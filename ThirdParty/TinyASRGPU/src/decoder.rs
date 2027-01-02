//! RNN-T and token-and-duration transducers. All catalogued models
//! share a 512-wide decoder/joiner. Emission times use UTF-16 in browsers.
#[cfg(target_os = "macos")]
mod accelerate;
mod beam;
mod punctuation;
pub(crate) use beam::Beam;
pub(crate) mod context;
#[cfg(feature = "gpu")]
pub(crate) mod tables;
use crate::tzf::Language;
use std::collections::BTreeMap;
use wide::f32x4;

pub(crate) const D: usize = 512;
/// One transducer frame per 40 ms. Share the output budget between the
/// two search implementations, including CPU-only WebAssembly builds.
pub(crate) const MAX_FRAMES: usize = crate::weights::MAX_TIME / 2;
pub(crate) const BEAM_TOKENS: usize = MAX_FRAMES * 6;
type Row = [f32; D];
type Tensors = BTreeMap<String, Vec<f32>>;

struct Matrix<const K: usize = D> {
    rows: Vec<f32>,
    bias: Vec<f32>,
}

impl<const K: usize> Matrix<K> {
    fn load(t: &mut Tensors, key: &str) -> Self {
        let rows = t.remove(&format!("{key}.weight")).unwrap();
        let bias = t
            .remove(&format!("{key}.bias"))
            .unwrap_or_else(|| vec![0.; rows.len() / K]);
        assert_eq!(rows.len(), bias.len() * K, "{key}");
        Self { rows, bias }
    }

    // IDs are strictly ascending. Compact in place to avoid a second copy
    // of large vocabularies (e.g. Chinese and Arabic).
    fn select(mut self, ids: &[usize]) -> Self {
        for (dst, &src) in ids.iter().enumerate() {
            if dst != src {
                self.rows.copy_within(src * K..(src + 1) * K, dst * K);
                self.bias[dst] = self.bias[src];
            }
        }
        self.rows.truncate(ids.len() * K);
        self.bias.truncate(ids.len());
        self
    }

    fn project(&self, input: &[[f32; K]], output: &mut [f32]) {
        #[cfg(target_os = "macos")]
        accelerate::project(&self.rows, input, &self.bias, output);
        #[cfg(not(target_os = "macos"))]
        for (x, dst) in input.iter().zip(output.chunks_exact_mut(self.bias.len())) {
            self.apply(x, dst);
        }
    }

    fn apply(&self, x: &[f32; K], dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.bias.len());
        matvec(&self.rows, x, &self.bias, dst);
    }
}

#[inline]
fn load4(x: &[f32]) -> f32x4 {
    f32x4::from(<[f32; 4]>::try_from(&x[..4]).unwrap())
}

// Reuse each 16-value input block across two outputs. Four independent
// accumulators per row preserve the reduction order of the single-row path.
#[cfg(any(test, not(target_os = "macos")))]
#[inline]
fn dot2<const K: usize>(a: &[f32; K], b: &[f32; K], x: &[f32; K]) -> [f32; 2] {
    let mut s = [[f32x4::ZERO; 4]; 2];
    for ((a, b), c) in a
        .as_chunks::<16>()
        .0
        .iter()
        .zip(b.as_chunks::<16>().0)
        .zip(x.as_chunks::<16>().0)
    {
        for i in 0..4 {
            let r = i * 4..i * 4 + 4;
            let v = load4(&c[r.clone()]);
            s[0][i] += load4(&a[r.clone()]) * v;
            s[1][i] += load4(&b[r]) * v;
        }
    }
    s.map(|q| ((q[0] + q[1]) + (q[2] + q[3])).reduce_add())
}

#[cfg(any(test, not(target_os = "macos")))]
#[inline]
fn dot<const K: usize>(w: &[f32; K], x: &[f32; K]) -> f32 {
    dot2(w, w, x)[0]
}

#[cfg(target_os = "macos")]
fn matvec<const K: usize>(w: &[f32], x: &[f32; K], b: &[f32], dst: &mut [f32]) {
    accelerate::project(w, std::slice::from_ref(x), b, dst);
}

#[cfg(not(target_os = "macos"))]
fn matvec<const K: usize>(w: &[f32], x: &[f32; K], b: &[f32], dst: &mut [f32]) {
    debug_assert!(K.is_multiple_of(16));
    debug_assert_eq!(w.len(), dst.len() * K);
    debug_assert_eq!(b.len(), dst.len());
    let rows = w.as_chunks::<K>().0;
    let mut i = 0;
    while i + 1 < dst.len() {
        let [u, v] = dot2(&rows[i], &rows[i + 1], x);
        dst[i] = u + b[i];
        dst[i + 1] = v + b[i + 1];
        i += 2;
    }
    if i < dst.len() {
        dst[i] = dot(&rows[i], x) + b[i];
    }
}

fn sigmoid(x: f32x4) -> f32x4 {
    f32x4::ONE / (f32x4::ONE + (-x).exp())
}

struct Lstm {
    input: Matrix,
    recurrent: Vec<f32>,
    projection: Matrix,
    // Only project a token's input to LSTM gates once across segments.
    gates: Vec<Option<Box<[f32]>>>,
}

impl Lstm {
    fn load(t: &mut Tensors, vocab: usize) -> Option<Self> {
        let mut bias = t.remove("decoder.lstm.bias_ih_l0")?;
        for (i, b) in bias.iter_mut().zip(&t["decoder.lstm.bias_hh_l0"]) {
            *i += b;
        }
        let mut projection = Matrix::load(t, "decoder.lstm_proj");
        let gate = t["decoder.lstm_gate_m.g"][0];
        for w in &mut projection.rows {
            *w *= gate;
        }
        Some(Self {
            input: Matrix {
                rows: t.remove("decoder.lstm.weight_ih_l0").unwrap(),
                bias,
            },
            recurrent: t.remove("decoder.lstm.weight_hh_l0").unwrap(),
            projection,
            gates: vec![None; vocab],
        })
    }

    fn advance(&mut self, s: &mut State, token: usize, embedding: &Row, y: &mut Row) {
        let input = self.gates[token].get_or_insert_with(|| {
            let mut gates = vec![0.; 4 * D];
            self.input.apply(embedding, &mut gates);
            gates.into_boxed_slice()
        });
        let mut gates = [0.; 4 * D];
        matvec(&self.recurrent, &s.hidden, input, &mut gates);
        for j in (0..D).step_by(4) {
            let next = sigmoid(load4(&gates[D + j..])) * load4(&s.cell[j..])
                + sigmoid(load4(&gates[j..])) * load4(&gates[2 * D + j..]).tanh();
            s.cell[j..j + 4].copy_from_slice(next.as_array());
            s.hidden[j..j + 4]
                .copy_from_slice((sigmoid(load4(&gates[3 * D + j..])) * next.tanh()).as_array());
        }
        let mut h = [0.; D];
        self.projection.apply(&s.hidden, &mut h);
        for (v, w) in y.iter_mut().zip(h) {
            *v += w;
        }
    }
}

// Grouped causal convolution over two (Zipformer) or three (Zapformer) tokens.
fn grouped<const N: usize>(w: &[f32], ctx: &[&Row]) -> Row {
    std::array::from_fn(|j| {
        let mut sum = 0.;
        for ch in 0..4 {
            let col = j / 4 * 4 + ch;
            let base = (j * 4 + ch) * N;
            if N == 2 {
                sum += ctx[0][col] * w[base] + ctx[1][col] * w[base + 1];
            } else {
                for k in 0..N {
                    sum += ctx[k][col] * w[base + k];
                }
            }
        }
        sum.max(0.)
    })
}

struct Conv2 {
    weights: Vec<f32>,
    bias: Vec<f32>,
    input: Matrix,
    output: Matrix<{ D / 2 }>,
    gate: f32,
}

impl Conv2 {
    fn load(t: &mut Tensors) -> Option<Self> {
        Some(Self {
            weights: t.remove("decoder.conv2_dw.weight")?,
            bias: t.remove("decoder.conv2_dw.bias").unwrap(),
            input: Matrix::load(t, "decoder.conv2_in"),
            output: Matrix::load(t, "decoder.conv2_out"),
            gate: t["decoder.conv2_gate.g"][0],
        })
    }

    fn apply(&self, w: &[f32], ctx: &[&Row]) -> Row {
        let mut dw: Row = self.bias.as_slice().try_into().unwrap();
        let mut last = [0.; D];
        for (tap, window) in ctx.windows(3).enumerate() {
            last = grouped::<3>(w, window);
            for (c, v) in dw.iter_mut().enumerate() {
                *v += self.weights[c * 4 + tap] * last[c];
            }
        }
        let mut vg = [0.; D];
        self.input.apply(&dw, &mut vg);
        let mut mid = [0.; D / 2];
        for (j, out) in mid.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let g = load4(&vg[D / 2 + j * 4..]);
            *out = (load4(&vg[j * 4..]) * (g * sigmoid(g))).to_array();
        }
        let mut res = [0.; D];
        self.output.apply(&mid, &mut res);
        for (v, z) in last.iter_mut().zip(res) {
            *v += self.gate * z;
        }
        last
    }
}

pub struct Decoder {
    hint_locale: &'static str,
    pub(crate) punctuation: Option<tinyasr::tpnc::Tpnc>,
    pub(crate) hints: context::Context,
    pub(crate) beam: Beam,
    pieces: Vec<String>,
    ids: Vec<usize>,
    embedding: Vec<f32>,
    conv: Vec<f32>,
    conv2: Option<Conv2>,
    lstm: Option<Lstm>,
    language: Option<Box<Row>>,
    decoder: Matrix,
    logits: Matrix,
    durations: Option<Matrix>,
}

#[derive(Clone)]
struct State {
    ctx: [usize; 6],
    cell: Row,
    hidden: Row,
    out: Row,
}

// The predictor depends on the emitted token sequence alone. Keep a
// bounded path for one live take (less than 800 KiB of recurrent state).
#[derive(Default)]
pub(crate) struct History(Vec<State>);

#[derive(Default)]
pub(crate) struct Decoded {
    pub text: String,
    // A single frame and confidence map for both native and JS word spans.
    pub frames: Vec<u16>,
    pub margins: Vec<u8>,
    pub rivals: Vec<(f32, Decoded)>,
    pub substitutions: Vec<u16>,
}

impl Decoded {
    // One local alternative reuses the chosen frame and raw margin. Keep
    // only letters inside the same word, without copying the whole window.
    // Layout per record: from, to, replacement length, UTF-16 code units.
    fn offer(&mut self, piece: &str, other: &str) {
        let boundary = piece.starts_with('▁');
        if boundary != other.starts_with('▁') || self.substitutions.len() >= 512 {
            return;
        }
        let a = piece.strip_prefix('▁').unwrap_or(piece);
        let b = other.strip_prefix('▁').unwrap_or(other);
        if a.is_empty()
            || b.is_empty()
            || a == b
            || !a.chars().chain(b.chars()).all(char::is_alphabetic)
        {
            return;
        }
        let from = self.frames.len() + usize::from(boundary && !self.text.is_empty());
        let to = from + a.encode_utf16().count();
        let n = b.encode_utf16().count();
        if to <= u16::MAX as usize && n <= 64 {
            self.substitutions
                .extend([from as u16, to as u16, n as u16]);
            self.substitutions.extend(b.encode_utf16());
        }
    }

    fn add_rival(&mut self, gap: f32, path: Decoded) {
        if !path.text.is_empty()
            && self.text != path.text
            && !self.rivals.iter().any(|(_, other)| other.text == path.text)
        {
            self.rivals.push((gap, path));
        }
    }

    fn append(&mut self, id: usize, piece: &str, _frame: usize, _margin: u8) {
        if id == 12 {
            return; // EOU updates decoder state but has no printable characters.
        }
        for c in piece.chars() {
            let c = if c == '▁' { ' ' } else { c };
            if self.text.is_empty() && c.is_whitespace() {
                continue;
            }
            self.text.push(c);
            {
                self.frames
                    .extend(std::iter::repeat_n(_frame as u16, c.len_utf16()));
                self.margins
                    .extend(std::iter::repeat_n(_margin, c.len_utf16()));
            }
        }
    }

    fn finish(mut self) -> Self {
        self.text.truncate(self.text.trim_end().len());
        {
            self.frames.truncate(self.text.encode_utf16().count());
            self.margins.truncate(self.frames.len());
        }
        self
    }
}

impl Decoder {
    pub fn load(mut t: Tensors, pieces: Vec<String>, language: &Language) -> Self {
        let ids = language.ids(&pieces);
        let hint_locale = match language.code {
            "tr" | "az" | "lt" => language.code,
            _ => "en",
        };
        assert_eq!(ids.first(), Some(&0));
        let embedding = t.remove("decoder.embedding.weight").unwrap();
        let language = t
            .get("lang_dec.weight")
            .map(|v| Box::new(v.as_chunks::<D>().0[language.slot]));
        let logits = Matrix::load(&mut t, "joiner.output_linear").select(&ids);
        Self {
            hint_locale,
            punctuation: None,
            hints: context::Context::default(),
            beam: Beam::Greedy,
            pieces,
            ids,
            language,
            logits,
            lstm: Lstm::load(&mut t, embedding.len() / D),
            embedding,
            conv: t.remove("decoder.conv.weight").unwrap(),
            conv2: Conv2::load(&mut t),
            decoder: Matrix::load(&mut t, "joiner.decoder_proj"),
            durations: t
                .contains_key("joiner.duration_linear.weight")
                .then(|| Matrix::load(&mut t, "joiner.duration_linear")),
        }
    }

    pub(crate) fn configure(&mut self, terms: &str, beam: u32) -> Result<(), &'static str> {
        let beam = Beam::try_from(beam)?;
        self.hints = context::Context::compile(&self.pieces, &self.ids, terms, self.hint_locale)?;
        self.beam = beam;
        Ok(())
    }

    fn advance(&mut self, s: &mut State, token: usize) {
        s.ctx.rotate_left(1);
        s.ctx[5] = token;
        let rows = self.embedding.as_chunks::<D>().0;
        let ctx = s.ctx.map(|id| &rows[id]);
        let mut y = match &self.conv2 {
            Some(c) => c.apply(&self.conv, &ctx),
            None => grouped::<2>(&self.conv, &ctx[4..]),
        };
        if let Some(lstm) = &mut self.lstm {
            lstm.advance(s, token, ctx[5], &mut y);
        }
        if let Some(lang) = &self.language {
            for (a, b) in y.iter_mut().zip(lang.iter()) {
                *a += b;
            }
        }
        self.decoder.apply(&y, &mut s.out);
    }

    fn initial_state(&mut self) -> State {
        let mut state = State {
            ctx: [0; 6],
            cell: [0.; D],
            hidden: [0.; D],
            out: [0.; D],
        };
        self.advance(&mut state, 0);
        state
    }

    // A spelling hint can influence the decision but cannot increase its
    // acoustic margin. Mark a change of winner as a candidate for review.
    fn rank_logits(&self, prefix: u32, logits: &mut [f32]) -> (usize, u8, usize) {
        let (raw, margin, runner) = top_two(logits);
        if self.hints.data.is_empty() {
            return (raw, margin, runner);
        }
        for (i, score) in logits.iter_mut().enumerate() {
            *score += self.hints.step(prefix, i).1;
        }
        let winner = best(logits, 0);
        if winner != raw {
            (winner, 0, 0)
        } else if self.hints.step(prefix, winner).1 != 0. {
            (winner, margin, 0)
        } else {
            (winner, margin, runner)
        }
    }

    fn offer(&self, out: &mut Decoded, token: usize, runner: usize, margin: u8) {
        if margin < 32 && runner != 0 && token != 12 {
            let other = self.ids[runner];
            if other != 12 {
                out.offer(&self.pieces[token], &self.pieces[other]);
            }
        }
    }

    pub fn decode(&mut self, ep: &[f32]) -> Result<Decoded, &'static str> {
        self.decode_with_history(ep, None)
    }

    pub(crate) fn decode_with_history(
        &mut self,
        ep: &[f32],
        mut saved: Option<&mut History>,
    ) -> Result<Decoded, &'static str> {
        if self.beam.refines() {
            return self.refine(ep).map(|p| self.punctuate(p));
        }
        if ep.is_empty() || !ep.len().is_multiple_of(D) || !ep.iter().all(|v| v.is_finite()) {
            return Err("Invalid encoder output");
        }
        let mut state = if let Some(history) = saved.as_deref_mut() {
            if history.0.is_empty() {
                history.0.push(self.initial_state());
            }
            history.0[0].clone()
        } else {
            self.initial_state()
        };
        let mut emitted = 0;
        let mut result = Decoded::default();
        let mut logits = vec![0.; self.ids.len()];
        let mut joined = [0.; D];
        let (mut t, mut run) = (0, 0);
        let mut prefix = 0;
        let limit = if self.durations.is_some() { 5 } else { 3 };
        while t < ep.len() / D {
            for (j, v) in joined.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *v = (load4(&ep[t * D + j * 4..]) + load4(&state.out[j * 4..]))
                    .tanh()
                    .to_array();
            }
            self.logits.apply(&joined, &mut logits);
            let (index, margin, runner) = self.rank_logits(prefix, &mut logits);
            if !self.hints.data.is_empty() {
                prefix = self.hints.step(prefix, index).0;
            }
            let token = self.ids[index];
            let mut step = if let Some(d) = &self.durations {
                let mut durations = [0.; 5];
                d.apply(&joined, &mut durations);
                best(&durations, usize::from(token == 0))
            } else {
                usize::from(token == 0)
            };
            if token != 0 {
                self.offer(&mut result, token, runner, margin);
                result.append(token, &self.pieces[token], t, margin);
                emitted += 1;
                // Re-evaluate the joiner and every score even on a hit.
                // A changed token invalidates every following state.
                if let Some(hit) = saved
                    .as_ref()
                    .and_then(|h| h.0.get(emitted))
                    .filter(|s| s.ctx[5] == token)
                {
                    state.clone_from(hit);
                } else {
                    self.advance(&mut state, token);
                    if let Some(history) = saved.as_deref_mut() {
                        history.0.truncate(emitted);
                        if emitted < 128 {
                            history.0.push(state.clone());
                        }
                    }
                }
            }
            run = if step == 0 { run + 1 } else { 0 };
            if run == limit {
                step = 1;
                run = 0;
            }
            t += step;
        }
        Ok(self.punctuate(result.finish()))
    }
}

// Seven bits fit above a 9-bit frame number in the existing GPU result.
// Ties have zero margin and retain the first compact token ID.
fn top_two(values: &[f32]) -> (usize, u8, usize) {
    let (mut index, mut runner, mut high, mut second) = (1, 0, values[1], f32::NEG_INFINITY);
    for (i, &s) in values.iter().enumerate().skip(2) {
        if s > high {
            second = high;
            runner = index;
            high = s;
            index = i;
        } else if s > second {
            second = s;
            runner = i;
        }
    }
    // Blank indicates no emission at this frame. Its score matters to
    // alignment but does not compete with a spelling when we emit a word.
    if values[0] >= high {
        return (0, 127, 0);
    }
    (index, ((high - second) * 8.0 + 0.5).min(127.) as u8, runner)
}

fn best(values: &[f32], start: usize) -> usize {
    let mut high = values[start];
    let mut winner = start;
    for (i, &score) in values.iter().enumerate().skip(start + 1) {
        if score > high {
            winner = i;
            high = score;
        }
    }
    winner
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn model() -> Decoder {
        let mut pieces = vec![String::new(); 13];
        pieces[4] = "▁тест".into();
        pieces[8] = "🌙".into();
        let matrix = |rows: usize| Matrix {
            rows: (0..rows * D).map(|i| i as f32).collect(),
            bias: vec![0.; rows],
        };
        Decoder {
            hint_locale: "ru",
            punctuation: None,
            hints: Default::default(),
            beam: Beam::Greedy,
            pieces,
            ids: vec![0, 4, 8, 12],
            embedding: (0..13 * D).map(|i| i as f32).collect(),
            conv: vec![0.; D * 8],
            conv2: None,
            lstm: None,
            language: None,
            decoder: matrix(D),
            logits: matrix(4),
            durations: None,
        }
    }

    #[test]
    fn live_history_rechecks_margins_and_discards_a_divergent_suffix() {
        // The sign of each input frame selects one of the two visible
        // tokens. The model emits three tokens per nonblank frame.
        let mut d = model();
        d.logits.rows.fill(0.);
        d.logits.rows[D] = 2.;
        d.logits.rows[2 * D] = -2.;
        let mut history = History::default();
        let a = d
            .decode_with_history(&[1.; 3 * D], Some(&mut history))
            .unwrap();
        assert_eq!(history.0.len(), 10);
        let mut changed = [0.25; 2 * D];
        changed[D] = -1.;
        let b = d.decode_with_history(&changed, Some(&mut history)).unwrap();
        let exact = d.decode(&changed).unwrap();
        assert_ne!(a.margins[0], b.margins[0]);
        assert_eq!(
            (b.text, b.frames, b.margins),
            (exact.text, exact.frames, exact.margins)
        );
        assert_eq!(history.0.len(), 7);
        assert_eq!(history.0[4].ctx[5], 8);
    }

    #[test]
    fn a_personal_hint_cannot_turn_a_close_choice_into_a_confident_word() {
        let mut d = model();
        d.configure("тест", 1).unwrap();
        assert_eq!(d.rank_logits(0, &mut [0., 3., 2.5, -1.]), (1, 4, 0));
        // A short ordinary term can break a near tie, even against
        // blank, but a full logit of contrary evidence must prevail.
        assert_eq!(d.rank_logits(0, &mut [0., 2., 2.25, -1.]), (1, 0, 0));
        assert_eq!(d.rank_logits(0, &mut [2.25, 2., 1., -1.]), (1, 0, 0));
        assert_eq!(d.rank_logits(0, &mut [0., 2., 3., -1.]), (2, 8, 1));
        assert_eq!(d.rank_logits(0, &mut [3., 2., 1., -1.]).0, 0);
        d.configure("", 1).unwrap();
        assert_eq!(d.rank_logits(0, &mut [0., 2., 3., -1.]), (2, 8, 1));
    }

    #[test]
    fn beam_validates_input_and_switches_back_to_one_best() {
        let mut d = model();
        assert!(d.configure("test", 0).is_err());
        d.configure("тест", 4).unwrap();
        assert!(d.decode(&[f32::NAN; D]).is_err());
        assert!(d.decode(&[0.; D - 1]).is_err());
        let x = d.decode(&[0.; D]).unwrap();
        assert_eq!(x.frames.len(), x.text.encode_utf16().count());
        d.configure("", 1).unwrap();
        assert!(d.hints.data.is_empty());
        assert_eq!(d.beam, Beam::Greedy);
    }

    #[test]
    fn output_keeps_emission_frames_aligned_to_utf16() {
        let mut out = Decoded::default();
        out.append(1, "▁▁", 0, 0);
        out.append(2, "▁Ночь", 3, 4);
        out.append(12, "\"", 5, 0);
        out.append(3, "▁🌙", 7, 1);
        out.append(4, "山и\u{306}", 7, 2);
        out.append(5, "!▁ ", 12, 30);
        let out = out.finish();
        assert_eq!(out.text, "Ночь 🌙山и\u{306}!");
        assert_eq!(out.frames, [3, 3, 3, 3, 7, 7, 7, 7, 7, 7, 12]);
        assert_eq!(out.margins, [4, 4, 4, 4, 1, 1, 1, 2, 2, 2, 30]);
    }

    #[test]
    fn winning_margin_covers_ties_and_same_lane_runners_up() {
        let mut v = vec![-2.0; 1025];
        v[7] = 5.0;
        v[263] = 4.625;
        assert_eq!(top_two(&v), (7, 3, 263));
        v[0] = 4.999; // Blanks compete for timing, not spelling.
        assert_eq!(top_two(&v), (7, 3, 263));
        v[1024] = 5.0;
        assert_eq!(top_two(&v), (7, 0, 1024));
        v[0] = 99.0;
        assert_eq!(top_two(&v), (0, 127, 0));
    }
    #[test]
    fn greedy_pieces_keep_word_boundaries_and_utf16_offsets() {
        let mut out = Decoded::default();
        out.offer("▁дом", "▁том");
        out.append(1, "▁дом🌙", 3, 5);
        out.offer("▁сон", "▁тон");
        out.offer("▁сон", "тон");
        out.offer("▁сон", "▁то н");
        out.offer("▁сон", "▁,");
        assert_eq!(
            out.substitutions,
            [
                0,
                3,
                3,
                'т' as u16,
                'о' as u16,
                'м' as u16,
                6,
                9,
                3,
                'т' as u16,
                'о' as u16,
                'н' as u16
            ]
        );
    }
    #[test]
    fn blank_moves_forward_and_ties_choose_first() {
        let d = [8., 4., 4., 1., 2.];
        assert_eq!(best(&d, 1), 1);
        assert_eq!(best(&d, 0), 0);
    }
    #[test]
    fn simd_dot_uses_entire_row() {
        let w = std::array::from_fn::<_, D, _>(|i| i as f32);
        assert_eq!(dot(&w, &[0.5; D]), (0..D).sum::<usize>() as f32 * 0.5);
    }
    #[test]
    fn paired_projection_preserves_odd_tail_and_bias() {
        let w = (0..5 * D)
            .map(|i| (i % 29) as f32 - 14.)
            .collect::<Vec<_>>();
        let x = std::array::from_fn::<_, D, _>(|j| (j % 17) as f32 / 16.);
        let bias = [1., 2., -3., 4., 5.];
        let mut y = [0.; 5];
        matvec(&w, &x, &bias, &mut y);
        for (row, actual) in y.into_iter().enumerate() {
            let expected = (0..D).fold(bias[row], |s, j| s + x[j] * w[row * D + j]);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn classifier_preserves_selected_rows() {
        let m = Matrix::<2> {
            rows: vec![0., 1., 2., 3., 4., 5., 6., 7.],
            bias: vec![1., 2., 3., 4.],
        }
        .select(&[0, 2, 3]);
        assert_eq!(m.rows, [0., 1., 4., 5., 6., 7.]);
        assert_eq!(m.bias, [1., 3., 4.]);
    }
}
