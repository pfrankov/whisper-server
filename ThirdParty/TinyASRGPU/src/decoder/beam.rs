//! Full-context search for a finished audio window. The acoustic encoder
//! runs once. Predictor states are shared until a surviving path emits.
use super::{BEAM_TOKENS, D, Decoded, Decoder, MAX_FRAMES, State, context::Context, load4};
use std::rc::Rc;
use wide::f32x4;

/// Keep the configured width distinct even when a warm worker changes modes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Beam {
    Greedy = 1,
    Four = 4,
    Five = 5,
}

impl TryFrom<u32> for Beam {
    type Error = &'static str;

    fn try_from(width: u32) -> Result<Self, Self::Error> {
        match width {
            1 => Ok(Self::Greedy),
            4 => Ok(Self::Four),
            5 => Ok(Self::Five),
            _ => Err("Expected beam 1, 4 or 5"),
        }
    }
}

impl Beam {
    pub(crate) const GAP: f32 = 4.0;
    // Only bucket ranking uses this resolution. Keep path probabilities,
    // confidence margins and the pruning gap in their original precision.
    pub(crate) const RANK_SCALE: f32 = 32768.;

    pub(crate) const fn refines(self) -> bool {
        !matches!(self, Self::Greedy)
    }

    pub(crate) const fn width(self) -> usize {
        self as usize
    }
}

// Wider search is confined to excerpts explicitly requested by the reader.
const REVIEW_WIDTH: usize = 12;
#[derive(Clone, Copy)]
struct Token {
    id: usize,
    frame: u16,
    margin: u8,
}

#[derive(Clone)]
struct Path {
    predictor: Rc<State>,
    text: Rc<Vec<Token>>,
    pending: bool,
    score: f32,
    prefix: u32,
}

fn log_add(a: f32, b: f32) -> f32 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

// CPU and GPU reductions can differ by a few units in the last place.
// Prefer the latest arrival at tied ranks, as in choose_live. Keep the
// original scores for pruning and for merging identical token histories.
fn rank_duration_paths(live: &mut [Path]) {
    live.reverse();
    live.sort_by_key(|h| -(h.score * Beam::RANK_SCALE).round_ties_even() as i64);
}

fn spoken(path: &Path, pieces: &[String]) -> bool {
    path.text
        .iter()
        .any(|t| t.id != 12 && pieces[t.id].chars().any(char::is_alphanumeric))
}

// Recognition can split the evidence for speech over several spellings,
// while the entire silence hypothesis has a single path. Decide whether
// speech was present before selecting one spelling, without forcing text.
fn select_path<'a>(paths: &'a [Path], pieces: &[String]) -> Option<&'a Path> {
    let mut speech = f32::NEG_INFINITY;
    let mut silence = f32::NEG_INFINITY;
    let mut best = None;
    let mut empty = None;
    for path in paths {
        let (total, winner) = if spoken(path, pieces) {
            (&mut speech, &mut best)
        } else {
            (&mut silence, &mut empty)
        };
        *total = log_add(*total, path.score);
        if winner.is_none_or(|prev: &Path| path.score > prev.score) {
            *winner = Some(path);
        }
    }
    if speech > silence { best } else { empty }
}

fn merge(group: &mut Vec<Path>, path: Path) {
    if let Some(old) = group.iter_mut().find(|x| {
        x.text.len() == path.text.len()
            && x.text
                .iter()
                .rev()
                .zip(path.text.iter().rev())
                .all(|(a, b)| a.id == b.id)
    }) {
        let mass = log_add(old.score, path.score);
        if path.score > old.score {
            *old = path;
        }
        old.score = mass;
    } else {
        group.push(path);
    }
}

fn log_sum_exp(values: &[f32]) -> f32 {
    let high = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = f32x4::ZERO;
    let (rows, tail) = values.as_chunks::<4>();
    for row in rows {
        sum += (f32x4::from(*row) - f32x4::splat(high)).exp();
    }
    let rest: f32 = tail.iter().map(|v| (v - high).exp()).sum();
    high + (sum.reduce_add() + rest).ln()
}

fn best_tokens<const WIDTH: usize>(values: &[f32]) -> [usize; WIDTH] {
    let mut top = [0; WIDTH];
    let mut count = 0;
    for (i, &v) in values.iter().enumerate() {
        if count == WIDTH && v <= values[top[WIDTH - 1]] {
            continue;
        }
        let rank = top[..count].partition_point(|&k| values[k] >= v);
        let end = count.min(WIDTH - 1);
        top.copy_within(rank..end, rank + 1);
        top[rank] = i;
        count = (count + 1).min(WIDTH);
    }
    top
}

#[derive(Clone, Copy)]
struct Extension {
    score: f32,
    token: Token,
    prefix: u32,
    jump: usize,
}

impl Path {
    fn child(&self, output: Extension) -> Self {
        let mut next = self.clone();
        next.score = output.score;
        next.prefix = output.prefix;
        if output.token.id != 0 {
            Rc::make_mut(&mut next.text).push(output.token);
            next.pending = true;
        }
        next
    }
}

impl Decoder {
    pub(super) fn refine(&mut self, ep: &[f32]) -> Result<Decoded, &'static str> {
        let paths = match self.beam {
            Beam::Four => self.beam_paths::<4>(ep, false)?,
            Beam::Five => self.beam_paths::<5>(ep, false)?,
            Beam::Greedy => unreachable!("greedy decoding does not use beam search"),
        };
        let winner = select_path(&paths, &self.pieces).ok_or("Empty token search")?;
        let mut result = self.render_path(winner);
        if spoken(winner, &self.pieces) {
            // Keep the same order, ties and bounded output as beam.wgsl.
            let mut choices: Vec<_> = paths
                .iter()
                .filter(|p| !std::ptr::eq(*p, winner) && spoken(p, &self.pieces))
                .collect();
            choices.sort_by(|a, b| b.score.total_cmp(&a.score));
            let mut used = winner.text.len();
            for path in choices.into_iter().take(self.beam.width() - 1) {
                used += 2 + path.text.len();
                if used > BEAM_TOKENS {
                    break;
                }
                result.add_rival(winner.score - path.score, self.render_path(path));
            }
        }
        Ok(result)
    }

    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn alternatives(&mut self, ep: &[f32]) -> Result<Vec<(Decoded, f32)>, &'static str> {
        let mut paths = self.beam_paths::<4>(ep, true)?;
        paths.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        let mut choices: Vec<(Decoded, f32)> = Vec::new();
        for path in &paths {
            let gap = paths[0].score - path.score;
            if gap > 6. || choices.len() == REVIEW_WIDTH {
                break;
            }
            let result = self.render_path(path);
            if result.text.chars().any(char::is_alphanumeric)
                && !choices.iter().any(|(p, _)| p.text == result.text)
            {
                choices.push((result, gap));
            }
        }
        Ok(choices)
    }

    fn beam_paths<const WIDTH: usize>(
        &mut self,
        ep: &[f32],
        review: bool,
    ) -> Result<Vec<Path>, &'static str> {
        if ep.is_empty()
            || !ep.len().is_multiple_of(D)
            || ep.len() > MAX_FRAMES * D
            || !ep.iter().all(|v| v.is_finite())
            || self.ids.len() < WIDTH
        {
            return Err("Invalid encoder output");
        }
        let frames = ep.len() / D;
        let tdt = self.durations.is_some();
        let mut lattice = vec![Vec::new(); frames + 1];
        lattice[0].push(Path {
            predictor: Rc::new(self.initial_state()),
            score: 0.,
            text: Rc::new(Vec::new()),
            prefix: 0,
            pending: false,
        });
        let mut joined = [[0.; D]; REVIEW_WIDTH];
        let mut scores = vec![0.; self.ids.len() * REVIEW_WIDTH];
        let mut duration = [0.; 5];
        let mut pairs = Vec::with_capacity(WIDTH * 5);
        let width = if review { REVIEW_WIDTH } else { WIDTH };
        let mut rnnt = Vec::with_capacity(width * WIDTH);
        // Dictionary spellings are separate choices in the editor. Keep
        // the alternatives from the audio independent of a previous edit.
        let contextual = !review && !self.hints.data.is_empty();
        for t in 0..frames {
            let mut live = std::mem::take(&mut lattice[t]);
            for round in 0..=5 {
                if live.is_empty() {
                    break;
                }
                if tdt && !review {
                    rank_duration_paths(&mut live);
                } else {
                    live.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                }
                live.truncate(width);
                // Duration paths have already merged at this frame. Do not
                // prune RNN-T paths before their global path/token ranking.
                if tdt && !review && self.beam == Beam::Five {
                    let cutoff = live[0].score - Beam::GAP;
                    live.retain(|p| p.score >= cutoff);
                }
                let mut stay = Vec::new();
                rnnt.clear();
                for (h, joined) in live.iter_mut().zip(&mut joined) {
                    if h.pending {
                        self.advance(Rc::make_mut(&mut h.predictor), h.text.last().unwrap().id);
                        h.pending = false;
                    }
                    for (j, row) in joined.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        *row = (load4(&ep[t * D + 4 * j..]) + load4(&h.predictor.out[4 * j..]))
                            .tanh()
                            .to_array();
                    }
                }
                let rows = live.len();
                let values = &mut scores[..self.ids.len() * rows];
                self.logits.project(&joined[..rows], values);
                for (index, h) in live.iter().enumerate() {
                    let joined = &joined[index];
                    let logits = &mut values[index * self.ids.len()..(index + 1) * self.ids.len()];
                    let norm = log_sum_exp(logits);
                    let (winner, margin, _) = if contextual {
                        self.rank_logits(h.prefix, logits)
                    } else {
                        super::top_two(&logits)
                    };
                    if let Some(head) = &self.durations {
                        head.apply(joined, &mut duration);
                        let norm = log_sum_exp(&duration);
                        for v in &mut duration {
                            *v -= norm
                        }
                    }
                    pairs.clear();
                    for k in best_tokens::<WIDTH>(&logits) {
                        let id = self.ids[k];
                        let token = Token {
                            id,
                            frame: t as u16,
                            margin: if k == winner { margin } else { 0 },
                        };
                        let prefix = if contextual {
                            self.hints.step(h.prefix, k).0
                        } else {
                            0
                        };
                        let score = h.score + (logits[k] - norm);
                        if tdt {
                            for (jump, &step) in
                                duration.iter().enumerate().skip(usize::from(id == 0))
                            {
                                pairs.push(Extension {
                                    score: score + step,
                                    token,
                                    prefix,
                                    jump,
                                });
                            }
                        } else {
                            rnnt.push((
                                index,
                                Extension {
                                    score,
                                    token,
                                    prefix,
                                    jump: 1,
                                },
                            ));
                        }
                    }
                    // Duration-based models may emit several symbols before
                    // moving on, or skip frames. Compare only at the same frame.
                    if tdt {
                        pairs.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                        for &output in pairs.iter().take(WIDTH) {
                            let mut child = h.child(output);
                            if output.jump == 0 && round < 5 {
                                merge(&mut stay, child);
                            } else {
                                let next = (t + output.jump.max(1)).min(frames);
                                if next == frames {
                                    child.score -= Context::refund(child.prefix)
                                }
                                merge(&mut lattice[next], child);
                            }
                        }
                    }
                }
                // Modified RNN-T beam search keeps the best path/token
                // pairs globally, one emission or a blank per frame.
                if !tdt {
                    rnnt.sort_unstable_by(|a, b| b.1.score.total_cmp(&a.1.score));
                    for &(index, output) in rnnt.iter().take(width) {
                        let mut child = live[index].child(output);
                        if t + 1 == frames {
                            child.score -= Context::refund(child.prefix)
                        }
                        merge(&mut lattice[t + 1], child);
                    }
                    break;
                }
                live = stay;
            }
        }
        Ok(lattice.pop().unwrap())
    }

    fn render_path(&self, winner: &Path) -> Decoded {
        let mut result = Decoded::default();
        for token in winner.text.iter() {
            result.append(
                token.id,
                &self.pieces[token.id],
                token.frame as usize,
                token.margin,
            );
        }
        result.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn five_words() -> Decoder {
        let mut d = crate::decoder::tests::model();
        d.ids = vec![0, 4, 5, 6, 7, 8];
        for (id, word) in (4..=8).zip(["one", "two", "three", "four", "five"]) {
            d.pieces[id] = format!("▁{word}");
        }
        d.logits.rows = vec![0.; 6 * D];
        d.logits.bias = vec![-12., 5., 4., 3., 2., 1.];
        // Force a one-frame jump so the greedy transducer also emits once.
        d.durations = Some(crate::decoder::Matrix {
            rows: vec![0.; 5 * D],
            bias: vec![-100., 0., -100., -100., -100.],
        });
        d
    }

    #[test]
    fn close_duration_scores_keep_the_same_fifth_path_on_both_reductions() {
        let predictor = Rc::new(five_words().initial_state());
        // Two observed GPU reductions reverse the order of the last
        // two paths. Their different histories also change a word time.
        for (early, late) in [(-9.4077425, -9.40775), (-9.407759, -9.407753)] {
            let scores = [-9.36, -9.09, -8.29, early, late, -7.09];
            let mut live: Vec<_> = scores
                .iter()
                .enumerate()
                .map(|(i, &score)| Path {
                    predictor: predictor.clone(),
                    score,
                    prefix: i as u32,
                    text: Rc::new(vec![]),
                    pending: false,
                })
                .collect();
            rank_duration_paths(&mut live);
            assert_eq!(
                live.iter().map(|h| h.prefix).collect::<Vec<_>>(),
                [5, 2, 1, 0, 4, 3]
            );
            assert!(live.iter().all(|h| h.score == scores[h.prefix as usize]));
        }
    }

    #[test]
    fn five_paths_reach_the_ranker_without_changing_the_other_modes() {
        let mut d = five_words();
        let audio = [0.; D];
        for (width, rivals) in [(4, 3), (5, 4), (4, 3), (1, 0)] {
            d.configure("", width).unwrap();
            let result = d.decode(&audio).unwrap();
            assert_eq!(result.text, "one");
            assert_eq!(result.rivals.len(), rivals);
            if width == 5 {
                assert_eq!(result.rivals[3].1.text, "five");
                assert_eq!(result.rivals[3].1.frames, [0; 4]);
            }
        }
    }

    #[test]
    fn only_beam_five_prunes_weak_prefixes_of_duration_models() {
        let mut d = five_words();
        let audio = [0.; 2 * D];
        let mut has_prefix = |beam, gap: f32, duration: bool| {
            if !duration {
                d.durations = None;
            }
            d.logits.bias = vec![-20., 0., -gap, -10., -11., -12.];
            d.configure("", beam).unwrap();
            d.decode(&audio)
                .unwrap()
                .rivals
                .iter()
                .any(|(_, path)| path.text == "two one")
        };
        assert!(has_prefix(4, 4.5f32, true));
        assert!(has_prefix(5, 3.5, true));
        assert!(!has_prefix(5, 4.5, true));
        assert!(has_prefix(5, 4.5, false));
    }

    #[test]
    fn review_returns_distinct_hypotheses_and_leaves_the_main_decoder_alone() {
        let mut d = crate::decoder::tests::model();
        d.pieces[8] = "▁текст".into();
        d.logits.rows.fill(0.);
        d.logits.bias.copy_from_slice(&[-6., 3., 2., -7.]);
        d.configure("", 4).unwrap();
        let x = [0.; D];
        let before = d.decode(&x).unwrap();
        assert_eq!(before.rivals.len(), 1);
        assert_eq!(before.rivals[0].1.text, "текст");
        assert!((before.rivals[0].0 - 1.).abs() < 1e-4);
        assert_eq!(before.rivals[0].1.frames, [0; 5]);
        d.configure("текст\nGitHub", 4).unwrap();
        let before = d.decode(&x).unwrap();
        let choices = d.alternatives(&x).unwrap();
        assert_eq!(
            choices
                .iter()
                .map(|(p, _)| p.text.as_str())
                .collect::<Vec<_>>(),
            ["тест", "текст"]
        );
        assert!(
            choices
                .iter()
                .all(|(p, _)| p.text.encode_utf16().count() == p.frames.len())
        );
        assert_eq!(choices[0].1, 0.);
        assert!((choices[1].1 - 1.).abs() < 1e-4);
        assert_eq!(d.decode(&x).unwrap().text, before.text);
        assert!(d.alternatives(&[f32::NAN; D]).is_err());
        assert_eq!(d.decode(&x).unwrap().text, before.text);
        assert_eq!(d.beam, Beam::Four);
        d.configure("", 1).unwrap();
        assert!(d.decode(&x).unwrap().rivals.is_empty());
    }
    #[test]
    fn evidence_from_several_spellings_can_beat_a_blank_but_silence_stays_empty() {
        let pieces = ["", "Мир", "мир"].map(str::to_owned);
        let predictor = Rc::new(State {
            ctx: [0; 6],
            hidden: [0.; D],
            cell: [0.; D],
            out: [0.; D],
        });
        let candidate = |id, prob: f32| Path {
            predictor: predictor.clone(),
            pending: false,
            prefix: 0,
            text: Rc::new(if id == 0 {
                Vec::new()
            } else {
                vec![Token {
                    id,
                    frame: 0,
                    margin: 0,
                }]
            }),
            score: prob.ln(),
        };
        let spoken = [candidate(0, 0.4), candidate(1, 0.33), candidate(2, 0.27)];
        assert_eq!(select_path(&spoken, &pieces).unwrap().text[0].id, 1);
        let quiet = [candidate(0, 0.8), candidate(1, 0.12), candidate(2, 0.08)];
        assert!(select_path(&quiet, &pieces).unwrap().text.is_empty());
    }
    #[test]
    fn ties_keep_token_order_and_last_row_can_win() {
        assert_eq!(best_tokens(&[0., 3., 4., 2., 4., 8.]), [5, 2, 4, 1]);
        assert_eq!(best_tokens(&[0.; 9]), [0, 1, 2, 3]);
        assert!((log_sum_exp(&[1000.; 5]) - 1000. - 5f32.ln()).abs() < 0.0001);
    }
}
