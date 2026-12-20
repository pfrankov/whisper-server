//! Full-context search for a finished audio window. The acoustic encoder
//! runs once. Predictor states are shared until a surviving path emits.
use super::{D, Decoded, Decoder, State, context::Context, load4};
use std::rc::Rc;
use wide::f32x4;

const WIDTH: usize = 4;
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

fn best_tokens(values: &[f32]) -> [usize; WIDTH] {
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
    pub(crate) fn beam_four(&mut self, ep: &[f32], draft: Option<&super::History>) -> Result<Decoded, &'static str> {
        let paths = self.beam_paths(ep, false, draft)?;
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
            for path in choices.into_iter().take(WIDTH - 1) {
                used += 2 + path.text.len();
                if used > 2400 {
                    break;
                }
                result.add_rival(winner.score - path.score, self.render_path(path));
            }
        }
        Ok(result)
    }

    #[cfg(test)]
    pub(crate) fn alternatives(&mut self, ep: &[f32]) -> Result<Vec<(Decoded, f32)>, &'static str> {
        let mut paths = self.beam_paths(ep, true, None)?;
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

    fn beam_paths(&mut self, ep: &[f32], review: bool, draft: Option<&super::History>) -> Result<Vec<Path>, &'static str> {
        if ep.is_empty()
            || !ep.len().is_multiple_of(D)
            || ep.len() > 400 * D
            || !ep.iter().all(|v| v.is_finite())
            || self.ids.len() < WIDTH
        {
            return Err("Invalid encoder output");
        }
        let frames = ep.len() / D;
        let tdt = self.durations.is_some();
        let mut lattice = vec![Vec::new(); frames + 1];
        lattice[0].push(Path {
            predictor: Rc::new(draft.and_then(|h|h.0.first()).cloned().unwrap_or_else(||self.initial_state())),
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
                live.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                live.truncate(width);
                let mut stay = Vec::new();
                rnnt.clear();
                for (h, joined) in live.iter_mut().zip(&mut joined) {
                    if h.pending {
                        // Reuse a predictor only when its entire emitted prefix matches the draft.
                        // Beam scores and acoustic evidence are always recomputed.
                        if let Some(states) = draft.and_then(|d|d.0.get(1..=h.text.len()))
                            && states.iter().zip(h.text.iter()).all(|(s,t)|s.ctx[5]==t.id) {
                            Rc::make_mut(&mut h.predictor).clone_from(states.last().unwrap());
                        } else {
                            self.advance(Rc::make_mut(&mut h.predictor), h.text.last().unwrap().id);
                        }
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
                    for k in best_tokens(&logits) {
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
                // Modified RNN-T beam search keeps the four best path/token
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
        assert!(d.refine);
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
