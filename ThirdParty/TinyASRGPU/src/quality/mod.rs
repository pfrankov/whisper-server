//! Recording-level recognition for the native server. Reuse the device and weights,
//! but never keep audio, hints or evidence from a previous client.
mod align;
mod boundary;
mod input;
mod rank;
mod spelling;
mod timeline;
use timeline::Timeline;
pub(crate) mod words;

use crate::{
    Recognizer,
    audio::{self, Boundary, RATE},
    decoder::{Beam, Decoded, Decoder},
    fbank::Fbank,
};
use input::Audio;
use pollster::block_on;
use rank::{Ranker, Reading, Word};
use std::collections::BTreeMap;

/// The compact CUDA path commits whole search batches. Changing the matrix
/// shape for an early SSE delta can flip nearly tied predictions.
pub(crate) const CUDA_BATCH: usize = 256;

/// File profiles use the same checkpoint. Fast has no second acoustic pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    #[default]
    Quality,
    Fast,
}

/// Active CUDA kernel intervals in seconds. Model setup, PCM transfers,
/// feature extraction, output formatting and scoring are outside this clock.
#[derive(Default, Clone, Copy)]
pub struct DeviceTime {
    pub encoder: f64,
    pub greedy: f64,
    pub review: f64,
}
impl DeviceTime {
    pub fn total(self) -> f64 {
        self.encoder + self.greedy + self.review
    }
}

pub struct Engine {
    profile: Profile,
    compact: bool,
    model: Recognizer,
    language: String,
    request: Option<Request>,
}

struct Request {
    history: Option<Box<History>>,
    pending: Option<Timeline>,
}

struct History {
    terms: String,
    draft: Ranker,
    review: Ranker,
    checks: Ranker,
}

/// File and stream use the entire input and absolute end offsets. Language
/// processes one probed window and returns offsets relative to that input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delivery {
    File,
    Stream,
    Language,
}

/// Use the same spacing for cuts inside a Rust row and between Swift rows.
pub fn unspaced(language: &str) -> bool {
    let base = language.split_once('-').map_or(language, |(base, _)| base);
    ["ja", "zh", "yue", "th", "km", "lo", "my"]
        .iter()
        .any(|code| code.eq_ignore_ascii_case(base))
}

pub struct Segment {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub words: Vec<Word>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Span {
    from: usize,
    to: usize,
}

impl Span {
    fn start(self) -> f64 {
        self.from as f64 / RATE as f64
    }
    fn end(self) -> f64 {
        self.to as f64 / RATE as f64
    }

    fn segment(self, row: Reading) -> Option<Segment> {
        if row.text.is_empty() {
            return None;
        }
        Some(Segment {
            start: row.words.first().map_or(self.start(), |w| w.start),
            end: row.words.last().map_or(self.end(), |w| w.end),
            text: row.text,
            words: row.words,
        })
    }
}

impl Engine {
    pub fn new(weights: &[u8], language: &str, backend: &str) -> Result<Self, String> {
        Self::with_profile(weights, language, backend, Profile::Quality)
    }

    pub fn with_profile(
        weights: &[u8],
        language: &str,
        backend: &str,
        profile: Profile,
    ) -> Result<Self, String> {
        // The dense-frame models keep their original cadence. Only the
        // validated multilingual TDT pack uses the compact feature grid.
        let compact = profile == Profile::Fast
            && matches!(language.to_ascii_lowercase().as_str(), "en" | "ru" | "uk");
        Ok(Self {
            profile,
            compact,
            model: block_on(Recognizer::load_file(weights, language, backend, compact))?,
            language: language.to_ascii_lowercase(),
            request: None,
        })
    }

    pub fn backend(&self) -> &str {
        self.model.backend()
    }

    pub fn device_time(&self) -> Option<DeviceTime> {
        #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
        if let Some(cuda) = &self.model.cuda {
            return cuda.time();
        }
        None
    }

    pub fn clear(&mut self) {
        self.request = None;
        self.model.decoder.hints = Default::default();
    }

    pub fn begin(&mut self, terms: &str) -> Result<(), String> {
        self.start(terms, false)
    }

    /// Opt in to CUDA events only for the duration of a benchmark request.
    pub fn start(&mut self, terms: &str, _measure: bool) -> Result<(), String> {
        self.clear();
        #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
        if let Some(cuda) = &mut self.model.cuda {
            cuda.measure(_measure);
        }
        self.model.decoder.configure(terms, Beam::Greedy as u32)?;
        self.request = Some(Request {
            history: (self.profile == Profile::Quality).then(|| {
                Box::new(History {
                    terms: terms.to_owned(),
                    draft: Ranker::new(&self.language, terms),
                    review: Ranker::new(&self.language, terms),
                    checks: Ranker::new(&self.language, terms),
                })
            }),
            pending: None,
        });
        Ok(())
    }

    /// A file is normally one context. SSE commits bounded groups and keeps the
    /// language evidence across commits. Fast commits each row without a review.
    pub fn next_with(
        &mut self,
        samples: &[f32],
        delivery: Delivery,
        queue: usize,
        cpu: impl Fn(&[f32]) -> Option<Vec<f32>>,
        cancelled: impl Fn(usize) -> bool,
    ) -> Result<(usize, Vec<Segment>), String> {
        let request = self.request.as_mut().ok_or("Missing speech request")?;
        let mut state = match request.pending.take() {
            Some(state)
                if delivery == Delivery::Stream
                    && state.first.last().is_some_and(|s| s.to == samples.len()) =>
            {
                state
            }
            Some(_) => return Err("Recording changed during transcription".into()),
            None => Timeline::new(samples, &self.language, delivery, self.profile)?,
        };
        #[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
        let cuda = self.model.cuda.is_some();
        #[cfg(not(all(feature = "gpu", any(target_os = "windows", target_os = "linux"))))]
        let cuda = false;
        let step = state.step(delivery, cuda);
        let pcm = Audio {
            samples,
            power: std::borrow::Cow::Borrowed(&state.power),
        };
        let mut run = Run {
            model: &mut self.model,
            pcm: &pcm,
            cpu: &cpu,
            cancelled: &cancelled,
            processed: state.processed(),
            queue: queue.max(1),
            saved: Vec::new(),
        };
        let Some(history) = request.history.as_mut() else {
            let spans = &state.first[state.committed..step.stop];
            let mode = if self.compact {
                Mode::Compact
            } else {
                Mode::Single
            };
            let (decoded, _) = run.pass(spans, mode)?;
            let output = spans
                .iter()
                .zip(decoded)
                .filter_map(|(&span, words)| {
                    let tick = if self.compact {
                        let samples = span.to - span.from;
                        4. * samples as f64 / RATE as f64 / Fbank::compact_frames(samples) as f64
                    } else {
                        0.04
                    };
                    span.segment(Reading::greedy(&words, span.start(), span.end(), tick))
                })
                .collect();
            let consumed = state.first[step.stop - 1].to;
            if step.stop < state.first.len() {
                state.committed = step.stop;
                request.pending = Some(state);
            }
            return Ok((consumed, output));
        };
        let first = &state.first[..step.first];
        let review = &state.review[..step.review];
        let fresh = state.draft_rows.len();
        let new_first = &first[fresh..];
        let new_review = &review[state.review_rows.len()..];
        let plan = Schedule::new(&pcm, new_first, new_review)?;
        let inference::Recognition {
            draft,
            common,
            checked,
            refined,
        } = run.recognize(&plan)?;
        state.draft_rows.extend(ranked(
            new_first,
            &plan.draft,
            draft,
            &plan.shared,
            common,
            &mut history.draft,
        )?);
        state.review_rows.extend(ranked(
            new_review,
            &plan.review,
            refined,
            &plan.shared,
            checked,
            &mut history.review,
        )?);
        let dictionary = Ranker::new(&self.language, &history.terms);
        // The draft is also the anchor grid for long review windows. Rewriting
        // a past anchor would allow a word to cross an already emitted cut.
        spelling::correct(&mut state.draft_rows, &dictionary, fresh);
        let parts = &state.draft_rows;
        let aligned = align::align(&self.language, parts, first, &state.review_rows, review);
        let mut merged = std::mem::take(&mut state.frozen);
        // Keep only complete rows. Any cut longer than the next draft row
        // was decoded for alignment, and its tail belongs to a future step.
        for (old, next) in parts
            .iter()
            .zip(aligned)
            .take(step.stop + 1)
            .skip(merged.len())
        {
            let mut row = old.clone().refine(next);
            spelling::preserve(old, &mut row, &dictionary);
            merged.push(row);
        }
        let budget = boundary::budget(state.first.len()).saturating_sub(state.checked);
        let (indices, selected) = boundary::clips(
            &self.language,
            &pcm,
            first,
            parts,
            &merged,
            state.committed..step.stop,
            budget,
        )?;
        if !selected.is_empty() {
            let (checks, _) = run.pass(&selected, Mode::Boundary)?;
            let checks = ranked(
                &selected,
                &selected,
                checks,
                &[],
                vec![],
                &mut history.checks,
            )?;
            state.checked += indices.len();
            boundary::repair(
                &self.language,
                first,
                &mut merged,
                &indices,
                &checks,
                &history.terms,
            );
        }
        spelling::correct(&mut merged, &dictionary, state.committed);
        let consumed = first[step.stop - 1].to;
        let output = if step.stop < state.first.len() {
            // A repair can move a word from one row to the next. Commit the
            // ownership decision on both sides before returning the left row.
            let output = collect(
                &first[state.committed..step.stop],
                merged[state.committed..step.stop].iter().cloned(),
            );
            state.committed = step.stop;
            state.frozen = merged;
            request.pending = Some(state);
            output
        } else {
            collect(
                &first[state.committed..],
                merged.into_iter().skip(state.committed),
            )
        };
        Ok((consumed, output))
    }
}

fn collect(spans: &[Span], rows: impl Iterator<Item = Reading>) -> Vec<Segment> {
    spans
        .iter()
        .zip(rows)
        .filter_map(|(span, row)| span.segment(row))
        .collect()
}

/// Schedule equal acoustic inputs once, but run both independent token searches.
/// Quiet review windows have different samples even if the cuts coincide.
#[derive(Default)]
struct Schedule {
    draft: Vec<Span>,
    shared: Vec<Span>,
    review: Vec<Span>,
}

impl Schedule {
    fn new(pcm: &Audio<'_>, first: &[Span], review: &[Span]) -> Result<Self, String> {
        let mut jobs = Self::default();
        for &span in first {
            if review.binary_search(&span).is_ok() && pcm.gain(span)?.is_none() {
                jobs.shared.push(span);
            } else {
                jobs.draft.push(span);
            }
        }
        jobs.review.extend(
            review
                .iter()
                .copied()
                .filter(|s| jobs.shared.binary_search(s).is_err()),
        );
        Ok(jobs)
    }
}

/// Restore recording order before the first history-dependent operation.
fn ranked(
    timeline: &[Span],
    distinct: &[Span],
    primary: Vec<Decoded>,
    shared: &[Span],
    common: Vec<Decoded>,
    rank: &mut Ranker,
) -> Result<Vec<Reading>, String> {
    let mut rows: BTreeMap<_, _> = distinct
        .iter()
        .zip(primary)
        .chain(shared.iter().zip(common))
        .collect();
    timeline
        .iter()
        .map(|span| {
            let row = rows.remove(span).ok_or("Missing native decoder result")?;
            Ok(rank.select(row, span.start(), span.end()))
        })
        .collect()
}

mod inference;
use inference::{Mode, Run};

#[cfg(test)]
mod tests;
