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

pub struct Engine {
    model: Recognizer,
    language: String,
    request: Option<Request>,
}

struct Request {
    terms: String,
    draft: Ranker,
    review: Ranker,
    checks: Ranker,
    pending: Option<Timeline>,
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
        Ok(Self {
            model: block_on(Recognizer::load(weights, language, backend))?,
            language: language.to_ascii_lowercase(),
            request: None,
        })
    }

    pub fn backend(&self) -> &str {
        self.model.backend()
    }

    pub fn clear(&mut self) {
        self.request = None;
        self.model.decoder.hints = Default::default();
    }

    pub fn begin(&mut self, terms: &str) -> Result<(), String> {
        self.clear();
        self.model.decoder.configure(terms, Beam::Greedy as u32)?;
        self.request = Some(Request {
            terms: terms.to_owned(),
            draft: Ranker::new(&self.language, terms),
            review: Ranker::new(&self.language, terms),
            checks: Ranker::new(&self.language, terms),
            pending: None,
        });
        Ok(())
    }

    /// A file is normally one context. SSE commits bounded groups and keeps the
    /// two rankers across commits. The device queue is independent of that split.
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
            None => Timeline::new(samples, &self.language, delivery)?,
        };
        let step = state.step(delivery);
        let pcm = Audio::from_samples(samples);
        let mut run = Run {
            model: &mut self.model,
            pcm: &pcm,
            cpu: &cpu,
            cancelled: &cancelled,
            processed: state.processed(),
            queue: queue.max(1),
            saved: Vec::new(),
        };
        let first = &state.first[..step.first];
        let review = &state.review[..step.review];
        let fresh = state.draft_rows.len();
        let new_first = &first[fresh..];
        let new_review = &review[state.review_rows.len()..];
        let plan = Schedule::new(&pcm, new_first, new_review)?;
        let (draft, _) = run.pass(&plan.draft, Mode::Draft)?;
        let (common, checked) = run.pass(&plan.shared, Mode::Shared)?;
        state.draft_rows.extend(ranked(
            new_first,
            &plan.draft,
            draft,
            &plan.shared,
            common,
            &mut request.draft,
        )?);
        let (refined, _) = run.pass(&plan.review, Mode::Review)?;
        state.review_rows.extend(ranked(
            new_review,
            &plan.review,
            refined,
            &plan.shared,
            checked,
            &mut request.review,
        )?);
        let dictionary = Ranker::new(&self.language, &request.terms);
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
                &mut request.checks,
            )?;
            state.checked += indices.len();
            boundary::repair(
                &self.language,
                first,
                &mut merged,
                &indices,
                &checks,
                &request.terms,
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
            if review.binary_search(&span).is_ok() && audio::quiet_gain(pcm.slice(span)?).is_none()
            {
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
