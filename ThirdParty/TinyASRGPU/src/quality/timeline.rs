//! Both grids are planned on the original recording, before the first SSE
//! commit. Keep language evidence and decoded rows, never borrowed PCM.
use super::{Audio, Boundary, Delivery, Reading, Span, audio};

pub(super) struct Timeline {
    pub first: Vec<Span>,
    pub review: Vec<Span>,
    pub draft_rows: Vec<Reading>,
    pub review_rows: Vec<Reading>,
    pub checked: usize,
    // The last entry is the uncommitted right half of the most recent seam.
    pub frozen: Vec<Reading>,
    pub committed: usize,
}

pub(super) struct Step {
    pub stop: usize,
    pub first: usize,
    pub review: usize,
}

impl Timeline {
    pub fn new(samples: &[f32], lang: &str, delivery: Delivery) -> Result<Self, String> {
        let pcm = Audio::from_samples(samples);
        let cut = Boundary::for_language(lang);
        // Do not decode beyond the 16 s language probe in mixed speech.
        let (first, review) = if delivery == Delivery::Language {
            let window = pcm.windows(cut, 1)?;
            (window.clone(), window)
        } else {
            let first = pcm.windows(cut.file(), usize::MAX)?;
            let mut cut = cut;
            cut.limit = audio::REVIEW_WINDOW;
            (first, pcm.windows(cut, usize::MAX)?)
        };
        Ok(Self {
            first,
            review,
            draft_rows: vec![],
            review_rows: vec![],
            checked: 0,
            frozen: vec![],
            committed: 0,
        })
    }

    pub fn processed(&self) -> usize {
        let end = |grid: &[Span], n: usize| grid[..n].last().map_or(0, |s| s.to);
        end(&self.first, self.draft_rows.len()) + end(&self.review, self.review_rows.len())
    }

    pub fn step(&self, delivery: Delivery) -> Step {
        // One complete neighbour allows the seam to be reviewed before a
        // delta becomes irrevocable. Include the whole crossing review cut
        // and all draft anchors it can use. Never decode those rows twice.
        let n = self.first.len();
        let stop = if delivery != Delivery::Stream {
            n
        } else if self.committed == 0 {
            1
        } else {
            (self.committed + 48).min(n)
        };
        let next_end = self.first[stop.min(n - 1)].to;
        let review = self.review.partition_point(|s| s.from < next_end);
        let first = self
            .first
            .partition_point(|s| s.from < self.review[review - 1].to);
        Step {
            stop,
            first,
            review,
        }
    }
}
