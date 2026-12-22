//! Both grids are planned on the original recording, before the first SSE
//! commit. Keep language evidence and decoded rows, never borrowed PCM.
use super::{Audio, Boundary, Delivery, Profile, Reading, Span, audio};

pub(super) struct Timeline {
    pub power: Vec<f32>,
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
    pub fn new(
        samples: &[f32],
        lang: &str,
        delivery: Delivery,
        profile: Profile,
    ) -> Result<Self, String> {
        let cut = Boundary::for_language(lang);
        let pcm = if delivery == Delivery::Language {
            Audio::prefix(samples, cut.lookahead(samples.len()))
        } else {
            Audio::from_samples(samples)
        }?;
        // Do not decode beyond the 16 s language probe in mixed speech.
        let (first, review) = if delivery == Delivery::Language {
            let window = pcm.windows(cut, 1)?;
            if profile == Profile::Fast {
                (window, Vec::new())
            } else {
                (window.clone(), window)
            }
        } else {
            let first = pcm.windows(cut.file(), usize::MAX)?;
            if profile == Profile::Fast {
                (first, Vec::new())
            } else {
                let mut cut = cut;
                cut.limit = audio::REVIEW_WINDOW;
                (first, pcm.windows(cut, usize::MAX)?)
            }
        };
        Ok(Self {
            power: pcm.power.into_owned(),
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
        let draft = end(&self.first, self.draft_rows.len());
        if self.review.is_empty() {
            end(&self.first, self.committed) * 2
        } else {
            draft + end(&self.review, self.review_rows.len())
        }
    }

    pub fn step(&self, delivery: Delivery, cuda: bool) -> Step {
        // One complete neighbour allows the seam to be reviewed before a
        // delta becomes irrevocable. Include the whole crossing review cut
        // and all draft anchors it can use. Never decode those rows twice.
        let n = self.first.len();
        let stop = if delivery != Delivery::Stream {
            n
        } else if cuda && (self.review.is_empty() || self.committed > 0) {
            // Review emits the first complete row immediately. Subsequent
            // commits use a full CUDA queue, matching file matrix shapes.
            (self.committed + super::CUDA_BATCH).min(n)
        } else if self.committed == 0 {
            1
        } else {
            (self.committed + 48).min(n)
        };
        if self.review.is_empty() {
            return Step {
                stop,
                first: stop,
                review: 0,
            };
        }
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
