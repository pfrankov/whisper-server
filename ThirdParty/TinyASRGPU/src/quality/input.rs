use super::{Span, audio::Boundary};
use crate::audio;
use crate::fbank::Fbank;

/// The caller already owns validated 16 kHz mono PCM for the entire request.
pub(super) struct Audio<'a>(&'a [f32]);

impl<'a> Audio<'a> {
    pub(super) fn from_samples(samples: &'a [f32]) -> Self {
        Self(samples)
    }

    pub(super) fn slice(&self, span: Span) -> Result<&'a [f32], String> {
        self.0
            .get(span.from..span.to)
            .ok_or_else(|| "Invalid PCM range".into())
    }

    pub(super) fn windows(&self, boundary: Boundary, limit: usize) -> Result<Vec<Span>, String> {
        let mut at = 0;
        let mut spans = Vec::new();
        while at < self.0.len() && spans.len() < limit {
            let rest = &self.0[at..];
            let n = boundary.cut(rest, rest.len())?;
            spans.push(Span {
                from: at,
                to: at + n,
            });
            at += n;
        }
        if spans.is_empty() {
            return Err("Empty recording".into());
        }
        Ok(spans)
    }

    pub(super) fn features(
        &self,
        bank: &Fbank,
        batch: &[Span],
        lift: bool,
        saved: &[(usize, Vec<f32>)],
    ) -> Result<Vec<Vec<f32>>, String> {
        let mut frames = vec![Vec::new(); batch.len()];
        let fill = |offset: usize, slice: &mut [Vec<f32>]| -> Result<(), String> {
            for (dst, &span) in slice.iter_mut().zip(&batch[offset..]) {
                let pcm = self.slice(span)?;
                *dst = if lift && let Some(gain) = audio::quiet_gain(pcm) {
                    let lifted: Vec<_> = pcm.iter().map(|x| x * gain).collect();
                    bank.features(&lifted)
                } else {
                    bank.recut(pcm, span.from, saved)
                };
            }
            Ok(())
        };
        if frames.len() < 12 {
            fill(0, &mut frames)?
        } else {
            let workers = std::thread::available_parallelism().map_or(1, |v| v.get().min(4));
            let size = frames.len().div_ceil(workers);
            std::thread::scope(|scope| -> Result<(), String> {
                let (first, rest) = frames.split_at_mut(size);
                let mut handles = Vec::new();
                for (i, group) in rest.chunks_mut(size).enumerate() {
                    let run = &fill;
                    handles.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || run((i + 1) * size, group))
                            .map_err(|e| e.to_string())?,
                    );
                }
                fill(0, first)?;
                for handle in handles {
                    handle.join().map_err(|_| "Feature worker failed")??;
                }
                Ok(())
            })?;
        }
        Ok(frames)
    }
}
