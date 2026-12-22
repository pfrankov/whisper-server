use super::{Mode, Span, audio::Boundary};
use crate::audio::{self, BLOCK};
use crate::fbank::Fbank;
use std::borrow::Cow;

/// A file owns the energy map while planning. SSE borrows that map across
/// commits, so the original PCM never needs to be rescanned or retained here.
pub(super) struct Audio<'a> {
    pub samples: &'a [f32],
    pub power: Cow<'a, [f32]>,
}

impl<'a> Audio<'a> {
    pub(super) fn from_samples(samples: &'a [f32]) -> Result<Self, String> {
        Self::prefix(samples, samples.len())
    }

    pub(super) fn prefix(samples: &'a [f32], n: usize) -> Result<Self, String> {
        let blocks = samples[..n].as_chunks::<BLOCK>().0;
        // Independent blocks retain the scalar reduction order. For a long
        // recording split the read-only scan over a few memory streams.
        let power = if n < 120 * audio::RATE {
            audio::block_power(blocks)
        } else {
            let lanes = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
            let width = blocks.len().div_ceil(lanes);
            std::thread::scope(|scope| -> Result<_, String> {
                let (first, rest) = blocks.split_at(width);
                let mut handles = Vec::with_capacity(lanes - 1);
                for group in rest.chunks(width) {
                    handles.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || audio::block_power(group))
                            .map_err(|e| e.to_string())?,
                    );
                }
                let mut power = audio::block_power(first);
                power.reserve_exact(blocks.len() - first.len());
                for handle in handles {
                    power.extend(handle.join().map_err(|_| "Audio energy worker failed")?);
                }
                Ok(power)
            })?
        };
        Ok(Self {
            samples,
            power: Cow::Owned(power),
        })
    }

    pub(super) fn gain(&self, span: Span) -> Result<Option<f32>, String> {
        let pcm = self.slice(span)?;
        // Review cuts advance in whole 20 ms blocks, except for the final tail.
        let start = span.from / BLOCK;
        if !span.from.is_multiple_of(BLOCK) {
            return Err("Unaligned review window".into());
        }
        let power = self
            .power
            .get(start..start + pcm.len() / BLOCK)
            .ok_or("Missing review energy")?;
        Ok(audio::quiet_gain_from(pcm, power))
    }

    pub(super) fn slice(&self, span: Span) -> Result<&'a [f32], String> {
        self.samples
            .get(span.from..span.to)
            .ok_or_else(|| "Invalid PCM range".into())
    }

    pub(super) fn windows(&self, boundary: Boundary, limit: usize) -> Result<Vec<Span>, String> {
        // An invalid sample propagates through its squared block sum. Only
        // overflow from very large finite samples needs a second look.
        let n = if limit == 1 {
            boundary.lookahead(self.samples.len())
        } else {
            self.samples.len()
        };
        let (blocks, tail) = self.samples[..n].as_chunks::<BLOCK>();
        if self.power.len() < blocks.len()
            || !audio::finite(tail)
            || (!audio::finite(&self.power[..blocks.len()]) && !audio::finite(&self.samples[..n]))
        {
            return Err("Non-finite audio samples".into());
        }
        let mut at = 0;
        let mut spans = Vec::new();
        while at < self.samples.len() && spans.len() < limit {
            let n = boundary.cut_from(self.samples.len() - at, &self.power[at / BLOCK..])?;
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
        mode: Mode,
        saved: &[(usize, Vec<f32>)],
    ) -> Result<Vec<Vec<f32>>, String> {
        let mut frames = vec![Vec::new(); batch.len()];
        let fill = |offset: usize, slice: &mut [Vec<f32>]| -> Result<(), String> {
            for (dst, &span) in slice.iter_mut().zip(&batch[offset..]) {
                let pcm = self.slice(span)?;
                *dst = if mode == Mode::Compact {
                    bank.compact(pcm)
                } else if mode == Mode::Review
                    && let Some(gain) = self.gain(span)?
                {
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
            let workers = std::thread::available_parallelism().map_or(1, |v| v.get().min(8));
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
