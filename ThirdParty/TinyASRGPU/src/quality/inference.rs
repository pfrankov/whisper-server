use super::{Audio, Beam, Decoded, Decoder, Fbank, Recognizer, Span};
use pollster::block_on;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Draft,
    Shared,
    Review,
    Boundary,
}

type Results = (Vec<Decoded>, Vec<Decoded>);
type Projection<'a> = dyn Fn(&[f32]) -> Option<Vec<f32>> + 'a;

pub(super) struct Run<'a> {
    pub model: &'a mut Recognizer,
    pub pcm: &'a Audio<'a>,
    pub cpu: &'a Projection<'a>,
    pub cancelled: &'a dyn Fn(usize) -> bool,
    pub processed: usize,
    pub queue: usize,
    pub saved: Vec<(usize, Vec<f32>)>,
}

impl Mode {
    fn capacity_beam(self) -> Beam {
        match self {
            Self::Draft | Self::Boundary => Beam::Greedy,
            Self::Shared | Self::Review => Beam::Five,
        }
    }

    fn search(
        self,
        decoder: &mut Decoder,
        mut infer: impl FnMut(&mut Decoder) -> Result<Vec<Decoded>, String>,
    ) -> Result<Results, String> {
        decoder.beam = if self == Self::Review {
            Beam::Five
        } else {
            Beam::Greedy
        };
        let first = infer(decoder)?;
        let second = if self == Self::Shared {
            decoder.beam = Beam::Five;
            infer(decoder)?
        } else {
            Vec::new()
        };
        Ok((first, second))
    }
}

impl Run<'_> {
    fn check(&self) -> Result<(), String> {
        if (self.cancelled)(self.processed) {
            Err("Recognition cancelled".into())
        } else {
            Ok(())
        }
    }

    fn prepare(&mut self, mode: Mode, count: usize) -> Result<usize, String> {
        self.model.decoder.beam = mode.capacity_beam();
        #[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
        if let Some(cuda) = &mut self.model.cuda {
            return cuda.prepare(&self.model.decoder, &self.model.encoder.template);
        }
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.model.encoder.gpu.as_mut() {
            let result = block_on(gpu.prepare_search(&self.model.decoder, count));
            return Ok(self.model.encoder.gpu_result(result)?.unwrap_or(1));
        }
        Ok(1)
    }

    fn decode(&mut self, inputs: &[&[f32]], mode: Mode) -> Result<Results, String> {
        if inputs.is_empty() {
            return Ok(Results::default());
        }
        #[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
        if let Some(cuda) = &mut self.model.cuda {
            let spans = cuda.project_batch(&self.model.encoder.template, inputs)?;
            return mode.search(&mut self.model.decoder, |decoder| {
                cuda.search_batch(decoder, &spans)
            });
        }
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.model.encoder.gpu.as_mut() {
            let result = block_on(gpu.project_batch(
                &self.model.encoder.template,
                inputs,
                mode.capacity_beam(),
            ))
            .and_then(|spans| {
                mode.search(&mut self.model.decoder, |decoder| {
                    block_on(gpu.search_batch(decoder, &spans))
                })
            });
            if let Some(rows) = self.model.encoder.gpu_result(result)? {
                return Ok(rows);
            }
        }
        // No evidence is committed until a whole group succeeds. A lost
        // automatic adapter can replay this group with one CPU check per window.
        let mut rows = Results::default();
        for &input in inputs {
            self.check()?;
            let ep = match (self.cpu)(input) {
                Some(ep) => ep,
                None => block_on(self.model.encoder.encode(input.to_vec(), None))?,
            };
            let (first, second) = mode.search(&mut self.model.decoder, |decoder| {
                Ok(vec![decoder.decode(&ep)?])
            })?;
            rows.0.extend(first);
            rows.1.extend(second);
        }
        Ok(rows)
    }

    pub(super) fn pass(&mut self, spans: &[Span], mode: Mode) -> Result<Results, String> {
        self.check()?;
        if spans.is_empty() {
            return Ok(Results::default());
        }
        let group = self
            .prepare(mode, spans.len().min(self.queue))?
            .min(self.queue);
        let mut out = Results::default();
        for batch in spans.chunks(group) {
            self.check()?;
            let frames =
                self.pcm
                    .features(&self.model.fbank, batch, mode == Mode::Review, &self.saved)?;
            let active = |x: &Vec<f32>| !x.iter().all(|&v| v == f32::EPSILON.ln());
            let inputs: Vec<_> = frames
                .iter()
                .filter(|x| active(x))
                .map(Vec::as_slice)
                .collect();
            let (first, second) = self.decode(&inputs, mode)?;
            let collect = |rows: Vec<Decoded>, target: &mut Vec<Decoded>| -> Result<(), String> {
                if rows.len() != inputs.len() {
                    return Err("Missing native decoder output".into());
                }
                let mut rows = rows.into_iter();
                for frame in &frames {
                    target.push(if active(frame) {
                        rows.next().ok_or("Incomplete speech window")?
                    } else {
                        Decoded::default()
                    });
                }
                Ok(())
            };
            collect(first, &mut out.0)?;
            if mode == Mode::Shared {
                collect(second, &mut out.1)?;
            }
            // Work units are samples in the two original grids; seam checks
            // are optional and the host marks completion only after formatting.
            if mode != Mode::Boundary {
                let copies = if mode == Mode::Shared { 2 } else { 1 };
                self.processed += copies * batch.iter().map(|s| s.to - s.from).sum::<usize>();
            }
            if mode == Mode::Draft {
                // Only unmatched cuts need mel frames for the review.
                const MAX_SAVED: usize =
                    128 * 1024 * 1024 / (crate::fbank::BINS * size_of::<f32>());
                for (span, block) in batch.iter().zip(frames) {
                    if Fbank::num_frames(span.to) > MAX_SAVED {
                        break;
                    }
                    self.saved.push((span.from, block));
                }
            }
        }
        self.check()?;
        Ok(out)
    }
}
