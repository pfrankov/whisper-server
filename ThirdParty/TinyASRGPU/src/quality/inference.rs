use super::{Audio, Beam, Decoded, Decoder, Fbank, Recognizer, Schedule, Span};
use pollster::block_on;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Single,
    Compact,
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
            Self::Draft | Self::Boundary | Self::Single | Self::Compact => Beam::Greedy,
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

fn active(frame: &[f32]) -> bool {
    !frame.iter().all(|&v| v == f32::EPSILON.ln())
}

// Restore silent windows in their original positions after a compact search.
fn restore(
    present: impl Iterator<Item = bool>,
    decoded: Vec<Decoded>,
    out: &mut Vec<Decoded>,
) -> Result<(), String> {
    let mut rows = decoded.into_iter();
    for audible in present {
        out.push(if audible {
            rows.next().ok_or("Incomplete speech window")?
        } else {
            Decoded::default()
        });
    }
    if rows.next().is_some() {
        return Err("Excess decoder output".into());
    }
    Ok(())
}

fn reusable(span: Span) -> bool {
    const MAX_SAVED: usize = 128 * 1024 * 1024 / (crate::fbank::BINS * size_of::<f32>());
    Fbank::num_frames(span.to) <= MAX_SAVED
}

pub(super) struct Recognition {
    pub draft: Vec<Decoded>,
    pub common: Vec<Decoded>,
    pub checked: Vec<Decoded>,
    pub refined: Vec<Decoded>,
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

    pub(super) fn recognize(&mut self, plan: &Schedule) -> Result<Recognition, String> {
        self.check()?;
        #[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
        if self.model.cuda.is_some() && !plan.shared.is_empty() && !plan.review.is_empty() {
            let n = (plan.shared.len() + plan.review.len()).max(plan.draft.len());
            if n <= self.queue && n <= self.prepare(Mode::Review, n)? {
                return self.paired(plan);
            }
        }
        let (draft, _) = self.pass(&plan.draft, Mode::Draft)?;
        let (common, checked) = self.pass(&plan.shared, Mode::Shared)?;
        let (refined, _) = self.pass(&plan.review, Mode::Review)?;
        Ok(Recognition {
            draft,
            common,
            checked,
            refined,
        })
    }

    // Compute the second grid's features on the CPU while CUDA decodes the
    // first. Both grids fit the same bounded queue. Keep their original
    // encoder groups, then batch all review searches on a single launch grid.
    #[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
    fn paired(&mut self, plan: &Schedule) -> Result<Recognition, String> {
        let pcm = self.pcm;
        let bank = &self.model.fbank;
        let shared = &plan.shared;
        let spans: Vec<_> = shared.iter().chain(&plan.review).copied().collect();
        let rows = pcm.features(bank, &plan.draft, Mode::Draft, &[])?;
        let saved: Vec<_> = plan
            .draft
            .iter()
            .zip(rows)
            .map(|(span, frame)| (span.from, frame))
            .collect();
        let keep = plan.draft.partition_point(|&span| reusable(span));
        let inputs: Vec<_> = saved
            .iter()
            .filter(|(_, x)| active(x))
            .map(|(_, x)| x.as_slice())
            .collect();
        self.check()?;
        let (first, frames) = std::thread::scope(|scope| -> Result<_, String> {
            let next = std::thread::Builder::new()
                .spawn_scoped(scope, || {
                    pcm.features(bank, &spans, Mode::Review, &saved[..keep])
                })
                .map_err(|e| e.to_string())?;
            let mut first = Vec::new();
            if !inputs.is_empty() {
                let cuda = self.model.cuda.as_mut().ok_or("Missing CUDA engine")?;
                let ranges = cuda.project_batch(&self.model.encoder.template, &inputs)?;
                self.model.decoder.beam = Beam::Greedy;
                first = cuda.search_batch(&self.model.decoder, &ranges)?;
            }
            Ok((
                first,
                next.join().map_err(|_| "Feature extraction stopped")??,
            ))
        })?;
        let mut draft = Vec::with_capacity(saved.len());
        restore(saved.iter().map(|(_, x)| active(x)), first, &mut draft)?;
        drop(saved);
        self.processed += plan.draft.iter().map(|s| s.to - s.from).sum::<usize>();
        self.check()?;
        let mut common = Vec::with_capacity(shared.len());
        let mut checked = Vec::with_capacity(spans.len());
        let split = frames[..shared.len()].iter().filter(|x| active(x)).count();
        let inputs: Vec<_> = frames
            .iter()
            .filter(|x| active(x))
            .map(Vec::as_slice)
            .collect();
        let (mut greedy, mut beam) = Results::default();
        if !inputs.is_empty() {
            let cuda = self.model.cuda.as_mut().ok_or("Missing CUDA engine")?;
            let ranges = cuda.project_groups(&self.model.encoder.template, &inputs, split)?;
            if split > 0 {
                self.model.decoder.beam = Beam::Greedy;
                greedy = cuda.search_batch(&self.model.decoder, &ranges[..split])?;
            }
            self.model.decoder.beam = Beam::Five;
            beam = cuda.search_batch(&self.model.decoder, &ranges)?;
        }
        restore(
            frames[..shared.len()].iter().map(|x| active(x)),
            greedy,
            &mut common,
        )?;
        restore(frames.iter().map(|x| active(x)), beam, &mut checked)?;
        let refined = checked.split_off(shared.len());
        self.processed += shared
            .iter()
            .chain(&spans)
            .map(|s| s.to - s.from)
            .sum::<usize>();
        self.check()?;
        Ok(Recognition {
            draft,
            common,
            checked,
            refined,
        })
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
            #[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
            if mode == Mode::Compact
                && let Some(cuda) = &mut self.model.cuda
            {
                let inputs = batch
                    .iter()
                    .map(|&span| self.pcm.slice(span))
                    .collect::<Result<Vec<_>, _>>()?;
                // Leave constant PCM out of the GPU queue. Non-constant
                // sub-floor audio is checked in the mel kernel itself.
                let audible: Vec<_> = inputs
                    .iter()
                    .map(|pcm| pcm.iter().any(|x| *x != pcm[0]))
                    .collect();
                let active: Vec<_> = inputs
                    .iter()
                    .zip(&audible)
                    .filter_map(|(&pcm, &present)| present.then_some(pcm))
                    .collect();
                let rows = if active.is_empty() {
                    Vec::new()
                } else {
                    let ranges = cuda.project_batch(&self.model.encoder.template, &active)?;
                    cuda.search_batch(&self.model.decoder, &ranges)?
                };
                restore(audible.into_iter(), rows, &mut out.0)?;
                self.processed += 2 * inputs.iter().map(|x| x.len()).sum::<usize>();
                continue;
            }
            let frames = self
                .pcm
                .features(&self.model.fbank, batch, mode, &self.saved)?;
            let inputs: Vec<_> = frames
                .iter()
                .filter(|x| active(x))
                .map(Vec::as_slice)
                .collect();
            let (first, second) = self.decode(&inputs, mode)?;
            restore(frames.iter().map(|x| active(x)), first, &mut out.0)?;
            if mode == Mode::Shared {
                restore(frames.iter().map(|x| active(x)), second, &mut out.1)?;
            }
            // Work units are samples in the two original grids; seam checks
            // are optional and the host marks completion only after formatting.
            if mode != Mode::Boundary {
                let copies = if matches!(mode, Mode::Shared | Mode::Single | Mode::Compact) {
                    2
                } else {
                    1
                };
                self.processed += copies * batch.iter().map(|s| s.to - s.from).sum::<usize>();
            }
            if mode == Mode::Draft {
                // Only unmatched cuts need mel frames for the review.
                for (span, block) in batch.iter().zip(frames) {
                    if !reusable(*span) {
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
