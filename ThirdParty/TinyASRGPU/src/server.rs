//! Native file recognition. Each request owns its vocabulary and timeline.
//! The reusable device, window planner and acoustic weights belong to one model.
use crate::rank::Ranker;
use crate::decoder::History;
use crate::{Recognizer, audio, decoder::Decoded};
use pollster::block_on;

pub struct Engine {
    model: Recognizer,
    boundary: audio::Boundary,
    width: usize,
    language: String,
    draft: Ranker,
    improved: Ranker,
}

pub struct Segment {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub words: Vec<crate::rank::Word>,
}

type Window = (usize, usize, Vec<f32>);

// If a device was lost during inference, only the first window ran on the CPU.
// Resume at the next speech window, skipping any digital silence in between.
fn completed_samples(
    windows: &[Window],
    planned: usize,
    width: usize,
    results: usize,
) -> Result<usize, String> {
    if results != windows.len().min(width) {
        return Err("Incomplete TinyASR result".into());
    }
    Ok(windows.get(results).map_or(planned, |window| window.0))
}

impl Engine {
    pub fn new(weights: &[u8], language: &str, backend: &str) -> Result<Self, String> {
        let model = block_on(Recognizer::load(weights, language, backend))?;
        Ok(Self {
            model,
            boundary: audio::Boundary::for_language(language),
            width: 1,
            language: language.to_lowercase(),
            draft: Ranker::default(),
            improved: Ranker::default(),
        })
    }

    pub fn clear(&mut self) {
        self.model.decoder.hints = Default::default();
        self.draft = Ranker::default();
        self.improved = Ranker::default();
    }

    pub fn backend(&self) -> &str {
        self.model.backend()
    }

    pub fn begin(&mut self, terms: &str, beam: u32) -> Result<(), String> {
        self.model.decoder.configure(terms, beam)?;
        self.draft = Ranker::new(&self.language, terms);
        self.improved = Ranker::new(&self.language, terms);
        self.width = 1;
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.model.encoder.gpu {
            let prepare = block_on(gpu.prepare_search(&mut self.model.decoder));
            self.width = self.model.encoder.gpu_result(prepare)?.unwrap_or(1);
        }
        Ok(())
    }

    fn infer(
        &mut self,
        inputs: &[&[f32]],
        cpu: &impl Fn(&[f32]) -> Option<Vec<f32>>,
    ) -> Result<Vec<(Decoded, Option<Decoded>)>, String> {
        let Some(&input) = inputs.first() else {
            return Ok(vec![]);
        };
        let model = &mut self.model;
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut model.encoder.gpu {
            let run = block_on(gpu.recognize(&model.encoder.template, &mut model.decoder, inputs));
            if let Some(outputs) = model.encoder.gpu_result(run)? {
                return Ok(outputs);
            }
            self.width = 1;
        }
        // Return to the caller's cancellation check after one CPU window.
        let ep = match cpu(input) {
            Some(ep) => ep,
            None => block_on(model.encoder.encode(input.to_vec(), None))?,
        };
        let decoder = &mut model.decoder;
        let refined = decoder.refine;
        decoder.refine = false;
        let mut history = History::default();
        let draft = decoder.decode_with_history(&ep, Some(&mut history));
        decoder.refine = refined;
        let second = if refined {
            Some(decoder.decode_with_history(&ep, Some(&mut history))?)
        } else {
            None
        };
        Ok(vec![(draft?, second)])
    }

    pub fn next(&mut self, pcm: &[f32], limit: usize) -> Result<(usize, Vec<Segment>), String> {
        self.next_with(pcm, limit, |_| None)
    }

    pub fn next_with(
        &mut self,
        pcm: &[f32],
        limit: usize,
        cpu: impl Fn(&[f32]) -> Option<Vec<f32>>,
    ) -> Result<(usize, Vec<Segment>), String> {
        if pcm.is_empty() || limit == 0 {
            return Err("Empty speech window".into());
        }
        let mut windows = Vec::new();
        let mut consumed = 0;
        for _ in 0..limit.min(self.width) {
            let rest = &pcm[consumed..];
            if rest.len() < audio::MIN_SAMPLES {
                consumed += rest.len();
                break;
            }
            let n = self.boundary.cut(rest, rest.len())?;
            let raw = &rest[..n];
            let bank = &self.model.fbank;
            let frame = if self.model.decoder.refine {
                let mut x = raw.to_vec();
                audio::lift_quiet_speech(&mut x);
                bank.features(&x)
            } else {
                bank.features(raw)
            };
            if !frame.iter().all(|&v| v == f32::EPSILON.ln()) {
                windows.push((consumed, n, frame));
            }
            consumed += n;
        }
        let inputs: Vec<_> = windows.iter().map(|w| w.2.as_slice()).collect();
        let results = self.infer(&inputs, &cpu)?;
        consumed = completed_samples(&windows, consumed, self.width, results.len())?;
        let mut output = Vec::new();
        for ((offset, n, _), (draft, second)) in windows.into_iter().zip(results) {
            let start = offset as f64 / audio::RATE as f64;
            let end = (offset + n) as f64 / audio::RATE as f64;
            let first = self.draft.select(draft, start, end);
            let best = if let Some(second) = second {
                first.refine(self.improved.select(second, start, end))
            } else {
                first
            };
            if best.text.is_empty() {
                continue;
            }
            let start = best.words.first().map_or(start, |w| w.start);
            let end = best.words.last().map_or(end, |w| w.end);
            output.push(Segment {
                text: best.text,
                start,
                end,
                words: best.words,
            });
        }
        Ok((consumed, output))
    }
}

#[cfg(test)]
mod tests {
    use super::completed_samples;

    #[test]
    fn device_loss_retains_the_unprocessed_audio() {
        // Include leading, intervening and trailing silence.
        let windows: Vec<_> = (0..48).map(|i| (10 + i * 100, 80, Vec::new())).collect();
        assert_eq!(completed_samples(&windows, 4800, 1, 1).unwrap(), 110);
        assert_eq!(completed_samples(&windows, 4800, 48, 48).unwrap(), 4800);
        assert!(completed_samples(&windows, 4800, 48, 1).is_err());
        assert!(completed_samples(&windows, 4800, 1, 0).is_err());
        assert_eq!(completed_samples(&[], 4800, 1, 0).unwrap(), 4800);
    }
}
