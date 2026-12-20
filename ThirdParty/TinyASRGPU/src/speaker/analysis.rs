use super::{CROP, DIM, FRAMES, Models, SAMPLES, cpu, features::CLIP, model::Op};
use crate::graph::Plan;

// 251-sample sinc convolution at stride 10, two width-5 convolutions
// and three stride-3 pools. A frame sees 991 samples, centered at 495.
pub const HOP: usize = 270;
const FIRST: usize = 495 - HOP / 2;
const POWERS: [u8; 7] = [0, 1, 2, 4, 3, 5, 6];
pub const LIMIT: usize = 32;

pub struct Engine {
    models: Models,
    scratch: cpu::Scratch,
    #[cfg(feature = "gpu")]
    gpu: Option<crate::gpu::Gpu>,
    #[cfg(feature = "gpu")]
    automatic: bool,
    pub fallback: Option<String>,
}

#[derive(Default)]
pub struct Observations {
    pub activity: Vec<u8>,
    pub support: Vec<u16>,
    pub vectors: Vec<f32>,
}

// A local speaker can share frames with someone else. Use solo speech for
// the embedding whenever possible. A short interjection contributes to
// assignment, but gets less weight when forming the recording's clusters.
fn crop(pcm: &[f32], activity: &[u8], bit: u8, clip: &mut Vec<f32>) -> usize {
    clip.clear();
    let solo = activity.iter().filter(|&&c| c == bit).count();
    let keep = |c: u8| if solo >= 16 { c == bit } else { c & bit != 0 };
    let count = activity.iter().filter(|&&c| keep(c)).count();
    if count < 8 {
        return 0;
    }
    let take = CLIP.div_ceil(HOP);
    let start = count.saturating_sub(take) / 2;
    for (i, _) in activity
        .iter()
        .enumerate()
        .filter(|&(_, v)| keep(*v))
        .skip(start)
        .take(take)
    {
        let at = FIRST + i * HOP;
        clip.extend_from_slice(&pcm[at..at + HOP]);
    }
    // Preserve sample rate, never pad a short voice with a different one.
    while clip.len() < CLIP {
        clip.extend_from_within(..(CLIP - clip.len()).min(clip.len()));
    }
    clip.truncate(CLIP);
    count
}

impl Engine {
    pub async fn new(
        seg: &[u8],
        voice: &[u8],
        backend: &str,
        #[cfg(feature = "gpu")] startup: Option<Result<crate::gpu::Program, String>>,
    ) -> Result<Self, String> {
        let models = Models::new(seg, voice)?;
        let mut fallback = None;
        #[cfg(feature = "gpu")]
        let gpu = if backend == "cpu" {
            None
        } else {
            match crate::gpu::bounded(crate::gpu::Gpu::speaker(&models.weights, backend, startup))
                .await
            {
                Ok(gpu) => Some(gpu),
                Err(e) if backend == "auto" => {
                    fallback = Some(e);
                    None
                }
                Err(e) => return Err(e),
            }
        };
        #[cfg(not(feature = "gpu"))]
        match backend {
            "auto" => fallback = Some("CPU-only build".into()),
            "cpu" => (),
            _ => return Err("GPU support is not compiled in".into()),
        }
        Ok(Self {
            models,
            scratch: cpu::Scratch::default(),
            fallback,
            #[cfg(feature = "gpu")]
            gpu,
            #[cfg(feature = "gpu")]
            automatic: backend == "auto",
        })
    }
    pub fn backend(&self) -> &str {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            return &gpu.name;
        }
        "CPU"
    }
    pub fn capacity(&self) -> usize {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            // Embedding crops are batched independently below. The number
            // of active voices per window varies from zero to three.
            return gpu.speaker_limit(&self.models.segment);
        }
        1
    }

    async fn infer(&mut self, voices: bool, input: &[f32]) -> Result<Vec<f32>, String> {
        let plan: &Plan<Op> = if voices {
            &self.models.voice
        } else {
            &self.models.segment
        };
        let len = plan.steps[0].x.len();
        if input.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu.as_mut() {
            match crate::gpu::bounded(gpu.infer_speakers(plan, input)).await {
                Ok(out) => return Ok(out),
                Err(e) if self.automatic => {
                    self.fallback = Some(e);
                    self.gpu = None;
                }
                Err(e) => return Err(e),
            }
        }
        let mut results = Vec::with_capacity(input.len() / len * plan.output().len());
        for row in input.chunks_exact(len) {
            results.extend(self.scratch.run(plan, &self.models.weights, row));
        }
        Ok(results)
    }

    pub async fn analyze(&mut self, pcm: &[f32], last: usize) -> Result<Observations, String> {
        if pcm.is_empty()
            || pcm.len() > LIMIT * SAMPLES
            || !pcm.len().is_multiple_of(SAMPLES)
            || !(1..=SAMPLES).contains(&last)
            || !crate::audio::finite(pcm)
        {
            return Err("Invalid speaker audio batch".into());
        }
        let n = pcm.len() / SAMPLES;
        let mut observed = Observations {
            activity: vec![0; n * FRAMES],
            support: vec![0; n * 3],
            vectors: vec![0.; n * 3 * DIM],
        };
        // The silence decision uses the original samples and the valid
        // length, before normalization or padding. Leave their timeline
        // slots intact, but keep them out of both neural networks.
        let active: Vec<_> = pcm
            .as_chunks::<SAMPLES>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, audio)| {
                let valid = if i + 1 == n { last } else { SAMPLES };
                audio[..valid]
                    .iter()
                    .any(|v| v.abs() > 1e-6)
                    .then_some((i, audio, valid))
            })
            .collect();
        if active.is_empty() {
            return Ok(observed);
        }
        let mut x = Vec::with_capacity(active.len() * SAMPLES);
        let (bulk, tail) = active.as_chunks::<4>();
        for group in bulk {
            self.models
                .normalize(group.map(|(_, audio, _)| audio), &mut x);
        }
        for &(_, audio, _) in tail {
            self.models.normalize([audio], &mut x);
        }
        let scores = self.infer(false, &x).await?;
        drop(x);
        let mut selected = Vec::new();
        let mut clip = Vec::with_capacity(CLIP + HOP);
        let mut crops = Vec::with_capacity(active.len() * CROP * 80);
        for ((i, audio, valid), values) in active
            .into_iter()
            .zip(scores.as_chunks::<{ FRAMES * 8 }>().0)
        {
            let labels = &mut observed.activity[i * FRAMES..][..FRAMES];
            for (f, (dst, row)) in labels.iter_mut().zip(values.as_chunks::<8>().0).enumerate() {
                if FIRST + f * HOP + HOP / 2 >= valid {
                    break;
                }
                let mut best = 0;
                for k in 1..7 {
                    if row[k] > row[best] {
                        best = k;
                    }
                }
                *dst = POWERS[best];
            }
            for k in 0..3 {
                let count = crop(audio, labels, 1 << k, &mut clip);
                if count == 0 {
                    for v in labels.iter_mut() {
                        *v &= !(1 << k);
                    }
                    continue;
                }
                let j = i * 3 + k;
                observed.support[j] = count as u16;
                selected.push(j);
                let at = crops.len();
                crops.resize(at + CROP * 80, 0.);
                self.models.frontend.features(&clip, &mut crops[at..]);
            }
        }
        let voices = self.infer(true, &crops).await?;
        for (j, embedding) in selected.into_iter().zip(voices.as_chunks::<DIM>().0) {
            let norm = embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
            if !norm.is_finite() || norm < 1e-7 {
                return Err("Invalid speaker embedding".into());
            }
            for (dst, &v) in observed.vectors[j * DIM..].iter_mut().zip(embedding) {
                *dst = v / norm;
            }
        }
        Ok(observed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_clips_repeat_only_the_selected_voice() {
        let mut pcm = vec![0.; SAMPLES];
        let mut labels = [0; FRAMES];
        for i in 0..FRAMES {
            labels[i] = if i < 24 {
                3
            } else if i < 44 {
                2
            } else {
                1
            };
            pcm[FIRST + i * HOP..FIRST + (i + 1) * HOP].fill(labels[i] as f32);
        }
        let mut x = vec![];
        assert_eq!(crop(&pcm, &labels, 2, &mut x), 20);
        assert_eq!(x.len(), CLIP);
        assert!(x.iter().all(|&v| v == 2.));
        assert_eq!(crop(&pcm, &labels, 4, &mut x), 0);
        assert!(x.is_empty());
    }
}
