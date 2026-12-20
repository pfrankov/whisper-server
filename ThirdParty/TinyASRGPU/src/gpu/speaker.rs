//! The same bounded upload, dynamic uniforms and readback as the ASR
//! encoder. A whole batch is a single flat input with one readback.
use super::{
    Batch, Gpu, Program,
    batch::{ALIGNMENT, Kernel, PARAM_BYTES},
    error_scopes, tune, w,
};
use crate::{
    graph::Plan,
    speaker::{
        FRAMES,
        analysis::LIMIT as MAX_CLIPS,
        model::{LOGIT_SCALE, Op, panel_width},
    },
};

pub(super) const KERNELS: [&str; 10] = [
    "project",
    "pool_norm",
    "recurrent",
    "recurrent4",
    "depth",
    "average",
    "excite",
    "moments",
    "attention",
    "weighted",
];
const MAX_STEPS: usize = 64;

// Silent windows have already been taken out of the batch. A zeroed
// readback for even one remaining window must not be mistaken for silence.
fn valid_scores(values: &[f32], width: usize) -> bool {
    !values.is_empty()
        && values.len().is_multiple_of(width)
        && crate::audio::finite(values)
        && values
            .chunks_exact(width)
            .all(|row| row.iter().any(|&v| v != 0.))
}

fn batch(plan: &Plan<Op>, count: usize) -> Batch {
    let mut size = 0;
    let offsets: Vec<usize> = plan
        .sizes
        .iter()
        .map(|&n| {
            let at = size;
            size += n * count;
            at
        })
        .collect();
    let mut program = Vec::with_capacity(plan.steps.len());
    let stride = ALIGNMENT;
    let mut uniforms = vec![0; plan.steps.len() * stride];
    for (i, s) in plan.steps.iter().enumerate() {
        let (m, n) = (s.out.rows, s.out.cols);
        let mut params = [0u32; 16];
        params[..8].copy_from_slice(
            &[
                offsets[s.x.id],
                offsets[s.y.id],
                offsets[s.z.id],
                offsets[s.out.id],
                m,
                n,
                s.x.rows,
                s.x.cols,
            ]
            .map(|v| v as u32),
        );
        let mut args = |a: &[usize]| {
            for (d, v) in params[8..].iter_mut().zip(a) {
                *d = *v as u32;
            }
        };
        let mut groups = [(m * n).div_ceil(256), count, 1];
        let name = match s.op {
            Op::Matrix {
                w,
                b,
                k,
                stride,
                act,
            } => {
                args(&[w, b, k, stride, act as usize, panel_width(n)]);
                groups = [n.div_ceil(32), (m * count).div_ceil(64), 1];
                "project"
            }
            Op::PoolNorm {
                gain,
                bias,
                absolute,
            } => {
                args(&[gain, bias, absolute as usize]);
                groups = [n / 4, count, 1];
                "pool_norm"
            }
            Op::Recurrent { w } => {
                args(&[w]);
                groups = [2, count, 1];
                "recurrent"
            }
            Op::Depth { w, taps } => {
                args(&[w, taps]);
                "depth"
            }
            Op::Excite => {
                args(&[s.z.rows]);
                "excite"
            }
            Op::Attention { gain, bias } => {
                args(&[gain, bias]);
                "attention"
            }
            Op::Average => "average",
            Op::Moments => "moments",
            Op::Weighted => {
                params[14] = LOGIT_SCALE.recip().to_bits();
                "weighted"
            }
        };
        params[15] = count as u32;
        uniforms[i * stride..i * stride + PARAM_BYTES]
            .copy_from_slice(bytemuck::cast_slice(&params));
        program.push(Kernel {
            name,
            groups: groups.map(|v| v as u32),
        });
    }
    let out = plan.output();
    Batch {
        program,
        uniforms,
        stride,
        size,
        outputs: vec![(offsets[out.id], out.len() * count)],
    }
}

impl Program {
    pub async fn speaker(preference: &str) -> Result<Self, String> {
        Self::compile(
            preference,
            w::Features::TIMESTAMP_QUERY,
            "Speaker analysis",
            include_str!("../speaker.wgsl"),
            |device| {
                KERNELS
                    .into_iter()
                    .filter(|&k| {
                        k != "recurrent4"
                            || device.features().contains(w::Features::TIMESTAMP_QUERY)
                    })
                    .collect()
            },
        )
        .await
    }
}

impl Gpu {
    pub async fn speaker(
        weights: &[f32],
        preference: &str,
        startup: Option<Result<Program, String>>,
    ) -> Result<Self, String> {
        let program = match startup {
            Some(ready) => ready?,
            None => Program::speaker(preference).await?,
        };
        program
            .upload(
                bytemuck::cast_slice(weights),
                1,
                MAX_STEPS,
                MAX_CLIPS * FRAMES * 8 * 4 + tune::BYTES as usize,
            )
            .await
    }
    pub fn speaker_limit(&self, plan: &Plan<Op>) -> usize {
        let bytes = self.device.limits().max_storage_buffer_binding_size as usize;
        MAX_CLIPS.min(bytes / (plan.sizes.iter().sum::<usize>() * 4))
    }
    pub async fn infer_speakers(
        &mut self,
        plan: &Plan<Op>,
        data: &[f32],
    ) -> Result<Vec<f32>, String> {
        let limit = self.speaker_limit(plan);
        let input = plan.steps[0].x.len();
        let output = plan.output().len();
        let count = data.len() / input;
        if limit == 0
            || count == 0
            || count > MAX_CLIPS * 3
            || plan.steps.len() > MAX_STEPS
            || input * count != data.len()
            || output * count > MAX_CLIPS * FRAMES * 8
        {
            return Err("Invalid speaker batch".into());
        }
        let scopes = error_scopes(&self.device);
        // The embedding network may fit fewer crops than there are active
        // voices. Queue its sub-batches in one workspace, then read all
        // vectors together. A failed readback commits no partial results.
        let mut bytes = 0;
        let mut trial = None;
        for part in data.chunks(limit * input) {
            let n = part.len() / input;
            let mut batch = batch(plan, n);
            self.workspace(batch.size)?;
            // Time the four equal recurrent layers once on a full group.
            if n >= 12 && self.pipelines.contains_key("recurrent4") {
                for (i, layer) in batch
                    .program
                    .iter_mut()
                    .filter(|k| k.name == "recurrent")
                    .enumerate()
                {
                    if self.grouped_voices.is_none() && i == 0 && bytes == 0 {
                        trial = Some(tune::Trial::new(&self.device));
                    }
                    if self.grouped_voices.unwrap_or(matches!(i, 1 | 2)) {
                        layer.name = "recurrent4";
                        layer.groups[1] = layer.groups[1].div_ceil(4);
                    }
                }
            }
            let probe = trial.as_ref().filter(|_| bytes == 0).map(|t| &t.queries);
            bytes = self.submit(&batch, &[part], &self.readback, bytes, probe)?;
        }
        let mut size = bytes;
        if let Some(trial) = &trial {
            let mut commands = self.device.create_command_encoder(&Default::default());
            trial.resolve(&mut commands, &self.readback, bytes);
            self.queue.submit([commands.finish()]);
            size += tune::BYTES;
        }
        let mut out = self.download::<f32>(size, scopes).await?;
        if trial.is_some() {
            let len = bytes as usize / 4;
            let grouped = tune::prefer_alternative(bytemuck::cast_slice(&out[len..]));
            self.grouped_voices = Some(grouped);
            if !grouped {
                self.pipelines.remove("recurrent4");
            }
            out.truncate(len);
        }
        if !valid_scores(&out, output) {
            return Err("Invalid speaker scores from GPU".into());
        }
        Ok(out)
    }
}

#[test]
fn reject_a_single_missing_or_invalid_voice_in_a_full_readback() {
    assert!(valid_scores(&[0., -1., 2., 0.], 2));
    assert!(!valid_scores(&[0., -1., 0., 0., 1., 0.], 2));
    assert!(!valid_scores(&[0., -1., f32::NAN, 1.], 2));
    assert!(!valid_scores(&[1., 2., 3.], 2));
}
