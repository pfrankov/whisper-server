use crate::{audio::MAX_WINDOW, decoder::Decoder, tzf::Reader};
use half::f16;
use std::collections::BTreeMap;

pub const MAX_TIME: usize = MAX_WINDOW / 320;
pub const POS_CENTER: usize = MAX_TIME - 1;

#[derive(Clone, Copy)]
pub struct Weight {
    pub start: usize,
    pub len: usize,
    pub channels: usize,
}

pub type Index = BTreeMap<String, Weight>;

// Store the trained weights once in the order used by both backends. FP16
// storage fits the WebGPU baseline 128 MiB per binding. Arithmetic is FP32.
pub struct Weights {
    pub index: Index,
    pub packed: Vec<u16>,
    pub constants: Vec<f32>,
}

impl Weights {
    pub async fn load(bytes: &[u8], code: &str) -> Result<(Self, Decoder), &'static str> {
        let (mut reader, language) = Reader::new(bytes, code).await?;
        let mut index = Index::new();
        let mut packed = Vec::with_capacity(if language.zap { 64_000_000 } else { 58_000_000 });
        // Small filters, scales and biases form a prefix of the GPU bank.
        // Only these need a resident f32 copy for the CPU.
        let mut constants = Vec::new();
        let mut matrices = Vec::new();
        let mut dec = BTreeMap::new();
        let positions = if language.zap {
            angular_basis()
        } else {
            relative_positions()
        };
        // Zapformer projects folded time rows in both directions, without a bias.
        if language.zap {
            constants.resize(1024, 0);
            index.insert(
                "zero".to_owned(),
                Weight {
                    start: 0,
                    len: 1024,
                    channels: 1,
                },
            );
        }
        for _ in 0..reader.count() {
            let key = reader.string();
            let tensor = reader.tensor();
            if key.starts_with("eou_head.") {
                continue;
            }
            let matrix = key.ends_with(".weight")
                && !key.contains(".depthwise_conv")
                && !key.ends_with(".linear_pos.weight")
                && !key.ends_with(".rel_pos.weight")
                && key != "lang_embed.weight";
            let start = packed.len();
            if matrix
                && key.starts_with("encoder.")
                && !key.ends_with(".proj.weight")
                && tensor.pack_linear(&mut packed)
            {
                index.insert(
                    key.to_string(),
                    Weight {
                        start,
                        len: packed.len() - start,
                        channels: tensor.shape[0],
                    },
                );
                matrices.push(key.to_string());
                packed.resize(packed.len().next_multiple_of(8), 0);
                continue;
            }
            let (shape, mut data) = tensor.unpack();
            if key.starts_with("decoder.")
                || key == "lang_dec.weight"
                || (key.starts_with("joiner.") && !key.starts_with("joiner.encoder_proj."))
            {
                for v in &mut data {
                    *v = f16::from_f32(*v).to_f32();
                }
                dec.insert(key.to_string(), data);
                continue;
            }
            let n = shape.first().copied().unwrap_or(1);
            if key.ends_with(".log_scale") {
                data[0] = data[0].exp();
            } else if key.ends_with("downsample.bias") || key == "encoder.downsample_output.bias" {
                softmax(&mut data);
            } else if key.ends_with(".linear_pos.weight") {
                data = project_positions::<48>(&positions, &data);
            } else if key.ends_with(".rel_pos.weight") {
                data = project_positions::<128>(&positions, &data);
            } else if key == "lang_embed.weight" {
                let d = shape[1];
                data = data[language.slot * d..(language.slot + 1) * d].to_vec();
            } else if key.ends_with("chunkwise_conv_scale") {
                let half = data.len() / 2;
                for block in data.chunks_exact_mut(half) {
                    let t = transpose(block, shape[1]);
                    block.copy_from_slice(&t);
                }
            } else if key.starts_with("encoder_embed.conv.") && key.ends_with("weight") {
                // PyTorch [out, in, y, x] -> patches [y, x, in, out].
                let cin = shape[1];
                let mut out = vec![0.; (9 * cin).next_multiple_of(4) * n];
                for o in 0..n {
                    for i in 0..cin {
                        for tap in 0..9 {
                            out[(tap * cin + i) * n + o] = data[(o * cin + i) * 9 + tap];
                        }
                    }
                }
                data = out;
            } else if key == "encoder_embed.out.weight" {
                let mut out = vec![0.; data.len()];
                for o in 0..n {
                    for c in 0..128 {
                        for f in 0..19 {
                            out[(f * 128 + c) * n + o] = data[(o * 128 + c) * 19 + f];
                        }
                    }
                }
                data = out;
            } else if key.ends_with(".weight") {
                if language.zap && key.ends_with(".proj.weight") {
                    let reverse = key.replace(".proj.weight", ".proj_t.weight");
                    index.insert(
                        reverse.clone(),
                        Weight {
                            start: packed.len(),
                            len: data.len(),
                            channels: shape[1],
                        },
                    );
                    packed.extend(data.iter().map(|&v| f16::from_f32(v).to_bits()));
                    matrices.push(reverse);
                }
                data = transpose(&data, n);
            }
            let bank = if matrix {
                matrices.push(key.to_string());
                &mut packed
            } else {
                &mut constants
            };
            let start = bank.len();
            index.insert(
                key.to_string(),
                Weight {
                    start,
                    len: data.len(),
                    channels: n,
                },
            );
            bank.extend(data.into_iter().map(|v| f16::from_f32(v).to_bits()));
            bank.resize(bank.len().next_multiple_of(8), 0);
        }
        // Keep the first FP16 matrix on a 16-byte boundary for CUDA.
        constants.resize(constants.len().next_multiple_of(8), 0);
        for key in matrices {
            index.get_mut(&key).unwrap().start += constants.len();
        }
        let expanded = constants
            .iter()
            .map(|&h| f16::from_bits(h).to_f32())
            .collect();
        packed.splice(..0, constants);
        let pieces = (0..reader.count())
            .map(|_| reader.string().to_string())
            .collect();
        let punctuation = reader.punctuation()?;
        let mut decoder = Decoder::load(dec, pieces, &language);
        decoder.punctuation = punctuation;
        Ok((
            Self {
                index,
                packed,
                constants: expanded,
            },
            decoder,
        ))
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    use wide::f32x4;
    let (lanes, rest) = x.as_chunks_mut::<4>();
    for v in lanes {
        *v = (f32x4::from(*v) - max).exp().to_array();
    }
    for v in rest {
        *v = (*v - max).exp();
    }
    let inv = x.iter().sum::<f32>().recip();
    for v in x {
        *v *= inv;
    }
}

fn transpose(x: &[f32], rows: usize) -> Vec<f32> {
    let cols = x.len() / rows;
    let mut out = vec![0.; x.len()];
    // Small tiles avoid striding through every page for the wide FFN weights.
    for start in (0..cols).step_by(32) {
        for i in 0..rows {
            for j in start..(start + 32).min(cols) {
                out[j * rows + i] = x[i * cols + j];
            }
        }
    }
    out
}

fn relative_positions() -> Vec<f32> {
    let mut result = vec![0.; (2 * MAX_TIME - 1) * 48];
    let scale = 48f32.sqrt();
    for (i, row) in result.as_chunks_mut::<48>().0.iter_mut().enumerate() {
        let v = i as f32 - POS_CENTER as f32;
        let angle =
            (v.signum() * scale * (v.abs() / scale).ln_1p() * (std::f32::consts::TAU / 48.)).atan();
        for j in 0..24 {
            let (s, c) = (angle * (j + 1) as f32).sin_cos();
            row[j * 2] = c;
            row[j * 2 + 1] = s;
        }
        row[47] = 1.;
    }
    result
}

// Zapformer uses 64 complex frequencies with triangular support. Project the
// full range of lags once per model, then reuse it at every temporal rate.
// The cancellation in small-frequency bins needs double precision here.
fn angular_basis() -> Vec<f32> {
    const N: usize = 64;
    let low = 0.001_f64;
    let mut freq = [0_f64; N];
    for (i, f) in freq.iter_mut().enumerate().skip(1) {
        let a = low.ln() + ((1. + low).ln() - low.ln()) * i as f64 / (N - 1) as f64;
        *f = std::f64::consts::PI * (a.exp() - low);
    }
    let mut basis = vec![0.; (2 * MAX_TIME - 1) * 2 * N];
    for (i, row) in basis.as_chunks_mut::<{ 2 * N }>().0.iter_mut().enumerate() {
        let dt = i as f64 - POS_CENTER as f64;
        if dt == 0. {
            row[..N].fill(1.);
            continue;
        }
        for (j, &f) in freq.iter().enumerate() {
            let l = j.max(1);
            let r = j.min(N - 2);
            let left = freq[l] - freq[l - 1];
            let right = freq[r + 1] - freq[r];
            let (s, c) = (f * dt).sin_cos();
            let (sl, cl) = ((f + left) * dt).sin_cos();
            let (sr, cr) = ((f - right) * dt).sin_cos();
            let scale = 2. / ((left + right) * dt * dt);
            row[j] = (((c - cr) / right + (c - cl) / left) * scale) as f32;
            row[j + N] = (((s - sr) / right + (s - sl) / left) * scale) as f32;
        }
    }
    basis
}

fn project_positions<const WIDTH: usize>(positions: &[f32], projection: &[f32]) -> Vec<f32> {
    let mut result = Vec::with_capacity((2 * MAX_TIME - 1) * (projection.len() / WIDTH));
    for pos in positions.as_chunks::<WIDTH>().0 {
        for row in projection.as_chunks::<WIDTH>().0 {
            result.push(row.iter().zip(pos).map(|(w, x)| w * x).sum());
        }
    }
    result
}
