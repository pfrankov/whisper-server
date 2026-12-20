//! SIMD kernels for the speaker graphs. Time-major in both backends.
use super::model::{Act, LOGIT_SCALE, Op};
use crate::graph::Plan;
use wide::f32x4 as V;

#[inline(always)]
fn load(x: &[f32]) -> V {
    V::from(<[f32; 4]>::try_from(&x[..4]).unwrap())
}

#[inline(always)]
fn activate(v: V, act: Act) -> V {
    match act {
        Act::Plain => v,
        Act::Relu => v.max(V::ZERO),
        Act::Leaky => v.max(v * 0.01),
    }
}

// Use the same vector panels in both backends. SincNet reads
// strided, overlapping rows directly from the waveform and feature maps.
fn product<const N: usize>(
    x: &[f32],
    stride: usize,
    weights: &[f32],
    bias: &[f32],
    out: &mut [f32],
    n: usize,
    act: Act,
) {
    use crate::cpu::{apply4, project};
    let k = weights.len() / n;
    let panels = weights.as_chunks::<4>().0.as_chunks::<N>().0;
    for (index, panel) in panels.chunks_exact(k).enumerate() {
        let j = index * 4 * N;
        let b = std::array::from_fn(|c| load(&bias[j + c * 4..]));
        project(x, stride, panel, b, &mut out[j..], n);
    }
    if !matches!(act, Act::Plain) {
        apply4(out, |v| activate(v, act));
    }
}

fn recurrent(input: &[f32], w: &[f32], out: &mut [f32]) {
    for dir in 0..2 {
        let mut hidden = [0.; 128];
        let mut cell = [V::ZERO; 32];
        let mut gates = [V::ZERO; 128];
        let weights = w[dir * 65536..][..65536]
            .as_chunks::<4>()
            .0
            .as_chunks::<128>()
            .0
            .as_chunks::<8>()
            .0;
        let rows = out.len() / 256;
        for i in 0..rows {
            let t = if dir == 0 { i } else { rows - 1 - i };
            let bias = &input[t * 1024 + dir * 512..][..512];
            for (g, row) in gates.iter_mut().zip(bias.as_chunks::<4>().0) {
                *g = V::from(*row);
            }
            // Keep a gate tuple in registers for eight consecutive terms.
            // The feedback still sums hidden states in model order.
            for (h, rows) in hidden.as_chunks::<8>().0.iter().zip(weights) {
                let inputs = h.map(V::splat);
                for (i, gate) in gates.iter_mut().enumerate() {
                    let mut acc = *gate;
                    for k in 0..8 {
                        acc += inputs[k] * V::from(rows[k][i]);
                    }
                    *gate = acc;
                }
            }
            // SIMD across neurons for the nonlinearities. Transpose the
            // four interleaved gate tuples in registers, once per step.
            for ((state, dst), block) in cell
                .iter_mut()
                .zip(hidden.as_chunks_mut::<4>().0)
                .zip(gates.as_chunks::<4>().0)
            {
                let [a, b, c, d] = V::transpose(*block);
                let sigmoid = |v: V| V::ONE / (V::ONE + (-v).exp());
                *state = *state * sigmoid(c) + d.tanh() * sigmoid(a);
                *dst = (state.tanh() * sigmoid(b)).to_array();
            }
            let offset = t * 256 + dir * 128;
            out[offset..offset + 128].copy_from_slice(&hidden);
        }
    }
}

fn temporal_pool(x: &[f32], out: &mut [f32], gain: &[f32], bias: &[f32], abs: bool) {
    let n = gain.len();
    let len = out.len() / n;
    for (row, dst) in x.chunks_exact(n * 3).zip(out.chunks_exact_mut(n)) {
        for j in (0..n).step_by(4) {
            let mut v = load(&row[j..]);
            if abs {
                v = v.abs();
            }
            for k in 1..3 {
                let a = load(&row[k * n + j..]);
                v = v.max(if abs { a.abs() } else { a });
            }
            dst[j..j + 4].copy_from_slice(v.as_array());
        }
    }
    for j in (0..n).step_by(4) {
        let mut mean = V::ZERO;
        for row in out.chunks_exact(n) {
            mean += load(&row[j..]);
        }
        mean /= V::splat(len as f32);
        let mut var = V::ZERO;
        for row in out.chunks_exact(n) {
            let v = load(&row[j..]) - mean;
            var += v * v;
        }
        let mul = load(&gain[j..]) / (var / (len as f32) + 1e-5).sqrt();
        let add = load(&bias[j..]);
        for row in out.chunks_exact_mut(n) {
            let v = (load(&row[j..]) - mean) * mul + add;
            row[j..j + 4].copy_from_slice(activate(v, Act::Leaky).as_array());
        }
    }
}

fn depthwise(x: &[f32], weights: &[f32], out: &mut [f32], n: usize, taps: usize) {
    out.fill(0.);
    for (i, row) in out.chunks_exact_mut(n).enumerate() {
        for (s, tap) in weights.chunks_exact(n).enumerate() {
            let Some(t) = (i + s).checked_sub(taps / 2) else {
                continue;
            };
            let Some(input) = x.get(t * n..(t + 1) * n) else {
                continue;
            };
            for ((y, &a), &b) in row
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(input.as_chunks::<4>().0)
                .zip(tap.as_chunks::<4>().0)
            {
                *y = (V::from(*y) + V::from(a) * V::from(b)).to_array();
            }
        }
    }
}

fn reduce(x: &[f32], n: usize, out: &mut [f32], scores: &[f32]) {
    let len = (x.len() / n) as f32;
    for j in (0..n).step_by(4) {
        let mut mean = V::ZERO;
        let mut square = V::ZERO;
        if scores.is_empty() {
            for row in x.chunks_exact(n) {
                mean += load(&row[j..]);
            }
            mean /= V::splat(len);
            if out.len() > n {
                for row in x.chunks_exact(n) {
                    let v = load(&row[j..]) - mean;
                    square += v * v;
                }
                square /= V::splat(len);
            }
        } else {
            let mut top = V::splat(f32::NEG_INFINITY);
            for row in scores.chunks_exact(n) {
                top = top.max(load(&row[j..]));
            }
            let mut denom = V::ZERO;
            for (row, s) in x.chunks_exact(n).zip(scores.chunks_exact(n)) {
                let value = load(&row[j..]);
                let prob = ((load(&s[j..]) - top) * LOGIT_SCALE.recip()).exp();
                denom += prob;
                mean += value * prob;
                square += value * value * prob;
            }
            mean /= denom;
            square = square / denom - mean * mean;
        }
        out[j..j + 4].copy_from_slice(mean.as_array());
        if out.len() > n {
            out[n + j..n + j + 4].copy_from_slice(square.max(V::splat(1e-10)).sqrt().as_array());
        }
    }
}

#[derive(Default)]
pub struct Scratch(Vec<Vec<f32>>);

impl Scratch {
    pub fn run(&mut self, plan: &Plan<Op>, weights: &[f32], input: &[f32]) -> Vec<f32> {
        self.0
            .resize_with(self.0.len().max(plan.sizes.len()), Vec::new);
        self.0[0].clear();
        self.0[0].extend_from_slice(input);
        for step in &plan.steps {
            let mut out = std::mem::take(&mut self.0[step.out.id]);
            out.resize(step.out.len(), 0.);
            let x = &self.0[step.x.id];
            let y = &self.0[step.y.id];
            let n = step.out.cols;
            match step.op {
                Op::Matrix {
                    w,
                    b,
                    k,
                    stride,
                    act,
                } => {
                    let w = &weights[w..w + k * n];
                    let b = &weights[b..b + n];
                    match super::model::panel_width(n) {
                        16 => product::<4>(x, stride, w, b, &mut out, n, act),
                        12 => product::<3>(x, stride, w, b, &mut out, n, act),
                        8 => product::<2>(x, stride, w, b, &mut out, n, act),
                        _ => unreachable!(),
                    }
                }
                Op::PoolNorm {
                    gain,
                    bias,
                    absolute,
                } => temporal_pool(
                    x,
                    &mut out,
                    &weights[gain..gain + n],
                    &weights[bias..],
                    absolute,
                ),
                Op::Recurrent { w } => recurrent(x, &weights[w..], &mut out),
                Op::Depth { w, taps } => depthwise(x, &weights[w..w + n * taps], &mut out, n, taps),
                Op::Average | Op::Moments => reduce(x, step.x.cols, &mut out, &[]),
                Op::Weighted => reduce(x, step.x.cols, &mut out, y),
                Op::Excite => {
                    let skip = &self.0[step.z.id];
                    for j in (0..n).step_by(4) {
                        let scale = V::ONE / (V::ONE + (-load(&y[j..])).exp());
                        for p in (j..out.len()).step_by(n) {
                            let mut v = load(&x[p..]) * scale;
                            if step.z.rows != 0 {
                                v += load(&skip[p..]);
                            }
                            out[p..p + 4].copy_from_slice(v.max(V::ZERO).as_array());
                        }
                    }
                }
                Op::Attention { gain, bias } => {
                    for i in (0..out.len()).step_by(4) {
                        let j = i % n;
                        let v = (load(&x[i..]) + load(&y[j..])).max(V::ZERO)
                            * load(&weights[gain + j..])
                            + load(&weights[bias + j..]);
                        out[i..i + 4].copy_from_slice(v.tanh().as_array());
                    }
                }
            }
            self.0[step.out.id] = out;
        }
        self.0[plan.output().id].clone()
    }
}
