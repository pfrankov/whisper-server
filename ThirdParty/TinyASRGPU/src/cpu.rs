use crate::{
    graph::{Act, Op, Plan, Prefix, Step},
    weights::{POS_CENTER, Weights, softmax},
};
use wide::f32x4;

impl Prefix {
    fn extend(
        &mut self,
        plan: &Plan,
        weights: &Weights,
        features: Vec<f32>,
        slots: &mut [Vec<f32>],
    ) {
        // After a GPU loss the device prefix has no CPU counterpart.
        let keep = if self.embedded.is_empty() {
            0
        } else {
            self.reusable(&features)
        };
        let front = plan.front(keep);
        self.frames = features;
        slots[0].extend_from_slice(&self.frames[front.offset..]);
        run(&front.steps, slots, weights);
        let link = plan.steps[plan.front_end - 1].out;
        let part = &mut slots[link.id];
        self.embedded.truncate(front.keep * link.cols);
        self.embedded
            .extend_from_slice(&part[front.overlap * link.cols..]);
        debug_assert_eq!(self.embedded.len(), link.len());
        part.clone_from(&self.embedded);
    }
}

pub(crate) fn encode(
    plan: &Plan,
    weights: &Weights,
    features: Vec<f32>,
    saved: Option<&mut Prefix>,
) -> Vec<f32> {
    let mut slots: Vec<Vec<f32>> = plan.sizes.iter().map(|&n| Vec::with_capacity(n)).collect();
    let steps = if let Some(prefix) = saved {
        prefix.extend(plan, weights, features, &mut slots);
        &plan.steps[plan.front_end..]
    } else {
        slots[0] = features;
        &plan.steps[..]
    };
    run(steps, &mut slots, weights);
    std::mem::take(&mut slots[plan.output().id])
}

fn run(steps: &[Step], slots: &mut [Vec<f32>], weights: &Weights) {
    for step in steps {
        let dst = step.out.id;
        let mut out = std::mem::take(&mut slots[dst]);
        out.resize(step.out.len(), 0.);
        execute(step, slots, &mut out, weights);
        slots[dst] = out;
    }
}

#[inline]
fn load(x: &[f32]) -> f32x4 {
    f32x4::from(<[f32; 4]>::try_from(&x[..4]).unwrap())
}

// Half-to-f32 conversion table (256 KiB). Indexed loads also handle
// subnormals exactly. No second full-precision encoder is needed on CPU.
static HALF: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
    (0..=u16::MAX)
        .map(|i| half::f16::from_bits(i).to_f32())
        .collect()
});

// Two rows leave room for the input and 16-column weight panel alongside
// eight SIMD accumulators in a browser JIT. Native compilers can tile wider.
const GEMM_ROWS: usize = if cfg!(target_arch = "wasm32") { 2 } else { 4 };

#[inline]
fn gemm<const M: usize, const V: usize>(
    x: &[f32],
    stride: usize,
    w: &[[impl Copy + Into<f32x4>; V]],
    bias: [f32x4; V],
    dst: &mut [f32],
    n: usize,
) {
    let mut sum = [bias; M];
    let inputs: [&[f32]; M] = std::array::from_fn(|a| &x[a * stride..][..w.len()]);
    for (i, cols) in w.iter().enumerate() {
        for a in 0..M {
            let v = f32x4::splat(inputs[a][i]);
            for (s, c) in sum[a].iter_mut().zip(cols) {
                *s += v * (*c).into();
            }
        }
    }
    for (a, row) in sum.iter().enumerate() {
        for (v, s) in row.iter().enumerate() {
            let start = a * n + v * 4;
            dst[start..start + 4].copy_from_slice(s.as_array());
        }
    }
}

// Reuse each contiguous column panel for all output rows, including
// the time-weighted value matrix in self attention.
pub(crate) fn project<const V: usize>(
    x: &[f32],
    stride: usize,
    panel: &[[impl Copy + Into<f32x4>; V]],
    bias: [f32x4; V],
    dst: &mut [f32],
    n: usize,
) {
    let rows = dst.len().div_ceil(n);
    let mut i = 0;
    while i + GEMM_ROWS <= rows {
        gemm::<GEMM_ROWS, V>(&x[i * stride..], stride, panel, bias, &mut dst[i * n..], n);
        i += GEMM_ROWS;
    }
    while i < rows {
        gemm::<1, V>(&x[i * stride..], stride, panel, bias, &mut dst[i * n..], n);
        i += 1;
    }
}

fn mix<const V: usize>(
    values: &[f32],
    weights: &[f32],
    stride: usize,
    output: &mut [f32],
    n: usize,
    heads: usize,
) {
    let m = output.len() / n;
    let d = n / heads;
    let mut panel = Vec::with_capacity(m);
    for j in (0..n).step_by(4 * V) {
        let head = j / d;
        panel.clear();
        for row in values.chunks_exact(n) {
            panel.push(std::array::from_fn::<_, V, _>(|v| load(&row[j + v * 4..])));
        }
        project(
            &weights[head * m * stride..],
            stride,
            &panel,
            [f32x4::ZERO; V],
            &mut output[j..],
            n,
        );
    }
}

// Unpack a narrow panel, immediately use it for every time row, then reuse
// those same bytes. The largest projection needs only 152 KiB of scratch.
fn linear<const V: usize>(x: &[f32], w: &[u16], bias: &[f32], dst: &mut [f32], k: usize, n: usize) {
    let table = HALF.as_slice();
    let mut panel = vec![[f32x4::ZERO; V]; k];
    for j in (0..n).step_by(4 * V) {
        for (dst, src) in panel.iter_mut().zip(w.chunks_exact(n)) {
            for (v, codes) in dst.iter_mut().zip(src[j..].as_chunks::<4>().0) {
                *v = f32x4::from(codes.map(|h| table[h as usize]));
            }
        }
        let b = std::array::from_fn::<_, V, _>(|v| load(&bias[j + v * 4..]));
        project(x, k, &panel, b, &mut dst[j..], n);
    }
}

// softplus(x) = max(x, 0) + log(1 + exp(-|x|)). Interpolate only
// the smooth, bounded second term. Its second derivative is at most 1/4,
// so a step of 1/1024 contributes at most 3e-8 absolute interpolation
// error before rounding. Beyond 20 the correction is below 2.1e-9.
#[inline]
fn softplus(x: f32x4) -> f32x4 {
    const STEP: usize = 1024;
    const LAST: usize = 20 * STEP;
    static CURVE: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
        (0..=LAST + 1)
            .map(|i| (-(i as f32) / STEP as f32).exp().ln_1p())
            .collect()
    });
    let table = CURVE.as_slice();
    let at = (x.abs() * STEP as f32).min(f32x4::splat(LAST as f32));
    let base = at.floor();
    let indices = base.to_array().map(|v| v as usize);
    let lo = f32x4::from(indices.map(|i| table[i]));
    let hi = f32x4::from(indices.map(|i| table[i + 1]));
    x.max(f32x4::ZERO) + (lo + (hi - lo) * (at - base))
}

#[inline]
fn swoosh(x: f32x4, left: bool) -> f32x4 {
    softplus(x - if left { 4. } else { 1. }) - x * 0.08 - if left { 0.035 } else { 0.313_261_7 }
}

#[inline]
pub(crate) fn apply4(data: &mut [f32], f: impl Fn(f32x4) -> f32x4) {
    debug_assert!(data.len().is_multiple_of(4));
    for a in data.as_chunks_mut::<4>().0 {
        *a = f(f32x4::from(*a)).to_array();
    }
}

fn add_scaled(y: &mut [f32], x: &[f32], factor: f32) {
    for (dst, src) in y
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<4>().0)
    {
        let z = load(dst) + load(src) * f32x4::splat(factor);
        dst.copy_from_slice(z.as_array());
    }
}

fn add_tap(y: &mut [f32], x: &[f32], w: &[f32]) {
    for ((dst, src), tap) in y
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<4>().0)
        .zip(w.as_chunks::<4>().0)
    {
        let z = load(dst) + load(src) * load(tap);
        dst.copy_from_slice(z.as_array());
    }
}

// Hoist the repeated query loads out of the inner time loop. The two
// architectures apply the relative position at different points in the
// dot product, so retain their exact accumulation order.
fn scores<const N: usize>(step: &Step, heads: usize, x: &[f32], pos: &[f32], out: &mut [f32]) {
    let (time, k) = (step.x.rows, step.x.cols);
    let width = 4 * N;
    for (r, row) in out.chunks_exact_mut(step.out.cols).enumerate() {
        let (head, i) = (r / time, r % time);
        let q = &x[i * k + head * width..];
        let query = std::array::from_fn::<_, N, _>(|b| load(&q[4 * b..]));
        let pq = load(&x[i * k + heads * 2 * width + head * 4..]);
        let offset = ((POS_CENTER - i) * heads + head) * 4;
        let relative = pos[offset..].as_chunks::<4>().0.iter().step_by(heads);
        let start = (heads + head) * width;
        for ((score, keys), p) in row[..time].iter_mut().zip(x.chunks_exact(k)).zip(relative) {
            let loc = pq * f32x4::from(*p);
            let mut sum = if N == 8 { loc } else { f32x4::ZERO };
            for (q, values) in query
                .iter()
                .zip(keys[start..start + width].as_chunks::<4>().0)
            {
                sum += *q * f32x4::from(*values);
            }
            if N == 12 {
                sum = loc + sum * f32x4::splat(48_f32.sqrt().recip());
            }
            *score = sum.reduce_add();
        }
        softmax(&mut row[..time]);
        row[time..].fill(0.);
    }
}

fn execute(step: &Step, slots: &[Vec<f32>], out: &mut [f32], weights: &Weights) {
    let w = &weights.constants;
    let (m, n, k) = (step.out.rows, step.out.cols, step.x.cols);
    let [x, y, z] = [step.x, step.y, step.z].map(|t| slots[t.id].as_slice());
    match step.op {
        Op::Patches {
            freq,
            cin,
            step_t,
            step_f,
            pad,
        } => {
            let fo = (freq + 2 * pad - 3) / step_f + 1;
            out.fill(0.);
            for (i, row) in out.chunks_exact_mut(n).enumerate() {
                let t = i / fo * step_t;
                let f = i % fo * step_f;
                for dt in 0..3 {
                    let start = pad.saturating_sub(f);
                    let len = (3.min(freq + pad - f) - start) * cin;
                    let src = ((t + dt) * freq + f + start - pad) * cin;
                    let dst = (3 * dt + start) * cin;
                    row[dst..dst + len].copy_from_slice(&x[src..src + len]);
                }
            }
        }
        Op::Linear {
            w: offset,
            bias,
            act,
        } => {
            let matrix = &weights.packed[offset..offset + n * k];
            let b = if act == Act::Triple {
                &w[..n]
            } else {
                &w[bias..bias + n]
            };
            if n == 8 {
                linear::<2>(x, matrix, b, out, k, n);
            } else {
                linear::<4>(x, matrix, b, out, k, n);
            }
            match act {
                Act::Plain => {}
                Act::Triple => {
                    for (i, v) in out.iter_mut().enumerate() {
                        *v = 3. * *v + w[bias + i % n];
                    }
                }
                Act::Swash => apply4(out, |x| {
                    softplus(x * 4. - 1.) * 0.25 - x * 0.08 - 0.078_315_42
                }),
                Act::Silu => apply4(out, |x| x / (f32x4::ONE + (-x).exp())),
                Act::Residual => add_scaled(out, y, 1.),
                Act::Left | Act::Right => apply4(out, |x| swoosh(x, act == Act::Left)),
            }
        }
        Op::ConvNext { w: base, bias } => {
            for (i, row) in out.chunks_exact_mut(n).enumerate() {
                row.copy_from_slice(&w[bias..bias + n]);
                let (t, f) = (i / 19, i % 19);
                for dt in 3usize.saturating_sub(t)..7.min(m / 19 + 3 - t) {
                    for df in 3usize.saturating_sub(f)..7.min(22 - f) {
                        let at = ((t + dt - 3) * 19 + f + df - 3) * n;
                        add_tap(row, &x[at..], &w[base + (dt * 7 + df) * n..]);
                    }
                }
            }
        }
        Op::Norm {
            bias,
            scale,
            language,
        } => {
            for (dst, src) in out.chunks_exact_mut(n).zip(x.chunks_exact(n)) {
                let sum = src
                    .iter()
                    .zip(&w[bias..])
                    .map(|(v, b)| (v - b) * (v - b))
                    .sum::<f32>();
                let a = w[scale] / (sum / n as f32).sqrt();
                for j in 0..n {
                    dst[j] = src[j] * a + language.map_or(0., |l| w[l + j]);
                }
            }
        }
        Op::Resize => {
            let len = k.min(n);
            for (dst, src) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
                dst[..len].copy_from_slice(&src[..len]);
                dst[len..].fill(0.);
            }
        }
        Op::Reduce { weights, factor } => {
            out.fill(0.);
            for (i, row) in out.chunks_exact_mut(n).enumerate() {
                for j in 0..factor {
                    let start = (i * factor + j).min(step.x.rows - 1) * n;
                    add_scaled(row, &x[start..], w[weights + j]);
                }
            }
        }
        Op::Bypass { scale, factor } => {
            for (i, row) in out.chunks_exact_mut(n).enumerate() {
                for j in 0..n {
                    let v = x[i * n + j];
                    row[j] = v + (y[i / factor * n + j] - v) * w[scale + j];
                }
            }
        }
        Op::Scores { positions, heads } => match (k / heads - 4) / 2 {
            32 => scores::<8>(step, heads, x, &w[positions..], out),
            48 => scores::<12>(step, heads, x, &w[positions..], out),
            _ => unreachable!("invalid attention width"),
        },
        Op::Mix { heads, nonlinear } => {
            let d = n / heads;
            if d.is_multiple_of(16) {
                mix::<4>(x, y, step.y.cols, out, n, heads);
            } else if d.is_multiple_of(12) {
                mix::<3>(x, y, step.y.cols, out, n, heads);
            } else if d.is_multiple_of(8) {
                mix::<2>(x, y, step.y.cols, out, n, heads);
            } else {
                mix::<1>(x, y, step.y.cols, out, n, heads);
            }
            if nonlinear {
                for (i, row) in out.chunks_exact_mut(n).enumerate() {
                    for (v, w) in row.iter_mut().zip(&z[(3 * i + 2) * n..]) {
                        *v *= w;
                    }
                }
            }
        }
        Op::Gate { nonlinear } => {
            for (dst, src) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
                for (j, part) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let u = load(&src[j * 4..]);
                    let v = load(&src[n + j * 4..]);
                    *part = if nonlinear {
                        u.tanh() * v
                    } else {
                        u / (f32x4::ONE + (-v).exp())
                    }
                    .to_array();
                }
            }
        }
        Op::Depthwise {
            causal,
            centered,
            cb,
            mb,
            scale,
            taps,
        } => {
            let half = taps / 2;
            let mut mid = vec![0.; n];
            for (i, row) in out.chunks_exact_mut(n).enumerate() {
                row.copy_from_slice(&w[cb..cb + n]);
                mid.copy_from_slice(&w[mb..mb + n]);
                for u in half.saturating_sub(i)..taps.min(m + half - i) {
                    let data = &x[(i + u - half) * n..];
                    if u <= half {
                        add_tap(row, data, &w[causal + u * n..]);
                    }
                    add_tap(&mut mid, data, &w[centered + u * n..]);
                }
                for j in 0..n {
                    let mut s = 1.;
                    if i < taps {
                        s += w[scale + i * n + j];
                    }
                    if i + taps >= m {
                        s += w[scale + (i + taps * 2 - m) * n + j];
                    }
                    row[j] += s * mid[j];
                }
                apply4(row, |x| swoosh(x, false));
            }
        }
        Op::EmbedPad { language } => {
            for (i, row) in out.chunks_exact_mut(n).enumerate() {
                let base = i.min(step.x.rows - 1) * n;
                for (c, value) in row.iter_mut().enumerate() {
                    *value = x[base + c] * 0.15 + w[language + c];
                }
            }
        }
        Op::Scaled { scale, accumulate } => {
            for (i, v) in out.iter_mut().enumerate() {
                *v = x[i] * w[scale] + if accumulate { y[i] } else { 0. };
            }
        }
        Op::Rms { scale, epsilon, .. } => {
            let eps = (w[epsilon] * w[epsilon]).max(1e-12);
            for (row, src) in out.chunks_exact_mut(n).zip(x.chunks_exact(n)) {
                let mean = src.iter().map(|v| v * v).sum::<f32>() / n as f32;
                let gain = w[scale] / (mean + eps).sqrt();
                for (dest, v) in row.iter_mut().zip(src) {
                    *dest = *v * gain;
                }
            }
        }
        Op::Energy => {
            for (i, row) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let mut energy = 0.;
                for j in i * k..(i + 1) * k {
                    let v = y[j] + (x[j] - y[j]) * 0.25;
                    energy += v * v;
                }
                *row = [energy / k as f32, 0., 0., 0.];
            }
        }
        Op::CausalNorm {
            scale,
            offset,
            ballast,
            rms,
        } => {
            let frames = 100. * w[ballast].abs();
            let mut sum = frames * w[rms] * w[rms];
            for (i, row) in out.chunks_exact_mut(n).enumerate() {
                sum += z[i * 4];
                let gain =
                    w[scale] * ((frames + (i + 1) as f32) / sum.max(1e-12)).sqrt() + w[offset];
                for (j, v) in row.iter_mut().enumerate() {
                    let a = i * n + j;
                    *v = ((y[a] + 0.25 * (x[a] - y[a])) * gain).clamp(-5., 5.);
                }
            }
        }
        Op::Weighted { mean, conv } => {
            let mut prefix = vec![0.; n];
            for (i, row) in out.chunks_exact_mut(n).enumerate() {
                let src = &x[i * k..];
                add_scaled(&mut prefix, src, 1.);
                let inv = 1. / (i + 1) as f32;
                if let Some(dw) = conv {
                    row.fill(0.);
                    for tap in 30usize.saturating_sub(i)..31 {
                        add_tap(row, &x[(i + tap - 30) * k..], &w[dw + tap * n..]);
                    }
                }
                let gate = if conv.is_some() {
                    &src[n..]
                } else {
                    &z[(3 * i + 2) * n..]
                };
                for (j, dst) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let c = j * 4;
                    let orig = if conv.is_some() {
                        load(dst)
                    } else {
                        load(&y[i * n + c..])
                    };
                    let avg = load(&prefix[c..]) * inv * load(&w[mean + c..]);
                    let h = (orig + avg) / (f32x4::ONE + (-load(&gate[c..])).exp());
                    *dst = if conv.is_some() {
                        h / (f32x4::ONE + (-h).exp())
                    } else {
                        h
                    }
                    .to_array();
                }
            }
        }
        Op::Concat => {
            for (i, row) in out.as_chunks_mut::<512>().0.iter_mut().enumerate() {
                row[..256].copy_from_slice(&x[i * 256..(i + 1) * 256]);
                row[256..384].copy_from_slice(&y[i * 384 + 256..(i + 1) * 384]);
                row[384..].copy_from_slice(&z[i * 512 + 384..(i + 1) * 512]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Tensor;

    #[test]
    fn attention_keeps_heads_separate_and_ignores_score_padding() {
        let (time, heads, stride) = (7, 3, 8);
        for width in [4, 8, 12, 16, 48, 64] {
            let cols = heads * width;
            let values: Vec<_> = (0..time * cols).map(|i| (i as f32 * 0.1).sin()).collect();
            let mut weights: Vec<_> = (0..heads * time * stride)
                .map(|i| (i as f32 * 0.3).cos())
                .collect();
            for row in weights.chunks_exact_mut(stride) {
                row[time] = f32::NAN;
            }
            let out = Tensor {
                id: 2,
                rows: time,
                cols,
            };
            let step = Step {
                op: Op::Mix {
                    heads,
                    nonlinear: false,
                },
                x: Tensor { id: 0, ..out },
                y: Tensor {
                    id: 1,
                    rows: time * heads,
                    cols: stride,
                },
                z: Tensor::default(),
                out,
            };
            let slots = [values, weights];
            let unused = Weights {
                constants: vec![],
                packed: vec![],
                index: Default::default(),
            };
            let mut result = vec![f32::NAN; out.len()];
            execute(&step, &slots, &mut result, &unused);
            for (i, row) in result.chunks_exact(cols).enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    let at = (j / width * time + i) * stride;
                    let expected =
                        (0..time).fold(0., |s, t| s + slots[0][t * cols + j] * slots[1][at + t]);
                    assert_eq!(v, expected);
                }
            }
        }
    }

    #[test]
    fn activation_error_is_bounded_including_tails() {
        for j in -50_000..=50_000 {
            let v = f32x4::from(std::array::from_fn(|lane| {
                (j * 4 + lane as i32) as f32 / 7001.
            }));
            for (actual, x) in softplus(v).to_array().into_iter().zip(v.to_array()) {
                let expected = x.max(0.) + (-x.abs()).exp().ln_1p();
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "{x}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn packed_projection_handles_tail_rows_and_columns() {
        for n in [8, 16, 48] {
            let (m, k) = (7, 12);
            let x = (0..m * k).map(|i| i as f32 * 0.01).collect::<Vec<_>>();
            let w = (0..n * k)
                .map(|i| half::f16::from_f32((i as f32 - 72.) / 4096.).to_bits())
                .collect::<Vec<_>>();
            let b = (0..n).map(|j| j as f32 - 5.).collect::<Vec<_>>();
            let mut y = vec![0.; m * n];
            if n == 8 {
                linear::<2>(&x, &w, &b, &mut y, k, n);
            } else {
                linear::<4>(&x, &w, &b, &mut y, k, n);
            }
            for i in 0..m {
                for j in 0..n {
                    let value = (0..k).fold(b[j], |sum, l| {
                        sum + x[i * k + l] * half::f16::from_bits(w[l * n + j]).to_f32()
                    });
                    assert!((value - y[i * n + j]).abs() < 1e-5);
                }
            }
        }
    }
}
