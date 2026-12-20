//! Fixed inference graphs. Segmentation uses overlapping ten-second windows.
//! Each voice crop has a separate temporal axis, including in batched mode.
use super::{CROP, SAMPLES, onnx::Tensors};
use crate::graph::{Plan, Step, Tensor};

// The attention input is bounded by tanh. Some trained coefficients and
// activations are both around 1e-20. Their products can be subnormal and
// very slow on x86. Move this projection up by 32 binary exponents, then
// undo the shift once per logit before softmax. No channels are pruned.
pub(crate) const LOGIT_SCALE: f32 = (1u64 << 32) as f32;

#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(crate) enum Act {
    Plain,
    Relu,
    Leaky,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Op {
    Matrix {
        w: usize,
        b: usize,
        k: usize,
        stride: usize,
        act: Act,
    },
    PoolNorm {
        gain: usize,
        bias: usize,
        absolute: bool,
    },
    Recurrent {
        w: usize,
    },
    Depth {
        w: usize,
        taps: usize,
    },
    Average,
    Excite,
    Moments,
    Attention {
        gain: usize,
        bias: usize,
    },
    Weighted,
}

type Result<T> = std::result::Result<T, &'static str>;

// All offsets count scalar f32 values. The first 3072 entries are shared
// zeros for bias-free projections. Projected columns are vec4-aligned.
struct Builder<'a> {
    weights: &'a mut Vec<f32>,
    steps: Vec<Step<Op>>,
}

pub(crate) fn panel_width(cols: usize) -> usize {
    if cols.is_multiple_of(16) {
        16
    } else if cols == 60 {
        12
    } else {
        8
    }
}

impl Builder<'_> {
    // One time-major panel per SIMD output tile. Pack once on model load,
    // including the strided convolutions. Use this layout on both devices.
    fn matrix(&mut self, data: &[f32], cols: usize) -> usize {
        let at = self.weights.len();
        let width = panel_width(cols);
        for col in (0..cols).step_by(width) {
            for row in data.chunks_exact(cols) {
                self.weights.extend_from_slice(&row[col..col + width]);
            }
        }
        at
    }
    fn keep(&mut self, data: &[f32]) -> usize {
        let at = self.weights.len();
        self.weights.extend_from_slice(data);
        self.weights
            .resize(self.weights.len().next_multiple_of(4), 0.);
        at
    }
    fn push<const N: usize>(
        &mut self,
        op: Op,
        src: [Tensor; N],
        rows: usize,
        cols: usize,
    ) -> Tensor {
        Plan::push(&mut self.steps, op, src, rows, cols)
    }
    fn mul(&mut self, x: Tensor, w: &[f32], bias: &[f32], act: Act) -> Tensor {
        let cols = w.len() / x.cols;
        debug_assert_eq!(w.len(), x.cols * cols);
        debug_assert!(bias.is_empty() || bias.len() == cols);
        let w = self.matrix(w, cols);
        let b = if bias.is_empty() { 0 } else { self.keep(bias) };
        self.push(
            Op::Matrix {
                w,
                b,
                k: x.cols,
                stride: x.cols,
                act,
            },
            [x],
            x.rows,
            cols,
        )
    }
    // PyTorch convolution/Gemm stores one row per output channel.
    fn dense(
        &mut self,
        x: Tensor,
        tensors: &Tensors,
        index: usize,
        cols: usize,
        act: Act,
    ) -> Result<Tensor> {
        let w = tensors.read(index, x.cols * cols)?;
        let bias = tensors.read(index + 1, cols)?;
        Ok(self.mul(x, &transpose(&w, cols), &bias, act))
    }
}

fn transpose(a: &[f32], rows: usize) -> Vec<f32> {
    let cols = a.len() / rows;
    let mut out = vec![0.; a.len()];
    for (j, row) in a.chunks_exact(cols).enumerate() {
        for (i, &x) in row.iter().enumerate() {
            out[i * rows + j] = x;
        }
    }
    out
}

pub(super) fn segmentation(t: &Tensors, weights: &mut Vec<f32>) -> Result<Plan<Op>> {
    let mut g = Builder {
        weights,
        steps: Vec::new(),
    };
    let input = Tensor {
        id: 0,
        rows: SAMPLES,
        cols: 1,
    };
    let mut x = input;
    // SincNet. On later layers the five adjacent frames already form
    // a contiguous patch. Only the filter coefficients need reordering.
    for (i, (id, n, taps, stride)) in [(39, 80, 251, 10), (2, 60, 5, 1), (4, 60, 5, 1)]
        .into_iter()
        .enumerate()
    {
        let k0 = taps * x.cols;
        let k = k0.next_multiple_of(4);
        let source = t.read(id, n * k0)?;
        let mut matrix = vec![0.; k * n];
        for j in 0..n {
            for m in 0..k0 {
                matrix[m * n + j] = source[j * k0 + (m % x.cols) * taps + m / x.cols];
            }
        }
        let w = g.matrix(&matrix, n);
        let b = if i == 0 {
            0
        } else {
            g.keep(&t.read(id + 1, n)?)
        };
        let rows = (x.rows - taps) / stride + 1;
        x = g.push(
            Op::Matrix {
                w,
                b,
                k,
                stride: stride * x.cols,
                act: Act::Plain,
            },
            [x],
            rows,
            n,
        );
        let gain = g.keep(&t.read(6 + i * 2, n)?);
        let bias = g.keep(&t.read(7 + i * 2, n)?);
        x = g.push(
            Op::PoolNorm {
                gain,
                bias,
                absolute: i == 0,
            },
            [x],
            rows / 3,
            n,
        );
    }
    // ONNX stores input, output, forget and cell gates in four planes.
    // Pack one gate tuple per neuron, both directions in one projection.
    for i in 0..4 {
        let index = 15 + 3 * i;
        let raw = t.read(index, 2048)?;
        let mut bias = vec![0.; 1024];
        let pack = |pos: usize| (pos / 512) * 512 + (pos % 4) * 128 + (pos / 4) % 128;
        for (pos, v) in bias.iter_mut().enumerate() {
            let j = pack(pos) + 512 * (pos / 512);
            *v = raw[j] + raw[j + 512];
        }
        let src = t.read(index + 1, x.cols * 1024)?;
        let mut projection = vec![0.; src.len()];
        for (r, row) in projection.as_chunks_mut::<1024>().0.iter_mut().enumerate() {
            for (col, dst) in row.iter_mut().enumerate() {
                *dst = src[pack(col) * x.cols + r];
            }
        }
        x = g.mul(x, &projection, &bias, Act::Plain);
        let src = t.read(index + 2, 128 * 1024)?;
        let mut feedback = vec![0.; src.len()];
        for gate in 0..1024 {
            for j in 0..128 {
                feedback[(gate / 512 * 128 + j) * 512 + gate % 512] = src[pack(gate) * 128 + j];
            }
        }
        let w = g.keep(&feedback);
        x = g.push(Op::Recurrent { w }, [x], x.rows, 256);
    }
    for i in 0..2 {
        x = g.mul(
            x,
            &t.read(27 + i, x.cols * 128)?,
            &t.read(12 + i, 128)?,
            Act::Leaky,
        );
    }
    let mut w = t.read(29, 128 * 7)?;
    let mut padded = vec![0.; 128 * 8];
    for (s, o) in w
        .as_chunks_mut::<7>()
        .0
        .iter_mut()
        .zip(padded.as_chunks_mut::<8>().0)
    {
        o[..7].copy_from_slice(s);
    }
    let mut bias = t.read(14, 7)?;
    bias.push(0.);
    // Raw scores suffice for the powerset argmax. Ignore padding lane 7.
    g.mul(x, &padded, &bias, Act::Plain);
    Ok(Plan::layout(input, g.steps, 0, |_| false))
}

pub(super) fn embedding(t: &Tensors, weights: &mut Vec<f32>) -> Result<Plan<Op>> {
    let mut g = Builder {
        weights,
        steps: Vec::new(),
    };
    let input = Tensor {
        id: 0,
        rows: CROP,
        cols: 80,
    };
    let mut x = input;
    // TitaNet-S depthwise time convolutions, pointwise projections and SE.
    let mut depth = 2;
    let mut point = 26;
    for (block, taps) in [3, 7, 11, 15].into_iter().enumerate() {
        let residual = x;
        let layers = if block == 0 { 1 } else { 3 };
        for i in 0..layers {
            let taps_w = t.read(depth, x.cols * taps)?;
            let w = g.keep(&transpose(&taps_w, x.cols));
            depth += 1;
            x = g.push(Op::Depth { w, taps }, [x], x.rows, x.cols);
            x = g.dense(
                x,
                t,
                point,
                256,
                if i + 1 == layers {
                    Act::Plain
                } else {
                    Act::Relu
                },
            )?;
            point += 2;
        }
        let mean = g.push(Op::Average, [x], 1, 256);
        let low = g.mul(mean, &t.read(52 + 2 * block, 256 * 32)?, &[], Act::Relu);
        let gate = g.mul(low, &t.read(53 + 2 * block, 32 * 256)?, &[], Act::Plain);
        x = if block == 0 {
            g.push(Op::Excite, [x, gate], x.rows, x.cols)
        } else {
            let bypass = g.dense(residual, t, point, 256, Act::Plain)?;
            point += 2;
            g.push(Op::Excite, [x, gate, bypass], x.rows, x.cols)
        };
    }
    let mean = g.push(Op::Average, [x], 1, 256);
    let low = g.dense(mean, t, 14, 384, Act::Relu)?;
    let gate = g.mul(low, &t.read(60, 384 * 3072)?, &[], Act::Plain);
    let high = g.dense(x, t, 12, 3072, Act::Plain)?;
    x = g.push(Op::Excite, [high, gate], x.rows, 3072);

    // The time-independent mean and standard deviation need one projection
    // per crop, instead of concatenation on every acoustic frame.
    let stats = g.push(Op::Moments, [x], 1, 6144);
    let ctx = g.mul(stats, &t.read(61, 6144 * 128)?, &[], Act::Plain);
    let frames = g.dense(x, t, 16, 128, Act::Plain)?;
    let mut scale = t.read(18, 128)?;
    let mut offset = t.read(19, 128)?;
    let mean = t.read(20, 128)?;
    let var = t.read(21, 128)?;
    for i in 0..128 {
        scale[i] /= (var[i] + 1e-5).sqrt();
        offset[i] -= mean[i] * scale[i];
    }
    let gain = g.keep(&scale);
    let bias = g.keep(&offset);
    let attention = g.push(Op::Attention { gain, bias }, [frames, ctx], x.rows, 128);
    let start = g.weights.len();
    let scores = g.dense(attention, t, 22, 3072, Act::Plain)?;
    for coefficient in &mut g.weights[start..] {
        *coefficient *= LOGIT_SCALE;
    }
    let features = g.push(Op::Weighted, [x, scores], 1, 6144);
    g.dense(features, t, 24, 192, Act::Plain)?;
    Ok(Plan::layout(input, g.steps, 0, |_| false))
}
