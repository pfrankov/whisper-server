//! Full-context Zipformer2 and Zapformer graphs for WASM SIMD and WGSL.
//! Shapes are exact for a single recording. No batch padding enters attention.
use crate::weights::Index;
mod zap;

#[derive(Clone, Copy, Debug, Default)]
pub struct Tensor {
    pub id: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Tensor {
    pub fn len(self) -> usize {
        self.rows * self.cols
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Plain,
    Left,
    Right,
    Residual,
    Swash,
    Silu,
    Triple,
}

#[derive(Debug, Clone, Copy)]
pub enum Op {
    Patches {
        freq: usize,
        cin: usize,
        step_t: usize,
        step_f: usize,
        pad: usize,
    },
    Linear {
        w: usize,
        bias: usize,
        act: Act,
    },
    ConvNext {
        w: usize,
        bias: usize,
    },
    Norm {
        bias: usize,
        scale: usize,
        language: Option<usize>,
    },
    Resize,
    Reduce {
        weights: usize,
        factor: usize,
    },
    Bypass {
        scale: usize,
        factor: usize,
    },
    Scores {
        positions: usize,
        heads: usize,
    },
    Mix {
        heads: usize,
        nonlinear: bool,
    },
    Gate {
        nonlinear: bool,
    },
    Depthwise {
        causal: usize,
        centered: usize,
        cb: usize,
        mb: usize,
        scale: usize,
        taps: usize,
    },
    Concat,
    EmbedPad {
        language: usize,
    },
    Scaled {
        scale: usize,
        accumulate: bool,
    },
    Rms {
        trim_padding: bool,
        scale: usize,
        epsilon: usize,
    },
    Energy,
    CausalNorm {
        scale: usize,
        offset: usize,
        ballast: usize,
        rms: usize,
    },
    Weighted {
        mean: usize,
        conv: Option<usize>,
    },
}

#[derive(Clone, Copy)]
pub struct Step<T = Op> {
    pub op: T,
    pub x: Tensor,
    pub y: Tensor,
    pub z: Tensor,
    pub out: Tensor,
}

pub struct Plan<T = Op> {
    pub front_end: usize,
    pub steps: Vec<Step<T>>,
    pub sizes: Vec<usize>,
}

// Only the local convolutional front end can reuse a prefix. Attention and
// the token scores are always evaluated on the complete current window.
#[derive(Default)]
pub(crate) struct Prefix {
    pub frames: Vec<f32>,
    pub embedded: Vec<f32>, // CPU only. WebGPU keeps these in the device arena.
}

impl Prefix {
    pub fn reusable(&self, features: &[f32]) -> usize {
        // The FFT reflects at the right edge, so compare actual input bits
        // even when two windows start at the same sample.
        let common = features
            .iter()
            .zip(&self.frames)
            .take_while(|(a, b)| a.to_bits() == b.to_bits())
            .count()
            / crate::fbank::BINS;
        // Three convolutions read 2i..=2i+8 and ConvNeXt includes up to
        // three rows on either side. Row i is unchanged if 2i+14 < common.
        common.saturating_sub(13) / 2
    }
}

pub(crate) struct Front<'a> {
    pub steps: std::borrow::Cow<'a, [Step]>,
    pub offset: usize,
    pub keep: usize,
    pub overlap: usize,
}

impl Plan {
    pub(crate) fn front(&self, keep: usize) -> Front<'_> {
        // Recompute three rows of left context, discarding them before
        // joining the fresh embeddings to those already available.
        let skip = keep.saturating_sub(3);
        let steps = if skip == 0 {
            std::borrow::Cow::Borrowed(&self.steps[..self.front_end])
        } else {
            let frames = self.steps[0].x.rows - 2 * skip;
            std::borrow::Cow::Owned(self.specialize(frames, self.front_end).steps)
        };
        Front {
            steps,
            offset: 2 * skip * crate::fbank::BINS,
            keep,
            overlap: keep - skip,
        }
    }

    pub fn new(index: &Index, frames: usize) -> Self {
        let input = Tensor {
            id: 0,
            rows: frames,
            cols: 80,
        };
        let mut g = Graph {
            w: index,
            steps: Vec::with_capacity(520),
        };
        let zap = index.contains_key("encoder.out_norm.eps");
        let x = g.front(input, zap);
        let front_end = g.steps.len();
        if zap {
            let out = g.zap(x);
            g.linear(out, "joiner.encoder_proj", Act::Plain, None);
            return g.allocate(input, front_end);
        }
        let mut stacks = [x; 6];
        for s in 0..6 {
            let prev = if s == 0 { x } else { stacks[s - 1] };
            stacks[s] = g.stack(prev, s);
        }
        let full = g.emit(Op::Concat, [stacks[5], stacks[4], stacks[3]], x.rows, 512);
        let x = g.reduce(full, "encoder.downsample_output.bias", 2);
        g.linear(x, "joiner.encoder_proj", Act::Plain, None);
        g.allocate(input, front_end)
    }

    // Weight addresses, channels and lifetimes depend only on the checkpoint.
    // Replay the shape changes for this window using the preallocated slots.
    // A reshape can fold adjacent frames, but never changes their storage.
    pub fn window(&self, frames: usize) -> Self {
        self.specialize(frames, self.steps.len())
    }

    fn specialize(&self, frames: usize, count: usize) -> Self {
        let mut steps = self.steps[..count].to_vec();
        let mut live = vec![Tensor::default(); self.sizes.len()];
        let mut sizes = vec![0; live.len()];
        live[0] = Tensor {
            id: 0,
            rows: frames,
            cols: crate::fbank::BINS,
        };
        sizes[0] = live[0].len();
        let mut unpadded = 0;
        for step in &mut steps {
            for t in [&mut step.x, &mut step.y, &mut step.z] {
                // Unused operands have zero columns and no rows.
                t.rows = live[t.id].len().checked_div(t.cols).unwrap_or_default();
            }
            let out = &mut step.out;
            out.rows = match step.op {
                Op::Patches {
                    freq,
                    cin,
                    step_t,
                    step_f,
                    pad,
                } => {
                    let t = step.x.len() / (freq * cin);
                    ((t - 3) / step_t + 1) * ((freq + 2 * pad - 3) / step_f + 1)
                }
                Op::Reduce { factor, .. } => step.x.rows.div_ceil(factor),
                Op::Scores { heads, .. } => {
                    out.cols = step.x.rows.next_multiple_of(4);
                    step.x.rows * heads
                }
                Op::Mix { .. } => {
                    // Scores are the only source with a variable column count.
                    step.y = live[step.y.id];
                    step.x.rows
                }
                Op::EmbedPad { .. } => {
                    unpadded = step.x.rows;
                    unpadded.next_multiple_of(4)
                }
                Op::Rms {
                    trim_padding: true, ..
                } => {
                    // The final Zapformer projection folds pairs and drops the
                    // extra frame from padding the residual to a multiple of 4.
                    step.x.rows = unpadded.div_ceil(2);
                    step.x.rows
                }
                _ => step.x.rows,
            };
            live[out.id] = *out;
            sizes[out.id] = sizes[out.id].max(out.len());
        }
        Self {
            steps,
            sizes,
            front_end: self.front_end,
        }
    }
}

struct Graph<'a> {
    w: &'a Index,
    steps: Vec<Step>,
}

impl<T> Plan<T> {
    pub fn output(&self) -> Tensor {
        self.steps.last().unwrap().out
    }

    pub fn push<const N: usize>(
        steps: &mut Vec<Step<T>>,
        op: T,
        sources: [Tensor; N],
        rows: usize,
        cols: usize,
    ) -> Tensor {
        assert!(rows > 0 && cols.is_multiple_of(4));
        let mut src = [Tensor::default(); 3];
        src[..N].copy_from_slice(&sources);
        let out = Tensor {
            id: steps.len() + 1,
            rows,
            cols,
        };
        let [x, y, z] = src;
        steps.push(Step { op, x, y, z, out });
        out
    }

    // Reuse a storage slot only after its last reader has finished. Both
    // backends use the same lifetimes. The GPU places slots in one buffer.
    pub fn layout(
        input: Tensor,
        mut steps: Vec<Step<T>>,
        front_end: usize,
        isolate: impl Fn(&T) -> bool,
    ) -> Self {
        let mut last = vec![0; steps.len() + 1];
        for (i, step) in steps.iter().enumerate() {
            for t in [step.x, step.y, step.z].into_iter().filter(|t| t.rows > 0) {
                last[t.id] = i + 1;
            }
        }
        let mut sizes = vec![input.len()];
        let mut busy = vec![last[0]];
        let mut mapping = vec![0];
        // Attention layers can share one slot for their large score matrices.
        // Each layer consumes its own scores before the next one starts.
        let mut scores = None;
        for step in &mut steps {
            let id = step.out.id;
            let size = step.out.len();
            let attention = isolate(&step.op);
            let slot = (0..sizes.len())
                .filter(|&i| busy[i] < id && scores.is_none_or(|id| (id == i) == attention))
                .min_by_key(|&i| sizes[i].abs_diff(size))
                .unwrap_or_else(|| {
                    sizes.push(0);
                    busy.push(0);
                    sizes.len() - 1
                });
            if attention {
                scores = Some(slot);
            }
            sizes[slot] = sizes[slot].max(size);
            busy[slot] = last[id];
            mapping.push(slot);
            for t in [&mut step.x, &mut step.y, &mut step.z, &mut step.out] {
                t.id = mapping[t.id];
            }
        }
        Plan {
            front_end,
            steps,
            sizes,
        }
    }
}

impl Graph<'_> {
    fn emit<const N: usize>(
        &mut self,
        op: Op,
        sources: [Tensor; N],
        rows: usize,
        cols: usize,
    ) -> Tensor {
        Plan::push(&mut self.steps, op, sources, rows, cols)
    }

    fn allocate(self, input: Tensor, front_end: usize) -> Plan {
        Plan::layout(input, self.steps, front_end, |op| {
            matches!(op, Op::Scores { .. })
        })
    }

    fn linear(&mut self, x: Tensor, key: &str, act: Act, residual: Option<Tensor>) -> Tensor {
        let w = self.w[&format!("{key}.weight")];
        let bias = if key.ends_with(".proj") || key.ends_with(".proj_t") {
            self.w["zero"].start
        } else {
            self.w[&format!("{key}.bias")].start
        };
        assert_eq!(w.len, w.channels * x.cols, "{key}");
        let op = Op::Linear {
            w: w.start,
            bias,
            act,
        };
        self.emit(op, [x, residual.unwrap_or_default()], x.rows, w.channels)
    }
    fn residual(&mut self, x: Tensor, h: Tensor, key: &str) -> Tensor {
        self.linear(h, key, Act::Residual, Some(x))
    }

    fn norm(&mut self, x: Tensor, key: &str, lang: bool) -> Tensor {
        let bias = self.w[&format!("{key}.bias")].start;
        let scale = self.w[&format!("{key}.log_scale")].start;
        let language = lang.then(|| self.w["lang_embed.weight"].start);
        self.emit(
            Op::Norm {
                bias,
                scale,
                language,
            },
            [x],
            x.rows,
            x.cols,
        )
    }

    fn front(&mut self, features: Tensor, zap: bool) -> Tensor {
        let time = (features.rows - 7) / 2;
        let (mut x, mut freq, mut cin) = (features, 80, 1);
        let stages = if zap { [0, 3, 5] } else { [0, 4, 7] };
        for (stage, step_t, step_f, pad) in [(0, 1, 1, 1), (1, 2, 2, 0), (2, 1, 2, 0)] {
            let out_f = (freq + 2 * pad - 3) / step_f + 1;
            let out_t = match stage {
                0 => features.rows - 2,
                1 => (features.rows - 5) / 2 + 1,
                _ => time,
            };
            let op = Op::Patches {
                freq,
                cin,
                step_t,
                step_f,
                pad,
            };
            let col = self.emit(op, [x], out_t * out_f, (9 * cin).next_multiple_of(4));
            x = self.linear(
                col,
                &format!("encoder_embed.conv.{}", stages[stage]),
                if zap { Act::Swash } else { Act::Right },
                None,
            );
            freq = out_f;
            cin = x.cols;
        }
        let op = Op::ConvNext {
            w: self.w["encoder_embed.convnext.depthwise_conv.weight"].start,
            bias: self.w["encoder_embed.convnext.depthwise_conv.bias"].start,
        };
        let h = self.emit(op, [x], x.rows, x.cols);
        let h = self.linear(
            h,
            "encoder_embed.convnext.pointwise_conv1",
            if zap { Act::Swash } else { Act::Left },
            None,
        );
        let h = self.residual(x, h, "encoder_embed.convnext.pointwise_conv2");
        let flat = Tensor {
            rows: time,
            cols: 19 * 128,
            ..h
        };
        let x = self.linear(flat, "encoder_embed.out", Act::Plain, None);
        if zap {
            x
        } else {
            self.norm(x, "encoder_embed.out_norm", true)
        }
    }

    fn reduce(&mut self, x: Tensor, key: &str, factor: usize) -> Tensor {
        let op = Op::Reduce {
            weights: self.w[key].start,
            factor,
        };
        self.emit(op, [x], x.rows.div_ceil(factor), x.cols)
    }

    fn bypass(&mut self, orig: Tensor, x: Tensor, key: &str, factor: usize) -> Tensor {
        let scale = self.w[&format!("{key}.bypass_scale")].start;
        self.emit(
            Op::Bypass { scale, factor },
            [orig, x],
            orig.rows,
            orig.cols,
        )
    }

    fn stack(&mut self, input: Tensor, s: usize) -> Tensor {
        let (d, f, num, heads) = [
            (192, 1, 2, 4),
            (256, 2, 2, 4),
            (384, 4, 3, 4),
            (512, 8, 3, 8),
            (384, 4, 3, 4),
            (256, 2, 2, 4),
        ][s];
        let p = format!("encoder.encoders.{s}");
        let orig = if input.cols != d {
            self.emit(Op::Resize, [input], input.rows, d)
        } else {
            input
        };
        let (mut x, root) = if f > 1 {
            (
                self.reduce(orig, &format!("{p}.downsample.bias"), f),
                format!("{p}.encoder"),
            )
        } else {
            (orig, p.clone())
        };
        for j in 0..num {
            x = self.layer(x, &format!("{root}.layers.{j}"), heads);
        }
        if f > 1 {
            self.bypass(orig, x, &format!("{p}.out_combiner"), f)
        } else {
            x
        }
    }

    fn layer(&mut self, orig: Tensor, p: &str, heads: usize) -> Tensor {
        let t = orig.rows;
        let q = self.linear(
            orig,
            &format!("{p}.self_attn_weights.in_proj"),
            Act::Plain,
            None,
        );
        let positions = self.w[&format!("{p}.self_attn_weights.linear_pos.weight")].start;
        let a = self.emit(
            Op::Scores { positions, heads },
            [q],
            t * heads,
            t.next_multiple_of(4),
        );
        let mut x = self.ff(orig, p, 1);
        x = self.attention(x, a, &format!("{p}.nonlin_attention"), 1, true);
        x = self.attention(x, a, &format!("{p}.self_attn1"), heads, false);
        x = self.conv(x, &format!("{p}.conv_module1"));
        x = self.ff(x, p, 2);
        x = self.bypass(orig, x, &format!("{p}.bypass_mid"), 1);
        x = self.attention(x, a, &format!("{p}.self_attn2"), heads, false);
        x = self.conv(x, &format!("{p}.conv_module2"));
        x = self.ff(x, p, 3);
        x = self.norm(x, &format!("{p}.norm"), false);
        self.bypass(orig, x, &format!("{p}.bypass"), 1)
    }

    fn ff(&mut self, x: Tensor, p: &str, j: usize) -> Tensor {
        let h = self.linear(x, &format!("{p}.feed_forward{j}.in_proj"), Act::Left, None);
        self.residual(x, h, &format!("{p}.feed_forward{j}.out_proj"))
    }

    fn attention(
        &mut self,
        x: Tensor,
        a: Tensor,
        p: &str,
        heads: usize,
        nonlinear: bool,
    ) -> Tensor {
        let v = self.linear(x, &format!("{p}.in_proj"), Act::Plain, None);
        let h = if nonlinear {
            self.emit(Op::Gate { nonlinear }, [v], x.rows, v.cols / 3)
        } else {
            v
        };
        let y = self.emit(Op::Mix { heads, nonlinear }, [h, a, v], x.rows, h.cols);
        self.residual(x, y, &format!("{p}.out_proj"))
    }

    fn conv(&mut self, x: Tensor, p: &str) -> Tensor {
        let v = self.linear(x, &format!("{p}.in_proj"), Act::Plain, None);
        let h = self.emit(Op::Gate { nonlinear: false }, [v], x.rows, x.cols);
        let get = |s| self.w[&format!("{p}.depthwise_conv.{s}")];
        let center = get("chunkwise_conv.weight");
        let op = Op::Depthwise {
            causal: get("causal_conv.weight").start,
            centered: center.start,
            cb: get("causal_conv.bias").start,
            mb: get("chunkwise_conv.bias").start,
            scale: get("chunkwise_conv_scale").start,
            taps: center.len / x.cols,
        };
        let h = self.emit(op, [h], x.rows, x.cols);
        self.residual(x, h, &format!("{p}.out_proj"))
    }
}
