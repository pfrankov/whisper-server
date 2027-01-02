//! Four time scales. The residual stream keeps its full rate throughout.
//! Folding adjacent frames into columns is a view of the same memory.
use super::{Act, Graph, Op, Tensor};

impl Graph<'_> {
    fn scaled(&mut self, x: Tensor, scale: usize, base: Option<Tensor>) -> Tensor {
        self.emit(
            Op::Scaled {
                scale,
                accumulate: base.is_some(),
            },
            [x, base.unwrap_or_default()],
            x.rows,
            x.cols,
        )
    }

    fn rms(&mut self, x: Tensor, p: &str) -> Tensor {
        self.emit(
            Op::Rms {
                trim_padding: p == "encoder.out_norm",
                scale: self.w[&format!("{p}.scale")].start,
                epsilon: self.w[&format!("{p}.eps")].start,
            },
            [x],
            x.rows,
            x.cols,
        )
    }

    pub(super) fn zap(&mut self, x: Tensor) -> Tensor {
        let rows = x.rows.next_multiple_of(4);
        let mut full = self.emit(
            Op::EmbedPad {
                language: self.w["lang_embed.weight"].start,
            },
            [x],
            rows,
            x.cols,
        );
        for (i, factor) in [1, 2, 4, 2].into_iter().enumerate() {
            let p = format!("encoder.encoders.{i}");
            let folded = Tensor {
                rows: rows / factor,
                cols: x.cols * factor,
                ..full
            };
            let proj = self.linear(folded, &format!("{p}.proj"), Act::Plain, None);
            // These scales weight the input and every trained layer. TZF8
            // English has ten layers in its middle stack, not twelve.
            let scales = self.w[&format!("{p}.residual_scales")];
            let count = scales.len - 1;
            let weights = scales.start;
            let mut sum = self.scaled(proj, weights, None);
            let mut src = self.scaled(proj, self.w[&format!("{p}.input_scale")].start, None);
            for j in 0..count {
                src = self.zap_layer(src, &format!("{p}.layers.{j}"), i != 2);
                sum = self.scaled(src, weights + j + 1, Some(sum));
            }
            let updated = self.residual(folded, sum, &format!("{p}.proj_t"));
            full = Tensor {
                rows,
                cols: x.cols,
                ..updated
            };
        }
        let end = Tensor {
            rows: x.rows.div_ceil(2),
            cols: x.cols * 2,
            ..full
        };
        self.rms(end, "encoder.out_norm")
    }

    fn zap_ff(&mut self, x: Tensor, p: &str) -> Tensor {
        let h = self.linear(x, &format!("{p}.in_proj"), Act::Silu, None);
        self.residual(x, h, &format!("{p}.out_proj"))
    }

    fn zap_layer(&mut self, orig: Tensor, p: &str, has_conv: bool) -> Tensor {
        let (t, d) = (orig.rows, orig.cols);
        let x = self.zap_ff(orig, &format!("{p}.feed_forward1"));
        // Queries and keys use the pre-FFN input. Values and gates use x.
        let att = format!("{p}.self_attn");
        let q = self.rms(orig, &format!("{att}.in_norm"));
        let q = self.linear(q, &format!("{att}.qkp_in_proj"), Act::Plain, None);
        let attention = self.emit(
            Op::Scores {
                positions: self.w[&format!("{att}.rel_pos.weight")].start,
                heads: 4,
            },
            [q],
            t * 4,
            t.next_multiple_of(4),
        );
        let vg = self.linear(x, &format!("{att}.vg_in_proj"), Act::Plain, None);
        let v = self.emit(Op::Gate { nonlinear: false }, [vg], t, 256);
        let mix = self.emit(
            Op::Mix {
                heads: 4,
                nonlinear: false,
            },
            [v, attention],
            t,
            256,
        );
        let h = self.emit(
            Op::Weighted {
                mean: self.w[&format!("{att}.weighted_mean.weights")].start,
                conv: None,
            },
            [v, mix, vg],
            t,
            256,
        );
        let mut x = self.residual(x, h, &format!("{att}.out_proj"));
        if has_conv {
            let c = format!("{p}.conv_module");
            let xy = self.linear(x, &format!("{c}.in_proj"), Act::Triple, None);
            let h = self.emit(
                Op::Weighted {
                    mean: self.w[&format!("{c}.weighted_mean.weights")].start,
                    conv: Some(self.w[&format!("{c}.depthwise_conv.weight")].start),
                },
                [xy],
                t,
                d,
            );
            x = self.residual(x, h, &format!("{c}.out_proj"));
            x = self.zap_ff(x, &format!("{p}.feed_forward2"));
        }
        let energy = self.emit(Op::Energy, [x, orig], t, 4);
        let get = |key: &str| self.w[&format!("{p}.norm.{key}")].start;
        self.emit(
            Op::CausalNorm {
                scale: get("scale"),
                offset: get("offset"),
                ballast: get("ballast_frames"),
                rms: get("ballast_rms"),
            },
            [x, orig, energy],
            t,
            d,
        )
    }
}
