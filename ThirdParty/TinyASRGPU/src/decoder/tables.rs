//! Decoder parameters for the WebGPU token search. Keep input components
//! in groups of four in the same order as the SIMD dot products. Neighbouring
//! GPU lanes then read neighbouring output rows. Checkpoint matrices are
//! already rounded to binary16 by the loader. Only the gated projection
//! has been rescaled since then and must stay in f32.
use super::{Beam, D, Decoded, Decoder, MAX_FRAMES};
use half::f16;

// A single u32 per emitted token. The ID addresses the selected rows,
// not the full multilingual embedding table. Margins keep all seven bits.
pub(crate) const ID_BITS: u32 = 15;
const ID_MASK: u32 = (1 << ID_BITS) - 1;
const FRAME_MASK: u32 = (1 << (25 - ID_BITS)) - 1;
const _: () = assert!(MAX_FRAMES <= FRAME_MASK as usize + 1);
// Beam search can exhaust five zero-duration rounds and emit once again
// before it is forced to advance to the next frame.
pub(crate) const fn token_stride(frames: usize, refine: bool) -> usize {
    let per_frame = if refine { 6 } else { 5 };
    frames * per_frame + 1
}
// Exact layout of one BeamState in beam.wgsl. A shader test checks this
// stride against Naga. Only an explicit refinement allocates this arena.
pub(crate) const fn beam_bytes(beam: Beam) -> usize {
    let n = beam.width();
    let bucket = 4 + 4 * 6 * n * n * 32;
    let history = (MAX_FRAMES * 6 * n * n + 1) * 8;
    let predictors = (5 * 6 * n + 1) * 3 * D * 4;
    24 + 32 * n + 6 * bucket + history + predictors
}

#[derive(Default)]
pub(crate) struct Tables {
    pub data: Vec<u32>,
    pub offsets: [u32; 24],
}

impl Tables {
    pub(crate) fn vocab(&self) -> Result<usize, String> {
        let size = self.offsets[0] as usize;
        if !(1..=1 << ID_BITS).contains(&size) {
            return Err("GPU search vocabulary exceeds the token layout".into());
        }
        Ok(size)
    }

    fn vector(&mut self, values: &[f32]) -> u32 {
        let start = self.data.len();
        self.data.extend_from_slice(bytemuck::cast_slice(values));
        self.data.resize(self.data.len().next_multiple_of(4), 0);
        start as u32
    }

    fn matrix(&mut self, rows: &[f32], width: usize) -> u32 {
        self.blocks(rows, width, |v| {
            let [a, b, c, d] = v.map(|x| u32::from(f16::from_f32(x).to_bits()));
            [a | (b << 16), c | (d << 16)]
        })
    }

    fn blocks<const WORDS: usize>(
        &mut self,
        rows: &[f32],
        width: usize,
        pack: impl Fn([f32; 4]) -> [u32; WORDS],
    ) -> u32 {
        let start = self.data.len();
        let height = rows.len() / width;
        self.data.resize(start + rows.len() / 4 * WORDS, 0);
        for (r, row) in rows.chunks_exact(width).enumerate() {
            for (i, block) in row.as_chunks::<4>().0.iter().enumerate() {
                let offset = start + WORDS * (i * height + r);
                self.data[offset..offset + WORDS].copy_from_slice(&pack(*block));
            }
        }
        start as u32
    }
}

impl Decoder {
    pub(crate) fn tables(&self) -> Tables {
        let mut table = Tables::default();
        let mut offsets = [0u32; 24];
        // See Layout in decoder.wgsl. All offsets count 32-bit words.
        offsets[0] = self.ids.len() as u32;
        offsets[1] = table.matrix(&self.logits.rows, D);
        if let Some(d) = &self.durations {
            offsets[2] = table.matrix(&d.rows, D);
            offsets[7] = table.vector(&d.bias);
        }
        if let Some(rnn) = &self.lstm {
            offsets[3] = table.matrix(&rnn.recurrent, D);
            offsets[4] = table.blocks(&rnn.projection.rows, D, |v| v.map(f32::to_bits));
            offsets[8] = table.vector(&rnn.projection.bias);
            offsets[13] = table.matrix(&rnn.input.rows, D);
            offsets[14] = table.vector(&rnn.input.bias);
            offsets[15] = 1;
        }
        offsets[5] = table.matrix(&self.decoder.rows, D);
        offsets[6] = table.vector(&self.logits.bias);
        offsets[9] = table.vector(&self.decoder.bias);
        offsets[10] = table.vector(&self.conv);
        offsets[11] = table.vector(self.language.as_deref().unwrap_or(&[0.; D]));
        offsets[12] = table.data.len() as u32;
        let embeddings = self.embedding.as_chunks::<D>().0;
        for &id in &self.ids {
            table
                .data
                .extend_from_slice(bytemuck::cast_slice(&embeddings[id]));
        }
        if let Some(conv) = &self.conv2 {
            offsets[15] = 2;
            offsets[16] = table.vector(&conv.weights);
            offsets[17] = table.vector(&conv.bias);
            offsets[18] = table.matrix(&conv.input.rows, D);
            offsets[19] = table.vector(&conv.input.bias);
            offsets[20] = table.matrix(&conv.output.rows, D / 2);
            offsets[21] = table.vector(&conv.output.bias);
            offsets[22] = table.vector(&[conv.gate]);
        }
        debug_assert_eq!(self.durations.is_some(), offsets[15] != 0);
        // Both token searches use this immutable table, including the speech
        // flags needed only by the five-path decoder.
        offsets[23] = table.data.len() as u32;
        for &k in &self.ids {
            table.data.push(u32::from(
                k != 12 && self.pieces[k].chars().any(char::is_alphanumeric),
            ));
        }
        table.data.resize(table.data.len().next_multiple_of(4), 0);
        table.offsets = offsets;
        table
    }

    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn render(&self, records: &[u32], frames: usize) -> Result<Decoded, String> {
        self.render_raw(records, frames).map(|p| self.punctuate(p))
    }

    pub(crate) fn render_batch(
        &self,
        records: &[u32],
        ranges: &[[u32; 2]],
        stride: usize,
    ) -> Result<Vec<Decoded>, String> {
        if ranges.len().checked_mul(stride) != Some(records.len()) || stride == 0 {
            return Err("Invalid GPU token batch size".into());
        }
        let blocks = ranges.iter().zip(records.chunks_exact(stride));
        #[cfg(target_arch = "wasm32")]
        return blocks
            .map(|(span, tokens)| self.render(tokens, (span[1] & 0xffff) as usize))
            .collect();
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Decode token IDs first, then format independent windows with
            // the same read-only formatter, including every beam alternative.
            let mut rows: Vec<_> = blocks
                .map(|(span, tokens)| self.render_raw(tokens, (span[1] & 0xffff) as usize))
                .collect::<Result<_, _>>()?;
            self.punctuate_batch(&mut rows);
            Ok(rows)
        }
    }

    fn render_raw(&self, records: &[u32], frames: usize) -> Result<Decoded, String> {
        let header = *records.first().ok_or("Missing GPU search header")?;
        let count = header >> 16;
        if count as usize >= self.beam.width() {
            return Err("Invalid GPU alternative count".into());
        }
        let mut used = (header & 0xffff) as usize;
        let mut main = self.render_tokens(records, frames, used)?;
        for _ in 0..count {
            let rest = &records[used..];
            if rest.len() < 2 {
                return Err("Missing GPU alternative".into());
            }
            let gap = f32::from_bits(rest[0]);
            if !gap.is_finite() || gap < 0. {
                return Err("Invalid GPU search score".into());
            }
            let n = rest[1] as usize;
            main.add_rival(gap, self.render_tokens(&rest[1..], frames, n)?);
            used += n + 1;
        }
        Ok(main)
    }

    fn render_tokens(
        &self,
        records: &[u32],
        frames: usize,
        used: usize,
    ) -> Result<Decoded, String> {
        let mut out = Decoded::default();
        let mut previous = 0;
        // A zero sentinel means the GPU did not finish. An empty, completely
        // processed recording has a one and emits no tokens.
        if used == 0 || used > records.len() || used > token_stride(frames, self.beam.refines()) {
            return Err("Incomplete GPU token search".into());
        }
        // Only a complete greedy readback contains mirrored runner IDs.
        // Ignore the whole tail if the primary path grew into it.
        let greedy = !self.beam.refines()
            && records.len() == token_stride(MAX_FRAMES, false)
            && used <= records.len().div_ceil(2);
        for (i, &packed) in records[1..used].iter().enumerate() {
            let k = (packed & ID_MASK) as usize;
            let t = ((packed >> ID_BITS) & FRAME_MASK) as usize;
            if k == 0 || k >= self.ids.len() || t >= frames || t < previous {
                return Err("Invalid GPU token or time".into());
            }
            let id = self.ids[k];
            let margin = (packed >> 25) as u8;
            if greedy {
                let runner = records[records.len() - 1 - i] as usize;
                if runner >= self.ids.len() || runner == k {
                    return Err("Invalid GPU alternative token".into());
                }
                self.offer(&mut out, id, runner, margin);
            }
            out.append(id, &self.pieces[id], t, margin);
            previous = t;
        }
        Ok(out.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{Lstm, Matrix, tests::model};

    #[test]
    fn batch_render_keeps_original_window_order_and_rejects_bad_layout() {
        let d = model();
        let data = [2, (8 << 25) | 1, 2, (15 << 25) | 2];
        let ranges = [[0, 1], [512, (1 << 16) | 1]];
        let rows = d.render_batch(&data, &ranges, 2).unwrap();
        assert_eq!(rows.len(), 2);
        for (i, (span, row)) in ranges.iter().zip(&rows).enumerate() {
            let single = d
                .render(&data[i * 2..i * 2 + 2], (span[1] & 0xffff) as usize)
                .unwrap();
            assert_eq!(row.text, single.text);
            assert_eq!(row.frames, single.frames);
            assert_eq!(row.margins, single.margins);
            assert_eq!(row.substitutions, single.substitutions);
        }
        assert!(d.render_batch(&data, &ranges, 0).is_err());
        assert!(d.render_batch(&data, &ranges, 1).is_err());
        assert!(d.render_batch(&data[..3], &ranges, 2).is_err());
    }

    #[test]
    fn reject_a_vocabulary_that_can_overwrite_frame_bits() {
        let mut t = Tables::default();
        assert!(t.vocab().is_err());
        t.offsets[0] = 1 << ID_BITS;
        assert_eq!(t.vocab(), Ok(1 << ID_BITS));
        t.offsets[0] += 1;
        assert!(t.vocab().is_err());
    }

    #[test]
    fn tables_keep_selected_embedding_ids_and_dot_product_order() {
        let d = model();
        let t = d.tables();
        assert_eq!(t.offsets[0], 4);
        assert_eq!(t.offsets[15], 0);
        for r in 0..4 {
            for k in 0..D {
                let loc = t.offsets[1] as usize + ((k / 4) * 4 + r) * 2 + k % 4 / 2;
                let bits = (t.data[loc] >> (16 * (k % 2))) as u16;
                assert_eq!(f16::from_bits(bits).to_f32(), d.logits.rows[r * D + k]);
                let embed = t.offsets[12] as usize + r * D + k;
                assert_eq!(f32::from_bits(t.data[embed]), d.embedding[d.ids[r] * D + k]);
            }
        }
    }
    #[test]
    fn packed_pairs_are_lossless_and_gated_projection_keeps_full_precision() {
        let mut d = model();
        let values = [0x8000, 1, 0x7bff, 0xd123];
        d.logits.rows[..4].copy_from_slice(&values.map(|v| f16::from_bits(v).to_f32()));
        let row = || Matrix {
            rows: vec![0.; D],
            bias: vec![0.],
        };
        let mut projection = row();
        let scaled = f16::from_bits(0x3c01).to_f32().powi(2);
        assert_ne!(scaled, f16::from_f32(scaled).to_f32());
        projection.rows[3] = scaled;
        d.lstm = Some(Lstm {
            input: row(),
            recurrent: vec![0.; D],
            projection,
            gates: Vec::new(),
        });
        d.durations = Some(row());
        let t = d.tables();
        let logits = t.offsets[1] as usize;
        assert_eq!(&t.data[logits..logits + 2], &[0x0001_8000, 0xd123_7bff]);
        assert_eq!(t.data[t.offsets[4] as usize + 3], scaled.to_bits());
    }

    #[test]
    fn six_emissions_fit_in_a_single_refined_frame_only() {
        let mut d = model();
        let tokens = [7, 1, 1, 1, 1, 1, 1];
        assert!(d.render(&tokens, 1).is_err());
        d.configure("", 4).unwrap();
        assert_eq!(
            d.render(&tokens, 1).unwrap().text,
            "тест тест тест тест тест тест"
        );
        assert!(d.render(&[8, 1, 1, 1, 1, 1, 1, 1], 1).is_err());
    }

    #[test]
    fn mirrored_greedy_tokens_cannot_overwrite_the_main_path() {
        let mut d = model();
        d.pieces[8] = "▁текст".into();
        let stride = token_stride(MAX_FRAMES, false);
        let mut data = vec![0; stride];
        data[0] = 2;
        data[1] = 1 | (8 << 25);
        data[stride - 1] = 2;
        let out = d.render(&data, 1).unwrap();
        assert_eq!(out.text, "тест");
        assert_eq!(out.margins, [8; 4]);
        assert_eq!(&out.substitutions[..3], &[0, 4, 5]);
        assert_eq!(
            String::from_utf16(&out.substitutions[3..]).unwrap(),
            "текст"
        );
        data[stride - 1] = u32::MAX;
        assert!(d.render(&data, 1).is_err());
        let crowded = stride.div_ceil(2) + 1;
        data[0] = crowded as u32;
        data[1..crowded].fill(1);
        let dense = d.render(&data, MAX_FRAMES).unwrap();
        assert!(dense.substitutions.is_empty());
        assert_eq!(dense.text.split_whitespace().count(), crowded - 1);
    }

    #[test]
    fn refinement_reads_only_complete_ranked_paths_and_ignores_stale_tail() {
        let mut d = model();
        let records = [
            (1 << 16) | 2,
            1,
            0.625f32.to_bits(),
            2,
            (15 << 25) | (2 << ID_BITS) | 2,
            0xffff_ffff,
        ];
        assert!(d.render(&records, 3).is_err());
        d.configure("", 4).unwrap();
        let main = d.render(&records, 3).unwrap();
        assert_eq!(main.text, "тест");
        assert_eq!(main.rivals.len(), 1);
        let (gap, other) = &main.rivals[0];
        assert_eq!(*gap, 0.625);
        assert_eq!(other.text, "🌙");
        assert_eq!(other.frames, [2, 2]);
        assert_eq!(other.margins, [15, 15]);
        assert!(d.render(&records[..4], 3).is_err());
        for (at, v) in [
            (0, 4 << 16 | 2),
            (2, f32::NAN.to_bits()),
            (2, (-1f32).to_bits()),
            (3, 0),
            (3, 99),
            (4, 3 << ID_BITS | 1),
        ] {
            let mut broken = records;
            broken[at] = v;
            assert!(d.render(&broken, 3).is_err());
        }
        assert!(d.render(&[1, 1, 1, 1], 3).unwrap().rivals.is_empty());
    }

    #[test]
    fn fourth_rival_is_valid_only_in_the_five_path_layout() {
        let mut d = model();
        let mut records = vec![(4 << 16) | 2, 1];
        for n in 1..=4 {
            records.extend([(n as f32).to_bits(), n + 1]);
            records.extend(std::iter::repeat_n(2, n as usize));
        }
        d.configure("", 4).unwrap();
        assert!(d.render(&records, 2).is_err());
        d.configure("", 5).unwrap();
        let result = d.render(&records, 2).unwrap();
        assert_eq!(result.rivals.len(), 4);
        assert_eq!(result.rivals[3].1.text, "🌙🌙🌙🌙");
        assert!(d.render(&records[..records.len() - 1], 2).is_err());
        records[0] = (5 << 16) | 2;
        assert!(d.render(&records, 2).is_err());
    }

    #[test]
    fn last_frame_and_token_margin_share_one_readback_word() {
        let d = model();
        let last = (MAX_FRAMES - 1) as u32;
        let s = d
            .render(
                &[
                    3,
                    (12 << 25) | (1 << ID_BITS) | 1,
                    (127 << 25) | (last << ID_BITS) | 2,
                ],
                MAX_FRAMES,
            )
            .unwrap();
        assert_eq!(s.text, "тест🌙");
        assert_eq!(s.frames, [1, 1, 1, 1, last as u16, last as u16]);
        assert_eq!(s.margins, [12, 12, 12, 12, 127, 127]);
    }

    #[test]
    fn token_readback_enforces_bounds_and_preserves_utf16_frames() {
        let d = model();
        let s = d
            .render(&[4, 1, (3 << ID_BITS) | 3, (4 << ID_BITS) | 2], 5)
            .unwrap();
        assert_eq!(s.text, "тест🌙");
        assert_eq!(s.frames, [0, 0, 0, 0, 4, 4]);
        assert_eq!(d.render(&[1, 100], 1).unwrap().text, "");
        assert!(
            d.render(&[0; token_stride(MAX_FRAMES, false)], MAX_FRAMES)
                .is_err()
        );
        assert!(d.render(&[3, 1], 4).is_err());
        assert!(d.render(&[2, 0], 4).is_err());
        assert!(d.render(&[2, 4], 4).is_err());
        assert!(d.render(&[2, (4 << ID_BITS) | 2], 4).is_err());
        assert!(d.render(&[3, (2 << ID_BITS) | 1, 2], 4).is_err());
    }
}
