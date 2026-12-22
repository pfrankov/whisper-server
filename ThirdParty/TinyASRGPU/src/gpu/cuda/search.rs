use super::{Cuda, WIDTH, WINDOWS, error};
use crate::decoder::{
    Beam, Decoded, Decoder, MAX_FRAMES,
    context::MAX_TABLE,
    tables::{beam_bytes, token_stride},
};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

const GREEDY: usize = token_stride(MAX_FRAMES, false);
const BEAM: usize = token_stride(MAX_FRAMES, true);
pub(super) const CONTEXT: usize = 2 * WINDOWS;
const STATE: usize = 12 + 3 * WIDTH;

pub(super) struct Search {
    model: CudaSlice<u32>,
    layout: CudaSlice<u32>,
    gates: CudaSlice<f32>,
    spans: CudaSlice<u32>,
    tokens: CudaSlice<u32>,
    states: CudaSlice<u32>,
    duration: bool,
    windows: usize,
}

impl Cuda {
    pub fn prepare(&mut self, decoder: &Decoder, template: &super::Plan) -> Result<usize, String> {
        if let Some(search) = &self.search {
            return Ok(search.windows);
        }
        let tables = decoder.tables();
        let stream = &self.stream;
        let vocab = tables.vocab()?;
        let kind = tables.offsets[15];
        let model = stream.clone_htod(&tables.data).map_err(error)?;
        let layout = stream.clone_htod(&tables.offsets).map_err(error)?;
        let mut gates = stream
            .alloc_zeros(if kind == 1 { vocab * 2048 } else { 1 })
            .map_err(error)?;
        if kind == 1 {
            let mut args = stream.launch_builder(&self.functions["prepare"]);
            args.arg(&model).arg(&layout).arg(&mut gates);
            // SAFETY: one block per 256 columns and token, 2048 columns total.
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (8, vocab as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(error)?;
        }
        let spans = stream.alloc_zeros(CONTEXT + MAX_TABLE).map_err(error)?;
        let tokens = stream.alloc_zeros(WINDOWS * BEAM).map_err(error)?;
        // Measure after the checkpoint, decoder and gates have been placed.
        // Leave space for overlapping old and new allocations during growth.
        let (free, _) = stream.context().mem_get_info().map_err(error)?;
        let budget = free / 4;
        let bytes = beam_bytes(Beam::Five) + MAX_FRAMES * WIDTH * size_of::<f32>();
        let windows = (budget / bytes).min(WINDOWS);
        let compact = matches!(self.encoder, super::Encoder::Compact(..));
        let compact_plan = || {
            template.window(crate::fbank::Fbank::compact_frames(
                crate::audio::FILE_WINDOW,
            ))
        };
        let bytes_per_window = if compact {
            super::Batch::packed_front(&[compact_plan()]).size * size_of::<half::f16>()
                + crate::audio::FILE_WINDOW * size_of::<f32>()
        } else {
            super::Batch::new(std::slice::from_ref(template)).size * size_of::<f32>()
        };
        self.lanes = if compact {
            let address_limit =
                u32::MAX as usize / super::Batch::packed_front(&[compact_plan()]).size;
            (budget / bytes_per_window)
                .min(address_limit)
                .min(super::FAST_LANES)
        } else {
            super::Batch::capacity(template, budget as u64)
        };
        if windows == 0 || self.lanes == 0 || bytes_per_window > budget {
            return Err("Not enough free CUDA memory for a speech window".into());
        }
        self.search = Some(Search {
            model,
            layout,
            gates,
            spans,
            tokens,
            windows,
            states: stream.alloc_zeros(1).map_err(error)?,
            duration: kind != 0,
        });
        Ok(windows)
    }

    pub(crate) fn project_batch(
        &mut self,
        template: &super::Plan,
        features: &[&[f32]],
    ) -> Result<Vec<[u32; 2]>, String> {
        self.project_groups(template, features, 0)
    }

    pub(crate) fn project_groups(
        &mut self,
        template: &super::Plan,
        features: &[&[f32]],
        split: usize,
    ) -> Result<Vec<[u32; 2]>, String> {
        if features.is_empty()
            || split > features.len()
            || self
                .search
                .as_ref()
                .is_none_or(|state| features.len() > state.windows)
        {
            return Err("Invalid CUDA window count".into());
        }
        self.project(template, features, split)
    }

    pub(crate) fn search_batch(
        &mut self,
        decoder: &Decoder,
        spans: &[[u32; 2]],
    ) -> Result<Vec<Decoded>, String> {
        let mut ranges = spans.to_vec();
        let s = self.search.as_mut().ok_or("CUDA search not initialized")?;
        let stream = &self.stream;
        let n = ranges.len();
        let hints = &decoder.hints.data;
        let longest = ranges
            .iter()
            .map(|x| x[1] as usize)
            .max()
            .ok_or("Missing CUDA frames")?;
        if longest > MAX_FRAMES
            || n > s.windows
            || hints.len() > MAX_TABLE
            || ranges.iter().any(|&[base, frames]| {
                frames == 0 || base as usize + frames as usize * WIDTH > self.projections.len()
            })
        {
            return Err("Invalid CUDA search size".into());
        }
        if !hints.is_empty() {
            stream
                .memcpy_htod(
                    hints,
                    &mut s.spans.slice_mut(CONTEXT..CONTEXT + hints.len()),
                )
                .map_err(error)?;
            for span in &mut ranges {
                span[1] |= 1 << 16;
            }
        }
        let offsets: &[u32] = bytemuck::cast_slice(&ranges);
        stream
            .memcpy_htod(offsets, &mut s.spans.slice_mut(..offsets.len()))
            .map_err(error)?;
        let (name, stride, state_words, steps) = match decoder.beam {
            Beam::Greedy => ("greedy", GREEDY, STATE, if s.duration { 5 } else { 3 }),
            Beam::Five => (
                "refine",
                BEAM,
                beam_bytes(Beam::Five) / 4,
                Beam::Five.width() * if s.duration { 6 } else { 1 },
            ),
            Beam::Four => return Err("Expected greedy or five paths for CUDA".into()),
        };
        let total = n * stride;
        let capacity = n * state_words;
        if s.states.len() < capacity {
            s.states = stream.alloc_zeros(capacity).map_err(error)?;
        }
        let begin = self
            .clock
            .as_ref()
            .map(|_| super::tick(stream))
            .transpose()?;
        let mut state = s.states.slice_mut(..capacity);
        let mut tokens = s.tokens.slice_mut(..total);
        stream.memset_zeros(&mut state).map_err(error)?;
        stream.memset_zeros(&mut tokens).map_err(error)?;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        for _ in 0..(steps * longest + usize::from(decoder.beam.refines())).div_ceil(96) {
            let mut args = stream.launch_builder(&self.functions[name]);
            args.arg(&s.model)
                .arg(&s.layout)
                .arg(&s.gates)
                .arg(&self.projections)
                .arg(&s.spans)
                .arg(&mut tokens)
                .arg(&mut state);
            // SAFETY: one private state and output span per checked window.
            // The compiled layout is verified against the decoder's strides.
            unsafe { args.launch(cfg) }.map_err(error)?;
        }
        let end = self
            .clock
            .as_ref()
            .map(|_| super::tick(stream))
            .transpose()?;
        let output = stream.clone_dtoh(&s.tokens.slice(..total)).map_err(error)?;
        stream.synchronize().map_err(error)?;
        if let (Some(clock), Some(begin), Some(end)) = (&mut self.clock, begin, end) {
            for (a, b) in clock.pending.drain(..) {
                clock.totals.encoder += f64::from(a.elapsed_ms(&b).map_err(error)?) * 0.001;
            }
            let seconds = f64::from(begin.elapsed_ms(&end).map_err(error)?) * 0.001;
            if decoder.beam.refines() {
                clock.totals.review += seconds;
            } else {
                clock.totals.greedy += seconds;
            }
        }
        output
            .chunks_exact(stride)
            .zip(ranges)
            .map(|(records, range)| decoder.render(records, (range[1] & 0xffff) as usize))
            .collect()
    }
}
