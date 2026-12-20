use super::{Cuda, WIDTH, WINDOWS, error};
use crate::decoder::{
    Decoded, Decoder,
    context::MAX_TABLE,
    tables::{BEAM_BYTES, MAX_FRAMES, token_stride},
};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

const GREEDY: usize = token_stride(MAX_FRAMES, false);
const BEAM: usize = token_stride(MAX_FRAMES, true);
pub(super) const CONTEXT: usize = 2 * WINDOWS;
const STATE: usize = 12 + 3 * WIDTH;
const _: () = assert!(GREEDY == 2001 && BEAM == 2401 && BEAM_BYTES == 1124536);

pub(super) struct Search {
    model: CudaSlice<u32>,
    layout: CudaSlice<u32>,
    gates: CudaSlice<f32>,
    spans: CudaSlice<u32>,
    tokens: CudaSlice<u32>,
    states: CudaSlice<u32>,
    duration: bool,
}

impl Cuda {
    pub fn prepare(&mut self, decoder: &mut Decoder) -> Result<(), String> {
        if self.search.is_some() {
            return Ok(());
        }
        let refined = decoder.refine;
        decoder.refine = true;
        let tables = decoder.tables();
        decoder.refine = refined;
        let stream = &self.stream;
        let vocab = tables.offsets[0] as usize;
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
        self.search = Some(Search {
            model,
            layout,
            gates,
            spans: stream.alloc_zeros(CONTEXT + MAX_TABLE).map_err(error)?,
            tokens: stream
                .alloc_zeros(WINDOWS * (GREEDY + BEAM))
                .map_err(error)?,
            states: stream.alloc_zeros(1).map_err(error)?,
            duration: kind != 0,
        });
        Ok(())
    }

    pub fn recognize(
        &mut self,
        template: &super::Plan,
        decoder: &mut Decoder,
        features: &[&[f32]],
    ) -> Result<Vec<(Decoded, Option<Decoded>)>, String> {
        if features.is_empty() || features.len() > WINDOWS {
            return Err("Invalid CUDA window count".into());
        }
        let mut ranges = self.project(template, features)?;
        let s = self.search.as_mut().ok_or("CUDA search not initialized")?;
        let stream = &self.stream;
        let n = ranges.len();
        let hints = &decoder.hints.data;
        let longest = ranges
            .iter()
            .map(|x| x[1] as usize)
            .max()
            .ok_or("Missing CUDA frames")?;
        if longest > MAX_FRAMES || n > WINDOWS || hints.len() > MAX_TABLE {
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
        let refined = decoder.refine;
        let total = n * (GREEDY + if refined { BEAM } else { 0 });
        let capacity = n * if refined { BEAM_BYTES / 4 } else { STATE };
        if s.states.len() < capacity {
            s.states = stream.alloc_zeros(capacity).map_err(error)?;
        }
        stream
            .memset_zeros(&mut s.tokens.slice_mut(..total))
            .map_err(error)?;
        for beam in [false, true] {
            if beam && !refined {
                break;
            }
            let (name, states, output, steps) = if beam {
                (
                    "refine",
                    n * BEAM_BYTES / 4,
                    n * GREEDY..total,
                    if s.duration { 24 } else { 4 },
                )
            } else {
                (
                    "greedy",
                    n * STATE,
                    0..n * GREEDY,
                    if s.duration { 5 } else { 3 },
                )
            };
            let mut state = s.states.slice_mut(..states);
            stream.memset_zeros(&mut state).map_err(error)?;
            let mut tokens = s.tokens.slice_mut(output);
            let cfg = LaunchConfig {
                grid_dim: (n as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            for _ in 0..(steps * longest + usize::from(beam)).div_ceil(96) {
                let mut args = stream.launch_builder(&self.functions[name]);
                args.arg(&s.model)
                    .arg(&s.layout)
                    .arg(&s.gates)
                    .arg(&self.projections)
                    .arg(&s.spans)
                    .arg(&mut tokens)
                    .arg(&mut state);
                // SAFETY: one private state and output span per window.
                // Each invocation advances at most 96 search steps.
                unsafe { args.launch(cfg) }.map_err(error)?;
            }
        }
        let output = stream.clone_dtoh(&s.tokens.slice(..total)).map_err(error)?;
        stream.synchronize().map_err(error)?;
        let (drafts, beams) = output.split_at(n * GREEDY);
        let mut result = Vec::with_capacity(n);
        for (i, range) in ranges.iter().enumerate() {
            let frames = (range[1] & 0xffff) as usize;
            decoder.refine = false;
            let draft = decoder.render(&drafts[i * GREEDY..(i + 1) * GREEDY], frames);
            decoder.refine = refined;
            let second = if refined {
                Some(decoder.render(&beams[i * BEAM..(i + 1) * BEAM], frames)?)
            } else {
                None
            };
            result.push((draft?, second));
        }
        Ok(result)
    }
}
