//! CUDA uses the file engine's graph, packed tensors, frame boundaries and vocabulary.
//! CUDA libraries are only opened after an explicit request for this backend.
#![allow(unsafe_code)]
mod front;
mod search;
use super::{Batch, KERNELS, Plan, Weights};
use crate::{
    decoder::{
        Beam, MAX_FRAMES,
        tables::{ID_BITS, beam_bytes, token_stride},
    },
    fbank,
};
use cudarc::{
    cublas::{self, CudaBlas, Gemm, GemmConfig, sys::cublasOperation_t::CUBLAS_OP_N},
    driver::{self, CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc::{self, CompileOptions},
};
use driver::{DeviceRepr, ValidAsZeroBits};
use front::Front;
use half::f16;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

// Bound the queue by the available device memory. Search owns one CTA
// per window, so a full queue keeps large GPUs busy without padding audio.
pub(crate) const WINDOWS: usize = crate::quality::CUDA_BATCH;
const GROUP: usize = super::batch::LANES;
const WIDTH: usize = 512;
const FAST_LANES: usize = 64;

fn error(e: impl std::fmt::Debug) -> String {
    format!("CUDA: {e:?}")
}

// The module is identical for every language on device 0. Keep only the
// compiled host code between sessions, never a context, model or audio.
fn program(major: i32, compact: bool) -> Result<nvrtc::Ptx, String> {
    static PTX: Mutex<[Option<nvrtc::Ptx>; 2]> = Mutex::new([None, None]);
    let mut slots = PTX.lock().map_err(|_| "CUDA compiler unavailable")?;
    let cache = &mut slots[usize::from(compact)];
    if let Some(ptx) = &*cache {
        return Ok(ptx.clone());
    }
    let code = concat!(
        include_str!("encoder.cu"),
        "\n",
        include_str!("features.cu"),
        "\n",
        include_str!("search.cu"),
        "\n",
        include_str!("beam.cu")
    );
    let options = CompileOptions {
        arch: Some(if major >= 8 {
            "compute_80"
        } else {
            "compute_75"
        }),
        options: vec![
            format!("-DASR_FAST={}", usize::from(compact)),
            format!("-DASR_HINTS={}", search::CONTEXT),
            format!("-DASR_MAX_TIME={}", crate::weights::MAX_TIME),
            format!("-DASR_FRAMES={MAX_FRAMES}"),
            format!("-DASR_ID_BITS={ID_BITS}"),
            format!("-DASR_PATHS={}", Beam::Five.width()),
            format!("-DASR_GAP={:.1}f", Beam::GAP),
            format!("-DASR_SCALE={:.1}f", Beam::RANK_SCALE),
            format!("-DASR_BEAM_BYTES={}", beam_bytes(Beam::Five)),
            format!("-DASR_GREEDY={}", token_stride(MAX_FRAMES, false)),
            format!("-DASR_BEAM={}", token_stride(MAX_FRAMES, true)),
        ],
        name: Some("tinyasr.cu".into()),
        ..Default::default()
    };
    let ptx = nvrtc::compile_ptx_with_opts(code, options).map_err(error)?;
    *cache = Some(ptx.clone());
    Ok(ptx)
}

pub(crate) struct Cuda {
    pub name: String,
    lanes: usize,
    search: Option<search::Search>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    functions: BTreeMap<&'static str, CudaFunction>,
    encoder: Encoder,
    clock: Option<Clock>,
    params: CudaSlice<u32>,
    projections: CudaSlice<f32>,
}

struct Matrices<T> {
    weights: CudaSlice<T>,
    scratch: CudaSlice<T>,
    one: T,
}
enum Encoder {
    Standard(Matrices<f32>),
    Compact(Matrices<f16>, Front),
}

type Event = driver::CudaEvent;
#[derive(Default)]
struct Clock {
    // CUDA events stay on the model stream. The regular token readback
    // completes the interval, without a synchronization per kernel.
    pending: Vec<(Event, Event)>,
    totals: crate::quality::DeviceTime,
}

fn tick(stream: &Arc<CudaStream>) -> Result<Event, String> {
    stream
        .record_event(Some(driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(error)
}

impl Cuda {
    pub(crate) fn measure(&mut self, enabled: bool) {
        self.clock = enabled.then(Clock::default);
    }
    pub(crate) fn time(&self) -> Option<crate::quality::DeviceTime> {
        self.clock.as_ref().map(|clock| clock.totals)
    }

    pub fn new(weights: &Weights, template: &Plan, compact: bool) -> Result<Self, String> {
        // SAFETY: probe the same three runtime libraries cudarc uses, before
        // calling any dynamically linked functions (missing libraries panic).
        unsafe {
            if !driver::sys::is_culib_present() {
                return Err("CUDA driver unavailable".into());
            }
            if !nvrtc::sys::is_culib_present() {
                return Err("CUDA requires NVRTC 12".into());
            }
            if !cublas::sys::is_culib_present() {
                return Err("CUDA requires cuBLAS 12".into());
            }
        }
        let ctx = CudaContext::new(0).map_err(error)?;
        let name = format!("CUDA · {}", ctx.name().map_err(error)?);
        let (major, minor) = ctx.compute_capability().map_err(error)?;
        if (major, minor) < (7, 5) {
            return Err("CUDA requires compute capability 7.5 or later".into());
        }
        let stream = ctx.new_stream().map_err(error)?;
        let blas = CudaBlas::new(stream.clone()).map_err(error)?;
        let ptx = program(major, compact)?;
        let module = ctx.load_module(ptx).map_err(error)?;
        let mut functions = BTreeMap::new();
        for k in KERNELS.into_iter().chain(["prepare", "greedy", "refine"]) {
            functions.insert(k, module.load_function(&format!("asr_{k}")).map_err(error)?);
        }
        let (encoder, bindings) = if compact {
            for k in ["mel", "project32"] {
                functions.insert(k, module.load_function(&format!("asr_{k}")).map_err(error)?);
            }
            let packed = weights
                .packed
                .iter()
                .map(|&w| f16::from_bits(w))
                .collect::<Vec<_>>();
            let half = Matrices::new(&stream, &packed, f16::ONE)?;
            (
                Encoder::Compact(half, Front::new(&stream)?),
                (template.steps.len() - 1) * FAST_LANES * super::batch::PARAM_BYTES,
            )
        } else {
            let floats: Vec<_> = weights
                .packed
                .iter()
                .map(|&w| f16::from_bits(w).to_f32())
                .collect();
            (
                Encoder::Standard(Matrices::new(&stream, &floats, 1f32)?),
                Batch::slots(template, GROUP) * super::batch::BINDING_BYTES,
            )
        };
        let params = stream.alloc_zeros(bindings / 4).map_err(error)?;
        let projections = stream.alloc_zeros(1).map_err(error)?;
        Ok(Self {
            lanes: 1,
            search: None,
            name,
            stream,
            blas,
            functions,
            encoder,
            clock: None,
            params,
            projections,
        })
    }
}

impl<T: DeviceRepr + ValidAsZeroBits + Copy + Default> Matrices<T>
where
    CudaBlas: Gemm<T>,
{
    fn new(stream: &Arc<CudaStream>, weights: &[T], one: T) -> Result<Self, String> {
        Ok(Self {
            weights: stream.clone_htod(weights).map_err(error)?,
            scratch: stream.alloc_zeros(1).map_err(error)?,
            one,
        })
    }

    fn reserve(&mut self, stream: &Arc<CudaStream>, n: usize) -> Result<(), String> {
        if self.scratch.len() < n {
            self.scratch = stream.alloc_zeros(n).map_err(error)?;
        }
        Ok(())
    }

    // Row-major X*W has the same storage as column-major W^T*X^T.
    fn linear(&mut self, blas: &CudaBlas, p: &[u32]) -> Result<(), String> {
        let (x, y, weight) = (p[0] as usize, p[3] as usize, p[8] as usize);
        let (rows, cols, k) = (p[4] as usize, p[5] as usize, p[6] as usize);
        let (nx, ny) = (rows * k, rows * cols);
        let w = self.weights.slice(weight..weight + k * cols);
        let (mut l, mut r) = self.scratch.split_at_mut(x.max(y));
        let (src, mut dst) = if x + nx <= y {
            (l.slice_mut(x..x + nx), r.slice_mut(..ny))
        } else if y + ny <= x {
            (r.slice_mut(..nx), l.slice_mut(y..y + ny))
        } else {
            return Err("Overlapping CUDA matrix slots".into());
        };
        let cfg = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            m: cols as i32,
            n: rows as i32,
            k: k as i32,
            lda: cols as i32,
            ldb: k as i32,
            ldc: cols as i32,
            alpha: self.one,
            beta: T::default(),
        };
        // SAFETY: the disjoint views above contain all rows of the two
        // matrices and the output. This handle only uses this engine's stream.
        unsafe { blas.gemm(cfg, &w, &src, &mut dst) }.map_err(error)
    }

    fn run(
        &mut self,
        batch: &Batch,
        stream: &Arc<CudaStream>,
        blas: &CudaBlas,
        functions: &BTreeMap<&'static str, CudaFunction>,
        params: &CudaSlice<u32>,
    ) -> Result<(), String> {
        let records: &[u32] = bytemuck::cast_slice(&batch.uniforms);
        for (idx, kernel) in batch.program.iter().enumerate() {
            let entry = idx * batch.stride / 4;
            let p = &records[entry..entry + 16];
            let blocks = if kernel.name == "linear" {
                self.linear(blas, p)?;
                (p[4] * p[5]).div_ceil(256)
            } else {
                kernel.groups[0]
            };
            let first = (entry / 16) as u32;
            let cfg = LaunchConfig {
                grid_dim: (blocks, 1, kernel.groups[2]),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = stream.launch_builder(&functions[kernel.name]);
            args.arg(&mut self.scratch)
                .arg(&self.weights)
                .arg(params)
                .arg(&first);
            // SAFETY: Batch constructs the same bounded arena offsets as
            // the Vulkan backend. Each kernel checks its exact lane extent.
            unsafe { args.launch(cfg) }.map_err(error)?;
        }
        Ok(())
    }
}

impl Cuda {
    fn encode(&mut self, batch: &Batch, inputs: &[&[f32]], start: usize) -> Result<usize, String> {
        let stream = &self.stream;
        match &mut self.encoder {
            Encoder::Standard(m) => {
                let mut end = 0;
                for input in inputs {
                    let next = end + input.len();
                    stream
                        .memcpy_htod(*input, &mut m.scratch.slice_mut(end..next))
                        .map_err(error)?;
                    end = next;
                }
            }
            Encoder::Compact(m, front) => front.prepare(
                stream,
                &self.functions["mel"],
                inputs,
                &batch.outputs,
                &mut m.scratch,
            )?,
        }
        let records: &[u32] = bytemuck::cast_slice(&batch.uniforms);
        stream
            .memcpy_htod(records, &mut self.params.slice_mut(..records.len()))
            .map_err(error)?;
        let at = batch.outputs[0].0;
        let size: usize = batch.outputs.iter().map(|item| item.1).sum();
        let mut projection = self.projections.slice_mut(start..start + size);
        let begin = self.clock.as_ref().map(|_| tick(stream)).transpose()?;
        match &mut self.encoder {
            Encoder::Standard(m) => {
                m.run(batch, stream, &self.blas, &self.functions, &self.params)?;
                stream
                    .memcpy_dtod(&m.scratch.slice(at..at + size), &mut projection)
                    .map_err(error)?;
            }
            Encoder::Compact(m, front) => {
                m.run(batch, stream, &self.blas, &self.functions, &self.params)?;
                let longest = batch
                    .outputs
                    .iter()
                    .map(|&(_, n)| n)
                    .max()
                    .ok_or("Missing fast projection")?;
                let src = m.scratch.slice(at..at + size);
                let mut job = stream.launch_builder(&self.functions["project32"]);
                job.arg(&src).arg(&mut projection).arg(&front.spans);
                let cfg = LaunchConfig {
                    grid_dim: (longest.div_ceil(256) as u32, inputs.len() as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: Front::prepare checked the contiguous projection
                // spans. Each row writes only the elements in its own span.
                unsafe { job.launch(cfg) }.map_err(error)?;
            }
        }
        if let (Some(clock), Some(begin)) = (&mut self.clock, begin) {
            clock.pending.push((begin, tick(stream)?));
        }
        Ok(start + size)
    }

    fn project(
        &mut self,
        template: &Plan,
        features: &[&[f32]],
        split: usize,
    ) -> Result<Vec<[u32; 2]>, String> {
        self.stream.context().bind_to_thread().map_err(error)?;
        let compact = matches!(self.encoder, Encoder::Compact(..));
        let mut indices: Vec<_> = (0..features.len()).collect();
        // Keep the encoder groups intact when two searches share one queue.
        // A different matrix shape can change a near-tied prediction.
        let (prefix, suffix) = indices.split_at_mut(split);
        for side in [&mut *prefix, &mut *suffix] {
            side.sort_unstable_by_key(|&i| features[i].len());
        }
        let mut offsets = vec![[0u32; 2]; features.len()];
        let mut groups = Vec::new();
        let mut size = 0;
        for lanes in prefix.chunks(self.lanes).chain(suffix.chunks(self.lanes)) {
            let plans: Vec<_> = lanes
                .iter()
                .map(|&i| {
                    template.window(if compact {
                        fbank::Fbank::compact_frames(features[i].len())
                    } else {
                        features[i].len() / fbank::BINS
                    })
                })
                .collect();
            let batch = if compact {
                Batch::packed_front(&plans)
            } else {
                Batch::new(&plans)
            };
            // All kernel addresses are 32-bit element offsets.
            if batch.size > u32::MAX as usize {
                return Err("CUDA batch exceeds the addressable arena".into());
            }
            size = size.max(batch.size);
            groups.push((batch, lanes));
        }
        match &mut self.encoder {
            Encoder::Standard(m) => m.reserve(&self.stream, size)?,
            Encoder::Compact(m, _) => m.reserve(&self.stream, size)?,
        }
        const { assert!(WINDOWS * WIDTH * MAX_FRAMES < u32::MAX as usize) };
        let capacity = features.len() * WIDTH * MAX_FRAMES;
        if self.projections.len() < capacity {
            self.projections = self.stream.alloc_zeros(capacity).map_err(error)?;
        }
        let mut base = 0;
        for (batch, lanes) in groups {
            let inputs: Vec<_> = lanes.iter().map(|&i| features[i]).collect();
            let mut offset = base;
            for (&i, &(_, len)) in lanes.iter().zip(&batch.outputs) {
                offsets[i] = [offset as u32, (len / WIDTH) as u32];
                offset += len;
            }
            base = self.encode(&batch, &inputs, base)?;
        }
        Ok(offsets)
    }
}
