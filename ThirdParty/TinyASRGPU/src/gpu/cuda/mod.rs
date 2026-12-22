//! CUDA uses the file engine's graph, packed tensors, frame boundaries and vocabulary.
//! CUDA libraries are only opened after an explicit request for this backend.
#![allow(unsafe_code)]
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
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

// Bound the queue by the available device memory. Search owns one CTA
// per window, so a full queue keeps large GPUs busy without padding audio.
pub(crate) const WINDOWS: usize = 256;
const GROUP: usize = super::batch::LANES;
const WIDTH: usize = 512;

fn error(e: impl std::fmt::Debug) -> String {
    format!("CUDA: {e:?}")
}

// The module is identical for every language on device 0. Keep only the
// compiled host code between sessions, never a context, model or audio.
fn program(major: i32) -> Result<nvrtc::Ptx, String> {
    static PTX: Mutex<Option<nvrtc::Ptx>> = Mutex::new(None);
    let mut cache = PTX.lock().map_err(|_| "CUDA compiler unavailable")?;
    if let Some(ptx) = &*cache {
        return Ok(ptx.clone());
    }
    let code = concat!(
        include_str!("encoder.cu"),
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
    weights: CudaSlice<f32>,
    scratch: CudaSlice<f32>,
    params: CudaSlice<u32>,
    projections: CudaSlice<f32>,
}

impl Cuda {
    pub fn new(weights: &Weights, template: &Plan) -> Result<Self, String> {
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
        let ptx = program(major)?;
        let module = ctx.load_module(ptx).map_err(error)?;
        let mut functions = BTreeMap::new();
        for k in KERNELS.into_iter().chain(["prepare", "greedy", "refine"]) {
            functions.insert(k, module.load_function(&format!("asr_{k}")).map_err(error)?);
        }
        let floats: Vec<_> = weights
            .packed
            .iter()
            .map(|&w| half::f16::from_bits(w).to_f32())
            .collect();
        let weights = stream.clone_htod(&floats).map_err(error)?;
        let params = stream
            .alloc_zeros(Batch::slots(template, GROUP) * super::batch::BINDING_BYTES / 4)
            .map_err(error)?;
        let scratch = stream.alloc_zeros(1).map_err(error)?;
        let projections = stream.alloc_zeros(1).map_err(error)?;
        Ok(Self {
            lanes: 1,
            search: None,
            name,
            stream,
            blas,
            functions,
            weights,
            scratch,
            params,
            projections,
        })
    }

    // Row-major X*W has the same storage as column-major W^T*X^T.
    fn linear(&mut self, p: &[u32]) -> Result<(), String> {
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
            alpha: 1f32,
            beta: 0f32,
        };
        // SAFETY: the disjoint views above contain all rows of the two
        // matrices and the output. This handle only uses this engine's stream.
        unsafe { self.blas.gemm(cfg, &w, &src, &mut dst) }.map_err(error)
    }

    fn encode(&mut self, batch: &Batch, inputs: &[&[f32]], start: usize) -> Result<usize, String> {
        let mut end = 0;
        for input in inputs {
            let next = end + input.len();
            self.stream
                .memcpy_htod(*input, &mut self.scratch.slice_mut(end..next))
                .map_err(error)?;
            end = next;
        }
        let records: &[u32] = bytemuck::cast_slice(&batch.uniforms);
        self.stream
            .memcpy_htod(records, &mut self.params.slice_mut(..records.len()))
            .map_err(error)?;
        for (idx, kernel) in batch.program.iter().enumerate() {
            let entry = idx * batch.stride / 4;
            let p = &records[entry..entry + 16];
            let blocks = if kernel.name == "linear" {
                self.linear(p)?;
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
            let mut args = self.stream.launch_builder(&self.functions[kernel.name]);
            args.arg(&mut self.scratch)
                .arg(&self.weights)
                .arg(&self.params)
                .arg(&first);
            // SAFETY: Batch constructs the same bounded arena offsets as
            // the Vulkan backend. Each kernel checks its exact lane extent.
            unsafe { args.launch(cfg) }.map_err(error)?;
        }
        let at = batch.outputs[0].0;
        let size: usize = batch.outputs.iter().map(|item| item.1).sum();
        self.stream
            .memcpy_dtod(
                &self.scratch.slice(at..at + size),
                &mut self.projections.slice_mut(start..start + size),
            )
            .map_err(error)?;
        Ok(start + size)
    }

    fn project(&mut self, template: &Plan, features: &[&[f32]]) -> Result<Vec<[u32; 2]>, String> {
        self.stream.context().bind_to_thread().map_err(error)?;
        let mut indices: Vec<_> = (0..features.len()).collect();
        indices.sort_unstable_by_key(|&i| features[i].len());
        let mut offsets = vec![[0u32; 2]; features.len()];
        let mut groups = Vec::new();
        let mut size = 0;
        for lanes in indices.chunks(self.lanes) {
            let plans: Vec<_> = lanes
                .iter()
                .map(|&i| template.window(features[i].len() / fbank::BINS))
                .collect();
            let batch = Batch::new(&plans);
            size = size.max(batch.size);
            groups.push(batch);
        }
        if self.scratch.len() < size {
            self.scratch = self.stream.alloc_zeros(size).map_err(error)?;
        }
        let capacity = features.len() * WIDTH * MAX_FRAMES;
        if self.projections.len() < capacity {
            self.projections = self.stream.alloc_zeros(capacity).map_err(error)?;
        }
        let mut base = 0;
        for (batch, lanes) in groups.iter().zip(indices.chunks(self.lanes)) {
            let inputs: Vec<_> = lanes.iter().map(|&i| features[i]).collect();
            let mut offset = base;
            for (&i, &(_, len)) in lanes.iter().zip(&batch.outputs) {
                offsets[i] = [offset as u32, (len / WIDTH) as u32];
                offset += len;
            }
            base = self.encode(batch, &inputs, base)?;
        }
        Ok(offsets)
    }
}
