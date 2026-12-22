//! Fast-file frontend. One set of bounded input buffers per active engine.
use super::{CudaFunction, CudaSlice, CudaStream, FAST_LANES, LaunchConfig, PushKernelArg, error};
use crate::{
    audio,
    fbank::{self, Fbank},
};
use half::f16;
use std::sync::Arc;

// PCM offset/length, mel offset/length, projection offset/length, activity.
// Mirrored by asr_mel and asr_project32 in features.cu.
const RECORD: usize = 7;

pub(super) struct Front {
    // Copy the next group while the encoder consumes the current one.
    // Cudarc tracks the PCM read in the mel kernel and orders the next
    // overwrite after it. All model kernels remain on the compute stream.
    upload: Arc<CudaStream>,
    pcm: CudaSlice<f32>,
    pub(super) spans: CudaSlice<u32>,
    filter: CudaSlice<f32>,
}

impl Front {
    pub(super) fn new(stream: &Arc<CudaStream>) -> Result<Self, String> {
        let upload = stream.context().new_stream().map_err(error)?;
        Ok(Self {
            pcm: upload.alloc_zeros(1).map_err(error)?,
            upload,
            spans: stream.alloc_zeros(FAST_LANES * RECORD).map_err(error)?,
            filter: stream
                .clone_htod(&Fbank::new().cuda_filter())
                .map_err(error)?,
        })
    }

    pub(super) fn prepare(
        &mut self,
        stream: &Arc<CudaStream>,
        kernel: &CudaFunction,
        windows: &[&[f32]],
        outputs: &[(usize, usize)],
        scratch: &mut CudaSlice<f16>,
    ) -> Result<(), String> {
        if windows.len() != outputs.len()
            || windows.is_empty()
            || windows.len() > FAST_LANES
            || windows
                .iter()
                .any(|x| !(audio::MIN_SAMPLES..=audio::FILE_WINDOW).contains(&x.len()))
        {
            return Err("Invalid CUDA audio batch".into());
        }
        let len = windows.iter().map(|x| x.len()).sum();
        if self.pcm.len() < len {
            self.pcm = self.upload.alloc_zeros(len).map_err(error)?;
        }
        let (mut start, mut dst, mut longest) = (0, 0, 0);
        let mut table = Vec::with_capacity(RECORD * windows.len());
        let mut projected = 0;
        for (samples, &(base, width)) in windows.iter().zip(outputs) {
            let n = samples.len();
            let count = Fbank::compact_frames(n);
            if base != outputs[0].0 + projected {
                return Err("Noncontiguous fast projection".into());
            }
            table.extend([
                start as u32,
                n as u32,
                dst as u32,
                count as u32,
                projected as u32,
                width as u32,
                0,
            ]);
            projected += width;
            self.upload
                .memcpy_htod(*samples, &mut self.pcm.slice_mut(start..start + n))
                .map_err(error)?;
            start += n;
            dst += count * fbank::BINS;
            longest = longest.max(count);
        }
        if dst > scratch.len() {
            return Err("Fast features exceed the encoder input arena".into());
        }
        stream
            .memcpy_htod(&table, &mut self.spans.slice_mut(..table.len()))
            .map_err(error)?;
        let cfg = LaunchConfig {
            grid_dim: (longest as u32, windows.len() as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut job = stream.launch_builder(kernel);
        job.arg(&self.pcm)
            .arg(&mut self.spans)
            .arg(&self.filter)
            .arg(scratch);
        // SAFETY: At most FAST_LANES * FILE_WINDOW PCM samples and checked
        // projection extents fit u32. Each grid row has one checked PCM interval and a disjoint
        // output offset. The frame count matches the plan exactly.
        unsafe { job.launch(cfg) }.map_err(error)?;
        Ok(())
    }
}
