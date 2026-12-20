//! Keep the encoder projection in device memory. One readback contains
//! compact token IDs and frame numbers for the entire group of windows.
use super::{Batch, Gpu, Plan, Usage, check, error_scopes, make_buffer, w};
use crate::{
    decoder::{
        Decoded, Decoder,
        context::MAX_TABLE,
        tables::{BEAM_BYTES, MAX_FRAMES, token_stride},
    },
    fbank,
};

const WIDTH: usize = 512;
const SEARCH_STEPS: usize = 96;
// Four cursor fields, six token IDs, alignment, hidden/cell/prediction rows.
const STATE_BYTES: usize = (12 + 3 * WIDTH) * 4;
const MAX_WINDOWS: usize = 96;
const BEAM_WINDOWS: usize = 48;
// A shared mapping buffer also serves a single 16 s encoder result.
const _: () = assert!(MAX_WINDOWS * token_stride(MAX_FRAMES, false) <= (MAX_FRAMES - 2) * WIDTH);
const _: () = assert!(BEAM_WINDOWS * token_stride(MAX_FRAMES, true) <= (MAX_FRAMES - 2) * WIDTH);

pub(super) struct Search {
    pipeline: w::ComputePipeline,
    binding: w::BindGroup,
    projections: w::Buffer,
    spans: w::Buffer,
    output: w::Buffer,
    sequences: w::Buffer,
    width: usize,
    stride: usize,
    steps_per_frame: usize,
    refine: bool,
}

fn storage(device: &w::Device, name: &str, size: usize, usage: Usage) -> w::Buffer {
    make_buffer(device, name, size as u64, Usage::STORAGE | usage)
}

impl Search {
    fn new(gpu: &Gpu, decoder: &Decoder, width: usize) -> Result<Self, String> {
        let device = &gpu.device;
        let queue = &gpu.queue;
        let tables = decoder.tables();
        let vocab = tables.offsets[0] as usize;
        let kind = tables.offsets[15];
        let params = make_buffer(
            device,
            "Token model layout",
            96,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        queue.write_buffer(&params, 0, bytemuck::cast_slice(&tables.offsets));
        let bytes: &[u8] = bytemuck::cast_slice(&tables.data);
        let gates = if kind == 1 { vocab * 2048 * 4 } else { 4 };
        if bytes.len().max(gates) > device.limits().max_storage_buffer_binding_size as usize {
            return Err("GPU binding too small for token search".into());
        }
        let weights = storage(device, "Token model", bytes.len(), Usage::COPY_DST);
        for (i, src) in bytes.chunks(4 << 20).enumerate() {
            queue.write_buffer(&weights, (i * (4 << 20)) as u64, src);
        }
        // Both passes read the same acoustic projection. Only the token
        // search and its history are specific to a beam width.
        let projections = if let Some(first) = &gpu.search {
            first.projections.clone()
        } else {
            storage(device, "Encoded windows", width * MAX_FRAMES * WIDTH * 4, Usage::COPY_DST)
        };
        // The first 96 pairs are frame offsets and lengths. A sparse
        // dictionary can follow, without using another storage binding.
        let spans = storage(
            device,
            "Frame ranges and hints",
            MAX_WINDOWS * 8 + MAX_TABLE * 4,
            Usage::COPY_DST,
        );
        let stride = token_stride(MAX_FRAMES, decoder.refine);
        let output = storage(
            device,
            "Token and frame",
            width * stride * 4,
            Usage::COPY_SRC,
        );
        let initial = storage(device, "Token gates", gates, Usage::empty());
        let sequences = storage(
            device,
            "Decoder state",
            width
                * if decoder.refine {
                    BEAM_BYTES
                } else {
                    STATE_BYTES
                },
            Usage::COPY_DST,
        );
        let shader = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("TinyASR token search"),
            source: w::ShaderSource::Wgsl(if decoder.refine {
                concat!(
                    include_str!("../decoder.wgsl"),
                    "\n",
                    include_str!("../beam.wgsl")
                )
                .into()
            } else {
                include_str!("../decoder.wgsl").into()
            }),
        });
        let pipeline_for = |name| {
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        // Slots 6 (one-best) and 7 (beam) have different WGSL layouts.
        // Only the one used by the selected entry point is bound.
        let buffers = [
            &weights,
            &projections,
            &spans,
            &output,
            &initial,
            &params,
            &sequences,
            &sequences,
        ];
        let group = |pipeline: &w::ComputePipeline, slots: &[u32]| {
            let entries: Vec<_> = slots
                .iter()
                .map(|&binding| w::BindGroupEntry {
                    binding,
                    resource: buffers[binding as usize].as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let pipeline = pipeline_for(if decoder.refine { "refine" } else { "search" });
        let binding = group(
            &pipeline,
            &[0, 1, 2, 3, 4, 5, if decoder.refine { 7 } else { 6 }],
        );
        if kind == 1 {
            let prepare = pipeline_for("prepare");
            let bind = group(&prepare, &[0, 4, 5]);
            let mut commands = device.create_command_encoder(&Default::default());
            {
                let mut pass = commands.begin_compute_pass(&Default::default());
                pass.set_pipeline(&prepare);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(8, vocab as u32, 1);
            }
            queue.submit([commands.finish()]);
        } else {
            queue.submit([]);
        }
        Ok(Self {
            pipeline,
            binding,
            projections,
            spans,
            output,
            sequences,
            width,
            stride,
            refine: decoder.refine,
            steps_per_frame: if decoder.refine {
                if kind == 0 { 4 } else { 24 }
            } else if kind == 0 {
                3
            } else {
                5
            },
        })
    }

    fn run(&self, gpu: &Gpu, spans: &mut [[u32; 2]], hints: &[u32]) -> u64 {
        let n = spans.len();
        let longest = spans.iter().map(|s| s[1]).max().unwrap() as usize;
        let blocks =
            (longest * self.steps_per_frame + usize::from(self.refine)).div_ceil(SEARCH_STEPS);
        let bytes = (n * self.stride * 4) as u64;
        if !hints.is_empty() {
            gpu.queue.write_buffer(
                &self.spans,
                (MAX_WINDOWS * 8) as u64,
                bytemuck::cast_slice(hints),
            );
            for span in spans.iter_mut() {
                span[1] |= 1 << 16;
            }
        }
        gpu.queue
            .write_buffer(&self.spans, 0, bytemuck::cast_slice(spans));
        let mut commands = gpu.device.create_command_encoder(&Default::default());
        commands.clear_buffer(
            &self.sequences,
            0,
            Some((n * if self.refine { BEAM_BYTES } else { STATE_BYTES }) as u64),
        );
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.binding, &[]);
            for _ in 0..blocks {
                pass.dispatch_workgroups(n as u32, 1, 1);
            }
        }
        commands.copy_buffer_to_buffer(&self.output, 0, &gpu.readback, 0, bytes);
        gpu.queue.submit([commands.finish()]);
        bytes
    }
}

impl Gpu {
    pub async fn prepare_search(&mut self, decoder: &mut Decoder) -> Result<usize, String> {
        // Bound the compiled programs and reusable scratch across requests.
        let width = (self.capacity * 8).min(BEAM_WINDOWS);
        if self.search.is_some() && (!decoder.refine || self.refinement.is_some()) {
            return Ok(width);
        }
        let scopes = error_scopes(&self.device);
        if self.search.is_none() {
            let refined = decoder.refine;
            decoder.refine = false;
            let search = Search::new(self, decoder, width);
            decoder.refine = refined;
            self.search = Some(search?);
        }
        if decoder.refine && self.refinement.is_none() {
            self.refinement = Some(Search::new(self, decoder, width)?);
        }
        check(scopes).await?;
        if let Some(e) = self.fault.lock().unwrap().clone() {
            return Err(e);
        }
        Ok(width)
    }

    pub async fn recognize(
        &mut self,
        template: &Plan,
        decoder: &mut Decoder,
        features: &[&[f32]],
    ) -> Result<Vec<(Decoded, Option<Decoded>)>, String> {
        let search = self.search.as_ref().ok_or("Token search not initialized")?;
        if features.is_empty() || features.len() > search.width {
            return Err("Invalid search batch".into());
        }
        let dst = search.projections.clone();
        let scopes = error_scopes(&self.device);
        // Similar lengths keep the workgroups busy. The search reads the
        // compact projections in the original order via this offset table.
        let mut spans = vec![[0u32; 2]; features.len()];
        let mut sorted: Vec<_> = (0..features.len()).collect();
        sorted.sort_unstable_by_key(|&i| features[i].len());
        // Plan before allocating. Resizing after each submit could keep
        // several large workspaces alive while the GPU drains its queue.
        let mut largest = 0;
        let mut offset = 0;
        let capacity = (search.width / 8).min(self.capacity);
        let mut groups = Vec::with_capacity(sorted.len().div_ceil(capacity));
        for group in sorted.chunks(capacity) {
            let inputs: Vec<_> = group.iter().map(|&i| features[i]).collect();
            let plans: Vec<_> = inputs
                .iter()
                .map(|x| template.window(x.len() / fbank::BINS))
                .collect();
            let batch = Batch::new(&plans);
            let start = offset;
            for (&i, &(_, len)) in group.iter().zip(&batch.outputs) {
                spans[i] = [offset as u32, (len / WIDTH) as u32];
                offset += len;
            }
            largest = largest.max(batch.size);
            groups.push((batch, inputs, (start * 4) as u64));
        }
        self.workspace(largest)?;
        for (batch, inputs, start) in groups {
            self.submit(&batch, &inputs, &dst, start, None)?;
        }
        let first = self.search.as_ref().ok_or("Token search not initialized")?;
        let bytes = first.run(self, &mut spans, &decoder.hints.data);
        let result = self.download::<u32>(bytes, scopes).await?;
        let refined = decoder.refine;
        decoder.refine = false;
        let drafts = spans.iter().zip(result.chunks_exact(first.stride))
            .map(|(span, tokens)| decoder.render(tokens, (span[1] & 0xffff) as usize))
            .collect::<Result<Vec<_>, _>>();
        decoder.refine = refined;
        let drafts = drafts?;
        if !refined {
            return Ok(drafts.into_iter().map(|d| (d, None)).collect());
        }
        let beam = self.refinement.as_ref().ok_or("Beam search not initialized")?;
        for span in &mut spans { span[1] &= 0xffff; }
        let scopes = error_scopes(&self.device);
        let bytes = beam.run(self, &mut spans, &decoder.hints.data);
        let result = self.download::<u32>(bytes, scopes).await?;
        drafts.into_iter().zip(spans).zip(result.chunks_exact(beam.stride))
            .map(|((draft, span), tokens)| {
                Ok((draft, Some(decoder.render(tokens, (span[1] & 0xffff) as usize)?)))
            })
            .collect()
    }
}
