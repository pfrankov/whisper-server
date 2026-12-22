//! The same WGSL program executes in the browser and on native adapters.
//! Each encoder batch costs one submission. A complete token search has one readback.
mod batch;
#[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
pub(crate) mod cuda;
mod search;
mod speaker;
mod tune;
use crate::{
    graph::{Op, Plan, Step},
    weights::{POS_CENTER, Weights},
};
use batch::{BINDING_BYTES, Batch};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};
use wgpu::{self as w, BufferBindingType as Binding, BufferUsages as Usage};

const KERNELS: [&str; 19] = [
    "input_conv",
    "patches",
    "linear",
    "convnext",
    "norm",
    "resize",
    "downsample",
    "bypass",
    "attention",
    "mix_values",
    "gate",
    "depthwise",
    "concat",
    "embed_pad",
    "scaled",
    "rms",
    "energy",
    "causal_norm",
    "weighted",
];

struct Dispatch {
    name: &'static str,
    groups: (u32, u32),
    params: [u32; 16],
}

impl Step {
    fn dispatch(&self, offsets: &[usize]) -> Dispatch {
        let (m, n) = (self.out.rows, self.out.cols);
        let mut groups = (self.out.len().div_ceil(256) as u32, 1);
        let mut params = [0u32; 16];
        // Matches Params in encoder.wgsl. All offsets count scalar elements.
        params[..8].copy_from_slice(
            &[
                offsets[self.x.id],
                offsets[self.y.id],
                offsets[self.z.id],
                offsets[self.out.id],
                m,
                n,
                self.x.cols,
                self.x.rows,
            ]
            .map(|v| v as u32),
        );
        let mut args = |values: &[usize]| {
            for (dst, v) in params[8..].iter_mut().zip(values) {
                *dst = *v as u32;
            }
        };
        let name = match self.op {
            Op::Patches {
                freq,
                cin,
                step_t,
                step_f,
                pad,
            } => {
                args(&[freq, cin, step_t, step_f, pad]);
                "patches"
            }
            Op::Linear { w, bias, act } => {
                groups = (n.div_ceil(32) as u32, m.div_ceil(64) as u32);
                args(&[w, bias, act as usize]);
                "linear"
            }
            Op::ConvNext { w, bias } => {
                args(&[w, bias]);
                "convnext"
            }
            Op::Norm {
                bias,
                scale,
                language,
            } => {
                groups = (m as u32, 1);
                args(&[
                    bias,
                    scale,
                    language.unwrap_or(0),
                    language.is_some() as usize,
                ]);
                "norm"
            }
            Op::Resize => "resize",
            Op::Reduce { weights, factor } => {
                args(&[weights, factor]);
                "downsample"
            }
            Op::Bypass { scale, factor } => {
                args(&[scale, factor]);
                "bypass"
            }
            Op::Scores { positions, heads } => {
                groups = (m as u32, 1);
                args(&[positions, heads, POS_CENTER, (self.x.cols / heads - 4) / 2]);
                "attention"
            }
            Op::Mix { heads, nonlinear } => {
                groups = ((m.div_ceil(4) * n).div_ceil(256) as u32, 1);
                args(&[heads, self.y.cols, nonlinear as usize]);
                "mix_values"
            }
            Op::Gate { nonlinear } => {
                args(&[nonlinear as usize]);
                "gate"
            }
            Op::Depthwise {
                causal,
                centered,
                cb,
                mb,
                scale,
                taps,
            } => {
                args(&[causal, centered, cb, mb, scale, taps]);
                "depthwise"
            }
            Op::Concat => "concat",
            Op::EmbedPad { language } => {
                args(&[language]);
                "embed_pad"
            }
            Op::Scaled { scale, accumulate } => {
                args(&[scale, accumulate as usize]);
                "scaled"
            }
            Op::Rms { scale, epsilon, .. } => {
                groups = (m as u32, 1);
                args(&[scale, epsilon]);
                "rms"
            }
            Op::Energy => {
                groups = (m as u32, 1);
                "energy"
            }
            Op::CausalNorm {
                scale,
                offset,
                ballast,
                rms,
            } => {
                groups = (m as u32, 1);
                args(&[scale, offset, ballast, rms]);
                "causal_norm"
            }
            Op::Weighted { mean, conv } => {
                // Each lane accumulates one prefix, then writes eight frames.
                groups = ((m.div_ceil(8) * n).div_ceil(256) as u32, 1);
                args(&[mean, conv.unwrap_or_default(), conv.is_some() as usize]);
                "weighted"
            }
        };
        Dispatch {
            name,
            groups,
            params,
        }
    }
}

// An unresponsive adapter or map promise must not stall an entire file.
// Native queue completion has a driver-level deadline in encode().
pub async fn bounded<T>(operation: impl Future<Output = Result<T, String>>) -> Result<T, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        operation.await
    }
    #[cfg(target_arch = "wasm32")]
    {
        use futures_util::future::{Either, select};
        use gloo_timers::future::TimeoutFuture;
        let work = std::pin::pin!(operation);
        match select(work, TimeoutFuture::new(30_000)).await {
            Either::Left((result, _)) => result,
            Either::Right(_) => Err("WebGPU timeout after 30 seconds".into()),
        }
    }
}

type Fault = Arc<Mutex<Option<String>>>;

pub struct Gpu {
    pub name: String,
    capacity: usize,
    search: Option<search::Search>,
    grouped_voices: Option<bool>,
    device: w::Device,
    queue: w::Queue,
    layout: w::BindGroupLayout,
    pipelines: BTreeMap<&'static str, w::ComputePipeline>,
    weights: w::Buffer,
    fault: Fault,
    params: w::Buffer,
    readback: w::Buffer,
    scratch: Option<(w::Buffer, w::BindGroup)>,
}

async fn adapter(preference: &str) -> Result<w::Adapter, String> {
    let backends = match preference {
        "auto" => w::Backends::PRIMARY,
        #[cfg(target_arch = "wasm32")]
        "webgpu" => w::Backends::BROWSER_WEBGPU,
        #[cfg(not(target_arch = "wasm32"))]
        "metal" => w::Backends::METAL,
        #[cfg(not(target_arch = "wasm32"))]
        "amd" | "vulkan" => w::Backends::VULKAN,
        #[cfg(not(target_arch = "wasm32"))]
        "dx12" => w::Backends::DX12,
        _ => return Err(format!("Unknown backend: {preference}")),
    };
    if !w::Instance::enabled_backend_features().intersects(backends) {
        return Err(format!(
            "Backend {preference} is unavailable on this platform"
        ));
    }
    let instance = w::Instance::new(w::InstanceDescriptor {
        backends,
        ..w::InstanceDescriptor::new_without_display_handle()
    });
    #[cfg(not(target_arch = "wasm32"))]
    if preference == "amd" {
        return instance
            .enumerate_adapters(backends)
            .await
            .into_iter()
            .filter(|a| {
                a.get_info().vendor == 0x1002 && a.get_info().device_type != w::DeviceType::Cpu
            })
            .max_by_key(|a| a.get_info().device_type == w::DeviceType::DiscreteGpu)
            .ok_or_else(|| "No AMD Vulkan adapter found".into());
    }
    let adapter = instance
        .request_adapter(&w::RequestAdapterOptions {
            power_preference: w::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .map_err(|e| e.to_string())?;
    if adapter.get_info().device_type == w::DeviceType::Cpu {
        return Err("Only a software GPU adapter was offered".into());
    }
    Ok(adapter)
}

fn make_buffer(device: &w::Device, label: &str, size: u64, usage: Usage) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn error_scopes(device: &w::Device) -> [w::ErrorScopeGuard; 3] {
    [
        w::ErrorFilter::Validation,
        w::ErrorFilter::OutOfMemory,
        w::ErrorFilter::Internal,
    ]
    .map(|filter| device.push_error_scope(filter))
}

async fn check([validation, alloc, internal]: [w::ErrorScopeGuard; 3]) -> Result<(), String> {
    let driver = internal.pop();
    let oom = alloc.pop();
    let validation = validation.pop();
    if let Some(e) = driver.await.or(oom.await).or(validation.await) {
        return Err(e.to_string());
    }
    Ok(())
}

// A submitted upload or token-table preparation may outlive its validation
// scope. Finish it before exposing the model as ready to the browser clock.
#[cfg(target_arch = "wasm32")]
async fn ready(queue: &w::Queue) -> Result<(), String> {
    let (tx, rx) = futures_channel::oneshot::channel();
    queue.on_submitted_work_done(move || {
        let _ = tx.send(());
    });
    rx.await.map_err(|e| e.to_string())
}

// No checkpoint data is needed to compile the fixed WebGPU programs.
// Keep the device in the same worker until the verified weights arrive.
pub struct Program {
    name: String,
    device: w::Device,
    queue: w::Queue,
    layout: w::BindGroupLayout,
    pipelines: BTreeMap<&'static str, w::ComputePipeline>,
    fault: Fault,
}

impl Program {
    pub async fn speech(preference: &str, template: Option<&Plan>) -> Result<Self, String> {
        Self::compile(
            preference,
            w::Features::empty(),
            "TinyASR encoder",
            &encoder_shader(),
            |_| {
                let Some(template) = template else {
                    return KERNELS.into_iter().collect();
                };
                let empty = vec![0; template.sizes.len()];
                template
                    .steps
                    .iter()
                    .skip(1)
                    .map(|s| s.dispatch(&empty).name)
                    .chain(["input_conv"])
                    .collect()
            },
        )
        .await
    }

    async fn compile(
        preference: &str,
        optional: w::Features,
        label: &str,
        source: &str,
        kernels: impl FnOnce(&w::Device) -> BTreeSet<&'static str>,
    ) -> Result<Self, String> {
        let adapter = adapter(preference).await?;
        let info = adapter.get_info();
        let name = match info.backend {
            w::Backend::BrowserWebGpu => "WebGPU".to_string(),
            _ => format!("{:?} · {}", info.backend, info.name),
        };
        let descriptor = w::DeviceDescriptor {
            required_features: adapter.features() & optional,
            #[cfg(target_arch = "wasm32")]
            required_limits: {
                let limit = adapter.limits();
                w::Limits {
                    max_storage_buffer_binding_size: limit
                        .max_storage_buffer_binding_size
                        .min(limit.max_buffer_size)
                        .min(256 << 20),
                    ..Default::default()
                }
            },
            ..Default::default()
        };
        let (device, queue) = adapter
            .request_device(&descriptor)
            .await
            .map_err(|e| e.to_string())?;
        let fault = Fault::default();
        let lost = fault.clone();
        device.set_device_lost_callback(move |why, message| {
            *lost.lock().unwrap() = Some(format!("GPU lost ({why:?}): {message}"));
        });
        let failed = fault.clone();
        device.on_uncaptured_error(Arc::new(move |err: w::Error| {
            *failed.lock().unwrap() = Some(err.to_string());
        }));
        let scopes = error_scopes(&device);
        let entry = |binding, ty, dynamic| w::BindGroupLayoutEntry {
            binding,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::Buffer {
                ty,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                entry(0, Binding::Storage { read_only: false }, false),
                entry(1, Binding::Storage { read_only: true }, false),
                entry(2, Binding::Uniform, true),
            ],
        });
        let pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some(label),
            source: w::ShaderSource::Wgsl(source.into()),
        });
        let pipelines = kernels(&device)
            .into_iter()
            .map(|entry| {
                (
                    entry,
                    device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                        label: Some(entry),
                        layout: Some(&pl),
                        module: &shader,
                        entry_point: Some(entry),
                        // Every shared value we read was written before the barrier.
                        // Avoid the redundant SPIR-V clear loop, which MoltenVK 1.4.2
                        // translates to an undeclared gl_WorkGroupSize.
                        compilation_options: w::PipelineCompilationOptions {
                            zero_initialize_workgroup_memory: info.backend != w::Backend::Vulkan,
                            ..Default::default()
                        },
                        cache: None,
                    }),
                )
            })
            .collect();
        check(scopes).await?;
        Ok(Self {
            name,
            device,
            queue,
            layout,
            pipelines,
            fault,
        })
    }

    async fn upload(
        self,
        bytes: &[u8],
        capacity: usize,
        slots: usize,
        output_bytes: usize,
    ) -> Result<Gpu, String> {
        let Self {
            name,
            device,
            queue,
            layout,
            pipelines,
            fault,
        } = self;
        let scopes = error_scopes(&device);
        let params = make_buffer(
            &device,
            "Parameters",
            (slots * BINDING_BYTES) as u64,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let readback = make_buffer(
            &device,
            "Encoder output",
            output_bytes as u64,
            Usage::MAP_READ | Usage::COPY_DST,
        );
        if bytes.len() > device.limits().max_storage_buffer_binding_size as usize {
            return Err("GPU storage binding too small for encoder weights".into());
        }
        let weights = make_buffer(
            &device,
            "Encoder weights",
            bytes.len() as u64,
            Usage::STORAGE | Usage::COPY_DST,
        );
        // Keep upload staging memory bounded on unified-memory devices.
        const CHUNK: usize = 4 << 20;
        for (i, data) in bytes.chunks(CHUNK).enumerate() {
            queue.write_buffer(&weights, (i * CHUNK) as u64, data);
        }
        queue.submit([]);
        check(scopes).await?;
        #[cfg(target_arch = "wasm32")]
        ready(&queue).await?;
        if let Some(e) = fault.lock().unwrap().take() {
            return Err(e);
        }
        Ok(Gpu {
            name,
            capacity,
            search: None,
            grouped_voices: None,
            device,
            queue,
            layout,
            pipelines,
            weights,
            fault,
            params,
            readback,
            scratch: None,
        })
    }
}

impl Gpu {
    pub async fn new(
        model: &Weights,
        template: &Plan,
        preference: &str,
        startup: Option<Result<Program, String>>,
    ) -> Result<Self, String> {
        let program = match startup {
            Some(ready) => ready?,
            None => Program::speech(preference, Some(template)).await?,
        };
        // Keep the usual queue width for the first pass. Longer review
        // windows can use fewer lanes within the same binding limit.
        let capacity = Batch::capacity(
            &template.window(crate::fbank::Fbank::num_frames(crate::audio::FILE_WINDOW)),
            program.device.limits().max_storage_buffer_binding_size,
        );
        program
            .upload(
                bytemuck::cast_slice(&model.packed),
                capacity,
                Batch::slots(template, capacity),
                template.output().len() * 4,
            )
            .await
    }

    pub async fn encode(
        &mut self,
        plan: &Plan,
        features: &[f32],
        keep: Option<usize>,
    ) -> Result<Vec<f32>, String> {
        let scopes = error_scopes(&self.device);
        let (batch, offset) = if let Some(keep) = keep {
            let (batch, offset) = Batch::live(plan, keep);
            // Growing the workspace discards its old activations. Seed the
            // new arena from the full window in this same submission.
            if keep > 0 && self.needs_workspace(batch.size) {
                Batch::live(plan, 0)
            } else {
                (batch, offset)
            }
        } else {
            (Batch::new(std::slice::from_ref(plan)), 0)
        };
        self.workspace(batch.size)?;
        let bytes = self.submit(&batch, &[&features[offset..]], &self.readback, 0, None)?;
        let values = self.download(bytes, scopes).await?;
        if values.iter().all(|v| *v == 0.) || values.iter().any(|v: &f32| !v.is_finite()) {
            return Err("Invalid encoder values from GPU".into());
        }
        Ok(values)
    }

    fn needs_workspace(&self, elements: usize) -> bool {
        self.scratch
            .as_ref()
            .is_none_or(|(b, _)| b.size() < (4 * elements) as u64)
    }

    fn workspace(&mut self, elements: usize) -> Result<(), String> {
        let device = &self.device;
        let bytes = (4 * elements) as u64;
        if bytes > device.limits().max_storage_buffer_binding_size {
            return Err("GPU storage binding too small for encoder workspace".into());
        }
        if self.needs_workspace(elements) {
            // Do not grow the allocation for every one-frame difference.
            let bytes = bytes
                .next_multiple_of(4 << 20)
                .min(device.limits().max_storage_buffer_binding_size);
            let scratch = make_buffer(
                device,
                "Activations",
                bytes,
                Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            );
            let group = device.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &self.layout,
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: scratch.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: self.weights.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 2,
                        resource: w::BindingResource::Buffer(w::BufferBinding {
                            buffer: &self.params,
                            offset: 0,
                            size: w::BufferSize::new(BINDING_BYTES as u64),
                        }),
                    },
                ],
            });
            self.scratch = Some((scratch, group));
        }
        Ok(())
    }

    fn submit(
        &self,
        batch: &Batch,
        features: &[&[f32]],
        dst: &w::Buffer,
        start_at: u64,
        probe: Option<&w::QuerySet>,
    ) -> Result<u64, String> {
        if let Some(e) = self.fault.lock().unwrap().clone() {
            return Err(e);
        }
        if features.is_empty()
            || features.len() > self.capacity
            || features.len() != batch.outputs.len()
        {
            return Err("Invalid GPU batch length".into());
        }
        let device = &self.device;
        let (scratch, group) = self.scratch.as_ref().unwrap();
        debug_assert!(batch.size as u64 * 4 <= scratch.size());
        let mut offset = 0;
        for input in features {
            self.queue
                .write_buffer(scratch, offset, bytemuck::cast_slice(input));
            offset += (input.len() * 4) as u64;
        }
        self.queue.write_buffer(&self.params, 0, &batch.uniforms);
        let mut commands = device.create_command_encoder(&Default::default());
        let mut record = |range: std::ops::Range<usize>, index: Option<u32>| {
            if range.is_empty() {
                return;
            }
            let timestamp_writes =
                probe
                    .zip(index)
                    .map(|(query_set, index)| w::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(index * 2),
                        end_of_pass_write_index: Some(index * 2 + 1),
                    });
            let mut pass = commands.begin_compute_pass(&w::ComputePassDescriptor {
                label: None,
                timestamp_writes,
            });
            for i in range {
                let op = &batch.program[i];
                pass.set_pipeline(&self.pipelines[op.name]);
                pass.set_bind_group(0, group, &[(i * batch.stride) as u32]);
                pass.dispatch_workgroups(op.groups[0], op.groups[1], op.groups[2]);
            }
        };
        // The speaker graph can time four equal recurrent layers in one batch.
        if probe.is_some() {
            let mut start = 0;
            let mut layer = 0;
            for (i, op) in batch.program.iter().enumerate() {
                if matches!(op.name, "recurrent" | "recurrent4") {
                    record(start..i, None);
                    record(i..i + 1, Some(layer));
                    start = i + 1;
                    layer += 1;
                }
            }
            debug_assert_eq!(layer, 4);
            record(start..batch.program.len(), None);
        } else {
            record(0..batch.program.len(), None);
        }
        // The stack writes its projections directly in packed window order.
        let start = batch.outputs[0].0;
        let bytes = batch
            .outputs
            .iter()
            .map(|&(_, n)| n as u64 * 4)
            .sum::<u64>();
        commands.copy_buffer_to_buffer(scratch, (start * 4) as u64, dst, start_at, bytes);
        self.queue.submit([commands.finish()]);
        Ok(start_at + bytes)
    }

    async fn download<T: bytemuck::Pod>(
        &self,
        len: u64,
        scopes: [w::ErrorScopeGuard; 3],
    ) -> Result<Vec<T>, String> {
        let readback = &self.readback;
        let (sender, receiver) = futures_channel::oneshot::channel();
        readback.slice(..len).map_async(w::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(w::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|e| e.to_string())?;
        check(scopes).await?;
        receiver
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        if let Some(e) = self.fault.lock().unwrap().clone() {
            return Err(e);
        }
        let data = readback
            .slice(..len)
            .get_mapped_range()
            .map_err(|e| e.to_string())?;
        let mut out = vec![T::zeroed(); len as usize / std::mem::size_of::<T>()];
        bytemuck::cast_slice_mut(&mut out).copy_from_slice(&data);
        drop(data);
        readback.unmap();
        Ok(out)
    }
}

fn encoder_shader() -> String {
    format!(
        "const MAX_TIME={}u;\n{}",
        crate::weights::MAX_TIME,
        include_str!("encoder.wgsl")
    )
}

// Array sizes in WGSL must be constants. Compile just the selected
// decoder and keep the first pass independent of the beam program.
// The checkpoint fixes the predictor for the lifetime of the pipeline.
// FXC must see that choice before validating workgroup barriers.
fn search_shader(beam: crate::decoder::Beam, kind: u32) -> String {
    use crate::decoder::{
        Beam, MAX_FRAMES,
        tables::{ID_BITS, token_stride},
    };
    let decoder = format!(
        "const PREDICTOR_KIND={kind}u; const ID_BITS={ID_BITS}u; const MAX_FRAMES={MAX_FRAMES}u; const GREEDY_STRIDE={}u; const BEAM_STRIDE={}u;\n{}",
        token_stride(MAX_FRAMES, false),
        token_stride(MAX_FRAMES, true),
        include_str!("decoder.wgsl")
    );
    if !beam.refines() {
        return decoder;
    }
    let search = include_str!("beam.wgsl");
    format!(
        "{decoder}\nconst PATHS={}u; const PRUNE_GAP={}f; const RANK_SCALE={}f;\n{search}",
        beam.width(),
        Beam::GAP,
        Beam::RANK_SCALE
    )
}

#[cfg(test)]
mod tests {
    use super::{KERNELS, search_shader};
    use crate::decoder::{Beam, tables::beam_bytes};
    use naga::{
        ShaderStage,
        back::{hlsl, spv},
        valid::{Capabilities, ValidationFlags, Validator},
    };

    #[test]
    fn all_compute_entry_points_translate_to_vulkan_and_direct3d() {
        translate(&super::encoder_shader(), &KERNELS, None);
        for kind in 0..=2 {
            translate(
                &search_shader(Beam::Greedy, kind),
                &["prepare", "search"],
                None,
            );
            for beam in [Beam::Four, Beam::Five] {
                translate(
                    &search_shader(beam, kind),
                    &["prepare", "search", "refine"],
                    Some(beam),
                );
            }
        }
        translate(include_str!("speaker.wgsl"), &super::speaker::KERNELS, None);
    }

    fn translate(shader: &str, kernels: &[&str], beam: Option<Beam>) {
        let module = naga::front::wgsl::parse_str(shader)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(shader)));
        let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(shader)));
        assert_eq!(module.entry_points.len(), kernels.len());
        if let Some(beam) = beam {
            let state = module
                .global_variables
                .iter()
                .find(|(_, v)| v.name.as_deref() == Some("beams"))
                .unwrap()
                .1;
            let naga::TypeInner::Array { stride, .. } = module.types[state.ty].inner else {
                panic!("Expected beam array")
            };
            assert_eq!(stride as usize, beam_bytes(beam));
            // Check the variables reachable from refine, not the disjoint
            // workgroup storage used by the greedy entry point.
            let entry = module
                .entry_points
                .iter()
                .position(|p| p.name == "refine")
                .unwrap();
            let usage = info.get_entry_point(entry);
            let mut layout = naga::proc::Layouter::default();
            layout.update(module.to_ctx()).unwrap();
            let scratch: u32 = module
                .global_variables
                .iter()
                .filter(|(id, v)| {
                    v.space == naga::AddressSpace::WorkGroup && !usage[*id].is_empty()
                })
                .map(|(_, v)| layout[v.ty].size.next_multiple_of(16))
                .sum();
            assert!(
                scratch <= 16384,
                "{beam:?} needs {scratch} bytes of shared storage"
            );
        }
        for &name in kernels {
            let pipeline = spv::PipelineOptions {
                shader_stage: ShaderStage::Compute,
                entry_point: name.into(),
            };
            let options = spv::Options {
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                ..Default::default()
            };
            let words = spv::write_vec(&module, &info, &options, Some(&pipeline)).unwrap();
            assert_eq!(words[0], 0x07230203);
        }
        let mut code = String::new();
        let options = hlsl::Options::default();
        let pipeline = hlsl::PipelineOptions::default();
        let result = hlsl::Writer::new(&mut code, &options, &pipeline)
            .write(&module, &info, None)
            .unwrap();
        assert_eq!(result.entry_point_names.len(), kernels.len());
        for entry in result.entry_point_names {
            assert!(code.contains(&entry.unwrap()));
        }
    }
}
