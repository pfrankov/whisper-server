//! Local multilingual TinyASR inference. See NOTICE.md for the port and checkpoint.
#![deny(unsafe_code)]
pub mod audio;
mod cpu;
mod decoder;
mod fbank;
#[cfg(feature = "gpu")]
mod gpu;
mod graph;
pub mod quality;
pub mod speaker;
mod tzf;
mod weights;

use decoder::Decoder;
pub use decoder::context::accepts_vocabulary;
use fbank::Fbank;
use graph::Plan;
pub use tzf::model_name;
use weights::Weights;

pub struct Recognizer {
    #[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
    cuda: Option<gpu::cuda::Cuda>,
    encoder: Encoder,
    decoder: Decoder,
    fbank: Fbank,
    #[cfg(not(target_arch = "wasm32"))]
    compute: std::time::Duration,
}

struct Encoder {
    weights: Weights,
    template: Plan,
    #[cfg(feature = "gpu")]
    gpu: Option<gpu::Gpu>,
    #[cfg(feature = "gpu")]
    automatic: bool,
    fallback: Option<String>,
}

impl Recognizer {
    /// "auto" is the only mode allowed to switch backends. Explicit requests
    /// must fail visibly if that device is missing, including in benchmarks.
    pub async fn load(bytes: &[u8], language: &str, backend: &str) -> Result<Self, String> {
        Self::load_file(bytes, language, backend, false).await
    }

    async fn load_file(
        bytes: &[u8],
        language: &str,
        backend: &str,
        _compact: bool,
    ) -> Result<Self, String> {
        let cuda = backend == "cuda";
        #[cfg(not(all(feature = "gpu", any(target_os = "windows", target_os = "linux"))))]
        if cuda {
            return Err("CUDA is unavailable on this platform".into());
        }
        // CUDA shares the checkpoint and graph with the CPU. Do not
        // initialize a second device on an explicit CUDA request.
        let (encoder, decoder) = Encoder::load(
            bytes,
            language,
            if cuda { "cpu" } else { backend },
            #[cfg(feature = "gpu")]
            None,
        )
        .await?;
        Ok(Self {
            #[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
            cuda: if cuda {
                Some(gpu::cuda::Cuda::new(
                    &encoder.weights,
                    &encoder.template,
                    _compact,
                )?)
            } else {
                None
            },
            encoder,
            decoder,
            fbank: Fbank::new(),
            #[cfg(not(target_arch = "wasm32"))]
            compute: std::time::Duration::ZERO,
        })
    }

    pub fn backend(&self) -> &str {
        #[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
        if let Some(cuda) = &self.cuda {
            return &cuda.name;
        }
        self.encoder.backend()
    }
    pub fn fallback(&self) -> Option<&str> {
        self.encoder.fallback()
    }

    /// Cumulative encoder and decoder time for completed native windows.
    /// Snapshot before and after each file to exclude file I/O and features.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_time(&self) -> std::time::Duration {
        self.compute
    }

    pub async fn transcribe(&mut self, pcm: &[f32]) -> Result<String, String> {
        if !(audio::MIN_SAMPLES..=audio::WINDOW).contains(&pcm.len()) || !audio::finite(pcm) {
            return Err("Expected 160 ms to 16 s of finite 16 kHz mono audio".into());
        }
        let features = self.fbank.features(pcm);
        #[cfg(not(target_arch = "wasm32"))]
        let started = std::time::Instant::now();
        #[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
        if let Some(cuda) = &mut self.cuda {
            cuda.prepare(&self.decoder, &self.encoder.template)?;
            let spans = cuda.project_batch(&self.encoder.template, &[&features])?;
            let mut rows = cuda.search_batch(&self.decoder, &spans)?;
            self.compute += started.elapsed();
            return rows
                .pop()
                .map(|r| r.text)
                .ok_or_else(|| "Missing CUDA output".into());
        }
        let ep = self.encoder.encode(features, None).await?;
        let result = self.decoder.decode(&ep).map_err(String::from)?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.compute += started.elapsed();
        }
        Ok(result.text)
    }
}

impl Encoder {
    async fn load(
        bytes: &[u8],
        language: &str,
        backend: &str,
        #[cfg(feature = "gpu")] startup: Option<Result<gpu::Program, String>>,
    ) -> Result<(Self, Decoder), String> {
        let (weights, decoder) = Weights::load(bytes, language).await?;
        let template = Plan::new(&weights.index, weights::MAX_TIME * 2);
        let mut fallback = None;
        #[cfg(feature = "gpu")]
        let gpu = if backend == "cpu" {
            None
        } else {
            match gpu::bounded(gpu::Gpu::new(&weights, &template, backend, startup)).await {
                Ok(gpu) => Some(gpu),
                Err(e) if backend == "auto" => {
                    fallback = Some(e);
                    None
                }
                Err(e) => return Err(e),
            }
        };
        #[cfg(not(feature = "gpu"))]
        match backend {
            "cpu" => (),
            "auto" => fallback = Some("CPU-only build".into()),
            _ => return Err("GPU support is not compiled in".into()),
        }
        Ok((
            Self {
                weights,
                template,
                fallback,
                #[cfg(feature = "gpu")]
                gpu,
                #[cfg(feature = "gpu")]
                automatic: backend == "auto",
            },
            decoder,
        ))
    }

    fn backend(&self) -> &str {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            return &gpu.name;
        }
        "CPU"
    }

    fn fallback(&self) -> Option<&str> {
        self.fallback.as_deref()
    }

    #[cfg(feature = "gpu")]
    fn gpu_result<T>(&mut self, result: Result<T, String>) -> Result<Option<T>, String> {
        match result {
            Ok(value) => Ok(Some(value)),
            Err(message) if self.automatic => {
                self.gpu = None;
                self.fallback = Some(message);
                Ok(None)
            }
            Err(message) => Err(message),
        }
    }

    async fn encode(
        &mut self,
        features: Vec<f32>,
        prefix: Option<&mut graph::Prefix>,
    ) -> Result<Vec<f32>, String> {
        let plan = self.template.window(features.len() / fbank::BINS);
        #[cfg(feature = "gpu")]
        let mut prefix = prefix;
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu.as_mut() {
            let keep = prefix.as_mut().map(|p| {
                let rows = p.reusable(&features);
                // Only a completed pass leaves valid device activations.
                p.frames.clear();
                rows
            });
            let run = gpu::bounded(gpu.encode(&plan, &features, keep)).await;
            if let Some(ep) = self.gpu_result(run)? {
                if let Some(prefix) = prefix {
                    prefix.frames = features;
                }
                return Ok(ep);
            }
        }
        Ok(cpu::encode(&plan, &self.weights, features, prefix))
    }
}
