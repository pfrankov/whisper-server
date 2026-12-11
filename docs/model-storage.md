# Model sizes in the macOS menu

Sizes are approximate decimal GB of installed model files (1 GB = 1,000,000,000 bytes),
not parameter counts, RAM requirements, or peak disk usage during installation.

| Model | GB | Contents counted |
| --- | ---: | --- |
| Whisper Tiny | 0.05 | ggml weights + extracted Core ML encoder |
| Whisper Medium | 1.15 | ggml weights + extracted Core ML encoder |
| Whisper Large v3 Turbo | 1.85 | ggml weights + extracted Core ML encoder |
| Parakeet TDT v2 | 0.46 | encoder, preprocessor, decoder, joint and vocabulary |
| Parakeet TDT v3 | 0.48 | default int8 encoder, preprocessor, decoder, v3 joint and vocabulary |
| Nemotron Streaming English | 0.63 | selected 2240 ms bundle, not other chunk tiers |
| Nemotron 3.5 Streaming Multilingual | 0.66 | selected 2240 ms full-vocabulary pack; Latin adds up to ~0.61 GB |
| Nemotron Labs Unified ASR | 2.4 | both fp16 encoders plus shared files; ~1.2 GB for either mode alone |
| Cohere Transcribe 2 Nano | 0.51 | INT8 encoder, FP16 decoder and vocabulary |
| Cohere Transcribe 2 | 4.0 | FP16 encoder, FP16 decoder and vocabulary |
| TinyASR | 0.04 | bundled speech and VAD models, included in the app |
| GigaAM v4 | 1.7 | incremental ONNX graphs and the Python environment (fresh setup) |

Whisper estimates are from [the weight sizes and ZIP directories](https://huggingface.co/pfrankov/whisper-server/tree/main).
The [FluidInference Core ML repositories](https://huggingface.co/FluidInference) list file sizes;
the count excludes alternate precisions and exports the app does not load. Files shared
between Unified modes are counted once. Any optional diarization models are separate.
GigaAM was measured on Apple Silicon; Python package sizes can vary. These estimates exclude temporary downloads and local Core ML caches.
Imported Whisper models do not report a built-in estimate.
