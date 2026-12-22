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
| TinyASR | 0.04 | bundled speech and VAD files. Additional language packs and optional speaker models are cached separately |
| GigaAM v4 | 1.7 | incremental ONNX graphs and the Python environment (fresh setup) |

Whisper estimates use the [weight sizes and ZIP directories](https://huggingface.co/pfrankov/whisper-server/tree/main).
The [FluidInference Core ML repositories](https://huggingface.co/FluidInference) list file sizes;
the count excludes alternate precisions and exports the app does not load. Files shared
between Unified modes are counted once. Any optional diarization models are separate.
GigaAM was measured on Apple Silicon; Python package sizes can vary. These estimates exclude temporary downloads and local Core ML caches.
Imported Whisper models do not report a built-in estimate.

## Upgrading Whisper Large v3 Turbo

Install WhisperServer 3.1.1 or newer and keep the same model directory. The app and `serve` inspect the built-in `ggml-large-v3-turbo-q5_0.bin` on startup even when another model is selected. The CLI also checks the model on first use. A new installation downloads Turbo only when requested.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [Former stock file](https://huggingface.co/pfrankov/whisper-server/blob/31d1c4b0e987b1d11f8b748b0f22034b2a3d0e7b/ggml-large-v3-turbo-q5_0.bin) | 574,041,195 | `f3d8dc1fb1ba4700e8f550d84f8c05187d53fea2dfcbdd7988f74b81e401f8ff` |
| [OpenAI original, quantized by whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo-q5_0.bin) | 574,041,195 | `394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2` |

Only a match for the former stock digest triggers replacement. The new file is staged, checked for size and SHA-256, then atomically renamed in the same directory. Failure or cancellation preserves the original. An online request or a subsequent launch can retry. The [existing Core ML encoder](https://huggingface.co/pfrankov/whisper-server/blob/31d1c4b0e987b1d11f8b748b0f22034b2a3d0e7b/ggml-large-v3-turbo-encoder.mlmodelc.zip) is reused. Imported models under `Models/User` are separate, including files with the same name.

For offline hosts, install the verified new file in advance. `--offline` never initiates an update and reports an outdated model on use. An unknown file is left untouched. Move it aside before requesting a fresh stock download. A 3.1.0 CLI will reject the new digest, so give older binaries a separate directory if you still use them.
