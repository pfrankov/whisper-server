# Headless WhisperServer

The SwiftPM executable runs in the foreground on Linux and macOS without a window server,
Keychain, an application bundle or a logged-in desktop user. The macOS GUI remains an Xcode target.
Windows is not a tested target.

For prebuilt release archives, see [CLI installation](https://github.com/pfrankov/whisper-server/blob/main/docs/cli-install.md).

## Run from source

Use Swift 6.4 with a native C toolchain, Git, CMake, FFmpeg 7+, Python 3.12+ and rustup with Rust 1.91.1.
On macOS use Apple Silicon and macOS 27 or later. Select the full Xcode installation
for XCTest and install the Metal toolchain with `xcodebuild -downloadComponent MetalToolchain`. The Linux CI job uses Ubuntu 26.04 on x86-64.

```sh
rustup toolchain install 1.91.1 --profile minimal
./scripts/build_headless.sh
.build/headless/whisper-server --help
.build/headless/whisper-server transcribe jfk.wav --language en
.build/headless/whisper-server serve --host 127.0.0.1 --port 12017
```

The build produces `.build/headless/whisper-server` and an adjacent `TinyASRModels/` directory.
On macOS this also produces `default.metallib` and `ggml-tensor.metallib`.
Keep them together on the same platform with the Swift runtime installed, or pass
`--models /absolute/path/to/TinyASRModels` to either command. The directory must contain
`en-ru-uk.tzf` and `silero_vad.onnx`; new archives also include `en.tzf` for offline English.
If it is absent from an older installation, the first online English request downloads and verifies the archive.
Set `TINYASR_ASSETS_DIR` at build time to stage an
existing copy. Keep the cache when upgrading to [the original Whisper Turbo weights](model-storage.md#upgrading-whisper-large-v3-turbo). The server verifies TinyASR at startup for the live routes. Whisper and
Parakeet use a separate file model cache in the same directory. At most one of these
larger models is resident at a time. On first use the process downloads missing weights
from a pinned Hugging Face revision, verifies size and SHA-256, then activates the model.
Local files are also checked before loading. Use `--offline` to disable downloads.
A missing offline file model produces HTTP 503. It never silently switches engines.

```sh
.build/headless/whisper-server transcribe interview.m4a --model medium-q5_0 --language ru --format srt > interview.srt
.build/headless/whisper-server serve --model tiny-q5_1 --port 12018
curl -fsS http://127.0.0.1:12018/v1/audio/transcriptions -F file=@jfk.wav -F model=parakeet-tdt-0.6b-v3
```

See [distribution notes](distribution-licensing.md) before redistributing the binary.

The default bind address is loopback. For LAN access set `WHISPER_API_KEY` in the
service environment and pass `serve --host 0.0.0.0`. Remote clients then need an
`Authorization: Bearer …` header. Without the variable, requests are unauthenticated.
Loopback bypasses authentication, including requests forwarded by a local proxy.
Use a trusted network or terminate TLS and enforce authentication at the proxy.
A service manager can run the same foreground command and stop it with SIGTERM.

## Automatic GPU selection

`serve` and `transcribe` select a device automatically when loading each model.
For TinyASR files, `--tinyasr-backend` can request a specific device. The selected
model, file formats and API remain the same on CPU.
The default model is TinyASR. It chooses native CPU processing for short clips and live audio, and can batch longer recordings on a GPU.

| Recognition engine | macOS | Linux |
|---|---|---|
| Whisper and Parakeet | Metal | CUDA or Vulkan, including supported AMD and integrated GPUs |
| Cohere Nano, Cohere Full and Nemotron Unified | PyTorch MPS | PyTorch CUDA or ROCm |
| TinyASR file recognition | Metal | Vulkan in Auto, [CUDA on request](tinyasr.md#choose-a-file-backend) |
| TinyASR speaker estimation | Metal | Vulkan |
| TinyASR live and short clips in Auto, Nemotron English, Nemotron Multilingual and GigaAM | CPU | CPU |

TinyASR reuses acoustic projections when its draft and five-path review receive the same samples and gain. Quality uses the CPU for preprocessing and context ranking. The compact Fast path computes Russian and Ukrainian features on CUDA. Dedicated English keeps the full 10 ms feature grid. The optional sherpa-onnx speaker worker for other models uses the CPU. A host without a usable hardware adapter can run TinyASR on CPU. Inspect the file backend after recognition in `/v1/audio/transcriptions/status`.

The TinyASR CUDA path loads the driver, [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) and [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) at runtime. You can compile it without a CUDA SDK. The backend flag selects only TinyASR file recognition. [Measure your recording](tinyasr.md#measure-your-recording)

The native Whisper and Parakeet builds compile Metal kernels ahead of time on macOS. On Linux the build detects a CUDA 12+
toolkit with nvcc and cuBLAS and/or the Vulkan SDK. On Ubuntu install
`libvulkan-dev glslc spirv-headers` for the Vulkan build. The host needs a compatible
driver at runtime. A machine without either SDK builds the native engines for CPU.
Run `scripts/build_headless.sh` again after installing an SDK. When moving a build,
keep the linked CUDA or Vulkan runtime libraries available on the target machine.

Run `scripts/setup_runtime.py` on the intended host for optional models. For PyTorch
it checks visible NVIDIA devices and the driver version, then checks ROCm on Linux
x86-64 with `rocminfo` and access to `/dev/kfd`. The [pinned PyTorch builds](https://pytorch.org/get-started/previous-versions/)
use CUDA 12.6 or 12.8, ROCm 7.1, or CPU on Linux. Run setup again when changing hosts
or upgrading the worker. The worker checks device availability again at launch.

After a file request, inspect `GET /v1/models` or the status of the requested model.

```sh
curl -fsS http://127.0.0.1:12017/v1/audio/transcriptions -F file=@jfk.wav -F model=tiny-q5_1
curl -fsS 'http://127.0.0.1:12017/v1/audio/transcriptions/status?model=tiny-q5_1'
```

A loaded model reports `device` (`gpu` or `cpu`) and `backend` (`metal`, `mps`,
`cuda`, `rocm`, `vulkan` or `cpu`). Both fields are omitted for unloaded models.
The catalog describes file recognition. Use `mode=live` in the status query during
a live session to inspect its separate worker. Status requests never start a model.

## Current API

| File model ID | Engine | Extra download | Options |
|---|---|---|---|
| `tinyasr-en-ru-uk` or `tinyasr` | TinyASR | en, ru, uk bundled. Other packs on demand | [Language codes, dictionary, speaker labels, incremental SSE and live audio](tinyasr.md) |
| `tiny-q5_1` | Whisper Tiny | 32 MB | Whisper languages and prompt |
| `medium-q5_0` | Whisper Medium | 539 MB | Whisper languages and prompt |
| `large-v3-turbo-q5_0` | Whisper Large v3 Turbo | 574 MB | Whisper languages and prompt |
| `parakeet-tdt-0.6b-v2` | NVIDIA Parakeet TDT v2 [Q4 conversion](https://huggingface.co/JoaoZaokk/parakeet-tdt-0.6b-v2-ggml) | 350 MB | English only |
| `parakeet-tdt-0.6b-v3` | Parakeet TDT v3 Q4 | 356 MB | Automatic language detection. Timings cover each recognition window |

`GET /v1/models` lists the available engines. Select a file default with `--model` or override
it per request. `GET /v1/audio/transcriptions/status?model=tiny-q5_1` inspects local availability
and residency without downloading weights. The live default remains TinyASR. It also accepts [speaker labels during microphone capture](tinyasr.md#live-speaker-labels) on the native WebSocket.

`POST /v1/audio/transcriptions` accepts PCM16 RIFF/WAV (mono or stereo, 8–48 kHz) and
compressed MP3, M4A, AAC, FLAC, OGG and WebM via FFmpeg. The multipart limit is 128 MiB
and the decoded audio limit is two hours. Both CLI and HTTP support text, JSON,
verbose JSON, SRT and VTT. Use `stream=true` with JSON or text for SSE. Whisper and
Parakeet deliver their file events after inference. Whisper accepts an initial prompt
(`--prompt` on the command line).

Native live audio and [OpenAI Realtime](openai-realtime-transcription.md) use the
same routes, PCM contracts and shared session limit as the desktop app. The optional
[GigaAM worker](gigaam.md) adds bilingual file and live transcription.

## Optional speech models

Install the local Python 3.12 runtime in a trusted directory. Repeat `--model` for the models you need. Set the same absolute directory for the CLI or service that should use them.

```sh
export WHISPER_RUNTIME_DIR="$PWD/.build/headless/runtime"
python3.12 scripts/setup_runtime.py "$WHISPER_RUNTIME_DIR" \
  --model nemotron-speech-streaming-en-0.6b \
  --model nemotron-3.5-asr-streaming-multilingual-0.6b
.build/headless/whisper-server transcribe jfk.wav --model nemotron-en --language en
.build/headless/whisper-server serve --model nemotron-multilingual
```

The 560 ms INT8 [sherpa-onnx exports](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models)
download during setup (464 MB English, 475 MB multilingual). Both support CLI, file HTTP, SSE,
native live and OpenAI Realtime. Select the live model explicitly in each session. The
multilingual variant supports automatic language selection and locale hints such as `ru-RU`.
The following additional models run with PyTorch and Transformers. The installer
checks the pinned weights, configuration and tokenizer files before loading. Inference
runs offline in a private process. The GGML and Python file engines share one resident
model slot. Each live session uses its own process and memory.

| Additional model | Weights | Supported operations |
|---|---|---|
| [`nemotron-labs-unified-asr-0.6b`](https://huggingface.co/nyamkhuu/Nemotron-Labs-Unified-ASR-0.6B-hf) | 2.51 GB | 25 languages including Russian. Files, subtitles, SSE, speaker labels, native live and Realtime |
| [`cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 912 MB | 14 languages excluding Russian. Text, JSON, SSE, native live and Realtime |
| [`cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 4.29 GB | Same file modes as Nano. File input only |

```sh
python3.12 scripts/setup_runtime.py "$WHISPER_RUNTIME_DIR" --model cohere-transcribe-2.0-nano
.build/headless/whisper-server transcribe jfk.wav --model cohere-transcribe-2.0-nano --language en
```

Both Cohere models accept up to ten minutes of audio and support `diarize=true` on
JSON and `diarized_json`, including file SSE, when speaker detection is installed.
Unified sends incremental file SSE updates on completed windows of up to eight seconds. Budget extra memory
for float32 inference (over 8 GB for the full Cohere model). Unified and Nano live
sessions preview the current utterance after two seconds, then revise it at a pause,
after twelve seconds of continuous input or on finish. Timings for Parakeet and
Nemotron files cover recognition windows. Transcripts can differ from Core ML.

## Speaker labels

For TinyASR, request `response_format=diarized_json` or use `--diarize` on a file. Its own verified 29.8 MB speaker pack is cached on first use. No external runtime is needed. See [the SDK examples](tinyasr.md#identify-known-speakers).

Parakeet and Nemotron can identify speakers locally with the optional sherpa-onnx runtime.
Use Python 3.12 with venv and install it in a trusted directory. Initial setup downloads
the Reverb v1 segmentation model and the 3D-Speaker embedding model with SHA-256 checks.

```sh
export WHISPER_RUNTIME_DIR="$PWD/.build/headless/runtime"
python3.12 scripts/setup_runtime.py "$WHISPER_RUNTIME_DIR" --speakers
.build/headless/whisper-server transcribe meeting.m4a --model parakeet-tdt-0.6b-v3 --format diarized_json
.build/headless/whisper-server serve --model parakeet-tdt-0.6b-v3
```

Set the same environment variable on the server to enable `response_format=diarized_json`,
including file SSE. For JSON or supported verbose JSON with speaker labels use
`diarize=true` over HTTP or `--diarize` with `transcribe --format json`.
Each speaker turn is transcribed individually and overlapping intervals are clipped
to avoid duplicate audio. Labels apply within one recording. Simultaneous speech is not separated.

## Checks and boundaries

Run `./scripts/build_headless.sh --test` for an optimized build, Swift unit tests, real
recognition and an HTTP/WebSocket smoke test on a temporary loopback port. The smoke
test runs from a different directory with the display variables unset and verifies shutdown.
Use `./scripts/build_headless.sh --package` to run the suite against a fresh extraction of
the release archive. The separate `swift test --package-path ASRCore` suite needs no model files.

SwiftPM and Xcode compile the same sources from `ASRCore/Sources`, `WhisperServer/Transport`
and `WhisperServer/Engines`. The two entry points supply their own model registry, audio
input and credential source. Keep SwiftPM network dependencies aligned with the Xcode lockfile.
The CLI links the Rust TinyASR library and native libraries from the pinned whisper.cpp source. The desktop app uses its existing XCFramework.

## Local macOS QA without duplicating models

Use the current Xcode 27 toolchain and a separate build directory. The hosted
`test_parakeet_native.py api` command seeds preferences for a disposable runner
and may download models; do not run it on a personal host. Keep the existing app,
preferences, model directories and installed GigaAM worker intact.

Inventory model caches and free space before running model-dependent tests. Use
already-installed model bytes in place where the loader is read-only. Where an
isolated test account or build needs its own writable copy, use an APFS copy-on-write
clone on the same volume; never make mutable model-cache entries hard links.
Skip missing weights in an offline pass rather than letting an inference test
silently download them. For the no-download smoke use a disposable macOS session
and the already bundled TinyASR model; unit tests do not require model downloads.
