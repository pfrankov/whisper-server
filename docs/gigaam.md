# GigaAM v4 RNN-T

GigaAM is a separate, opt-in Russian and English transcription model. It runs locally
using the upstream Python ONNX streaming runner on CPU and does not change your
selected model unless you choose it from the menu. The model will not be downloaded by an API request.

## Console setup

Use an absolute, private directory and Python 3.12. The CLI and the worker need the
same `GIGAAM_ROOT`. No macOS application container is required.

```sh
export GIGAAM_ROOT="$PWD/.build/headless/gigaam"
PYTHON=python3.12 bash scripts/setup_gigaam.sh
bash scripts/setup_gigaam.sh --serve
```

In a second terminal at the repository root, run

```sh
export GIGAAM_ROOT="$PWD/.build/headless/gigaam"
.build/headless/whisper-server transcribe jfk.wav --model gigaam-v4-rnnt
.build/headless/whisper-server serve --model gigaam-v4-rnnt
```

The console uses the worker’s authenticated streaming connection for files and live inputs.
A worker handles one such recording at a time. Stop the worker with Ctrl-C when finished.
The CLI checks its lock and descriptor before listing the model.

## Desktop setup

Open WhisperServer once to create its macOS sandbox container. On Apple Silicon,
run from this checkout with native arm64 Python 3.12 and Git:

```sh
PYTHON=python3.12 bash scripts/setup_gigaam.sh
bash scripts/setup_gigaam.sh --serve
```

Setup installs an isolated Python environment, verifies the upstream checkpoint and
tokenizers, and exports the 320 ms model to your Application Support directory. It
needs an internet connection and several GB of free space temporarily. A fresh setup
retains only the incremental ONNX graphs and the isolated Python environment (~1.7 GB
on Apple Silicon). The source checkpoint is temporary. Inference is offline.
Keep the worker terminal open while using GigaAM. It listens only on a temporary
loopback port, uses a private capability file, and loads the graphs once. This
keeps the existing app sandbox enabled.
Do not put API-facing or untrusted users in charge of the local model directory.

## Usage

In a build containing this change, `GET /v1/models` will list
`gigaam-v4-rnnt` once the local worker is running. Pick **GigaAM v4
RNN-T** from **Select Model** to make it the default, or pass the model ID in
an individual request without changing your selection. Before installation,
clicking the model opens worker setup instructions without changing your selection.

```sh
curl -fsSN http://localhost:12017/v1/audio/transcriptions \
  -F file=@speech.wav -F model=gigaam-v4-rnnt -F response_format=json -F stream=true
```

Streaming sends incremental text deltas in order; concatenate them without
adding spaces. SSE sends `transcript.text.delta` with a `delta` string and ends with
`transcript.text.done` with the full text; a failed stream emits a terminal
`error` object
first. Without SSE, streaming JSON is newline-delimited. Omit `stream=true`
for a single JSON or plain text response. Audio is uploaded first; this endpoint
does not stream microphone frames over the network. The 320 ms model context is
not wall-clock latency. Each request starts a new decoder state without loading
the graphs again.

GigaAM uses bilingual decoding, including when the API request specifies `ru`
or `en`. Timestamps, prompts, and diarization are not supported. Limits are
32 MiB and 10 minutes per clip.

Check both response modes with `python3 scripts/test_gigaam_api.py speech.wav`.


## Live microphone clients

Start the local worker, then connect to
`ws://localhost:12017/v1/audio/transcriptions/live?model=gigaam-v4-rnnt`.
The worker maintains decoder state while PCM frames arrive and flushes the
tail when the client finishes. Read the [live WebSocket protocol](../README.md#live-audio-input)
for the PCM format and transcript snapshot events.
