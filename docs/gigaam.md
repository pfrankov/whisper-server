# GigaAM v4 RNN-T (experimental)

GigaAM is a separate, opt-in Russian and English transcription model. It runs locally
using the upstream Python ONNX streaming runner on CPU and does not change your
selected model or language defaults. The model will not be downloaded by an API request.

## Setup

On Apple Silicon, run from this checkout with native arm64 Python 3.12 and Git:

```sh
PYTHON=python3.12 bash scripts/setup_gigaam.sh
```

Setup installs an isolated Python environment, verifies the upstream checkpoint and
tokenizers, and exports the 320 ms model to your Application Support directory. It
needs an internet connection and several GB of free space. Inference is offline.
Do not put API-facing or untrusted users in charge of the local model directory.

## Usage

In a build containing this change, `GET /v1/models` will list
`gigaam-v4-rnnt` once the local installation is present. The experimental model is
selected only by API model ID. In the menu bar, open **Select Model → GigaAM v4
RNN-T** to view setup instructions, or to copy the model ID once it is ready.

```sh
curl -fsSN http://localhost:12017/v1/audio/transcriptions \
  -H 'Accept: text/event-stream' \
  -F file=@speech.wav -F model=gigaam-v4-rnnt -F response_format=json -F stream=true
```

Streaming sends incremental text deltas in order; concatenate them without
adding spaces. SSE ends with `event: end`; a failed stream emits `event: error`
first. Without SSE, streaming JSON is newline-delimited. Omit `stream=true`
for a single JSON or plain text response. Audio is uploaded first; this endpoint
does not stream microphone frames over the network. The 320 ms model context is
not wall-clock latency. This prototype starts a new inference worker on each
request, so cold-start time is paid on each request.

GigaAM uses bilingual decoding, including when the API request specifies `ru`
or `en`. Timestamps, prompts, and diarization are not supported. Limits are
32 MiB and 10 minutes per clip.

Check both response modes with `python3 scripts/test_gigaam_api.py speech.wav`.
