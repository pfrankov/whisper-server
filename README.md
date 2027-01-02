# WhisperServer

Transcribe audio locally with an OpenAI-compatible API. Start WhisperServer from the
Mac menu bar or run the [command-line server](#command-line-server-on-linux-and-macos) on macOS or Linux.

[Download the Mac app](https://github.com/pfrankov/whisper-server/releases/latest/download/WhisperServer.zip) ·
[Console builds](#command-line-server-on-linux-and-macos) ·
[Watch the demo with sound](https://github.com/pfrankov/whisper-server/releases/latest)

<a href="https://github.com/pfrankov/whisper-server/releases/latest"><img src="docs/media/file-transcription.gif" width="640" height="360" alt="Previous multilingual TinyASR checkpoint benchmark on Apple M4 Pro and RTX 4090, followed by a local transcription demo."></a>

### Previous TinyASR checkpoint: one hour of English speech

| Device | TinyASR Fast | TinyASR Quality · default |
|---|---:|---:|
| MacBook Pro · M4 Pro · Metal | **3.406 s** · **1,057×** · 8.88% | 14.41 s · 250× · **4.09%** |
| RTX 4090 · CUDA | **146 ms** · **24,650×** · 8.91% | 1.326 s · 2,714× · **4.09%** |

Each cell shows time, speed relative to real time and word error rate (WER).
These historical measurements and the demo above use the original multilingual model and compact Fast profile. The dedicated TinyASR 0.2.0 English model runs the full feature grid; new WhisperServer hardware measurements are pending. [Run the benchmark](docs/tinyasr.md#measure-your-recording) · [English and Russian results](docs/tinyasr-runs.csv)

### Try it in Terminal

1. Open WhisperServer on your Mac. Click the waveform in the menu bar and choose **Select Model → TinyASR**. The dedicated TinyASR 0.2.0 English model and the original Russian/Ukrainian model are included.
2. [Download and unzip the repository](https://github.com/pfrankov/whisper-server/archive/refs/heads/main.zip). Open Terminal in the folder containing `jfk.wav` and run the sample command.

```sh
./examples/transcribe jfk.wav
```

The [example client](examples/transcribe) uses `curl` and `jq` to send the file to
`localhost:12017`. The server uses your selected model. The client prints each piece of text as it arrives.
The demo highlights words during playback of this 11-second sample.

For your own file, replace `jfk.wav` with its path. To save just the text, use
`./examples/transcribe "My recording.m4a" > transcript.txt`.

## Command-line server on Linux and macOS

Download the [macOS arm64](https://github.com/pfrankov/whisper-server/releases/latest/download/whisper-server-macos-arm64.tar.gz)
or [Ubuntu 26.04 x86-64](https://github.com/pfrankov/whisper-server/releases/latest/download/whisper-server-linux-x86_64.tar.gz)
archive. Follow the [installation guide](docs/cli-install.md) for runtime requirements.
After extracting the archive, try `./whisper-server transcribe jfk.wav --offline --language en`
or `./whisper-server serve` in its directory.

Build from source with Swift 6.4, Python 3.12+, Git, CMake, FFmpeg 7+ and Rust 1.91.1 via rustup.
The first build fetches locked Swift and Rust dependencies, verified TinyASR resources and word tables.
Subsequent runs work offline.

```sh
rustup toolchain install 1.91.1 --profile minimal
./scripts/build_headless.sh
.build/headless/whisper-server transcribe jfk.wav --language en
.build/headless/whisper-server transcribe jfk.wav --model tiny-q5_1 --language en --format srt
.build/headless/whisper-server serve
```

From another terminal, try a request.

```sh
curl -fsS http://127.0.0.1:12017/v1/audio/transcriptions -F file=@jfk.wav -F language=en
```

Use Ctrl-C or SIGTERM to stop. If the menu bar app is running, choose another port with
`serve --port 12018`. Choose a default file model with `serve --model large-v3-turbo-q5_0`.
The console runs TinyASR, three Whisper variants and Parakeet TDT v2/v3.
Both commands [select acceleration automatically](docs/portability.md#automatic-gpu-selection)
for supported engines. TinyASR automatically uses Metal or Vulkan for long files on compatible GPUs.
The Linux archive also supports [TinyASR on NVIDIA CUDA](docs/tinyasr.md#choose-a-file-backend)
with `--tinyasr-backend cuda`. For the fastest file transcription, use `--model tinyasr-fast`.
[Measure both modes on your hardware](docs/tinyasr.md#measure-your-recording).

The console accepts
WAV, MP3, M4A, AAC, FLAC, OGG and WebM files. TinyASR handles both live protocols.
Optional local components add
[three Nemotron models and both Cohere Transcribe 2 models](docs/portability.md#optional-speech-models),
[speaker labels for Parakeet and Nemotron](docs/portability.md#speaker-labels)
and [GigaAM v4 file and live input](docs/gigaam.md#console-setup).
The first request for a missing model or language pack downloads and verifies its weights.
Use `--offline` to restrict the process to local models.
See [headless setup and deployment](docs/portability.md) for network access, model paths and testing.

## macOS app features
- Local HTTP server compatible with the OpenAI Whisper API
- Menu bar application (no Dock icon)
- OpenAI-compatible file transcription over Server-Sent Events (SSE)
- Whisper keeps quiet speech and uses pauses to choose boundaries for windows of up to 30 seconds. The app and CLI preserve subtitle times across digital silence.
- Automatically downloads models on first use
- Fast, high‑quality quantized models
- Parakeet model can transcribe ~1 hour of audio in about 1 minute

## macOS app requirements
- macOS 27.0 or newer
- Apple Silicon (ARM64) only

## Recommended by
| Project | Platform | Key features |
|---------|----------|------------------------|
| [VibeScribe](https://github.com/pfrankov/vibe-scribe) | macOS | Automatic call summarization and transcription for meetings, interviews, and brainstorming. Key features: AI-powered summaries, easy export of notes, transcription. |

## Installation

### Download from GitHub Releases
1. Go to the [Releases page](https://github.com/pfrankov/whisper-server/releases).
2. Download `WhisperServer.zip` from the latest release.
3. Unzip it and move `WhisperServer.app` to your Applications folder.

### 🚨 First launch
This app is not signed by Apple. To open it the first time:
1. Control‑click (or right‑click) WhisperServer in Applications.
2. Choose Open.
3. In the warning dialog, click Open.
4. Or go to System Settings → Privacy & Security and allow the app.

## Usage
###  Apple Shortcut
[From Audio to SRT](https://www.icloud.com/shortcuts/064f7f2047524421b4b8b8e7f1612608)
<details>
  <summary>Example</summary>
  <p><video src="https://github.com/user-attachments/assets/1e75e284-f178-460c-a42b-182acea03480"/></p>
</details>

### HTTP
```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@/path/to/audio.mp3
```

The multipart body is limited to 128 MiB and must arrive within 120 seconds. The shared PCM converter accepts recordings
up to two hours; some models have lower limits. If a file or model preparation is
already running, the next request returns HTTP 429 rather than queuing an upload.

### Supported parameters
| Parameter        | Description                        | Values                              | Required |
|------------------|------------------------------------|-------------------------------------|----------|
| file             | Audio file                         | wav, mp3, m4a                       | yes      |
| model            | Model to use                       | model ID                            | no       |
| prompt | Whisper context or TinyASR vocabulary | string | no |
| keywords[] | TinyASR spelling hints | one term per field | no |
| response_format | Output format | json, text, srt, vtt, verbose_json, diarized_json | no |
| language | Input language | language or variant code | no |
| languages[] | Candidate languages for TinyASR files | one code per field, instead of language | no |
| chunking_strategy | Automatic audio chunking | auto | no |
| known_speaker_names[], known_speaker_references[] | [TinyASR speaker references](docs/tinyasr.md#identify-known-speakers) | up to 4 names and 2–10 s audio data URLs | no |
| timestamp_granularities[] | Timings for verbose_json | segment, word (TinyASR) | no |
| diarize | Include speaker segments in supported JSON formats | true, false (default false) | no |
| stream           | Enable OpenAI file SSE  | true, false                         | no       |

### Models
| Model | Languages | Best for |
|--------------------------|----------------|---------------------------------------|
| `parakeet-tdt-0.6b-v3` | Multilingual (25 European languages) | Fast batch transcription and diarization |
| `parakeet-tdt-0.6b-v2` | English | English-only batch transcription and diarization |
| `nemotron-speech-streaming-en-0.6b` | English | Low-latency streaming |
| `nemotron-3.5-asr-streaming-multilingual-0.6b` | Multilingual | Low-latency multilingual streaming |
| `nemotron-labs-unified-asr-0.6b` | 25 European languages | Batch and incremental Core ML transcription (including Russian) |
| `cohere-transcribe-2.0-nano` | 14 languages; no Russian | Compact on-device batch and live transcription (~0.51 GB) |
| `cohere-transcribe-2.0` | 14 languages; no Russian | Full-precision on-device batch transcription (~4.0 GB) |
| `tinyasr` | [94 language and script codes](ThirdParty/TinyASRGPU/checkpoint.json) | Automatic review, vocabulary and speaker labels |
| `tinyasr-fast` | Same packs as TinyASR | Single-pass transcription of recorded files |
| `tiny-q5_1` | Multilingual | Fast Whisper transcription |
| `large-v3-turbo-q5_0` | Multilingual | Balanced Whisper quality and speed |
| `medium-q5_0` | Multilingual | Higher-quality Whisper transcription |

Select Parakeet v2 in the menu or pass `model=parakeet-tdt-0.6b-v2`. Parakeet v3 remains the default Fluid model; `default` and `fluid-default` still resolve to v3. The two versions use separate caches.

Models are downloaded on first request or explicit selection and cached locally.
At startup the app checks for the [Turbo weights update](#whisper-large-v3-turbo-update). A model preparation failure does not stop the API server. For the multilingual Nemotron model, pass `language` as an ISO 639-1 code such as `en`, `de`, or `ru`; locale forms such as `de-DE` are also accepted. If omitted, the model uses automatic language selection. The English Nemotron model always transcribes as English.

An optional local [GigaAM v4 RNN-T setup](docs/gigaam.md) adds Russian/English ONNX transcription without changing the default model.

#### TinyASR files and speaker labels

Use `model=tinyasr` for quality. It reviews uncertain words near cuts and learns names
from the current recording. `model=tinyasr-fast` returns the first pass. Both use
the same weights and accept `prompt` or `keywords[]` for names and technical terms.

```sh
curl -fsS http://localhost:12017/v1/audio/transcriptions \
  -F file=@meeting.wav -F model=tinyasr -F language=en \
  -F response_format=diarized_json -F chunking_strategy=auto
```

The first speaker request downloads 29.8 MB of verified weights. All analysis runs locally. See [the Python SDK examples, speaker references, word times and offline guide](docs/tinyasr.md).

#### Whisper Large v3 Turbo update

WhisperServer uses the [original OpenAI large-v3-turbo weights in Q5_0](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo-q5_0.bin). The desktop app and `serve` update a previously downloaded stock file in the background. `transcribe` checks it when you request Turbo. Allow one online run and about 574 MB of temporary disk space. The existing Core ML encoder, model selection and user imports stay in place. [Update checks and offline use](docs/model-storage.md#upgrading-whisper-large-v3-turbo).

Both [Cohere Transcribe 2 models](https://github.com/FluidInference/FluidAudio/releases/tag/v0.18.6)
are optional and download on first selection or request, then run locally. Send a file up to 10
minutes long with `response_format=json` or `text`; omit `language` for auto detection. Either
model supports file SSE with `stream=true`, but only Nano supports the live WebSocket for
sending audio and receiving text concurrently. Full is file-only. On JSON file requests,
`diarize=true` adds `speaker_segments` with speaker IDs, turn times and text, including with
`stream=true`. These are generated by the shared FluidAudio diarizer and Cohere decoding per turn;
they are not word timestamps or live speaker labels. If the speaker pass fails, the transcript is
returned with an empty `speaker_segments` array. Cohere does not support subtitle formats
or prompts. For Russian, use TinyASR or a multilingual model that supports Russian.

**Speaker labels and streaming are separate options.** On uploaded files, Parakeet v2/v3
and all three Nemotron variants support `diarize=true` on JSON responses (including
`verbose_json`) and on streamed JSON. Cohere supports speaker labels on JSON, including
streamed JSON. With diarization enabled, the server returns the labels with the final
transcript. TinyASR can label files, file SSE and the native microphone WebSocket.
Whisper and GigaAM do not provide speaker labels.

#### Model availability

`GET /v1/models` includes the effective defaults for `batch`, `file_stream`, and `live`.
Omitting `model` uses the menu selection for files and TinyASR for duplex audio.

```sh
curl -fsS 'http://localhost:12017/v1/audio/transcriptions/status?mode=live&language=ru'
```

Status never downloads or starts inference. `availability: "local"` means the assets (or local
worker descriptor) were found for that mode and language. The macOS app reports `resident` for TinyASR. The console also reports the loaded model’s `device` and `backend`.
Use `mode=file_stream&diarize=true` to check the recognition path used for streamed files with
speaker labels. For TinyASR this check includes both speaker files.

Cohere Nano and Nemotron download missing live assets on first use. The native WebSocket emits
`ready` when the session can receive audio. OpenAI Realtime starts the model on the first
audio append and buffers audio within its documented limits while the model loads.

#### OpenAI-compatible file transcription

Use `POST /v1/audio/transcriptions` with a multipart `file` and a **local** model
ID from `GET /v1/models`. An unmodified OpenAI client can use the local base URL
`http://localhost:12017/v1`. Standard response fields are described in the
[OpenAI Audio API reference](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create/).

```bash
curl -N http://localhost:12017/v1/audio/transcriptions \
  -F file=@jfk.wav -F model=tinyasr -F stream=true
```

With `stream=true`, the file endpoint always returns SSE, even without an
`Accept` header. The audio file must still be uploaded first. For Whisper models,
inference completes before any deltas are emitted; those deltas split the finished
text, rather than reporting progress during recognition.

| Event | Meaning |
| --- | --- |
| `transcript.text.delta` | Append `delta` verbatim. Engines without incremental file output can omit deltas. |
| `transcript.text.segment` | A completed speaker segment with `id`, `start`, `end`, `text`, and `speaker`. |
| `transcript.text.done` | Authoritative full `text`, including an empty string for a successful recording with no speech. |
| `error` | Terminal stream failure with an `error` object; no `done` follows. |

Prefer `response_format=diarized_json` for diarization. Its non-streamed result
contains `task`, `duration`, `text`, and `segments`; its streamed result uses
named segment objects inside the SSE data. The `diarize=true` option works with JSON and retains `speaker_segments` in the ordinary JSON response.
If a requested speaker pass cannot supply labels, WhisperServer can add the
extension field `speaker_segments_status` without discarding the transcript.

**Reading a file stream**

- Parse each SSE data frame as JSON. Append each `delta` once. Use the complete text from `transcript.text.done` if the selected engine sends only a final event.
- Choose `json`, `text`, or, where supported, `diarized_json` for streamed
  requests. SRT, VTT, and verbose segment JSON are non-streamed exports.
- Unsupported options return HTTP errors instead of being silently ignored.
  HTTP errors use `{"error":{"message":...,"type":...,"code":...,"param":...}}`.
- TinyASR accepts known-speaker references, language lists, keywords and word timestamps.
  Nonzero temperature, token log probabilities and cloud usage metadata are unavailable.
  `verbose_json` exposes local segment metadata, not every Whisper-1 field.
  Check the model catalog for supported languages, diarization, formats and live input.
- The released binary WebSocket protocol keeps its wire format. The separate
  [OpenAI Realtime transcription subset](docs/openai-realtime-transcription.md)
  documents supported events and differences; it is not the full Realtime API.

The self-contained [OpenAPI document](docs/api/whisper-server.openapi.json)
and [JSON Schema for events](docs/api/whisper-server-events.schema.json) can
be used offline. See [generation and release assets](docs/api/README.md).

#### Live audio input

Connect to `ws://localhost:12017/v1/audio/transcriptions/live?language=en`.
The WebSocket carries audio and text in both directions. It defaults to TinyASR
regardless of the menu's batch selection. Use `auto` for the three bundled languages
or specify any language in the [pack catalog](docs/tinyasr.md#language-selection-and-storage).

For microphone speaker labels, connect to
`ws://localhost:12017/v1/audio/transcriptions/live?language=en&diarize=true`.
TinyASR sends [speaker updates](docs/tinyasr.md#live-speaker-labels) while audio is arriving.
Check `capabilities.live_diarization` in `GET /v1/models` before enabling this extension.
The separate OpenAI Realtime subset returns a single transcript on commit.

Cohere Transcribe 2 Nano live uses voice activity detection and ordinary Cohere inference on
bounded utterances. It returns revisable snapshots while PCM is still arriving
and commits text at pauses or a window limit, with at most one tentative decode
per utterance. It does not have a native incremental encoder and does not reprocess already committed audio. The larger FP16
`cohere-transcribe-2.0` is file-only: it can take longer than the recording to
produce a first result. Requests to use it for live audio are rejected without
substituting Nano.

Other models can be selected explicitly:

| `model` | First live use |
| --- | --- |
| `cohere-transcribe-2.0-nano` | Downloads the model and its VAD if missing. Use a supported language or `auto`. |
| `nemotron-labs-unified-asr-0.6b` | Downloads its separate streaming encoder if missing. Use an explicit language when known. |
| `nemotron-speech-streaming-en-0.6b` | Downloads the English model if missing. |
| `nemotron-3.5-asr-streaming-multilingual-0.6b` | Downloads the appropriate vocabulary variant if missing. |
| `gigaam-v4-rnnt` | Run the [local GigaAM worker](docs/gigaam.md) from this version. Russian and English are recognized automatically. |

`GET /v1/models` distinguishes live capability (`supports_live_streaming`) from
streamed responses to an uploaded file (`supports_streaming`). Native live starts
an automatic download at connection time for a missing TinyASR language pack, Cohere Nano or Nemotron model.
The cold startup window is at most 10 minutes. Wait for `ready` before sending
PCM rather than relying on the short pending-audio queue. A missing bundled
TinyASR model or external GigaAM worker still returns HTTP 503.

1. Wait for `ready`. Send raw **16 kHz mono signed 16-bit little-endian PCM**
   as binary messages (no WAV header). Use 20–100 ms per message at capture speed.
2. While sending audio, read `{"type":"transcript","events":[…]}`.
   For TinyASR, append the words in each `commit` and replace the draft with
   `open` plus `tail` in each `partial`. Word times are in seconds from the
   start. For the other models, an event `{"type":"snapshot","text":"…"}`
   **replaces** the displayed transcript; do not concatenate snapshots.
3. When capture stops, send `{"type":"finish"}`. Keep reading until
   `{"type":"end"}`; the last transcript update comes first. On error or
   disconnect, open a new connection to start a new session.

The existing LAN API-key requirement also applies at upgrade. Direct browser
connections must be from the same loopback origin. For a web client hosted
elsewhere, use an authenticated same-origin gateway, not an API key in the URL.
The server allows 4 live sessions in total and one session using a large model, an additional pack or live speaker labels at a time, 8 KiB per binary
message (an even number of bytes), 10 s of queued audio, 20 s without client messages
once ready, and 10 minutes of audio per connection. For changes to multipart responses, see [the file streaming migration notes](#openai-compatible-file-transcription).

## Response formats

The server supports multiple response formats:
```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@/path/to/audio.mp3 \
  -F response_format=json
```

1. json (default)
```json
{
  "text": "Transcription text."
}
```

2. verbose_json
```json
{
  "task": "transcribe",
  "language": "en",
  "duration": 10.5,
  "text": "Full transcription text.",
  "segments": [
    {
      "id": 0,
      "seek": 0,
      "start": 0.0,
      "end": 5.0,
      "text": "First segment.",
      "tokens": [50364, 13, 11, 263, 6116],
      "temperature": 0.0,
      "avg_logprob": -0.45,
      "compression_ratio": 1.275,
      "no_speech_prob": 0.1
    }
  ]
}
```

3. text
```
And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

4. srt
```
1
00:00:00,240 --> 00:00:07,839
And so, my fellow Americans, ask not what your country can do for you

2
00:00:07,839 --> 00:00:10,640
ask what you can do for your country.
```

5. vtt
```
WEBVTT

00:00:00.240 --> 00:00:07.839
And so, my fellow Americans, ask not what your country can do for you

00:00:07.839 --> 00:00:10.640
ask what you can do for your country.
```

### Nemotron Labs Unified ASR

Nemotron Labs Unified ASR is a separate selection under **Select Model**. It supports
`language=ru` (or `ru-RU`) and auto-detection when omitted. The first use downloads
the Core ML models for the chosen mode. Batch requests use the full-context encoder.
`stream=true` uses the streaming encoder (160 ms chunk plus 400 ms right context)
and emits incremental text after the file upload. The two encoders can return different text:
the streaming encoder can miss speech that the batch encoder recognizes, including some synthesized speech.
Use the separate WebSocket endpoint for live microphone input. When diarization is requested,
the API returns a single final result.

```sh
curl -fsS http://localhost:12017/v1/audio/transcriptions \
  -F file=@speech.wav -F model=nemotron-labs-unified-asr-0.6b -F language=ru
```

## FluidAudio diarization

Add speaker labels (who is talking) when you use the FluidAudio provider. Diarization is off by default to stay compatible with the OpenAI Whisper API.

How to enable:
- Select the Fluid provider in the menu bar (or pass the Fluid model ID), and
- Add `diarize=true` to your request.

Example:
```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@meeting.wav \
  -F model=parakeet-tdt-0.6b-v3 \
  -F response_format=json \
  -F diarize=true
```

What you get:
- For `response_format=json`, the server adds a `speaker_segments` array:
  ```json
  {
    "text": "Good morning everyone...",
    "speaker_segments": [
      {
        "speaker": "Speaker_1",
        "start": 0.0,
        "end": 4.2,
        "text": "Good morning everyone"
      },
      {
        "speaker": "Speaker_2",
        "start": 4.2,
        "end": 7.8,
        "text": "Morning! Shall we begin?"
      }
    ]
  }
  ```
- For `response_format=verbose_json`, `speaker_segments` is added as well. The existing `segments` field stays unchanged.

Streaming:
- Streaming emits `transcript.text.segment` objects when speaker segments are ready, then `transcript.text.done` with the full text.
- The recommended OpenAI request is `response_format=diarized_json`. The legacy `diarize=true` request option is still accepted.

## Preferences

Toggles available from the menu bar:

- **Launch at Login** — registers WhisperServer as a login item via `SMAppService`, so the server starts automatically when you sign in. You can also revoke this from *System Settings → General → Login Items*.
- **Expose on Local Network** — binds the HTTP server to `0.0.0.0:12017` instead of `localhost`, so other devices on your LAN (phone, another Mac) can reach the API. When enabled, the menu shows the full URL (e.g. `http://192.168.1.42:12017`) and offers a *Copy Server URL* action.
- **Require API Key** — appears under the LAN URL when LAN exposure is on. When enabled, LAN clients must present a bearer token; requests from this Mac (`127.0.0.1` / `::1`) always bypass the check so local tooling keeps working.

### API key authentication

When *Require API Key* is on for the first time, WhisperServer generates a random key (`ws-` prefix + 64 hex chars) and stores it in the macOS Keychain. Clients must send it in the `Authorization` header:

```bash
curl -X POST http://192.168.1.42:12017/v1/audio/transcriptions \
  -H "Authorization: Bearer ws-<your-key>" \
  -F file=@audio.wav
```

The menu exposes two actions while the toggle is on:

- **Copy API Key** — copies the current key to the clipboard.
- **Regenerate API Key…** — replaces the key; any existing clients stop working until they receive the new value. The new key is copied to your clipboard automatically.

Turning *Require API Key* off (or turning LAN exposure off entirely) does not delete the key — it stays in the Keychain so the same key works when you re-enable the toggle.

> On first connection, macOS may show a prompt asking you to allow incoming connections for WhisperServer — that's the macOS Application Firewall, unrelated to the app itself.

## Build from Source
If you want to build WhisperServer yourself:

1. Clone the repository:
```bash
git clone https://github.com/pfrankov/whisper-server.git
cd whisper-server
```

2. Build the vendored TinyASR static library and stage the bundled models for Apple Silicon:
```bash
rustup toolchain install 1.91.1 --profile minimal --target aarch64-apple-darwin
bash scripts/build_tinyasr.sh
```
   To build without network, set `TINYASR_ASSETS_DIR` to a directory with the two original pinned gzip files.
   The project also uses the whisper.cpp SDK at revision `1da4dc82fa7996d4edda05890dca65aeceaafd6d`.
   [The native build workflow](.github/workflows/parakeet-models.yml) records how it is built and packaged.

3. Open the project in Xcode.

4. Select your development team:
   - Click the project in Xcode
   - Select the WhisperServer target
  - Go to "Signing & Capabilities"
  - Choose your team

5. Build and run:
   - Press `Cmd + R` to build and run
   - Or use the menu: Product → Run

### Testing
- Run the app, then run the script: `test_api.sh` (complete API test suite)

### Importing Custom Models
- In the menu bar, open `Select Model` → `Import Whisper Model…`
- Choose a `.bin` model file (optionally add its `.mlmodelc` bundle in the same dialog)
- The model becomes selectable in the menu and is listed in `GET /v1/models`

## License
WhisperServer is [MIT-licensed](LICENSE). The bundled [TinyASR](ThirdParty/TinyASR/UPSTREAM)
and [TinyASR GPU](ThirdParty/TinyASRGPU/UPSTREAM) engines and TinyASR model files use
[Apache 2.0](ThirdParty/TinyASR/LICENSE). See [component notices and source archives](docs/distribution-licensing.md)
for third-party models, data and libraries.

For development, see the [testing guide](TESTING.md) and [platform boundaries](docs/portability.md).
