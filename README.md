# WhisperServer for macOS

<img src="https://github.com/user-attachments/assets/bf882d55-f1f6-4765-9124-e2cb351eabe0" alt="Demo" width="500"/>

_No speedup. MacBook Pro 13, M2, 16 GB._

WhisperServer is a lightweight macOS menu bar app that runs in the background.  
It exposes a local HTTP server compatible with the OpenAI Whisper API for audio transcription.

<img width="506" alt="menu bar demo" src="https://github.com/user-attachments/assets/7470e00a-3bc6-4cd3-ab95-d45606393954" />

## Key features
- Local HTTP server compatible with the OpenAI Whisper API
- Menu bar application (no Dock icon)
- Streaming via Server‑Sent Events (SSE) with automatic chunked fallback
- Automatic VAD-based chunking for Whisper models to prevent repeated text in long audio files — a common issue with standard whisper.cpp
- Automatically downloads models on first use
- Fast, high‑quality quantized models
- Parakeet model can transcribe ~1 hour of audio in about 1 minute

## Requirements
- macOS 14.6 or newer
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

### Supported parameters
| Parameter        | Description                        | Values                              | Required |
|------------------|------------------------------------|-------------------------------------|----------|
| file             | Audio file                         | wav, mp3, m4a                       | yes      |
| model            | Model to use                       | model ID                            | no       |
| prompt           | Guide style/tone (Whisper)         | string                              | no       |
| response_format  | Output format                      | json, text, srt, vtt, verbose_json  | no       |
| language         | Input language (ISO 639‑1)         | 2‑letter code                       | no       |
| diarize          | Enable Fluid speaker diarization   | true, false (default false)         | no       |
| stream           | Enable streaming (SSE or chunked)  | true, false                         | no       |

### Models
| Model | Languages | Best for |
|--------------------------|----------------|---------------------------------------|
| `parakeet-tdt-0.6b-v3` | Multilingual (25 European languages) | Fast batch transcription and diarization |
| `parakeet-tdt-0.6b-v2` | English | English-only batch transcription and diarization |
| `nemotron-speech-streaming-en-0.6b` | English | Low-latency streaming |
| `nemotron-3.5-asr-streaming-multilingual-0.6b` | Multilingual | Low-latency multilingual streaming |
| `nemotron-labs-unified-asr-0.6b` | 25 European languages | Batch and incremental Core ML transcription (including Russian) |
| `cohere-transcribe-2.0-nano` | 14 languages; no Russian | Compact on-device batch transcription (~0.51 GB) |
| `cohere-transcribe-2.0` | 14 languages; no Russian | Full-precision on-device batch transcription (~4.0 GB) |
| `tinyasr-en-ru-uk` | English, Russian, Ukrainian | Compact CPU model with incremental committed text |
| `tiny-q5_1` | Multilingual | Fast Whisper transcription |
| `large-v3-turbo-q5_0` | Multilingual | Balanced Whisper quality and speed |
| `medium-q5_0` | Multilingual | Higher-quality Whisper transcription |

Select Parakeet v2 in the menu or pass `model=parakeet-tdt-0.6b-v2`. Parakeet v3 remains the default Fluid model; `default` and `fluid-default` still resolve to v3. The two versions use separate caches.

Models are downloaded on first use and cached locally. For the multilingual Nemotron model, pass `language` as an ISO 639-1 code such as `en`, `de`, or `ru`; locale forms such as `de-DE` are also accepted. If omitted, the model uses automatic language selection. The English Nemotron model always transcribes as English.

An optional local [GigaAM v4 RNN-T setup](docs/gigaam.md) adds Russian/English ONNX transcription without changing the default model.

Select TinyASR in the menu or pass `model=tinyasr-en-ru-uk` (`tinyasr` is an alias).
The engine and verified English, Russian and Ukrainian models ship inside the app (~39 MiB of
uncompressed resources). TinyASR works offline on first use and preloads in the background.
Omit `language` for automatic selection, or choose `en`, `ru`, or `uk` for the fastest recognition.
TinyASR supports all batch formats and text/JSON streaming, without speaker diarization.

It emits committed text pieces after the upload, not revisable live microphone hypotheses.
Selecting a model is optional; existing selections and defaults are unchanged.

Both [Cohere Transcribe 2 models](https://github.com/FluidInference/FluidAudio/releases/tag/v0.18.6)
are optional on Apple Silicon with macOS 15 or later. They download on first selection
or request, then run locally. Send a file up to 10 minutes long with `response_format=json`
or `text`; omit `language` for auto detection. For either model, `stream=false` (the default)
returns an ordinary response; `stream=true` uses the existing streaming response contract.
Cohere emits one transcript chunk after processing the uploaded file. To send audio and receive
text concurrently, use the WebSocket below with the same `model` ID. On JSON file requests,
`diarize=true` adds `speaker_segments` with speaker IDs, turn times and text, including with
`stream=true`. These are generated by the shared FluidAudio diarizer and Cohere decoding per turn;
they are not word timestamps or live speaker labels. If the speaker pass fails, the transcript is
returned with an empty `speaker_segments` array. Cohere does not support subtitle formats
or prompts. For Russian, use TinyASR or a multilingual model that supports Russian.

**Speaker labels and streaming are separate options.** On uploaded files, Parakeet v2/v3
and all three Nemotron variants support `diarize=true` on JSON responses (including
`verbose_json`) and on streamed JSON. Cohere supports speaker labels on JSON, including
streamed JSON. With diarization enabled, the server returns the labels with the final
transcript, not as live speaker changes. Whisper, TinyASR and GigaAM do not provide
speaker labels. The bidirectional WebSocket does not currently return speaker labels.

#### Live audio input

Connect to `ws://localhost:12017/v1/audio/transcriptions/live?language=en`.
Unlike the multipart endpoint, the WebSocket carries audio and text in both
directions at the same time. If `model` is omitted, it still uses TinyASR
(`en`, `ru`, `uk` or `auto`), independent of the menu's batch selection.

Cohere live uses local voice activity detection and ordinary Cohere inference on
bounded utterances. It returns revisable snapshots while PCM is still arriving
and commits text at pauses or a window limit, with at most one tentative decode per utterance. It does not have a native
incremental encoder and does not reprocess already committed audio.

Other models can be selected explicitly:

| `model` | Before connecting |
| --- | --- |
| `cohere-transcribe-2.0-nano` / `cohere-transcribe-2.0` | Select or run an ordinary multipart request first. Use a supported language or `auto`. |
| `nemotron-labs-unified-asr-0.6b` | Run an ordinary multipart request with this model and `stream=true` to prepare its separate streaming encoder. Use an explicit language when known. |
| `nemotron-speech-streaming-en-0.6b` | Prepare the model via an ordinary multipart request. English only. |
| `nemotron-3.5-asr-streaming-multilingual-0.6b` | Prepare the model via an ordinary multipart request with the same language. |
| `gigaam-v4-rnnt` | Run the [local GigaAM worker](docs/gigaam.md) from this version. Russian and English are recognized automatically. |

`GET /v1/models` distinguishes live capability (`supports_live_streaming`) from
streamed responses to an uploaded file (`supports_streaming`). Live connections
do not initiate a model download. Missing preparation returns HTTP 503; supported
models can also be cold and need a moment to load before `ready`.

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
Limits: 4 live sessions in total, at most 1 non-TinyASR session, 8 KiB per binary
message (an even number of bytes), 10 s of queued audio, 20 s without client messages
once ready, and 10 minutes of audio per connection. The multipart API is unchanged.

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

## Streaming support

WhisperServer supports real‑time streaming with automatic protocol detection. Note: timestamped streaming (srt, vtt, verbose_json) requires the Whisper provider; the Fluid provider streams text/JSON only.

### Server‑Sent Events (SSE)
If the client sends the header `Accept: text/event-stream`, the server uses SSE:

```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -H "Accept: text/event-stream" \
  -F file=@audio.wav \
  -F stream=true \
  --no-buffer
```

Response format:
```
data: First transcribed segment
data:

data: Second transcribed segment
data:

event: end
data:
```

### Chunked response
If SSE isn’t supported, the server falls back to HTTP chunked transfer encoding:

```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F stream=true \
  --no-buffer
```

### Nemotron Labs Unified ASR

Nemotron Labs Unified ASR is a separate selection under **Select Model**. It supports
`language=ru` (or `ru-RU`) and auto-detection when omitted. The first use downloads
the Core ML models for the chosen mode. Batch requests use the full-context encoder.
`stream=true` uses the streaming encoder (160 ms chunk plus 400 ms right context)
and emits incremental text after the file upload; it does not accept live microphone
input. When diarization is requested, the API returns a single final result.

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
- Streaming sends one JSON chunk with `speaker_segments` when diarization completes.
- Then the standard `end` event is sent.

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
The combined app with TinyASR is distributed under [GPL-3.0-or-later](ThirdParty/TinyASR/LICENSE).
Existing WhisperServer code remains available separately under the [MIT license](LICENSE).
See [component notices and corresponding source](docs/distribution-licensing.md) for what applies to each part.
