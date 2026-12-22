# TinyASR files, speech packs and speaker labels

WhisperServer 3.2.0 uses the [TinyASR GPU runtime](https://github.com/pfrankov/whisper-server/blob/3.2.0/ThirdParty/TinyASRGPU/UPSTREAM) for finished recordings and the [native TinyASR runtime](https://github.com/pfrankov/whisper-server/blob/3.2.0/ThirdParty/TinyASR/UPSTREAM) for live speech and CPU encoding. The HTTP server and command-line transcriber use the same decoder. Everything runs on the host. Model downloads contain no audio, transcripts, names or vocabulary.

## Start with a recording

In the extracted macOS or Linux console archive, run

```sh
./whisper-server transcribe jfk.wav --language en --offline
./whisper-server transcribe meeting.m4a --model tinyasr --language ru --diarize
./whisper-server serve
```

The menu bar app serves the same endpoint. Send an upload to either server with the [OpenAI Python client](https://developers.openai.com/api/docs/guides/speech-to-text/#speaker-diarization).

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:12017/v1", api_key="local")
with open("meeting.m4a", "rb") as audio:
    result = client.audio.transcriptions.create(
        model="tinyasr", file=audio, language="ru",
        response_format="diarized_json", chunking_strategy="auto",
        extra_body={"keywords": ["PostgreSQL", "SwiftUI"]},
    )

for part in result.segments:
    print(f"{part.start:6.2f}–{part.end:6.2f} {part.speaker}  {part.text.strip()}")
```

Use the API key configured on the server for authenticated LAN access. `tinyasr` and the catalog ID `tinyasr-en-ru-uk` select the same local recognizer. For clients that require an OpenAI file model ID, `gpt-transcribe` and `gpt-4o-transcribe-diarize` route to local TinyASR. These aliases do not contact OpenAI or claim to run its hosted models.

### Recognize specific names

Use `prompt` for newline-separated spellings or supply `keywords[]` as repeated multipart fields. The CLI accepts `--prompt`. Hints bias the decoder toward plausible words and take precedence over automatic ranking. A hint does not force a global replacement. The combined vocabulary accepts at most 512 lines and 64 KiB. Keep each entry within 128 normalized characters and the whole list within 16,384. Oversized lists return HTTP 400 before SSE starts.

The recognizer compares acoustic alternatives with high-confidence words and recent word pairs from the same recording. It uses an additional local [word membership table](https://github.com/pfrankov/whisper-server/blob/3.2.0/ThirdParty/TinyASRGPU/ranking/README.md) for English, Russian, Ukrainian, German and French. Every new request starts with an empty recording dictionary. There is no shared history across users.

### Identify known speakers

The standard speaker response contains `task`, `duration`, `text` and timed `segments`. Each segment has a stable ID within the recording and a speaker label. A single voice receives label A. A plain transcription request leaves speaker detection off. The first speaker request fetches two verified models totaling 29.8 MB. No Python worker is required for TinyASR.

Use up to four pairs of distinct names and reference clips. Each reference must contain 2–10 seconds of clear speech by one person. The server accepts base64 audio data URLs and never fetches a URL supplied as a speaker reference. Unmatched voices receive letters. Matches are estimates intended for labeling a transcript.

```python
from base64 import b64encode
from pathlib import Path

def reference(path):
    return "data:audio/wav;base64," + b64encode(Path(path).read_bytes()).decode("ascii")

with open("meeting.m4a", "rb") as audio:
    with client.audio.transcriptions.create(
        model="tinyasr", file=audio, language="en", stream=True,
        response_format="diarized_json", chunking_strategy="auto",
        extra_body={
            "known_speaker_names": ["Sam", "Lee"],
            "known_speaker_references": [reference("sam.wav"), reference("lee.wav")],
        },
    ) as events:
        for event in events:
            if event.type == "transcript.text.segment":
                print(event.start, event.speaker, event.text)
```

For direct multipart requests, repeat `known_speaker_names[]` and `known_speaker_references[]` in matching order. The model finds local voices in overlapping ten-second windows while ASR runs. It clusters across the recording and assigns words by time overlap. It never re-transcribes individual turns. Simultaneous speech remains a single text stream.

With speaker labels, the stream waits for the recording-wide grouping. Each `transcript.text.delta` references a `segment_id`, followed by a finalized `transcript.text.segment` with the matching `id` and `speaker`. Consume one representation of the text to avoid displaying it twice. A successful stream ends with one `transcript.text.done`. If there are words but no reliable turns, the text is preserved and `speaker_segments_status` is `unavailable`. The native microphone WebSocket and OpenAI Realtime transcription keep their separate live event formats.

For the WhisperServer extension, use `diarize=true` with `json` or non-streaming `verbose_json` to receive `speaker_segments`. For individual word times use `response_format=verbose_json` and `timestamp_granularities[]=word` without diarization. You can also request `segment` in a second field. Timestamps are estimates. Only automatic chunking is supported.

### Live speaker labels

On the native microphone WebSocket, use `diarize=true` or `response_format=diarized_json` with TinyASR.
For example, connect to `ws://localhost:12017/v1/audio/transcriptions/live?language=ru&diarize=true`.
Check `/v1/audio/transcriptions/status?mode=live&model=tinyasr&language=ru&diarize=true` for local availability.
Wait for `ready` before sending mono PCM16LE at 16 kHz. The first connection may download the same speaker models as a file request.

The normal `partial` and `commit` events still carry the transcript. A `speakers` event in the same `events` array updates a separate list of labeled segments for committed words. Keep the first `from` entries and replace the remainder with `segments`. The array may be empty. Prepare to revise provisional labels as more voices arrive. Do not append labeled text to the plain transcript.

```js
const segments = [];
function onTranscript(message) {
  for (const event of message.events) {
    if (event.type !== "speakers") continue;
    segments.splice(event.from, segments.length - event.from, ...event.segments);
    if (event.final) console.log(segments);
  }
}
```

Each segment has the same fields as a `transcript.text.segment` file event. After sending `{"type":"finish"}` for a nonempty recording, expect a final speaker update followed by `end`. If no voice is found the segments are empty and the original commits remain available. The recognizer keeps only the current overlap of raw audio for speaker analysis. It reuses completed observations and does not replay the recording at the end. A session can last up to 10 minutes.

Named speaker references are available on uploaded files. The [OpenAI Realtime subset](openai-realtime-transcription.md) remains a separate, final-only transcription protocol.

## Language selection and storage

The [catalog](https://github.com/pfrankov/whisper-server/blob/3.2.0/ThirdParty/TinyASRGPU/checkpoint.json) covers 94 language and script codes in 37 packs. The bundled pack includes English, Russian and Ukrainian. With no language hint, file recognition uses TinyLID and the bundled recognizer to choose among those three. Specify `language` for other languages. For several candidate languages use `languages[]` in place of `language`. Language variants sharing a pack use the same download. A language list guides file recognition. Live sessions take a single language code or use the bundled multilingual mode.

```sh
curl -fsS http://localhost:12017/v1/audio/transcriptions \
  -F file=@meeting.wav -F model=tinyasr \
  -F 'languages[]=en' -F 'languages[]=fr' \
  -F 'keywords[]=SwiftUI' -F 'keywords[]=PostgreSQL'

curl -fsS 'http://localhost:12017/v1/audio/transcriptions/status?model=tinyasr&language=de&diarize=true'
```

The console stores optional packs and speaker models in `--models` or the adjacent `TinyASRModels` directory. The desktop app uses `TinyASRModels` inside its Application Support directory. Language archives are verified against the pinned compressed and uncompressed SHA-256 digests. Status is read-only. Run the wanted combination online once before using `--offline`.

## How files run

- The draft uses a single path and windows of up to 20 seconds. The review finds new quiet cuts up to 24 seconds apart and keeps up to five candidate paths. Duration models drop weak paths early. The two passes share an encoder result only when their sample ranges and gain match.
- Russian and Ukrainian use a 200 ms quiet-cut search window. Other languages use 120 ms. A mixed-language file that needs a new language probe for each window stays within the 16 seconds covered by that probe.
- The decoder aligns the review to the draft with word anchors and timestamps. It keeps well-supported speech that would otherwise disappear, checks a bounded set of disputed cuts with short clips, and uses evidence from this recording to review spelling. Files need no new weights, cloud service, or quality setting.
- With the default settings, short clips use native CPU encoding. Longer recordings with a stable language can use Metal on Apple Silicon or Vulkan on Linux. Available devices, the chosen language, batch size, and local CPU work affect throughput. The server reports the actual file backend on the status endpoint.
- Plain file SSE plans both grids across the complete file. It reviews the first boundary with its neighbour before sending text. Subsequent groups retain the right side of the last boundary. Sent deltas are final. A name first confirmed much later can improve an earlier word in a full response, while SSE leaves already delivered words intact.
- Speaker analysis runs in parallel and assigns labels to the same words after recognition. Speaker changes do not move the ASR cuts. The microphone uses its own live decoder and can revise its draft until a commit.

See [quality and speed on the same inputs](tinyasr-quality.md). To try the menu bar workflow, choose **Select Model → TinyASR**. Run `curl -fsS localhost:12017/v1/models | jq -r .defaults.batch` and look for `tinyasr-en-ru-uk`. Send a file without a `model` field to use this default.

## Choose a file backend

The 3.2.0 console includes device selection for `serve` and `transcribe`. The Linux build includes CUDA support. From a [source build](portability.md), run

```sh
.build/headless/whisper-server transcribe meeting.wav --language en --tinyasr-backend cuda
.build/headless/whisper-server serve --tinyasr-backend cuda
```

| Value | File processing |
| --- | --- |
| `auto` | Default. Uses the existing Metal or Vulkan policy for long recordings and CPU for short clips. |
| `cpu` | Keeps TinyASR file recognition on the CPU. |
| `metal` | Requires Apple Metal. |
| `vulkan` | Requires a hardware Vulkan adapter. |
| `cuda` | Requires NVIDIA device 0 with compute capability 7.5 or newer and CUDA 12 libraries. |

On Linux make the driver, `libnvrtc.so.12`, the matching NVRTC builtins and `libcublas.so.12` visible to the dynamic loader. No Python process or CUDA compiler executable is needed for TinyASR. Compilation of the embedded kernels happens on first use. The process keeps the compiled code when it releases the idle model.

An explicit choice also applies to short files and file SSE. If it cannot be honored, the request fails. The HTTP request schema, live CPU decoder, speaker analysis and other models keep their existing behavior. To check the actual device after a request, use the status endpoint while the model is resident.

```sh
curl -fsS http://127.0.0.1:12017/v1/audio/transcriptions -F model=tinyasr -F language=en -F file=@jfk.wav
curl -fsS 'http://127.0.0.1:12017/v1/audio/transcriptions/status?model=tinyasr&mode=batch'
```

The CUDA response reports `"device":"gpu"` and `"backend":"cuda"`. See [matched CUDA and Vulkan measurements](tinyasr-4090.md) for timings with the same recording and settings.

## Verify the catalog

Run `./scripts/build_headless.sh --test` for the bundled file and live paths. To exercise every pack, use a checkout of [the pinned TinyASR revision](https://github.com/dkaraush/tinyasr/tree/fe093cb214523821999dc66caca0a5ba0d87c07e) with the model blobs available.

```sh
python3 scripts/test_tinyasr_packs.py .build/headless/whisper-server \
  .build/headless/TinyASRModels /path/to/tinyasr
```

The check verifies all compressed and uncompressed weights. It sends a short public WAV through the file API and microphone WebSocket for every code, one pack at a time. The shared sample tests compatibility. Accuracy measurements require separate native-language recordings with transcripts.

## Measurements on Apple M4 Pro

For current results, see [3.2.0 measured against 3.1.1](tinyasr-quality.md).

### Historical 3.1.0 and 3.1.1 measurements

This comparison uses the released macOS 3.1.0 console and a local release build of 3.1.1 on the same Mac. Each server received the same 16 kHz mono PCM16 WAVs with `model=tinyasr` and `language=ru`. The tests used no prompts, manual corrections, known voices or speaker labels. The timer covers the local HTTP request and response, including the upload, decoding and JSON output. It excludes server startup and network downloads. Each server received one short warm-up request.

| Input | 3.1.0 elapsed | 3.1.1 elapsed | 3.1.0 WER | 3.1.1 WER |
| --- | ---: | ---: | ---: | ---: |
| [One-hour Russian audiobook](https://github.com/pfrankov/tinyasr-gpu/blob/9c158aea2d05578759689df38759480dd133b232/NOTICE.md#one-hour-recordings) | 40.19 s | **9.19 s** | 4.62% | **4.39%** |
| [FLEURS ru_ru/test](https://huggingface.co/datasets/google/fleurs), 775 separate requests | 73.46 s | 73.83 s | 5.91% | **5.69%** |

The hour is the median of three runs per version. The 3.1.0 CPU runs took 40.175, 40.186 and 40.230 seconds. The 3.1.1 Metal runs took 9.385, 9.188 and 9.168 seconds. That is a **4.37× speedup** and about 392× real time. The three transcripts were identical within each version. The file contained 7,603 reference words. Errors fell from 351 to 334.

Short recordings use the CPU. The table shows the total request time on one pass through each clip. Errors fell from 893 to 859 over 15,105 reference words. The new build made fewer errors on 63 clips, more on 37 and the same number on 675. The 0.5% time difference is too small to support a short-clip speed claim.

[Per-input hashes, timings and errors](https://github.com/pfrankov/whisper-server/blob/3.1.1/docs/tinyasr-ru.csv) use the same [scoring rules](https://github.com/pfrankov/tinyasr-gpu/blob/9c158aea2d05578759689df38759480dd133b232/native/tinyasr_cuda/score.py) for both versions. Each whole audiobook is scored once. For FLEURS, sum the edits per clip and divide by the total reference words. Punctuation and case are ignored, Russian ё and е compare equal, and digits stay distinct from spelled numbers. These recordings contain read speech. Meeting quality and hardware speed can differ.
