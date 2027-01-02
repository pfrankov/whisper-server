# TinyASR files, speech packs and speaker labels

WhisperServer uses the [TinyASR GPU runtime](https://github.com/pfrankov/whisper-server/blob/main/ThirdParty/TinyASRGPU/UPSTREAM) for finished recordings and the [native TinyASR runtime](https://github.com/pfrankov/whisper-server/blob/main/ThirdParty/TinyASR/UPSTREAM) for live speech and CPU encoding. The HTTP server and command-line transcriber use the same decoder. Everything runs on the host. Model downloads contain no audio, transcripts, names or vocabulary.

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

### Choose a file profile

- **Quality** (`tinyasr`) reviews uncertain words with up to five candidate paths. This is the TinyASR menu choice and the console default.
- **Fast** (`tinyasr-fast`) decodes once. It skips automatic spelling, history-based ranking and the second acoustic pass. It accepts the same explicit vocabulary and speaker options.

Select either model with `--model` in `transcribe` or `serve`, or send `model=tinyasr-fast` on a file request. The default for live audio stays `tinyasr`. Fast accepts uploaded files and file SSE. It uses the same speech packs as Quality.

### Recognize specific names

Use `prompt` for newline-separated spellings or supply `keywords[]` as repeated multipart fields. The CLI accepts `--prompt`. Hints bias the decoder toward plausible words and take precedence over automatic ranking. A hint does not force a global replacement. The combined vocabulary accepts at most 512 lines and 64 KiB. Keep each entry within 128 normalized characters and the whole list within 16,384. Oversized lists return HTTP 400 before SSE starts.

Quality compares acoustic alternatives with high-confidence words and recent word pairs from the same recording. It uses an additional local [word membership table](https://github.com/pfrankov/whisper-server/blob/main/ThirdParty/TinyASRGPU/ranking/README.md) for English, Russian, Ukrainian, German and French. Every new request starts with an empty recording dictionary. There is no shared history across users.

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

The [catalog](https://github.com/pfrankov/whisper-server/blob/main/ThirdParty/TinyASRGPU/checkpoint.json) covers 94 language and script codes in 38 packs. New releases bundle the dedicated English checkpoint (TinyASR 0.2.0) and the original English/Russian/Ukrainian checkpoint. With no language hint, file recognition uses TinyLID and chooses English, Russian or Ukrainian; English files use the dedicated checkpoint. Specify `language` for other languages. For several candidate languages use `languages[]` in place of `language`. Language variants sharing a pack use the same download. A language list guides file recognition. Explicit English live sessions use the dedicated model and restore punctuation on committed text. Automatic multilingual live sessions retain the original shared checkpoint so they can revise the language during an utterance without changing models. The public model IDs and language codes are unchanged.

```sh
curl -fsS http://localhost:12017/v1/audio/transcriptions \
  -F file=@meeting.wav -F model=tinyasr \
  -F 'languages[]=en' -F 'languages[]=fr' \
  -F 'keywords[]=SwiftUI' -F 'keywords[]=PostgreSQL'

curl -fsS 'http://localhost:12017/v1/audio/transcriptions/status?model=tinyasr&language=de&diarize=true'
```

The console stores optional packs and speaker models in `--models` or the adjacent `TinyASRModels` directory. The desktop app uses `TinyASRModels` inside its Application Support directory. Language archives are verified against the pinned compressed and uncompressed SHA-256 digests. Status is read-only. The packaged English model works offline; other optional checkpoints are automatically downloaded on first use and then reused.

## How files run

TinyASR finds quiet cuts up to 20 seconds apart. Russian and Ukrainian use a 200 ms search window. Other languages use 120 ms. A mixed-language input stays within the 16 seconds of each language probe.

**Quality** makes a second set of cuts up to 24 seconds apart. The two searches share an encoder result whenever the samples and gain match. TinyASR aligns the words, checks disputed boundaries and ranks candidates using evidence from this recording. On CUDA, the CPU prepares review features while the GPU decodes the draft.

**Fast** uses a single greedy path. Russian and Ukrainian use overlapping 25 ms analysis frames at most 20 ms apart. The new English checkpoint and other speech packs use their native 10 ms frame advance. The compact CUDA encoder transfers audio while processing the preceding group, extracts features on the GPU and uses FP16 matrices with FP32 accumulation.

File SSE commits text in groups. Quality reviews the first boundary before sending a delta. A CUDA Fast group can contain up to 256 windows, so a short recording may finish before the first text arrives. Completed deltas stay fixed. The live microphone decoder has its own state.

Speaker analysis runs alongside recognition and assigns labels afterwards. Speaker changes leave the acoustic cuts intact.

## Measure your recording

Run these commands in the extracted console directory. Replace `hour.wav` with your recording. Use `metal` on Apple Silicon or `cuda` on Linux with an NVIDIA GPU.

```sh
device=cuda
for model in tinyasr-fast tinyasr
do
  ./whisper-server transcribe hour.wav --language en --offline \
    --model "$model" --tinyasr-backend "$device" --benchmark 3 \
    > "$model.txt" 2> "$model.json"
done
```

The CLI warms each model once and measures 1–9 complete transcriptions from decoded samples to text. It checks that every transcript and device match the warm-up. The JSON shows the median in seconds (`median_s`) and audio duration divided by that median (`realtime_x`). Model loading, container decoding, speaker analysis and writing output are outside the timer. CUDA also reports `encoder_s`, `greedy_s`, `beam_s` and their sum (`model_s`). Only `realtime_x` measures the whole recognizer.

The historical demo used the previous multilingual checkpoint for English and [three timed CLI runs per profile](tinyasr-runs.csv) on a MacBook Pro with an M4 Pro (Metal) and an RTX 4090 PC (Linux CLI under WSL2, CUDA). Both received the same mono PCM16 WAV at 16 kHz. The table shows the median recognition time. WER counts substitutions, omissions and insertions relative to the original text. Lower is better.

To reproduce the demo, [prepare the two recordings](https://github.com/pfrankov/tinyasr-gpu/blob/main/docs/demo-native.md#time-tinyasr-alone) and use `en-16.wav` or `ru-16.wav` with the matching language. The reference books are used only for scoring.

## Choose a file backend

Set `--tinyasr-backend` on `serve` or `transcribe`. From a [source build](portability.md), run

```sh
.build/headless/whisper-server transcribe meeting.wav --language en --tinyasr-backend cuda
.build/headless/whisper-server serve --tinyasr-backend cuda
```

The default `auto` uses Metal or Vulkan for long recordings and CPU for short clips. Choose `cpu`, `metal`, `vulkan` or `cuda` to require a specific backend. CUDA requires NVIDIA device 0 with compute capability 7.5 or newer and CUDA 12 libraries.

On Linux make the driver, `libnvrtc.so.12`, the matching NVRTC builtins and `libcublas.so.12` visible to the dynamic loader. No Python process or CUDA compiler executable is needed for TinyASR. Compilation of the embedded kernels happens on first use. The process keeps the compiled code when it releases the idle model.

An explicit choice also applies to short files and file SSE. If it cannot be honored, the request fails. The HTTP request schema, live CPU decoder, speaker analysis and other models keep their existing behavior. To check the actual device after a request, use the status endpoint while the model is resident.

```sh
curl -fsS http://127.0.0.1:12017/v1/audio/transcriptions -F model=tinyasr -F language=en -F file=@jfk.wav
curl -fsS 'http://127.0.0.1:12017/v1/audio/transcriptions/status?model=tinyasr&mode=batch'
```

The CUDA response reports `"device":"gpu"` and `"backend":"cuda"`. Query the model you used, including `tinyasr-fast` for Fast.

## Verify the catalog

Run `./scripts/build_headless.sh --test` for the bundled file and live paths. To exercise every pack, use a checkout of [the pinned TinyASR revision](https://github.com/dkaraush/tinyasr/tree/1aeee83863b9fd795a8b994965d379735dfdab67) with the model blobs available.

```sh
python3 scripts/test_tinyasr_packs.py .build/headless/whisper-server \
  .build/headless/TinyASRModels /path/to/tinyasr
```

The check verifies all compressed and uncompressed weights. It sends a short public WAV through the file API and microphone WebSocket for every code, one pack at a time. The shared sample tests compatibility. Accuracy measurements require separate native-language recordings with transcripts.
