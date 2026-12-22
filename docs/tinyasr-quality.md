# TinyASR file quality in WhisperServer 3.2.0

[All Mac runs and hashes](tinyasr-quality.csv) · [RTX 4090](tinyasr-4090.md) · [File recognition](tinyasr.md#how-files-run)

We ran the same PCM16 files on one Apple M4 Pro. Both versions used the same bundled
checkpoint, an explicit language and no supplied names, prompts or keywords. Each
recording started with a fresh dictionary. The reference text was only read by
the scorer after recognition.

## Two one-hour files

| Recording | Reference words | 3.1.1 edits | 3.2.0 edits | WER before → after | CLI elapsed before → after |
|---|---:|---:|---:|---:|---:|
| Russian · *An Ordinary Story* | 7,603 | 334 | 318 | 4.39% → 4.18% | 9.19 → 15.64 s |
| English · *White Nights* | 9,315 | 410 | 381 | 4.40% → 4.09% | 8.71 → 14.83 s |

The new decoder made **45 fewer word errors** across the two files. It took
about 70% longer on this Mac. The review now cuts the recording independently,
so it sometimes needs new acoustic context. We reuse the encoder output on
identical windows with unchanged gain. This covered 39.9% of the Russian audio
and 43.5% of the English audio. No additional acoustic model is required.

The Mac timings are medians of three fresh invocations of `transcribe` for each
version and language, including startup, file I/O, model loading and formatting.
We alternated run order. We used the downloaded 3.1.1 console and a local 3.2.0
release build on macOS 27.2 with automatic device selection. Compare these times
only within this column. The separate Windows benchmark times a warmed native engine.

The UTF-8 text of both files matched the [native TinyASR GPU review](https://github.com/pfrankov/tinyasr-gpu/blob/df7487e63df9a671b07ed475ed96ba054b1ee32f/docs/demo-native.md).
The Mac app, CLI, plain file SSE and speaker-labeled output agreed on both recordings.
The Russian recording produced one voice, the English recording two. We checked
that all 16,759 reported word intervals were in order and inside their recordings.
We did not measure alignment against human word timestamps.

The clip in the [release demo](https://github.com/pfrankov/whisper-server/releases/tag/3.2.0)
comes from 12:40 in *White Nights*. The whole hour was transcribed in each case.
The two results read “I heard Saab after Saab” and “I heard sob after sob”.
The Mac menu supplied the default for the new local HTTP request. The video
uses edited captures of the running menu, the actual command and an excerpt
of the returned text. The processing wait is shortened.

## Checks on other recordings

| Input | Files | Reference words | 3.1.1 edits | 3.2.0 edits | WER before → after |
|---|---:|---:|---:|---:|---:|
| FLEURS Russian test, 775 clips | 3 | 15,105 | 901 | 846 | 5.96% → 5.60% |
| FLEURS English test, 647 clips | 2 | 14,573 | 1,353 | 1,243 | 9.28% → 8.53% |
| Four other Russian audiobook hours | 4 | 31,940 | 4,032 | 3,857 | 12.62% → 12.08% |
| All nine files | 9 | 61,618 | 6,286 | 5,946 | 10.20% → 9.65% |

We ran each additional file once per version. Each had fewer errors in this
comparison. The table weights recordings by reference word count. WER is
the total substitutions, deletions and insertions divided by the total
reference words. Text is normalized with NFKC and lowercased, Russian ё is
mapped to е, and punctuation is ignored.

We used the [pinned FLEURS test sets](https://github.com/pfrankov/tinyasr-gpu/blob/df7487e63df9a671b07ed475ed96ba054b1ee32f/docs/optimization/inputs.csv)
in filename order, with no inserted pauses. We closed each file at the first
clip end at or after 3,400 seconds to stay within the server's 128 MiB limit.
The additional book inputs are `hunter`, `belkin`, `nest` and the older Russian
*White Nights* sample from the [window study](https://github.com/pfrankov/tinyasr-gpu/blob/df7487e63df9a671b07ed475ed96ba054b1ee32f/docs/file-windows.md).
These benchmarks cover read speech in two languages. Other recording styles and
languages may behave differently. The [pack smoke test](tinyasr.md#verify-the-catalog)
checks that the file and live engines run for each language code.

## Reproduce the one-hour comparison

Build the [pinned TinyASR GPU checkout](https://github.com/pfrankov/tinyasr-gpu/tree/df7487e63df9a671b07ed475ed96ba054b1ee32f)
with its documented build tools. From that checkout, create a fresh directory
of float WAVs and convert each once for the WhisperServer PCM16 reader.

```sh
npm ci
npm run build
node --experimental-wasm-jspi scripts/benchmark-demo-models.mjs audio wav
for lang in ru en
do
  ffmpeg -v error -i "wav/$lang.wav" -bitexact -map_metadata -1 \
    -c:a pcm_s16le "wav/$lang-16.wav"
done
shasum -a 256 wav/*-16.wav
```

Both WAVs contain 57,600,000 mono samples at 16 kHz. Compare the hashes with
[the measurements](tinyasr-quality.csv). Point `CLI` to the extracted executable.
Keep its model directory beside it. Time only the command and save the result
before reading the reference. Repeat for each build and language.

```sh
export LANG_CODE=en
time "$CLI" transcribe "wav/$LANG_CODE-16.wav" --offline --model tinyasr \
  --language "$LANG_CODE" --format text > transcript.txt

PYTHONPATH=native python3 - <<'PY'
import json, os
from pathlib import Path
from tinyasr_cuda.score import distance, norm
suffix = {"en": "-en", "ru": ""}[os.environ["LANG_CODE"]]
book = json.loads(Path(f"web/example{suffix}.wer.json").read_bytes())
words = [book["vocabulary"][i] for i in book["words"]]
actual = norm(Path("transcript.txt").read_text(encoding="utf-8"))
edits = distance(words, actual)
print(edits, len(words), f"{edits / len(words):.2%}")
PY
```

To compare hashes, remove leading and trailing whitespace from the UTF-8
transcript. Do not normalize case or punctuation for the hash.
