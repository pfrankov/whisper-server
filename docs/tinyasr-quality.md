# TinyASR file quality and local HTTP time

[Individual HTTP requests](tinyasr-http.csv) · [CLI runs and hashes](tinyasr-quality.csv) · [CUDA and Vulkan](tinyasr-4090.md)

## Two one-hour files

Both machines received the same 16 kHz mono PCM16 files and the same language
code. No prompts, reference words or personal vocabulary were supplied. Each
file built its own dictionary. The scorer read the reference after recognition.

| Recording | Edits / words | WER | Metal · M4 Pro | CUDA · RTX 4090 |
|---|---:|---:|---:|---:|
| Russian · *An Ordinary Story* | 318 / 7,603 | 4.18% | 15.62 s | 2.71 s |
| English · *White Nights* | 381 / 9,315 | 4.09% | 14.80 s | 2.48 s |

Each time is the median of three local HTTP requests after a full warm-up
on the same file. We timed from sending the prepared multipart body through
receiving the complete JSON response, including the 115 MB upload. The client
ran on the server machine. We selected the backend explicitly and checked
`/v1/audio/transcriptions/status` after each request. The Mac used the macOS
console. The PC ran the Linux console under WSL2 with Ubuntu 26.04 runtime
libraries. The [CSV](tinyasr-http.csv) also records the first request for each
language and one SSE request separately.

The CLI, HTTP response, streamed text and speaker-labeled transcripts matched on
these recordings. The Russian recording yielded one speaker, the English recording
two. All 16,759 word intervals were ordered and inside their files. Human word
alignment was not evaluated.

The independent CLI benchmark starts a new process with automatic device
selection on the M4 Pro. Its median times were 15.64 s and 14.83 s, respectively.
They include startup, reading the WAV, loading the model and formatting the output.
See the [separate engine benchmark](tinyasr-4090.md) for native timing with PCM in memory.

## Checks on other recordings

| Input | Files | Edits / words | WER |
|---|---:|---:|---:|
| FLEURS Russian test, 775 clips | 3 | 846 / 15,105 | 5.60% |
| FLEURS English test, 647 clips | 2 | 1,243 / 14,573 | 8.53% |
| Four other Russian audiobook hours | 4 | 3,857 / 31,940 | 12.08% |
| All nine files | 9 | 5,946 / 61,618 | 9.65% |

We ran each additional file once on the Mac. WER is the total substitutions,
deletions and insertions divided by the number of reference words. We normalize
with NFKC, lowercase, map Russian ё to е and ignore punctuation.

We used the [pinned FLEURS test sets](https://github.com/pfrankov/tinyasr-gpu/blob/df7487e63df9a671b07ed475ed96ba054b1ee32f/docs/optimization/inputs.csv)
in filename order, with no inserted pauses. We closed each file at the first
clip end at or after 3,400 seconds to stay within the server's 128 MiB limit.
The additional book inputs are `hunter`, `belkin`, `nest` and the Russian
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
before reading the reference. Repeat for each language.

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
