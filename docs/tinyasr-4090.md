# TinyASR on one RTX 4090

On December 20, 2026, CUDA processed an hour of Russian speech **2.16× as fast as Vulkan** with the normal queues. With both queues limited to 48 windows, the speedup was **1.49×**. The first call was slightly faster on Vulkan once device initialization was included.

## Native engine on Windows

The [comparison executable](https://github.com/pfrankov/whisper-server/blob/main/ThirdParty/TinyASRGPU/examples/compare.rs) runs both backends in one Windows process. It calls the same Rust file engine as the Swift console. The PC had a GeForce RTX 4090 (24,564 MiB), an Intel Core i7-11700KF and NVIDIA driver 581.29. The CUDA libraries came from Toolkit 12.1. The measurement starts at `Engine::begin` with decoded mono audio in memory and ends after the last ranked, timed result. It includes window selection, audio processing, encoder, greedy search, beam 4, local vocabulary updates, ranking and missing-speech checks. File reads, setup, hashing and scoring are outside the timer.

| Queue | Backend | Batches | Median | Range | Real time |
|---|---|---:|---:|---:|---:|
| Device default | CUDA | 2 | 1.310 s | 1.297–1.321 s | 2,748× |
| Device default | Vulkan | 6 | 2.825 s | 2.811–2.836 s | 1,274× |
| 48 windows | CUDA | 6 | 1.888 s | 1.877–1.906 s | 1,907× |
| 48 windows | Vulkan | 6 | 2.823 s | 2.807–2.833 s | 1,275× |

Each comparison warmed both devices once on the entire file and then measured eight rounds per backend, reversing the order on alternate rounds. CUDA can process up to 144 windows per readback. Vulkan uses up to 48 for beam search. Both process the same 275 windows in recording order. CUDA setup took 2.043 s and its first recognition took 1.330 s. Vulkan took 0.307 s and 2.879 s respectively. These are first calls in a new process with the driver cache available. [All timings](tinyasr-4090.csv) include initialization and warm-ups in separate rows.

All 32 measured transcripts matched byte for byte. They had identical segment boundaries and 7,580 timed words after rounding to the 16 kHz sample grid. **334 edits / 7,603 reference words = 4.393% WER.** Each call started with an empty prompt and learned its own vocabulary. A separate diagnostic run saw the ranker choose alternatives in 22 draft windows and seven beam windows on each backend. These counts are decisions in the two passes. Some leave WER unchanged. The book was only used to score completed output.

| Object | SHA-256 |
|---|---|
| 3,600 s PCM16 WAV | `3dcadcf3a7077c74f4111c9563910b77de3559477e1753e78e595167e483d5fc` |
| en-ru-uk.tzf | `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69` |
| UTF-8 transcript | `2d56c20ee8ac22864403b973201e2ebeb004b428615db9bd2e4ebc1d4a5b13b7` |
| Segment and word timeline | `64d5ee50a824fa5cd9b029307dd3bc0faf43ce79c4f980de709e0f3522fd981b` |

## Console and HTTP on Linux

The Linux Swift console ran separately in Ubuntu 24.04 on WSL2 with CUDA 12.8 libraries on that PC. The first loopback HTTP request took **4.158 s**. Three more requests took **1.981, 1.985 and 2.030 s**. These times include the 115 MB multipart upload, audio reader and JSON response. The text matched the direct engine and the improved browser demo. The status endpoint and model list reported CUDA. English file streaming and word timings also passed. WSL exposed only a software Vulkan adapter, so the two-backend comparison above used native Windows. There is no HTTP Vulkan time in this table.

## Reproduce the comparison

Use the same Windows machine for both backends. Install the NVIDIA driver, make CUDA 12 cuBLAS and NVRTC DLLs available on `PATH`, and install the Rust MSVC toolchain and Python 3. The Windows target here is the engine benchmark. The [full console](portability.md) builds on Linux and macOS.

To obtain the identical WAV, build [TinyASR GPU at this revision](https://github.com/pfrankov/tinyasr-gpu/tree/538d2f5a259f41d1b1853dcf3cb66a11259fb2d3) with `npm ci` and `npm run build`. Run this from that checkout in a POSIX shell with Node 24.16.0. The WASM decoder and player quantization reproduce the WAV used for the [Mac measurement](tinyasr.md#measurements-on-apple-m4-pro).

```sh
node --experimental-wasm-jspi --input-type=module <<'JS'
import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import init, { AudioFile } from './dist/tinyasr.js';
import { playbackPart, playbackWave } from './dist/soundtrack.js';
await init({module_or_path: await readFile('dist/tinyasr_bg.wasm')});
const bytes = new Uint8Array(await readFile('web/example.opus'));
const file = await AudioFile.open({read: async (a,b) => bytes.subarray(a,b)}, bytes.length, 'ru', 1);
const parts = [];
try {
  for (let x; (x = await file.next_pcm()); ) parts.push(playbackPart(x));
} finally { file.free(); }
const wav = new Uint8Array(await playbackWave(parts).arrayBuffer());
const sha = createHash('sha256').update(wav).digest('hex');
if (sha !== '3dcadcf3a7077c74f4111c9563910b77de3559477e1753e78e595167e483d5fc') throw Error(sha);
await writeFile('hour.wav', wav, {flag:'wx'});
JS
```

Copy the WAV to the WhisperServer checkout. From that checkout run the following in PowerShell. Downloading weights and building happen before the benchmark. The report includes one transcript per device. Use a public file if you plan to share it.

```powershell
python scripts/prepare_rust.py
python scripts/prepare_tinyasr_assets.py .build/models
cargo build --locked --release --manifest-path ThirdParty/TinyASRGPU/Cargo.toml --example compare
$exe = ".\ThirdParty\target\release\examples\compare.exe"
$model = ".\.build\models\en-ru-uk.tzf"
cmd.exe /d /c "$exe vulkan,cuda $model hour.wav ru 8 > default.jsonl"
if ($LASTEXITCODE) { throw "The default comparison failed" }
$env:TINYASR_COMPARE_WINDOWS = "48"
try {
    cmd.exe /d /c "$exe cuda,vulkan $model hour.wav ru 8 > matched.jsonl"
    if ($LASTEXITCODE) { throw "The matched comparison failed" }
} finally {
    Remove-Item Env:TINYASR_COMPARE_WINDOWS
}
```

The runner accepts a standard 44-byte header, mono 16 kHz signed PCM16 and up to two hours of audio. An optional last argument supplies a UTF-8 terms file for a separate dictionary check. It refuses to time a different backend from the one requested and rejects inconsistent output across runs.

Score each saved transcript independently from the TinyASR GPU checkout. Set `REPORT` to a JSONL path and run the following with its Python environment. Repeat for the other report.

```python
import json, os
from pathlib import Path
import sys
sys.path.insert(0, 'native')
from tinyasr_cuda.score import distance, norm

r = json.loads(Path('web/example.wer.json').read_text(encoding='utf-8'))
words = [r['vocabulary'][i] for i in r['words']]
for line in Path(os.environ['REPORT']).read_text(encoding='utf-8').splitlines():
    row = json.loads(line)
    if row['kind'] == 'transcript':
        edits = distance(words, norm(row['text']))
        print(row['backend'], edits, len(words), f'{edits / len(words):.3%}')
```
