# TinyASR on one RTX 4090

[All runs and hashes](tinyasr-4090.csv) · [Mac and word error results](tinyasr-quality.md) · [Previous engine](https://github.com/pfrankov/whisper-server/blob/ffa9527300e7c4c618888e1d6a0b21cc381e222e/docs/tinyasr-4090.md)

## Native engine on Windows

We tested the 3.2.0 [Rust file engine](https://github.com/pfrankov/whisper-server/blob/3.2.0/ThirdParty/TinyASRGPU/examples/compare.rs)
on a Windows desktop with one NVIDIA GeForce RTX 4090 and driver 581.29.
Each file contains 3,600 seconds of mono speech. Both backends produced identical
text, word times and segment boundaries in every run. The Russian file had
318 word errors (4.18%). The English file had 381 (4.09%).

| Recording | Window limit | Backend | Runs | Median | Range | Real time |
|---|---:|---|---:|---:|---:|---:|
| Russian | default | CUDA | 5 | 2.150 s | 2.144–2.153 s | 1,675× |
| Russian | default | Vulkan | 5 | 5.849 s | 5.840–5.870 s | 615× |
| Russian | 48 | CUDA | 3 | 3.075 s | 3.072–3.075 s | 1,171× |
| Russian | 48 | Vulkan | 3 | 5.858 s | 5.849–5.859 s | 615× |
| English | default | CUDA | 5 | 1.936 s | 1.929–1.945 s | 1,859× |
| English | default | Vulkan | 5 | 5.361 s | 5.348–5.371 s | 672× |
| English | 48 | CUDA | 3 | 2.867 s | 2.865–2.873 s | 1,256× |
| English | 48 | Vulkan | 3 | 5.376 s | 5.361–5.377 s | 670× |

The default queue was fastest on CUDA. Limiting each submission to 48 windows
lets the reader compare smaller batches. The two acoustic grids, ranking,
review and selective seam checks stay the same. We warmed each device with
one full run, then alternated execution order. Each timed run includes feature
extraction through the final timed segments, with fresh context and no supplied
vocabulary. The timer excludes file I/O, setup, warm-up, serialization and
hashing. These measurements do not include Swift or HTTP.

We separately repeated the English run on each backend and queue setting
with three unrelated hints (`TinyASR`, `PostgreSQL`, `SwiftUI`). Those rows
have `terms=3` in the CSV and do not contribute to the table. The hashes were
unchanged. The shipped desktop app targets macOS, and the Linux console can
[select CUDA explicitly](tinyasr.md#choose-a-file-backend).

| Object | SHA-256 |
|---|---|
| en-ru-uk.tzf | `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69` |
| Russian PCM16 WAV | `3dcadcf3a7077c74f4111c9563910b77de3559477e1753e78e595167e483d5fc` |
| Russian UTF-8 text | `d63e483e616ec75ac1c031daa6c4c11b9b3bd58c6c3418a55d41cc8eece15260` |
| Russian word and segment times | `0cc3af830a286c0505b8af284a924b8deb1c7030e1cfc1b994fa52d8d476db77` |
| English PCM16 WAV | `1108df092dd0d89c14a95407c07c010fd386d67b0717c20529a6b87fe8efe9c7` |
| English UTF-8 text | `ddf3a82198f6b6ce9d4b947a9e129ee5eb6b312cf1b5d17b5845ce8eed74d8aa` |
| English word and segment times | `778626fe0035db940bea2ea6f574b8f9332f35b9dc3bdb4a19bbe6e2435fd7ef` |

The timeline digest covers segment start and end, number of words, text byte
length and word start and end times rounded to the 16 kHz sample grid.

## Reproduce

Prepare the [two WAVs](tinyasr-quality.md#reproduce-the-one-hour-comparison)
and place them in `wav` in the WhisperServer checkout. On Windows install the
NVIDIA driver, CUDA 12 cuBLAS and NVRTC DLLs on `PATH`, Rust and Python 3.
In PowerShell run the following from the repository root. Redirect with
`cmd.exe` to preserve UTF-8 JSON lines on Windows PowerShell.

```powershell
python scripts/prepare_rust.py
python scripts/prepare_tinyasr_assets.py .build/models
cargo build --locked --release --manifest-path ThirdParty/TinyASRGPU/Cargo.toml --example compare
$exe = ".\ThirdParty\target\release\examples\compare.exe"
$model = ".\.build\models\en-ru-uk.tzf"
foreach ($lang in "ru", "en") {
    cmd.exe /d /c "$exe cuda,vulkan $model wav\$lang-16.wav $lang 5 > default-$lang.jsonl"
    if ($LASTEXITCODE) { throw "The default comparison failed" }
    $env:TINYASR_COMPARE_WINDOWS = "48"
    try {
        cmd.exe /d /c "$exe cuda,vulkan $model wav\$lang-16.wav $lang 3 > limit-$lang.jsonl"
        if ($LASTEXITCODE) { throw "The matched comparison failed" }
    } finally {
        Remove-Item Env:TINYASR_COMPARE_WINDOWS
    }
}
```

The benchmark accepts a standard 44-byte WAV header and up to two hours
of 16 kHz mono PCM16. For a separate vocabulary check, append the path to a
UTF-8 file with one term per line. The executable rejects changes of backend,
invalid word spans and inconsistent text or timestamps across repeats. The
JSONL includes the transcript. Use public audio if you intend to share it.

To measure WER, extract the `text` of each `transcript` row to
`transcript.txt` and use the [same scorer](tinyasr-quality.md#reproduce-the-one-hour-comparison).
