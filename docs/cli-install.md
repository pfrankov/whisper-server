# WhisperServer CLI

Extract the entire archive into a writable directory. Keep the executable, TinyASRModels
and any Metal libraries together. Run the following in the extracted directory.

- **macOS** requires Apple Silicon and macOS 27 or later. The program is ad-hoc signed.
- **Linux** targets Ubuntu 26.04 x86-64 with the Swift 6.4 runtime and the Vulkan loader
  (`libvulkan1`). The GPU is optional. The Ubuntu release includes Vulkan support.
  For Whisper and Parakeet, build from source with the CUDA toolkit for native CUDA.
  TinyASR automatically selects Vulkan for long recordings. To use NVIDIA CUDA for
  TinyASR files, add `--tinyasr-backend cuda` to `transcribe` or `serve` and install
  the [CUDA 12 runtime libraries](./tinyasr.md#choose-a-file-backend).
- **Both platforms** use FFmpeg 7 or later on PATH for compressed audio. The included
  WAV file and TinyASR work offline without FFmpeg or additional model downloads.

```sh
./whisper-server --version
./whisper-server transcribe jfk.wav --offline --language en
./whisper-server serve --offline
```

For a single-pass transcription, pass `--model tinyasr-fast`. Use `--benchmark 3` with `transcribe` to [time a file](./tinyasr.md#measure-your-recording).

From a second terminal in the same directory, send a recording.

```sh
curl -fsS http://127.0.0.1:12017/v1/audio/transcriptions -F file=@jfk.wav -F language=en
```

Stop the server with Ctrl-C. Use `--port 12018` if the menu bar app is running.
The default address is loopback. Before exposing the server to a network, read the
[network and authentication notes](./portability.md#run-from-source).

Omit `--offline` for verified downloads. Reuse your previous `--models` directory to update stock Whisper Large v3 Turbo automatically. The update downloads 574 MB once. Keep an internet connection available for the initial run or preinstall the [new file](./model-storage.md#upgrading-whisper-large-v3-turbo).

Use `./whisper-server transcribe meeting.wav --model tinyasr --language en --diarize` for local speaker labels. Read the [TinyASR guide](./tinyasr.md) for language packs, names and file streaming.

For example,
`./whisper-server transcribe jfk.wav --model tiny-q5_1 --format srt` prints subtitles.
The [model guide](./portability.md) also explains GPU selection and optional
Python workers. In examples written for a source checkout, use `./whisper-server`
in place of `.build/headless/whisper-server`.

See the included Open Source Notices and the matching WhisperServer-source.zip on
[GitHub Releases](https://github.com/pfrankov/whisper-server/releases).
