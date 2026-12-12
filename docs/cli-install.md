# WhisperServer CLI

Extract the entire archive into a writable directory. Keep the executable, TinyASRModels
and any Metal libraries together. Run the following in the extracted directory.

- **macOS** requires Apple Silicon and macOS 27 or later. The program is ad-hoc signed.
- **Linux** targets Ubuntu 26.04 x86-64 with the Swift 6.4 runtime and the Vulkan loader
  (`libvulkan1`). The GPU is optional. The Ubuntu release includes Vulkan support.
  Build from source with the CUDA toolkit installed for native CUDA support.
- **Both platforms** use FFmpeg 7 or later on PATH for compressed audio. The included
  WAV file and TinyASR work offline without FFmpeg or additional model downloads.

```sh
./whisper-server --version
./whisper-server transcribe jfk.wav --offline --language en
./whisper-server serve --offline
```

From a second terminal in the same directory, send a recording.

```sh
curl -fsS http://127.0.0.1:12017/v1/audio/transcriptions -F file=@jfk.wav -F language=en
```

Stop the server with Ctrl-C. Use `--port 12018` if the menu bar app is running.
The default address is loopback. Before exposing the server to a network, read the
[network and authentication notes](docs/portability.md#run-from-source).

Omit `--offline` to allow verified Whisper and Parakeet downloads. For example,
`./whisper-server transcribe jfk.wav --model tiny-q5_1 --format srt` prints subtitles.
The [model guide](docs/portability.md) also explains GPU selection and optional
Python workers. In examples written for a source checkout, use `./whisper-server`
in place of `.build/headless/whisper-server`.

See the included Open Source Notices and the matching WhisperServer-source.zip on
[GitHub Releases](https://github.com/pfrankov/whisper-server/releases).
