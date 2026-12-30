# TinyASR in WhisperServer

This directory contains a modified copy of [TinyASR](https://github.com/dkaraush/tinyasr/tree/ded454fb883c967cbb970a866170ada4b7f85fc9)
by Dmytro Karaush and contributors, including Bruno Gonçalves for the x86 kernels.
See [UPSTREAM](UPSTREAM) for the source revision and local changes.
WhisperServer uses a private C interface for multilingual sessions, native file recognition and
speaker analysis. Its ABI 11 declarations are in `include/tinyasr.h` and `include/tinylid.h`.
The [upstream API documentation](https://github.com/dkaraush/tinyasr/blob/ded454fb883c967cbb970a866170ada4b7f85fc9/README.md)
describes the unmodified library.

### License

tinyasr, including the model files in `models/`, is licensed under the [Apache License 2.0](LICENSE).

Models were trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), a corpus of Creative Commons-licensed YouTube audio; see the dataset card for per-source attribution. Voice activity detection uses [Silero VAD](https://github.com/snakers4/silero-vad) (MIT).

### Attribution

<a id="uzbek-kotib"></a>
- The Uzbek model was trained in collaboration with [kotib.ai](https://kotib.ai/), which contributed to dataset collection and benchmarking.
