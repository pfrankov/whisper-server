# Distribution licensing

WhisperServer’s own code is covered by the [MIT license](../LICENSE).
The [TinyASR runtime](../ThirdParty/TinyASR/UPSTREAM) and the
[TinyASR GPU engine](../ThirdParty/TinyASRGPU/UPSTREAM) are modified under
[Apache 2.0](../ThirdParty/TinyASR/LICENSE). Include their license texts, change
notices and attributions with the app and CLI. Earlier releases retain the
notices shipped with them.

[TinyASR’s license](https://github.com/dkaraush/tinyasr/blob/1aeee83863b9fd795a8b994965d379735dfdab67/README.md#license)
also covers the model files in its repository. The [model catalog](../ThirdParty/TinyASRGPU/checkpoint.json)
pins the revision for the dedicated English checkpoint, unchanged original en/ru/uk model, language detector and optional packs. The embedded English punctuation model is executed by the pinned Apache-2.0 TinyASR 0.2.0 crate.
See the [model credits](../ThirdParty/TinyASR/README.md#license) for ESPnet’s YODAS v3 and kotib.ai.
Keep the separate [Silero VAD MIT notice](../ThirdParty/SileroVAD/LICENSE). The
[resource staging script](../scripts/prepare_tinyasr_assets.py) verifies both compressed
and decoded downloads and installs the resources before signing.

For reproducible releases, publish the matching source archive beside each binary.
Include the exact app and dependency revisions, build scripts and bundled model
files. Verify the archive and component notices before publishing.

See [Rebuild from the source archive](rebuild-from-source.md) for unpacking,
verifying source digests, and rebuilding from the extracted WhisperServer,
whisper.cpp and model files. The archive's `build-revisions.json` records the
linked Swift package revisions and their matching source bundles.

Hosted native builds produce explicit provenance for the app, native SDK and SwiftPM
dependencies. When preparing a release, retain all applicable notices from those exact
source revisions, including their vendored code; the upstream Swift package license
alone does not describe every embedded component. Do not bundle recognizer model
files unless their exact redistribution terms and notices have been verified.

**BoringSSL provenance.** The previous SwiftNIO SSL and Swift Crypto pins included
pre-relicense BoringSSL carrying the legacy OpenSSL and original SSLeay terms.
SwiftNIO SSL 2.37.8 now pins BoringSSL `8eb25be6`, and Swift Crypto 3.15.1 pins
`0226f304`; both are after the upstream Apache 2.0 relicense. Swift Certificates
1.19.4 is the minimum required by that SwiftNIO SSL pin. Verify the actual resolved
checkouts, file notices and native app before clearing distribution. CI or a draft
artifact is not a public release.

The optional [Cohere Transcribe 2 checkpoints](https://docs.cohere.com/v2/docs/transcribe)
are Apache 2.0 model downloads from FluidInference's Core ML repositories. Their
weights are not bundled in the app or the Corresponding Source archive.

### TinyASR GPU and language detection

The native file decoder and speaker analysis use the [pinned TinyASR GPU sources](../ThirdParty/TinyASRGPU/UPSTREAM).
The binary packages include the [engine notices](../ThirdParty/TinyASRGPU/NOTICE.md).
The native CPU and streaming implementation uses [WhisperServer’s TinyASR ABI 11](../ThirdParty/TinyASR/UPSTREAM).
The [language identification checkpoint](https://github.com/dkaraush/tinyasr/blob/1aeee83863b9fd795a8b994965d379735dfdab67/models/tinylid.bin.gz)
(unchanged verified content) and word filters are verified at build time. The filters are separate CC BY-SA 4.0 adaptations of
Robyn Speer's wordfreq 3.1.1. See [credits](../ThirdParty/TinyASRGPU/ranking/README.md) and the
[reproduction script](../ThirdParty/TinyASRGPU/ranking/build.py). The source ZIP includes the exact
data, Cargo.lock and all corresponding Rust crate sources. The binary packages ship the dependency notices, including those for ICU4X case mapping and word segmentation.

The [Terminal example](../examples/transcribe) and release demo use [jfk.wav](../jfk.wav),
the same sample as the local API tests. The movie replays the returned words
in time with the recording.

Optional language and speaker checkpoints are downloaded on demand. The [speaker model notices](../ThirdParty/TinyASRGPU/NOTICE.md)
identify the pyannote segmentation and TitaNet embedding sources. The OpenAI Whisper Turbo GGML file
and Core ML encoder are also downloaded separately.
