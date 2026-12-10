# Distribution licensing

Once every linked dependency is verified compatible, distribute builds that link
[TinyASR](../ThirdParty/TinyASR/UPSTREAM) as a combined program under the GNU GPL,
version 3 or later. Do not distribute incompatible builds. This does not replace
the [MIT copyright and permission notice](../LICENSE) on the original WhisperServer
code when reused separately. Past distributions are not affected.

The pinned TinyASR checkout includes its own [license](../ThirdParty/TinyASR/LICENSE).
Its en/ru/uk model is published by the authors under GPL-3.0-or-later with training-data
attribution in the [upstream README](../ThirdParty/TinyASR/README.md).
The Silero VAD is originally an [MIT-licensed project](https://github.com/snakers4/silero-vad);
the bundled weights are the exact assets published by TinyASR. The build downloads their
pinned gzip files or accepts local copies, verifies both the archive and decoded SHA-256,
and installs the uncompressed resources before signing. See [the resource manifest](../scripts/prepare_tinyasr_assets.py)
and TinyASR's upstream README for provenance and YODAS/ESPnet attribution.

Every published combined binary needs the complete matching Corresponding Source,
including the exact WhisperServer revision, linked third-party source, dependency pins,
and build, install and packaging scripts. Offer the matching source archive beside the
binary, without additional charge. Do not substitute a link to a moving branch or
release a binary without verifying the source archive and third-party notices.
The archive includes the exact model and VAD bytes used for this build; they are
also checked when rebuilding. If there is a separate preferred form for modifying
the bundled model, the corresponding archive must make that form available or
the model must have separate redistribution permission covering this use.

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
