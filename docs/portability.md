# Preparing for Ubuntu and Windows

WhisperServer still ships only on macOS. The portable tests do not build a
Linux/Windows app, load model weights, or establish which engines will ship there.

| Layer | Reuse on another OS | What needs an adapter |
|---|---|---|
| `ASRCore/` | OpenAI file event encoding, subtitle formatting, speaker labels, PCM resampling, session admission, recognition lifecycle and its tests | A recognizer that implements `LiveASRSession`; no Apple or model SDK import in the core |
| HTTP and WebSocket (`WhisperServer/Transport/` and `VaporServer.swift`) | JSON Schemas, authentication expectations, native and OpenAI transcriptions protocols, SDK and paced audio checks | Choose a server entry point and credential storage. Live routes take a `LiveModelCatalog` and share one admission limit |
| Recognition | Model discovery interface, audio and transcript contract, client expectations | `MacLiveASR` supplies the macOS engines. Replace only unavailable backends; do not advertise models or capabilities without verifying them |
| Desktop and system integration | Behavior that clients observe from the API | Menu bar, launch-at-login, Keychain, app lifecycle, AVFoundation, native model packaging/signing |

The first headless port should compose the live routes with a new backend registry;
keep the same contract tests and fixtures. Batch recognition, readiness/status and
desktop settings still have macOS dependencies in the app target. Split those at
their existing call sites as real replacements are added, rather than adding
conditional compilation to the API contract or stubbing unavailable models.

Run `swift test --package-path ASRCore` on any machine with the supported Swift
toolchain. The Ubuntu CI job checks the core and schemas; macOS CI still builds the
app and checks actual recognition, model timing, native WebSocket and SDK clients.

## Local macOS QA without duplicating models

Use the current Xcode 27 toolchain and a separate build directory. The hosted
`test_parakeet_native.py api` command seeds preferences for a disposable runner
and may download models; do not run it on a personal host. Keep the existing app,
preferences, model directories and installed GigaAM worker intact.

Inventory model caches and free space before running model-dependent tests. Use
already-installed model bytes in place where the loader is read-only. Where an
isolated test account or build needs its own writable copy, use an APFS copy-on-write
clone on the same volume; never make mutable model-cache entries hard links.
Skip missing weights in an offline pass rather than letting an inference test
silently download them. For the no-download smoke use a disposable macOS session
and the already bundled TinyASR model; unit tests do not require model downloads.
