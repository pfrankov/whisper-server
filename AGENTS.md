# Repository Guidelines

## Project Structure & Module Organization
- `CLI/` and `CLITests/`: foreground server, direct audio transcription and tests for Linux and macOS.
- `WhisperServer/`: shared transport and TinyASR engine in `Transport/` and `Engines/`. Desktop integration and Apple-specific engines live in `Platform/macOS/`.
- `ASRCore/`: platform-independent ASR behavior and tests. Both executables compile the same sources.
- `WhisperServer.xcodeproj/`: Xcode project and build settings.
- `test_api.sh`: Curl-based API smoke/streaming tests.
- `jfk.wav`: Sample audio used by tests.
- `Resources/`, `BuildPhases/`: Supporting assets and scripts.

## Build, Test, and Development Commands
- Build the console executable with `./scripts/build_headless.sh`, then use `.build/headless/whisper-server --help`.
- Build the macOS app with `xcodebuild build -project WhisperServer.xcodeproj -scheme WhisperServer`.
- Run (GUI): Open in Xcode and press Run (⌘R). The app starts a server on `http://localhost:12017`.
- API test suite: `./test_api.sh` (app must be running). Example: `curl -X POST http://localhost:12017/v1/audio/transcriptions -F file=@jfk.wav -F response_format=json`.
- App icon generation: `./GenerateAppIcon.sh` (uses `icon.png`).

## Coding Style & Naming Conventions
- Swift (Xcode 27.2+), 4-space indentation, keep lines readable (~120 cols).
- Types: PascalCase; methods/properties: lowerCamelCase; one primary type per file named after the type.
- Prefer `guard` for early exits; avoid force-unwraps; keep async work off the main thread.
- Do not commit model binaries: `.gitignore` excludes `*.bin`, `*.mlmodelc`.
 - Comments and strings in code must be written in English only.
 - Favor enums and strong types over string literals for modes and formats (e.g., response formats).
 - Centralize shared constants (e.g., notification names) in a single place.
 - Limit logging to actionable or error information; avoid verbose debug prints in production paths.

## Testing Guidelines
- Primary: run the app, then `./test_api.sh` to validate JSON/text/SRT/VTT and file SSE.
- Run portable tests with `swift test --package-path ASRCore` (no model weights or running app).
- Run `./scripts/build_headless.sh --test` for CLI tests and real file and live requests on Linux and macOS. Use `--package` to test the extracted Release archive. Desktop model tests still need macOS CI.
- Manual checks: use `curl` with `-F file=@jfk.wav` and `response_format` (`json|text|srt|vtt|verbose_json`).
- If adding Xcode tests, follow `test[Component][Behavior]()` naming and keep tests independent of network state.

## Commit & Pull Request Guidelines
- Commit style (per history): concise, imperative present tense, mention affected components (e.g., “Refactor WhisperTranscriptionService…”), include the “why” when useful.
- PRs: clear description, scope of change, testing steps (`xcodebuild build`, `./test_api.sh` results), linked issues, and screenshots if UI/menu-bar behavior changes.

## Security & Configuration Tips
- Default port is `12017`. The server binds to `localhost` by default; users can opt in to `0.0.0.0` via the "Expose on Local Network" menu bar toggle.
- LAN requests may optionally require a bearer token via the "Require API Key" toggle. Tokens live in `APIKeyStore` (Keychain-backed, service = bundle id, account = `whisper-api-key`). `APIKeyAuthMiddleware` enforces the check at the Vapor layer; loopback clients (127.0.0.1 / ::1) always bypass to keep local tooling working.
- User preferences (launch-at-login, LAN exposure, require-API-key) live in `SettingsStore` and are persisted via `UserDefaults`. Launch-at-login uses `SMAppService.mainApp` (no helper target).
- Large Whisper models live outside the repo; configure via the app UI; never commit model files.

## Platform Assumptions
- The desktop app ships on Apple Silicon with macOS 27 or later. The console builds on Linux and macOS. Keep the ASR core independent of Apple frameworks and model SDKs. See [the portability map](docs/portability.md).

## Server & API Conventions
- Vapor route handlers should use async/await.
- Prefer streaming SSE for incremental results; end file SSE with exactly one `transcript.text.done` or `error` event. The native WebSocket uses its own `end` message.
- Ensure temporary files are cleaned up after each request (success or failure).

## Crash Safety Practices
- When bridging Swift strings to C APIs, allocate stable C strings (e.g., via `strdup`) and free them after use.
- Always validate and unwrap external resources (contexts, files, model paths) before use; return early on failure.
- Avoid blocking calls on UI threads; dispatch UI changes to the main thread.

## Release demos
- Every published release, including a patch or prerelease, must include a version-specific video that demonstrates an actual change. For API-only or maintenance changes, record a real request and result or a focused before/after check.
- Prepare the video with the release PR, using the release candidate and public or synthetic inputs. Update affected README GIFs in that PR. See [the release checklist](docs/releasing.md).
- Put the inline video player first in the draft release notes, before any heading or text. Do not publish until the demo check passes and the video has been reviewed.
