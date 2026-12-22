# Rebuild from the WhisperServer source archive

For the desktop app use an Apple Silicon Mac with stable Xcode 27.2 or newer, the Xcode command-line tools,
CMake, Python 3.12 or newer, and Rust 1.91.1 for `aarch64-apple-darwin`.
The application builds for macOS 27.0 or newer. The archive includes the exact
project, whisper.cpp and Swift package source snapshots, TinyASR engine source, all locked Rust crates, word tables, the language detector,
and the model files used in the corresponding binary. The rebuild consumes the
archived project, whisper.cpp and model bytes. Xcode resolves the locked Swift
package revisions from their upstream repositories, so this procedure still
needs network access for SwiftPM if those revisions are not already cached.
Cargo builds offline from the verified rust-vendor archive. Bundled TinyASR languages work immediately. Other languages and the speaker models are optional downloads.

Download `WhisperServer-source.zip` and the checksum list from the same
release. Check the source ZIP against its entry in `SHA256SUMS`. Then run
these commands from the directory containing the ZIP:

```sh
unzip -p WhisperServer-source.zip whisperserver.tar.gz |
  tar -xzOf - scripts/rebuild_from_source.py > rebuild-whisperserver.py
python3 rebuild-whisperserver.py WhisperServer-source.zip ./whisper-rebuild --build
```

The output directory must not exist. The script verifies the registered
source and model member hashes, extracts into that new directory, builds the
macOS SDK and TinyASR, and uses the app's locked Xcode dependency settings.
A successful unsigned local build is at
`whisper-rebuild/DerivedData/Build/Products/Release/WhisperServer.app`.
Omit `--build` to verify and unpack only. The unsigned rebuild need not have
the same binary hash as the distributed signed version.

For licenses, pinned inputs and build provenance, see `build-revisions.json`
in the archive and `whisperserver/docs/distribution-licensing.md` within the
project source tarball. For the public release itself use its supplied
`build-provenance.json` and `SHA256SUMS`; those describe the signed artifact.


## Rebuild the console program

Follow the [platform prerequisites](https://github.com/pfrankov/whisper-server/blob/3.2.0/docs/portability.md)
on macOS or Linux. Use Python 3.12 or newer for archive extraction. Extract
`rebuild-whisperserver.py` as shown above, then run

```sh
python3 rebuild-whisperserver.py WhisperServer-source.zip ./cli-rebuild --build-cli
./cli-rebuild/src/WhisperServer/.build/headless/whisper-server --version
```

The CLI build uses the archived whisper.cpp sources and TinyASR weights. Its Swift
lockfile selects a subset of the archived app dependency revisions. SwiftPM still
resolves those exact dependencies from its cache or their original repositories.
The command also checks offline recognition using the included WAV sample.
