#!/usr/bin/env bash
# Build the foreground server and stage the same pinned model files as the desktop app.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$PWD/.build/headless"
configuration=release
case "${1:-}" in
    --test|--package) ;;
    "") ;;
    *) echo "Usage: $0 [--test|--package]" >&2; exit 2 ;;
esac
command -v ffmpeg >/dev/null || { echo "Install FFmpeg 7 or newer." >&2; exit 1; }
scripts/build_asr.sh
python3 scripts/release_version.py "$out/whisper-sdk/include/whisper-server-version.h"
export RUSTUP_TOOLCHAIN=1.91.1
python3 scripts/prepare_rust.py
cargo build --manifest-path ThirdParty/TinyASR/Cargo.toml --target-dir "$out/cargo" \
    --release --features c-api --locked --offline
flags=(-c "$configuration" --disable-automatic-resolution -j 4
    -Xcc "-I$out/whisper-sdk/include" -Xlinker "-L$out/whisper-sdk/lib" -Xlinker "-L$out/cargo/release")
if [[ "$(uname -s)" == Linux ]]; then
    flags+=(-Xlinker --start-group -Xlinker "$out/whisper-sdk/lib/libwhisper.a"
        -Xlinker "$out/whisper-sdk/lib/libparakeet.a")
    while IFS= read -r library; do
        flags+=(-Xlinker "$library")
        if [[ "$library" == *.so* ]]; then
            flags+=(-Xlinker -rpath -Xlinker "$(dirname "$library")")
        fi
    done < "$out/whisper-build/ggml-link.txt"
    flags+=(-Xlinker --end-group -Xlinker -lstdc++)
fi
# SwiftPM sees -ltinyasr but does not track changes to the external archive.
# Invalidate only stale link products. The staged CLI stays usable until install.
bin="$(swift build -c "$configuration" --show-bin-path)"
for product in "$bin/whisper-server" "$bin/WhisperServerPackageTests.xctest" \
    "$bin/CLITests.xctest/Contents/MacOS/CLITests"; do
    if [[ -f "$product" && "$out/cargo/release/libtinyasr.a" -nt "$product" ]]; then
        unlink "$product"
    fi
done
swift build "${flags[@]}" --product whisper-server
install -m 755 "$bin/whisper-server" "$out/whisper-server"
if [[ "$(uname -s)" == Darwin ]]; then
    install -m 644 "$out/whisper-sdk/bin/default.metallib" "$out/whisper-sdk/bin/ggml-tensor.metallib" "$out/"
fi
assets=()
if [[ -n "${TINYASR_ASSETS_DIR:-}" ]]; then
    assets+=(--offline-assets "$TINYASR_ASSETS_DIR")
fi
python3 scripts/prepare_tinyasr_assets.py "$out/TinyASRModels" ${assets[@]+"${assets[@]}"}
if [[ -n "${1:-}" ]]; then
    cargo test --manifest-path ThirdParty/Cargo.toml --target-dir "$out/cargo" \
        --lib --features c-api --locked --offline -j 4
    swift test "${flags[@]}"
    python3 scripts/test_runtime_setup.py
    python3 scripts/test_tinyasr_benchmark.py
    python3 scripts/test_tinyasr_notices.py
    if [[ "$1" == --package ]]; then
        python3 scripts/package_headless.py
    else
        python3 scripts/test_headless.py "$out/whisper-server" --models "$out/TinyASRModels"
    fi
fi
echo "Ready: $out/whisper-server"
