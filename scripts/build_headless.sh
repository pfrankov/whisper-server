#!/usr/bin/env bash
# Build the foreground server and stage the same pinned model files as the desktop app.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$PWD/.build/headless"
configuration=release
case "${1:-}" in
    --test) configuration=debug ;;
    "") ;;
    *) echo "Usage: $0 [--test]" >&2; exit 2 ;;
esac
command -v ffmpeg >/dev/null || { echo "Install FFmpeg 7 or newer." >&2; exit 1; }
scripts/build_asr.sh
export RUSTUP_TOOLCHAIN=1.91.1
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
swift build "${flags[@]}" --product whisper-server
bin="$(swift build -c "$configuration" --show-bin-path)"
install -m 755 "$bin/whisper-server" "$out/whisper-server"
assets=()
if [[ -n "${TINYASR_ASSETS_DIR:-}" ]]; then
    assets+=(--offline-assets "$TINYASR_ASSETS_DIR")
fi
python3 scripts/prepare_tinyasr_assets.py "$out/TinyASRModels" ${assets[@]+"${assets[@]}"}
if [[ "$configuration" == debug ]]; then
    swift test "${flags[@]}"
    python3 scripts/test_runtime_setup.py
    python3 scripts/test_headless.py "$out/whisper-server" --models "$out/TinyASRModels"
fi
echo "Ready: $out/whisper-server"
