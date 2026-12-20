#!/bin/bash
# Build the vendored TinyASR C ABI as an Apple Silicon macOS static XCFramework.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
vendor="$root/ThirdParty/TinyASR"
output="$root/.build/tinyasr"
work="$(mktemp -d "${TMPDIR:-/tmp}/whisperserver-tinyasr.XXXXXX")"
trap 'rm -rf "$work"' EXIT
mkdir -p "$output"
# Xcode sets the app deployment target. Cargo also builds host-side
# procedural macros, which must load into the pinned Rust compiler.
unset MACOSX_DEPLOYMENT_TARGET
export RUSTUP_TOOLCHAIN=1.91.1
python3 "$root/scripts/prepare_rust.py"
export CARGO_TARGET_DIR="$output/cargo"
target=aarch64-apple-darwin
cargo +1.91.1 build --manifest-path "$vendor/Cargo.toml" \
    --target "$target" --release --features c-api --locked --offline
cp "$CARGO_TARGET_DIR/$target/release/libtinyasr.a" "$work/libtinyasr.a"
xcrun lipo "$work/libtinyasr.a" -verify_arch arm64
xcodebuild -create-xcframework -library "$work/libtinyasr.a" \
    -headers "$vendor/include" -output "$work/TinyASR.xcframework"
rm -rf "$output/TinyASR.xcframework"
mv "$work/TinyASR.xcframework" "$output/TinyASR.xcframework"
asset_args=()
if [ -n "${TINYASR_ASSETS_DIR:-}" ]; then
    asset_args=(--offline-assets "$TINYASR_ASSETS_DIR")
fi
python3 "$root/scripts/prepare_tinyasr_assets.py" "$output/TinyASRModels" ${asset_args[@]+"${asset_args[@]}"}
