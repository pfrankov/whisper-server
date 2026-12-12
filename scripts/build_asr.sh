#!/usr/bin/env bash
# Build the native engines from the same whisper.cpp revision as the macOS SDK.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/.build/headless"
revision=1da4dc82fa7996d4edda05890dca65aeceaafd6d
if [[ -n "${WHISPER_CPP_SOURCE:-}" ]]; then
    # scripts/rebuild_from_source.py already verified the archived component.
    src="$WHISPER_CPP_SOURCE"
    test -f "$src/src/whisper.cpp"
else
    src="$root/whisper.cpp"
    if [[ ! -d "$src/.git" ]]; then
        git init -q "$src"
    fi
    if ! git -C "$src" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$src" fetch --depth 1 https://github.com/ggml-org/whisper.cpp.git "$revision"
    fi
    git -C "$src" checkout --quiet --detach "$revision"
    git -C "$src" diff --quiet "$revision" --
fi
if [[ "$(uname -s)" == Darwin ]]; then
    platform=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=OFF -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)")
else
    platform=("-DCMAKE_PROJECT_whisper.cpp_INCLUDE=$PWD/scripts/linux_asr.cmake")
fi
cmake -S "$src" -B "$root/whisper-build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$root/whisper-sdk" -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF \
    -DWHISPER_BUILD_SERVER=OFF "${platform[@]}" -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BLAS=OFF
cmake --build "$root/whisper-build" --config Release -j 4
cmake --install "$root/whisper-build" --config Release
