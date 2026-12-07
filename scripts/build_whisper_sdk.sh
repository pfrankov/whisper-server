#!/bin/bash
# Build a macOS Whisper XCFramework from a checked-out or extracted SDK tree.
set -euo pipefail
: "${1:?Pass the path to the exact whisper.cpp source tree}"
cd "$1"
# Reuse the upstream helpers and exact macOS build options without building iOS,
# tvOS and visionOS slices that this macOS-only app cannot use.
python3 - <<'PY'
from pathlib import Path
source = Path('build-xcframework.sh').read_text()
common = source[:source.index('echo "Building for iOS simulator..."')]
macos = source[source.index('echo "Building for macOS..."'):source.index('echo "Building for visionOS..."')]
Path('build-ci-macos.sh').write_text(common + macos + '''
setup_framework_structure "build-macos" ${MACOS_MIN_OS_VERSION} "macos"
combine_static_libraries "build-macos" "Release" "macos" "false"
xcodebuild -create-xcframework -framework "$(pwd)/build-macos/framework/whisper.framework" -output "$(pwd)/build-apple/whisper.xcframework"
''')
PY
bash build-ci-macos.sh
