#!/usr/bin/env bash
# Read-only check. Never creates, edits, or publishes a release.
set -euo pipefail

if [[ $# != 1 || ! "$1" =~ ^[[:alnum:]][[:alnum:]._-]*$ ]]; then
    echo "Usage: $0 RELEASE_TAG" >&2
    exit 2
fi
tag=$1
repo=pfrankov/whisper-server
asset=WhisperServer-demo.mp4
url="https://github.com/$repo/releases/download/$tag/$asset"

check=$(gh release view "$tag" --repo "$repo" --json assets,body --jq "
    any(.assets[]; .name == \"$asset\" and .state == \"uploaded\" and .size > 0) and
    (.body | contains(\"]($url)\"))
")
if [[ "$check" != true ]]; then
    echo "Release $tag needs an uploaded $asset and a notes link to $url" >&2
    exit 1
fi
echo "Release $tag has an uploaded demo and a notes link."
