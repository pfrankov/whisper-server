#!/usr/bin/env bash
# Read-only check. Never creates, edits, or publishes a release.
set -euo pipefail

if [[ $# != 1 || ! "$1" =~ ^[[:alnum:]][[:alnum:]._-]*$ ]]; then
    echo "Usage: $0 RELEASE_TAG" >&2
    exit 2
fi
tag=$1
repo=pfrankov/whisper-server
notes=$(gh release view "$tag" --repo "$repo" --json body --jq .body)
first_line=${notes%%$'\n'*}
first_line=${first_line%$'\r'}
after_first=${notes#*$'\n'}
attachment='^https://github\.com/user-attachments/assets/[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$'
if [[ ! "$first_line" =~ $attachment || ( "$notes" == *$'\n'* && "$after_first" != $'\n'* && "$after_first" != $'\r\n'* ) ]]; then
    echo "Release $tag needs a bare GitHub video attachment on the first line, followed by a blank line." >&2
    exit 1
fi

rendered=$(gh api markdown --method POST -f mode=gfm -f "context=$repo" -f "text=$first_line")
if ! grep -Eq '<video[[:space:]][^>]*[[:space:]]controls(=|[[:space:]>])' <<<"$rendered"; then
    echo "GitHub did not render the first attachment for release $tag as a video player." >&2
    exit 1
fi
echo "Release $tag starts with an inline video player."
