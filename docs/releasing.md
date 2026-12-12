# Release checklist

Prepare the version bump, migration notes when needed, build checks, and demo in
the same release PR. Test the packaged app, including startup with no cached
models and no network access. Use the existing required CI and independent review
before merging.

## Candidate artifacts

Use the same tested commit for all release files. The native Parakeet job saves
`whisper-server-desktop` after testing the signed, extracted app. Both headless
jobs save their tested CLI archives. Compare the source manifest, desktop and CLI
provenance revisions with the tag and verify both CLI version strings. Include the
two CLI archives, app, source, schemas, provenance and demo in the release and
recompute SHA256SUMS over all other files. Download and verify the published files.

## Demo video (required for every release)

1. Use the release candidate. Show the most important change in a short clip
   (about 15–60 seconds). For an API or maintenance release, show a real request
   and response or a small before/after check. Do not reuse an old video or rely on
   release-note slides alone.
2. Use public or synthetic data; don't expose personal paths, credentials, or
   recordings. Export as `WhisperServer-demo.mp4` (H.264, with captions if needed
   to follow the demo without audio). Play the entire export before uploading.
   Replace any README GIF made obsolete by the changes.
3. Upload the MP4 as a GitHub video attachment (for example, in the release PR
   editor). Put its bare `https://github.com/user-attachments/assets/…` URL on the
   **first line** of the draft release notes, then leave a blank line. The player
   goes immediately below the release title, before every heading or paragraph.
   An ordinary release-asset download link is not a substitute.
4. Run `./scripts/check_release_demo.sh TAG` using an authenticated GitHub CLI.
   This read-only check verifies that the notes start with a GitHub attachment
   and that GitHub renders it as a video player. Check the draft preview and
   play the video before publishing.
5. After publishing, open the public release without signing in. The first
   element of the notes should be a working video player.

This applies to patch releases and prereleases as well as major and minor releases.
