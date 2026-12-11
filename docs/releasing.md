# Release checklist

Prepare the version bump, migration notes when needed, build checks, and demo in
the same release PR. Test the packaged app, including startup with no cached
models and no network access. Use the existing required CI and independent review
before merging.

## Demo video (required for every release)

1. Use the release candidate. Show the most important change in a short clip
   (about 15–60 seconds). For an API or maintenance release, show a real request
   and response or a small before/after check. Do not reuse an old video or rely on
   release-note slides alone.
2. Use public or synthetic data; don't expose personal paths, credentials, or
   recordings. Export as `WhisperServer-demo.mp4` (H.264, with captions if needed
   to follow the demo without audio). Play the entire export before uploading.
   Replace any README GIF made obsolete by the changes.
3. Attach the MP4 to the GitHub **draft** and add a `## Demo` section with a short
   description and a link to the attached video. Use this link format, replacing
   `TAG` with the exact release tag:

   ```markdown
   [Watch the demo (MP4)](https://github.com/pfrankov/whisper-server/releases/download/TAG/WhisperServer-demo.mp4)
   ```

4. Run `./scripts/check_release_demo.sh TAG` using an authenticated GitHub CLI.
   This read-only check confirms the draft has the uploaded MP4 and the notes link
   to it. Do not publish without both this check and manual playback review.
5. After publishing, open the video link from the public notes to confirm that it
   works without signing in.

This applies to patch releases and prereleases as well as major and minor releases.
