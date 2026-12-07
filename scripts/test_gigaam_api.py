#!/usr/bin/env python3
"""Smoke-test an ordinary running WhisperServer app with GigaAM configured."""

import argparse
import json
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", help="A recording that contains recognizable speech")
    parser.add_argument("--url", default="http://127.0.0.1:12017")
    parser.add_argument("--expect-default", action="store_true")
    parser.add_argument("--contains", help="Expected case-insensitive substring in the transcript")
    args = parser.parse_args()
    model = "gigaam-v4-rnnt"

    def post(*extra, explicit=True):
        return subprocess.check_output([
            "curl", "-fsS", "--max-time", "120",
            args.url + "/v1/audio/transcriptions", "-F", "file=@" + args.audio,
            *(["-F", "model=" + model] if explicit else []), *extra,
        ], text=True)

    catalog = json.loads(subprocess.check_output([
        "curl", "-fsS", "--max-time", "10", args.url + "/v1/models"
    ]))
    info = next(entry for entry in catalog["data"] if entry["id"] == model)
    assert info["default"] == args.expect_default
    batch = json.loads(post("-F", "response_format=json"))["text"]
    assert batch
    if args.contains:
        assert args.contains.casefold() in batch.casefold(), batch
    if args.expect_default:
        assert json.loads(post("-F", "response_format=json", explicit=False))["text"] == batch
    assert post("-F", "response_format=text") == batch

    sse = post("-H", "Accept: text/event-stream", "-F", "stream=true", "-F", "response_format=json")
    assert sse.startswith(":ok\n\n")
    assert sse.count("event: end") == 1
    assert sse.rstrip().endswith("event: end\ndata:")
    assert "event: error" not in sse
    deltas = [json.loads(line[6:])["text"] for line in sse.splitlines()
              if line.startswith("data: {")]
    assert "".join(deltas).strip() == batch
    chunks = post("-F", "stream=true", "-F", "response_format=json")
    assert "".join(json.loads(line)["text"] for line in chunks.splitlines()).strip() == batch

    for field in ("language=uk", "response_format=srt", "diarize=true", "prompt=unsupported"):
        status = subprocess.check_output([
            "curl", "-sS", "--max-time", "10", "-o", "/dev/null", "-w", "%{http_code}",
            args.url + "/v1/audio/transcriptions", "-F", "file=@" + args.audio,
            "-F", "model=" + model, "-F", field,
        ], text=True)
        assert status == "400", (field, status)

    print(f"Batch JSON/text, chunked JSON and SSE agree ({len(deltas)} deltas); unsupported options return 400.")


if __name__ == "__main__":
    main()
