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
    if args.expect_default:
        assert json.loads(post("-F", "response_format=json", explicit=False))["text"] == batch
    assert post("-F", "response_format=text") == batch

    sse = post("-H", "Accept: text/event-stream", "-F", "stream=true", "-F", "response_format=json")
    assert sse.count("event: end") == 1
    assert "event: error" not in sse
    deltas = [json.loads(line[6:])["text"] for line in sse.splitlines()
              if line.startswith("data: {")]
    assert "".join(deltas).strip() == batch
    chunks = post("-F", "stream=true", "-F", "response_format=json")
    assert "".join(json.loads(line)["text"] for line in chunks.splitlines()).strip() == batch

    print(f"Batch JSON/text, chunked JSON and SSE agree ({len(deltas)} deltas).")


if __name__ == "__main__":
    main()
