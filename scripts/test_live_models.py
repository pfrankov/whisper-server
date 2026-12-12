"""Smoke-test live transcription with real-time paced PCM, using only the standard library."""

import argparse
import threading
import time
import unicodedata
import urllib.parse
import wave
from pathlib import Path

from test_tinyasr_live import Client

SAMPLE_RATE = 16_000
SAMPLE_BYTES = 2
CHUNK_BYTES = 100 * SAMPLE_RATE * SAMPLE_BYTES // 1000


def load_pcm(path):
    with wave.open(str(path)) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, SAMPLE_BYTES):
            raise ValueError("Expected 16 kHz, mono, signed 16-bit PCM WAV")
        samples = wav.getnframes()
        if not 0 < samples <= 600 * SAMPLE_RATE:
            raise ValueError("Expected a nonempty clip of at most 10 minutes")
        data = wav.readframes(samples)
        if len(data) != samples * SAMPLE_BYTES:
            raise ValueError("The WAV is truncated")
        return data


def packets(pcm):
    """Keep all samples and exercise a short final WebSocket packet even when the WAV is aligned."""
    stop = len(pcm)
    if stop % CHUNK_BYTES == 0:
        stop -= CHUNK_BYTES // 2

    for offset in range(0, stop, CHUNK_BYTES):
        yield pcm[offset:min(stop, offset + CHUNK_BYTES)]
    if stop != len(pcm):
        yield pcm[stop:]


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def smoke(base, fixture, model, language, expected, *, cold=False, on_ready=None):
    pcm = load_pcm(fixture)
    params = {"language": language}
    if model is not None:
        params["model"] = model
    query = urllib.parse.urlencode(params)
    started = time.monotonic()
    with Client(base, query=query, origin=base) as client:
        read_timeout = client.socket.gettimeout()
        client.socket.settimeout(605 if cold else 95)  # Include the appropriate startup watchdog.
        try:
            ready = client.receive()
        finally:
            client.socket.settimeout(read_timeout)
        assert ready == {
            "type": "ready", "sample_rate": SAMPLE_RATE, "encoding": "pcm_s16le", "channels": 1
        }, ready
        if on_ready:
            on_ready()
        start = time.monotonic()
        stop = threading.Event()
        first_audio = []
        end_audio = []
        finish_sent = []
        errors = []

        def send_audio():
            sent = 0
            try:
                for packet in packets(pcm):
                    sent += len(packet)
                    delay = start + sent / (SAMPLE_RATE * SAMPLE_BYTES) - time.monotonic()
                    if stop.wait(max(0, delay)):
                        return
                    if not first_audio:
                        first_audio.append(time.monotonic())
                    client.send(2, packet)
                end_audio.append(time.monotonic())
                finish_sent.append(time.monotonic())
                client.send(1, b'{"type":"finish"}')
            except Exception as error:
                errors.append(error)

        sender = threading.Thread(target=send_audio, daemon=True)
        sender.start()
        first_text = None
        snapshot = None
        committed = []
        events = 0
        try:
            while True:
                message = client.receive()
                received = time.monotonic()
                if message["type"] == "end":
                    ended = received
                    break
                assert message["type"] == "transcript", message
                updates = message["events"]
                for event in updates:
                    kind = event["type"]
                    if kind == "snapshot":
                        snapshot = event["text"]
                        has_text = bool(snapshot.strip())
                    elif kind == "partial":
                        has_text = any(word["text"].strip() for word in event["open"] + event["tail"])
                    elif kind == "commit":
                        words = [word["text"] for word in event["words"]]
                        committed.extend(words)
                        has_text = any(word.strip() for word in words)
                    elif kind in ("language", "eou"):
                        has_text = False
                    else:
                        raise AssertionError(f"Unexpected transcript event: {event}")
                    if has_text and first_text is None:
                        first_text = received
                        print(f"{model or 'default'}: first nonempty text "
                              f"{(received - first_audio[0]) * 1000:.0f} ms after first PCM", flush=True)
                    events += 1
        except TimeoutError:
            phase = "before first text" if first_text is None else "after first text"
            raise AssertionError(f"{model or 'default'}: timed out {phase}; "
                                 f"audio finished={bool(end_audio)}; events={events}") from None
        finally:
            stop.set()
            sender.join(timeout=1)

        assert not sender.is_alive() and not errors, errors
        assert first_audio and end_audio and finish_sent, "Server ended before the PCM sender finished"
        assert first_text is not None and first_text < end_audio[0], (
            "No nonempty transcript arrived while PCM was still being uploaded"
        )
        final = snapshot if snapshot is not None else " ".join(committed)
        for phrase in expected:
            assert normalized(phrase) in normalized(final), f"Missing {phrase!r} in final text: {final!r}"

        print(
            f"{model or 'default'} ({language}): ready in {(start - started) * 1000:.0f} ms; "
            f"first PCM to text {(first_text - first_audio[0]) * 1000:.0f} ms, "
            f"{(end_audio[0] - first_text) * 1000:.0f} ms before last audio was sent; "
            f"finish to end {(ended - finish_sent[0]) * 1000:.0f} ms. "
            f"{len(pcm) / (SAMPLE_RATE * SAMPLE_BYTES):.2f} s of audio, {events} transcript events; "
            "final text verified."
        )
        return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Server origin, e.g. http://localhost:12017")
    parser.add_argument("fixture", type=Path, help="Local 16 kHz, mono, signed 16-bit PCM WAV")
    parser.add_argument("--model", help="Model ID; omit to test the default")
    parser.add_argument("--language", default="en", help="Language or auto (default: en)")
    parser.add_argument("--cold", action="store_true", help="Allow a cold model download before ready")
    parser.add_argument("--expect", action="append", required=True, help="Required final-text substring; repeatable")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    url = urllib.parse.urlsplit(base)
    if url.scheme != "http" or not url.hostname or url.port is None or url.path or url.query or url.fragment:
        parser.error("base must be a plain HTTP origin with an explicit port")
    if any(not phrase.strip() for phrase in args.expect):
        parser.error("--expect must not be empty")
    smoke(base, args.fixture, args.model, args.language, args.expect, cold=args.cold)


if __name__ == "__main__":
    main()
