"""Check GA Realtime transcription's supported one-commit flow against a running app."""
import argparse
import base64
import json
import struct
import time
import wave
from pathlib import Path

from test_tinyasr_live import Client


def pcm24k(fixture):
    """Expand the existing 16 kHz fixture to 24 kHz with linear interpolation."""
    with wave.open(str(fixture)) as recording:
        assert (recording.getframerate(), recording.getnchannels(), recording.getsampwidth()) == (16000, 1, 2)
        count = recording.getnframes()
        samples = struct.unpack(f"<{count}h", recording.readframes(count))
    if not samples:
        raise ValueError("fixture cannot be empty")
    expanded = []
    for index in range(len(samples) * 3 // 2):
        i, fraction = divmod(index * 2, 3)
        expanded.append((samples[i] * (3 - fraction) + samples[min(i + 1, count - 1)] * fraction) // 3)
    return struct.pack(f"<{len(expanded)}h", *expanded)


def check(base, fixture, model="tinyasr", expected_model="tinyasr-en-ru-uk"):
    endpoint = "/v1/realtime"
    for query, origin, status in (
        ("intent=transcription", "https://example.test", 403),
        ("intent=transcription", "null", 403),
        ("intent=conversation", base, 400),
        ("intent=transcription&model=gpt-realtime", base, 400),
    ):
        with Client(base, query=query, origin=origin, status=status, path=endpoint):
            pass

    with Client(base, query="intent=transcription", origin=base, path=endpoint) as client:
        client.socket.settimeout(95)
        event_ids = set()

        def read(kind):
            event = client.receive()
            assert event["type"] == kind, event
            assert event["event_id"].startswith("event_") and event["event_id"] not in event_ids, event
            event_ids.add(event["event_id"])
            return event

        def send(kind, **fields):
            client.send(1, json.dumps({"type": kind, **fields}).encode())

        created = read("session.created")["session"]
        assert created["type"] == "transcription"
        configuration = {
            "type": "transcription",
            "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": model, "language": "en"},
                "turn_detection": {"type": "server_vad"},
            }},
        }
        send("session.update", session=configuration, event_id="test_vad")
        error = read("error")["error"]
        assert error["event_id"] == "test_vad" and error["code"] == "unsupported_session", error
        configuration["audio"]["input"]["turn_detection"] = None
        send("session.update", session=configuration)
        updated = read("session.updated")["session"]
        assert created["id"] == updated["id"], (created, updated)
        assert updated["audio"]["input"]["transcription"] == {"model": expected_model, "language": "en"}, updated

        send("input_audio_buffer.commit", event_id="test_empty")
        error = read("error")["error"]
        assert error["event_id"] == "test_empty" and error["code"] == "input_audio_buffer_commit_empty", error
        send("input_audio_buffer.append", audio="not base64", event_id="test_audio")
        error = read("error")["error"]
        assert error["event_id"] == "test_audio" and error["code"] == "invalid_audio", error

        audio = pcm24k(fixture)
        started = time.monotonic()
        for offset in range(0, len(audio), 4800):
            chunk = audio[offset:offset + 4800]
            deadline = started + (offset + len(chunk)) / 48000
            time.sleep(max(0, deadline - time.monotonic()))
            send("input_audio_buffer.append", audio=base64.b64encode(chunk).decode())
        commit_started = time.monotonic()
        send("input_audio_buffer.commit")
        committed = read("input_audio_buffer.committed")
        item_id = committed["item_id"]
        assert committed["previous_item_id"] is None
        item = read("conversation.item.added")["item"]
        assert item["id"] == item_id and item["content"] == [{"type": "input_audio"}], item
        final = read("conversation.item.input_audio_transcription.completed")
        completed = time.monotonic()
        assert final["item_id"] == item_id and final["content_index"] == 0, final
        assert final["usage"] == {"type": "duration", "seconds": len(audio) / 48000}, final
        transcript = " ".join(final["transcript"].lower().split())
        assert "ask not" in transcript and "your country" in transcript, final
        client.expect_close_and_eof()
    print(
        f"Realtime one-turn flow, paced {len(audio) / 48000:.2f} s of audio, "
        f"commit→completion {(completed - commit_started) * 1000:.1f} ms", flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    check(args.base.rstrip("/"), args.fixture)
