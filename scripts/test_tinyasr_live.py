"""Exercise the native TinyASR WebSocket with real-time paced PCM, without dependencies."""
import base64
import hashlib
import json
import os
import socket
import struct
import sys
import threading
import time
import urllib.parse
import wave


class Client:
    def __init__(self, base, query="language=en", *, origin=None, status=101, path="/v1/audio/transcriptions/live"):
        url = urllib.parse.urlsplit(base)
        self.socket = socket.create_connection((url.hostname, url.port), timeout=12)
        self.stream = self.socket.makefile("rb")
        try:
            key = base64.b64encode(os.urandom(16)).decode()
            request = (
                f"GET {path}?{query} HTTP/1.1\r\nHost: {url.netloc}\r\n"
                "Connection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
            )
            if origin:
                request += f"Origin: {origin}\r\n"
            self.socket.sendall((request + "\r\n").encode())
            line = self.stream.readline().decode().strip()
            assert line.split()[1] == str(status), line
            headers = {}
            while (line := self.stream.readline()) not in (b"\r\n", b""):
                name, value = line.decode().split(":", 1)
                headers[name.lower()] = value.strip()
            if status == 101:
                expected = base64.b64encode(
                    hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
                ).decode()
                assert headers["sec-websocket-accept"] == expected
        except BaseException:
            self.close()
            raise

    def send(self, opcode, data):
        mask = os.urandom(4)
        header = bytes([0x80 | opcode])
        if len(data) < 126:
            header += bytes([0x80 | len(data)])
        else:
            header += struct.pack("!BH", 0x80 | 126, len(data))
        self.socket.sendall(header + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def receive(self):
        while True:
            first, count = self.stream.read(2)
            assert first & 0x80 and not count & 0x80
            if count == 126:
                count = struct.unpack("!H", self.stream.read(2))[0]
            elif count == 127:
                count = struct.unpack("!Q", self.stream.read(8))[0]
            payload = self.stream.read(count)
            opcode = first & 15
            if opcode == 9:
                self.send(10, payload)
                continue
            assert opcode == 1, (opcode, payload)
            return json.loads(payload)

    def expect_close_and_eof(self):
        self.socket.settimeout(8)
        first, length = self.stream.read(2)
        assert first == 0x88 and 2 <= length <= 125, (first, length)
        assert len(self.stream.read(length)) == length
        # The server should finish the TCP close even while the handshake is pending.
        assert self.stream.read(1) == b""

    def close(self):
        self.socket.close()
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def check_overload(base):
    """A burst far above real time must fill the 10 s backlog and end with an error frame."""
    payload = os.urandom(8192)  # Noise, so voice activity detection cannot make recognition instant.
    # One masked binary frame (a zero mask key leaves the payload as is); 200 of them are ~51 s of audio.
    frame = bytes([0x82, 0x80 | 126]) + struct.pack("!H", len(payload)) + bytes(4) + payload
    with Client(base) as client:
        assert client.receive()["type"] == "ready"
        try:
            client.socket.sendall(frame * 200)
        except OSError:
            pass  # The server may already have stopped reading.
        while (message := client.receive())["type"] == "transcript":
            pass
        assert message == {"type": "error", "code": "overloaded"}, message


def check_live_speakers(base, fixture):
    """The ordinary text stays authoritative, even when speaker assignments change."""
    for invalid in ("diarize=yes", "diarize=false&response_format=diarized_json", "model=gigaam-v4-rnnt&diarize=true"):
        with Client(base, query=invalid, status=400):
            pass
    with wave.open(str(fixture)) as wav:
        pcm = wav.readframes(wav.getnframes())
    with Client(base, query="language=en&diarize=true") as client:
        client.socket.settimeout(60)
        assert client.receive()["type"] == "ready"
        segments, committed, final = [], "", False
        for offset in range(0, len(pcm), 6400):
            client.send(2, pcm[offset:offset + 6400])
            time.sleep(0.04)
        client.send(1, b'{"type":"finish"}')
        while (message := client.receive())["type"] != "end":
            assert message["type"] == "transcript", message
            for event in message["events"]:
                assert not final, event
                if event["type"] == "commit":
                    for word in event["words"]:
                        committed += ("" if not committed or word.get("join") else " ") + word["text"]
                if event["type"] == "speakers":
                    assert 0 <= event["from"] <= len(segments)
                    segments[event["from"]:] = event["segments"]
                    final = event["final"]
        assert final and "your country" in committed.lower()
        assert "".join(s["text"] for s in segments) == committed
        assert {s["speaker"] for s in segments} == {"A"}
        assert all(s["type"] == "transcript.text.segment" and s["id"] == f"seg_{i}"
                   and 0 <= s["start"] <= s["end"] <= len(pcm) / 32000 for i, s in enumerate(segments))
    # A completed recording must release its exclusive slot before the next upgrade.
    with Client(base, query="language=en&response_format=diarized_json") as client:
        assert client.receive()["type"] == "ready"
        client.send(2, bytes(6400))
        client.send(1, b'{"type":"finish"}')
        updates = []
        while (message := client.receive())["type"] != "end":
            assert message["type"] == "transcript", message
            updates.extend(e for e in message["events"] if e["type"] == "speakers")
        assert updates == [{"type": "speakers", "from": 0, "segments": [], "final": True}], updates
    print("Live speaker segments matched commits. Immediate reuse and silence passed.", flush=True)


def check_live(base, fixture):
    host = urllib.parse.urlsplit(base)
    for origin in ("https://example.test", "null", f"http://localhost.example.test:{host.port}",
                   f"{host.scheme}://{host.hostname}:{host.port + 1}"):
        with Client(base, origin=origin, status=403):
            pass
    with Client(base, query="language=zz", status=400):
        pass
    with Client(base) as odd:
        assert odd.receive()["type"] == "ready"
        odd.send(2, b"\x00\x00\x00")
        assert odd.receive() == {"type": "error", "code": "invalid_message"}
    with Client(base) as bad:
        assert bad.receive()["type"] == "ready"
        bad.send(1, b'{"type":"unknown"}')
        assert bad.receive() == {"type": "error", "code": "invalid_message"}
    with Client(base) as completed:
        assert completed.receive()["type"] == "ready"
        completed.send(1, b'{"type":"finish"}')
        assert completed.receive() == {"type": "end"}
        completed.expect_close_and_eof()
    check_overload(base)

    with wave.open(str(fixture)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        pcm = wav.readframes(wav.getnframes())

    # The private C ABI must accept a session without a language. Upstream
    # single-language constructors now reject an empty language tag.
    with Client(base, query="model=tinyasr") as automatic:
        automatic.socket.settimeout(60)
        assert automatic.receive()["type"] == "ready"
        for offset in range(0, len(pcm), 6400):
            automatic.send(2, pcm[offset:offset + 6400])
            time.sleep(0.04)
        automatic.send(1, b'{"type":"finish"}')
        committed = []
        while (frame := automatic.receive())["type"] != "end":
            assert frame["type"] == "transcript", frame
            for event in frame["events"]:
                if event["type"] == "commit":
                    committed.extend(word["text"] for word in event["words"])
        automatic.expect_close_and_eof()
        assert "your country" in " ".join(committed).lower(), committed

    with Client(base, origin=base) as client:
        assert client.receive() == {"type": "ready", "sample_rate": 16000, "encoding": "pcm_s16le", "channels": 1}
        start = time.monotonic()
        chunk_bytes = 3200  # 100 ms of 16 kHz, mono, signed 16-bit PCM.
        audio_send_finished = threading.Event()
        errors = []

        def send_audio():
            try:
                for offset in range(0, len(pcm), chunk_bytes):
                    deadline = start + (offset + chunk_bytes) / 32000
                    time.sleep(max(0, deadline - time.monotonic()))
                    client.send(2, pcm[offset:offset + chunk_bytes])
                audio_send_finished.set()
                client.send(1, b'{"type":"finish"}')
            except BaseException as error:
                errors.append(error)

        sender = threading.Thread(target=send_audio, daemon=True)
        sender.start()
        partial_before_end = None
        words = []
        count = 0
        while (message := client.receive())["type"] != "end":
            assert message["type"] == "transcript", message
            for event in message["events"]:
                if event["type"] == "partial" and event.get("open", []) + event.get("tail", []):
                    if not audio_send_finished.is_set() and partial_before_end is None:
                        partial_before_end = time.monotonic() - start
                if event["type"] == "commit":
                    words.extend(word["text"] for word in event["words"])
                count += 1
        sender.join(timeout=1)
        assert not sender.is_alive() and not errors, errors
        assert partial_before_end is not None, "No partial text arrived while audio was still being uploaded"
        final_text = " ".join(words).lower()
        assert "ask not" in final_text and "your country" in final_text, final_text
        print(f"TinyASR live: partial after {partial_before_end * 1000:.0f} ms while audio continued, {count} events; final text and end verified.", flush=True)

    with Client(base) as empty:
        assert empty.receive()["type"] == "ready"
        empty.send(1, b'{"type":"finish"}')
        assert empty.receive()["type"] == "end"


if __name__ == "__main__":
    check_live(sys.argv[1], sys.argv[2])
