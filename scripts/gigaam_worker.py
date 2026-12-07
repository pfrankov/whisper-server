"""Opt-in local GigaAM worker; one set of ONNX sessions, fresh state per request."""

import fcntl
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import secrets
import signal
from socketserver import StreamRequestHandler, TCPServer, ThreadingMixIn
import struct
import sys
import tempfile
from threading import BoundedSemaphore, Thread
import time

import numpy as np
import torch
from gigaam.onnx_utils import OnnxGigaAMStreaming, load_onnx

PACKET_BYTES = 5120 * 4
MAX_AUDIO_BYTES = 600 * 16000 * 4


def make_handler(token, config, sessions):
    key = token.encode("ascii")

    def mac(purpose, nonce):
        return hmac.digest(key, purpose + nonce, "sha256")

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(15)
            super().setup()

        def log_message(self, *_):
            pass

        def nonce(self):
            values = self.headers.get_all("X-GigaAM-Nonce", [])
            if len(values) != 1:
                return None
            value = values[0].encode("latin-1")
            if len(value) != 64 or any(byte not in b"0123456789abcdef" for byte in value):
                return None
            return value

        def do_GET(self):
            if self.path != "/proof":
                self.send_error(404)
                return
            nonce = self.nonce()
            if nonce is None:
                self.send_error(400)
                return
            proof = mac(b"proof:", nonce)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(proof)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(proof)

        def do_POST(self):
            if self.path != "/transcribe":
                self.send_error(404)
                return
            nonce = self.nonce()
            auth = self.headers.get("Authorization", "").encode("latin-1")
            if nonce is None or not secrets.compare_digest(
                    auth, b"GigaAM " + mac(b"transcribe:", nonce).hex().encode("ascii")):
                self.send_error(401)
                return
            lengths = self.headers.get_all("Content-Length", [])
            if (self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1
                    or not lengths[0].isascii() or not lengths[0].isdecimal() or len(lengths[0]) > 8):
                self.send_error(400)
                return
            length = int(lengths[0])
            if not 0 < length <= MAX_AUDIO_BYTES or length % 4:
                self.send_error(400)
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Connection", "close")
            self.end_headers()

            def send(record):
                self.wfile.write(json.dumps(record, ensure_ascii=True).encode("ascii") + b"\n")
                self.wfile.flush()

            try:
                recognizer = OnnxGigaAMStreaming(config, sessions, future_context_ms=320)
                remaining = length
                while remaining:
                    count = min(PACKET_BYTES, remaining)
                    packet = self.rfile.read(count)
                    if len(packet) != count:
                        raise ValueError("Incomplete audio")
                    remaining -= count
                    audio = torch.from_numpy(np.frombuffer(packet, dtype="<f4").copy())
                    delta = recognizer.transcribe_partial(audio)["e2e"].text
                    if delta:
                        send({"text": delta})
                delta = recognizer.flush()["e2e"].text
                if delta:
                    send({"text": delta})
                send({"end": True})
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
            except Exception:
                print("GigaAM could not finish a request.", file=sys.stderr, flush=True)
                try:
                    send({"error": True})
                except OSError:
                    pass

    return Handler


class LiveServer(ThreadingMixIn, TCPServer):
    """Admit at most one live decoder so held sockets cannot accumulate inference state."""

    daemon_threads = True
    request_queue_size = 2

    def __init__(self, address, handler):
        self.slot = BoundedSemaphore(1)
        super().__init__(address, handler)

    def process_request(self, request, address):
        if not self.slot.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slot.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slot.release()


def make_live_handler(token, config, sessions):
    class Handler(StreamRequestHandler):
        def handle(self):
            idle_timeout = 3
            deadline = time.monotonic() + 630

            def read(count):
                self.request.settimeout(max(0.001, min(idle_timeout, deadline - time.monotonic())))
                data = self.rfile.read(count)
                if len(data) != count:
                    raise EOFError
                return data

            def send(record):
                data = json.dumps(record, ensure_ascii=True).encode("ascii")
                if len(data) > 65536:
                    raise ValueError("Transcript update exceeds the frame limit")
                self.wfile.write(struct.pack("<I", len(data)) + data)

            try:
                key = token.encode("ascii")
                client_nonce = read(32)
                server_nonce = secrets.token_bytes(32)
                nonces = client_nonce + server_nonce
                server_proof = hmac.digest(key, b"gigaam-live-v1/server\0" + nonces, "sha256")
                self.wfile.write(server_nonce + server_proof)
                client_proof = hmac.digest(key, b"gigaam-live-v1/client\0" + nonces, "sha256")
                if not secrets.compare_digest(read(32), client_proof):
                    return
            except (OSError, EOFError):
                return

            # Let the public WebSocket enforce its own 20-second idle deadline first.
            idle_timeout = 25
            try:
                recognizer = OnnxGigaAMStreaming(config, sessions, future_context_ms=320)
                send({"ready": True})
                pending = bytearray()
                received = 0

                def recognize(packet):
                    audio = torch.from_numpy(np.frombuffer(packet, dtype="<f4").copy())
                    return recognizer.transcribe_partial(audio)["e2e"].text

                while time.monotonic() < deadline:
                    size, = struct.unpack("<I", read(4))
                    if size == 0:
                        tail = recognize(pending) if pending else ""
                        tail += recognizer.flush()["e2e"].text
                        send({"text": tail, "end": True})
                        return
                    received += size
                    if size > PACKET_BYTES or size % 4 or received > MAX_AUDIO_BYTES:
                        raise ValueError("Invalid live PCM frame")
                    pending.extend(read(size))
                    text = ""
                    if len(pending) >= PACKET_BYTES:
                        text = recognize(pending[:PACKET_BYTES])
                        del pending[:PACKET_BYTES]
                    send({"text": text})
            except (EOFError, OSError):
                return
            except Exception:
                print("GigaAM could not finish a live session.", file=sys.stderr, flush=True)
                try:
                    send({"error": True})
                except OSError:
                    pass

    return Handler


def main():
    os.umask(0o077)
    root = Path(sys.argv[1])
    models = root / "onnx"
    prefix = (models / "prefix.txt").read_text(encoding="utf-8").strip()
    if prefix != "v4_rnnt_320ms":
        raise SystemExit("Run setup_gigaam.sh first to install the supported model.")
    descriptor = root / "worker.json"
    with (root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A GigaAM worker is already running.") from None
        descriptor.unlink(missing_ok=True)
        torch.set_num_threads(2)
        sessions, config = load_onnx(models, prefix, provider="CPUExecutionProvider", num_threads=2)
        token = secrets.token_hex(32)

        def stop(*_):
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        with (
            HTTPServer(("127.0.0.1", 0), make_handler(token, config, sessions)) as server,
            LiveServer(("127.0.0.1", 0), make_live_handler(token, config, sessions)) as live,
        ):
            Thread(target=live.serve_forever, daemon=True).start()
            try:
                with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as record:
                    path = Path(record.name)
                    try:
                        json.dump({"port": server.server_port, "live_port": live.server_address[1], "token": token}, record)
                        record.flush()
                        path.replace(descriptor)
                    finally:
                        path.unlink(missing_ok=True)
                print("GigaAM is ready. Keep this terminal open while using it.", flush=True)
                server.serve_forever()
            finally:
                descriptor.unlink(missing_ok=True)
                live.shutdown()


if __name__ == "__main__":
    main()
