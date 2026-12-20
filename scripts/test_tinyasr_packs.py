"""Exercise every catalog entry on a short public input. This is a compatibility check, not WER."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.parse import urlencode
import wave

from test_headless import ENDPOINT, FIXTURE, request
from test_tinyasr_live import Client


def check(binary, bundled, source, work):
    spec = json.loads((Path(__file__).resolve().parents[1] / "ThirdParty/TinyASRGPU/checkpoint.json").read_text())
    with wave.open(str(FIXTURE)) as audio:
        assert audio.getsampwidth() == 2 and audio.getframerate() == 16000 and audio.getnchannels() == 1
        pcm = audio.readframes(16_000 * 3)
    short = io.BytesIO()
    with wave.open(short, 'wb') as clip:
        clip.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        clip.writeframes(pcm)
    for name in ('en-ru-uk.tzf', 'silero_vad.onnx'):
        shutil.copyfile(bundled / name, work / name)
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    with (work / "service.log").open("w") as log:
        process = subprocess.Popen([binary, "serve", "--models", work, "--offline", "--port", str(port)],
                                   cwd=binary.parent, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        try:
            for _ in range(150):
                assert process.poll() is None
                try:
                    catalog = request(port, "/v1/models")
                    break
                except ConnectionError:
                    time.sleep(.1)
            else:
                raise TimeoutError("Server did not start")
            codes = next(m for m in catalog["data"] if m["provider"] == "tinyasr")["capabilities"]["language_codes"]
            verified = []
            for pack in spec["models"]:
                name = pack["name"] + ".gz"
                path = work / name
                with path.open("wb") as dst:
                    subprocess.run(["git", "-C", source, "show", spec["revision"] + ":models/" + name],
                                   stdout=dst, check=True, timeout=120)
                compressed = path.read_bytes()
                assert len(compressed) == pack["gzipSize"]
                assert hashlib.sha256(compressed).hexdigest() == pack["gzipSha256"], name
                raw = gzip.decompress(compressed)
                assert len(raw) == pack["size"] and hashlib.sha256(raw).hexdigest() == pack["sha256"], name
                for language in pack["languages"]:
                    query = urlencode({"model": "tinyasr", "language": language})
                    status = request(port, ENDPOINT + "/status?" + query)
                    assert status["availability"] == "local", status
                    result = request(port, ENDPOINT, model="tinyasr", language=language, audio=short.getvalue())
                    assert isinstance(result["text"], str)
                    with Client(f"http://127.0.0.1:{port}", query=query) as client:
                        assert client.receive()["type"] == "ready"
                        for offset in range(0, len(pcm), 4096):
                            client.send(2, pcm[offset:offset+4096])
                        client.send(1, b'{"type":"finish"}')
                        while (event := client.receive())["type"] != "end":
                            assert event["type"] == "transcript", event
                        client.expect_close_and_eof()
                    verified.append(language)
                    print(len(verified), name, language, "batch and live passed", flush=True)
                path.unlink()
            assert sorted(codes) == sorted(verified)
            print(f"Verified {len(spec['models'])} packs and {len(verified)} language codes", flush=True)
        except Exception:
            log.flush()
            print((work / "service.log").read_text(errors='replace')[-1500:])
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("tinyasr_checkout", type=Path)
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        check(opts.binary.resolve(), opts.models.resolve(), opts.tinyasr_checkout.resolve(), Path(folder))
