"""Start the packaged macOS app with outbound IP access denied on a disposable runner."""
import os
from pathlib import Path
import subprocess
import time

from test_headless import ENDPOINT, FIXTURE, MODEL, check_text, request


def check():
    if os.environ.get("GITHUB_ACTIONS") != "true" or not __debug__:
        raise SystemExit("Run only on a disposable GitHub runner with assertions enabled.")
    root = Path(os.environ["QA_ROOT"])
    executable = root / "extracted/WhisperServer.app/Contents/MacOS/WhisperServer"
    port = 12017
    listener = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True)
    assert listener.returncode == 1 and not listener.stdout, "Port occupied before offline launch"
    profile = '(version 1)(allow default)(deny network-outbound (remote ip "*:*"))'
    with (root / "evidence/offline-launch.log").open("w") as log:
        proc = subprocess.Popen(["sandbox-exec", "-p", profile, executable], stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                assert proc.poll() is None, "Application exited during offline launch"
                try:
                    catalog = request(port, "/v1/models")
                    break
                except ConnectionRefusedError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("Offline server did not start")
            assert any(item["id"] == MODEL for item in catalog["data"])
            status = request(port, ENDPOINT + "/status?model=tiny-q5_1")
            assert status["availability"] == "missing", status
            result = request(port, ENDPOINT, model=MODEL, language="en", audio=FIXTURE.read_bytes())
            check_text(result["text"])
            print("Extracted app served TinyASR offline without a Whisper cache.", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)


if __name__ == "__main__":
    check()
