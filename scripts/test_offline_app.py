"""Start the packaged macOS app with outbound IP access denied on a disposable runner."""
from functools import partial
import hashlib
import os
import plistlib
from pathlib import Path
import subprocess
import time

from test_headless import ENDPOINT, FIXTURE, MODEL, check_text, request


def entitlements(bundle):
    raw = subprocess.check_output(["codesign", "-d", "--entitlements", ":-", bundle], stderr=subprocess.DEVNULL)
    return plistlib.loads(raw)


def offline_copy(root, original):
    # A second sandbox-exec profile kills App Sandbox processes before main.
    # Restrict the existing sandbox on a disposable copy instead.
    permissions = entitlements(original)
    assert permissions["com.apple.security.app-sandbox"] and permissions["com.apple.security.network.server"]
    assert permissions.pop("com.apple.security.network.client") is True
    copy = root / "offline/WhisperServer.app"
    copy.parent.mkdir()
    subprocess.run(["ditto", original, copy], check=True)
    profile = root / "offline/permissions.plist"
    profile.write_bytes(plistlib.dumps(permissions))
    subprocess.run(["codesign", "--force", "--sign", "-", "--entitlements", profile, copy], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", copy], check=True)
    assert entitlements(copy) == permissions
    return copy


def check():
    if os.environ.get("GITHUB_ACTIONS") != "true" or not __debug__:
        raise SystemExit("Run only on a disposable GitHub runner with assertions enabled.")
    root = Path(os.environ["QA_ROOT"])
    original = root / "extracted/WhisperServer.app"
    binary = Path("Contents/MacOS/WhisperServer")
    before = hashlib.sha256((original / binary).read_bytes()).digest()
    executable = offline_copy(root, original) / binary
    # The app binds localhost, which may resolve to ::1. The CLI defaults to IPv4.
    port = 12017
    local = partial(request, port, host="localhost")
    listener = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True)
    assert listener.returncode == 1 and not listener.stdout, "Port occupied before offline launch"
    with (root / "evidence/offline-launch.log").open("w") as log:
        # Exercise a real Cocoa launch override. Vapor must still start its HTTP server.
        proc = subprocess.Popen([executable, "-selectedProvider", "tinyasr"], stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                assert proc.poll() is None, f"Application exited during offline launch ({proc.returncode})"
                try:
                    catalog = local("/v1/models")
                    break
                except ConnectionRefusedError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("Offline server did not start")
            assert any(item["id"] == MODEL for item in catalog["data"])
            status = local(ENDPOINT + "/status?model=tiny-q5_1")
            assert status["availability"] == "missing", status
            result = local(ENDPOINT, model=MODEL, language="en", audio=FIXTURE.read_bytes())
            check_text(result["text"])
            print("Restricted app copy served TinyASR offline without a Whisper cache.", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    # The menu bar application can remain open after Vapor stops.
                    proc.kill()
                    proc.wait(timeout=10)
    stopped = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True)
    assert stopped.returncode == 1 and not stopped.stdout, "Offline app still listening"
    assert hashlib.sha256((original / binary).read_bytes()).digest() == before
    subprocess.run(["codesign", "--verify", "--deep", "--strict", original], check=True)


if __name__ == "__main__":
    check()
