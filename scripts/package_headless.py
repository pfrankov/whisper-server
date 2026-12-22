"""Build a redistributable CLI archive from verified release inputs and test the extracted files."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile

from package_corresponding_source import git, install_notices
from prepare_tinyasr_assets import ASSETS, prepare
from release_version import expected_app_version


def run(*args, **kwargs):
    return subprocess.check_output(args, text=True, timeout=90, **kwargs).strip()


def package():
    root = Path(__file__).resolve().parents[1]
    build = root / ".build/headless"
    output = build / "distribution"
    output.mkdir(exist_ok=True)
    version, number = expected_app_version()
    platform_id = {("Darwin", "arm64"): "macos-arm64", ("Linux", "x86_64"): "linux-x86_64"}[
        platform.system(), platform.machine()]
    name = "whisper-server-" + platform_id
    archive = output / (name + ".tar.gz")
    pins = json.loads((root / "Package.resolved").read_text())["pins"]
    app_lock = root / "WhisperServer.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved"
    app_pins = {p["identity"]: p["state"]["revision"] for p in json.loads(app_lock.read_text())["pins"]}
    components = [("whisper.cpp", build / "whisper.cpp", git(build / "whisper.cpp", "rev-parse", "HEAD"))]
    for pin in pins:
        identity, revision = pin["identity"], pin["state"]["revision"]
        checkout = root / ".build/checkouts" / identity
        if app_pins.get(identity) != revision or git(checkout, "rev-parse", "HEAD") != revision:
            raise ValueError(f"{identity} differs from the corresponding source revision")
        components.append((identity, checkout, revision))
    prepare(build / "TinyASRModels", None, verify_only=True)
    with tempfile.TemporaryDirectory() as work:
        staging = Path(work) / name
        models = staging / "TinyASRModels"
        models.mkdir(parents=True)
        for filename, *_ in ASSETS:
            shutil.copyfile(build / "TinyASRModels" / filename, models / filename)
        binary = staging / "whisper-server"
        shutil.copy2(build / binary.name, binary)
        if sys.platform == "darwin":
            for lib in ("default.metallib", "ggml-tensor.metallib"):
                shutil.copyfile(build / lib, staging / lib)
            run("codesign", "--force", "--sign", "-", binary)
            run("codesign", "--verify", "--strict", binary)
        rust = Path(run("rustc", "--print", "sysroot"))
        install_notices(root, components, staging / "Open Source Notices", rust)
        for path in ("examples/transcribe", "docs/tinyasr.md", "docs/tinyasr-4090.md", "docs/tinyasr-4090.csv",
                     "docs/tinyasr-quality.md", "docs/tinyasr-quality.csv", "docs/tinyasr-http.csv",
                     "docs/model-storage.md", "docs/portability.md", "docs/distribution-licensing.md", "docs/gigaam.md",
                     "docs/openai-realtime-transcription.md", "scripts/setup_runtime.py",
                     "scripts/speaker_turns.py", "scripts/recognition_worker.py",
                     "scripts/setup_gigaam.sh", "scripts/gigaam_worker.py"):
            (staging / path).parent.mkdir(exist_ok=True)
            shutil.copy2(root / path, staging / path)
        # The installation guide moves up one level in the console archive.
        guide = (root / "docs/cli-install.md").read_text()
        (staging / "README.md").write_text(guide.replace("](./", "](docs/"))
        shutil.copyfile(root / "jfk.wav", staging / "jfk.wav")
        metadata = dict(version=version, build=number, platform=platform_id, commit=git(root, "rev-parse", "HEAD"),
                        whisper_cpp_revision=components[0][2], swift=run("swift", "--version"), rust=run("rustc", "--version"),
                        executable_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
        (staging / "build-provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
        with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
            tar.add(staging, arcname=name)
        unpacked = Path(work) / "clean install"
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        home = unpacked / name
        binary = home / binary.name
        if run(binary, "--version", cwd=work) != f"WhisperServer {version} (build {number})":
            raise ValueError("Incorrect version in the extracted executable")
        prepare(home / "TinyASRModels", None, verify_only=True)
        text = run(binary, "transcribe", home / "jfk.wav", "--offline", "--language", "en", cwd=work)
        if "your country" not in text.lower():
            raise ValueError("Offline transcription failed")
        print(name, version, text, flush=True)
        subprocess.run([sys.executable, "scripts/test_headless.py", binary, "--models", home / "TinyASRModels"],
                       check=True, timeout=1200)
    print(archive)


if __name__ == "__main__":
    package()
