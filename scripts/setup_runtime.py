"""Stage the optional local recognition runtime and verified model files."""
import argparse
import ctypes
import hashlib
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import Request, urlopen
import venv


BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SEGMENTATION = "sherpa-onnx-reverb-diarization-v1"
EMBEDDING = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"


STREAMING = {
    "nemotron-speech-streaming-en-0.6b": (
        "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25", 463945051,
        "78e2b79fcf7271553a74402a76b771b09ea40117a39566a79f52235b23db6358",
    ),
    "nemotron-3.5-asr-streaming-multilingual-0.6b": (
        "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11", 475271763,
        "c6bf5e0df765f9d5b43bc9e0536d4b4b3e7d40bdf5ecf13e45f134c51c05ae3a",
    ),
}


COHERE_FILES = {
    "generation_config.json": (250, "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4"),
    "alignment_tokenizer/tokenizer_config.json": (269, "0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68"),
    "processor_config.json": (1187, "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773"),
    "chat_template.jinja": (1921, "54a355aeca36937a3152140f93316847497717c68bdcbd534ec0db154812746c"),
    "special_tokens_map.json": (4086, "d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf"),
    "tokenizer_config.json": (4238, "9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3"),
    "alignment_tokenizer/tokenizer.json": (1639617, "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587"),
    "tokenizer.json": (1816684, "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
}

TRANSFORMERS = {
    "cohere-transcribe-2.0-nano": (
        "CohereLabs/cohere-transcribe-2.0-nano", "bb5db01cc62986c11ea68c7e141ca95a262cc35b",
        {
            **COHERE_FILES,
            "config.json": (1936, "257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95"),
            "model.safetensors": (912147414, "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"),
        },
    ),
    "cohere-transcribe-2.0": (
        "CohereLabs/cohere-transcribe-2.0", "e317dfd3fbb332e2478a9d8f6672a5a73731ce6b",
        {
            **COHERE_FILES,
            "config.json": (1938, "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68"),
            "model.safetensors": (4294823566, "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30"),
        },
    ),
    "nemotron-labs-unified-asr-0.6b": (
        "nyamkhuu/Nemotron-Labs-Unified-ASR-0.6B-hf", "3b74531bbf85ce490b2624862e697b24713c9127",
        {
            "generation_config.json": (214, "05919a65a7e977d4bf146b286fd13320d5c75234fc142f3910a768f899af9333"),
            "tokenizer_config.json": (266, "7d1ff8504f2c6fc5ba0d227486dd82b7c862a6ff486fa0b24182c072e2ce217e"),
            "processor_config.json": (2439, "26b27f1e2205af67ff786cd5aceb0db5687287d2dd1f28cbe552e2b42fe2021a"),
            "tokenizer.json": (690200, "0bd66b0b5864820c1efa2de68ea311d5c850fd37f3394c598492e9289c9aa71f"),
            "config.json": (1160, "72188607a0a0f455b37d69f93d548b0e64c7579060d9c3ce8d2e4bcb58a4787c"),
            "model.safetensors": (2506943232, "2e3c89192c3fa06a4594faa974a76a913e7d714847156ac3fb62e3cbd7065b2d"),
        },
    ),
}


def verified(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        while chunk := stream.read(1024 * 1024):
            checksum.update(chunk)
        return checksum.hexdigest() == digest


def asset(path, url, size, digest):
    if verified(path, size, digest):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / path.name
        # Resume one interrupted multi-GB download within this setup invocation.
        for attempt in range(2):
            offset = target.stat().st_size if target.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                with urlopen(Request(url, headers=headers), timeout=90) as stream:
                    position = stream.headers.get("Content-Range", "")
                    if offset and (stream.status != 206 or not position.startswith(f"bytes {offset}-")):
                        raise ValueError(f"Unexpected download range for {path.name}")
                    with target.open("ab") as out:
                        while chunk := stream.read(1024 * 1024):
                            if out.tell() + len(chunk) > size:
                                raise ValueError(f"Oversized file: {path.name}")
                            out.write(chunk)
                if target.stat().st_size == size:
                    break
            except (TimeoutError, ConnectionError):
                if attempt:
                    raise
        if not verified(target, size, digest):
            raise ValueError(f"Unverified model file: {path.name}")
        target.replace(path)


def install_streaming(root, name):
    package, size, digest = STREAMING[name]
    files = ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx")
    with tempfile.TemporaryDirectory(dir=root) as temp:
        archive = Path(temp) / (package + ".tar.bz2")
        if verified(root / archive.name, size, digest):
            archive = root / archive.name
        else:
            asset(archive, BASE + "asr-models/" + archive.name, size, digest)
        target = root / name
        target.mkdir(exist_ok=True)
        with tarfile.open(archive, "r|bz2") as bundle:
            for info in bundle:
                filename = Path(info.name).name
                if info.isfile() and filename in files and info.name == f"{package}/{filename}":
                    with bundle.extractfile(info) as source, (Path(temp) / filename).open("wb") as out:
                        shutil.copyfileobj(source, out)
        for filename in files:
            (Path(temp) / filename).replace(target / filename)


def cuda_version():
    """Probe the visible driver, including device masks and container permissions."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        version = ctypes.c_int()
        count = ctypes.c_int()
        if (driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
                and count.value > 0 and driver.cuDriverGetVersion(ctypes.byref(version)) == 0):
            return version.value
    except (OSError, AttributeError):
        pass
    return 0


def rocm_available():
    if not os.access("/dev/kfd", os.R_OK | os.W_OK) or not shutil.which("rocminfo"):
        return False
    try:
        probe = subprocess.run(["rocminfo"], capture_output=True, timeout=10, text=True, check=True)
    except (OSError, subprocess.SubprocessError):
        return False
    return any(line.strip().startswith("Name:") and "gfx" in line for line in probe.stdout.splitlines())


def torch_install():
    if sys.platform != "linux":
        return ["torch==2.10.0"]
    version = cuda_version()
    if version >= 12080:
        build = "cu128"
    elif version >= 12060:
        build = "cu126"
    elif platform.machine() == "x86_64" and rocm_available():
        build = "rocm7.1"
    else:
        build = "cpu"
    # The local version suffix also upgrades a previously installed CPU wheel.
    return ["--index-url", f"https://download.pytorch.org/whl/{build}", f"torch==2.10.0+{build}"]


def setup(root, speakers, models):
    root.mkdir(exist_ok=True, parents=True)
    env = root / "venv"
    venv.create(env, with_pip=True, symlinks=True)
    python = env / "bin/python"
    pip = [python, "-m", "pip", "install", "--only-binary=:all:"]
    requirements = ["numpy==2.4.3"]
    if speakers or STREAMING.keys() & set(models):
        requirements.append("sherpa-onnx==2.0.4")
    if TRANSFORMERS.keys() & set(models):
        subprocess.run(pip + torch_install(), check=True, timeout=900)
        requirements.append("transformers==5.27.1")
    subprocess.run(pip + requirements, check=True, timeout=300)
    script = root / "recognition_worker.py"
    shutil.copyfile(Path(__file__).with_name(script.name), script)
    for name in dict.fromkeys(models):
        if name in TRANSFORMERS:
            repo, revision, files = TRANSFORMERS[name]
            for filename, (size, digest) in files.items():
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
                asset(root / name / filename, url, size, digest)
        else:
            install_streaming(root, name)
        subprocess.run([python, "-I", script, name, "--check"], check=True, timeout=120)
    if not speakers:
        return
    archive = root / "segmentation.tar.bz2"
    asset(archive, BASE + f"speaker-segmentation-models/{SEGMENTATION}.tar.bz2", 10918585,
          "615761e980be1688da0ef81618c056134d63aa55ea0a5f1494c47393b9398eab")
    with tarfile.open(archive, "r:bz2") as bundle:
        with bundle.extractfile(f"{SEGMENTATION}/model.onnx") as model:
            (root / "segmentation.onnx").write_bytes(model.read())
    asset(root / "embedding.onnx", BASE + "speaker-recongition-models/" + EMBEDDING, 39593762,
          "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498")
    shutil.copyfile(Path(__file__).with_name("speaker_turns.py"), root / "speaker_turns.py")
    subprocess.run([python, "-I", root / "speaker_turns.py", "--check"], check=True, timeout=45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--speakers", action="store_true")
    parser.add_argument("--model", action="append", choices=[*STREAMING, *TRANSFORMERS], default=[])
    args = parser.parse_args()
    if not (args.speakers or args.model):
        parser.error("Choose --speakers or --model.")
    setup(args.directory.resolve(), args.speakers, args.model)
