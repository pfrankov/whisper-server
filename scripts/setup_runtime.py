"""Stage the optional local recognition runtime and verified ONNX models."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen
import venv


BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SEGMENTATION = "sherpa-onnx-reverb-diarization-v1"
EMBEDDING = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"


MODELS = {
    "nemotron-speech-streaming-en-0.6b": (
        "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25", 463945051,
        "78e2b79fcf7271553a74402a76b771b09ea40117a39566a79f52235b23db6358",
    ),
    "nemotron-3.5-asr-streaming-multilingual-0.6b": (
        "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11", 475271763,
        "c6bf5e0df765f9d5b43bc9e0536d4b4b3e7d40bdf5ecf13e45f134c51c05ae3a",
    ),
}


def verified(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def asset(path, url, size, digest):
    if verified(path, size, digest):
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / path.name
        with urlopen(BASE + url, timeout=90) as stream, target.open("wb") as out:
            while chunk := stream.read(1024 * 1024):
                if out.tell() + len(chunk) > size:
                    raise ValueError(f"Oversized file: {path.name}")
                out.write(chunk)
        if not verified(target, size, digest):
            raise ValueError(f"Unverified model file: {path.name}")
        target.replace(path)


def install_model(root, python, name):
    package, size, digest = MODELS[name]
    files = ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx")
    script = root / "recognition_worker.py"
    shutil.copyfile(Path(__file__).with_name(script.name), script)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        archive = Path(temp) / (package + ".tar.bz2")
        if verified(root / archive.name, size, digest):
            archive = root / archive.name
        else:
            asset(archive, "asr-models/" + archive.name, size, digest)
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
    subprocess.run([python, "-I", script, name, "--check"], check=True, timeout=90)


def setup(root, speakers, models):
    root.mkdir(exist_ok=True, parents=True)
    env = root / "venv"
    venv.create(env, with_pip=True, symlinks=True)
    python = env / "bin/python"
    subprocess.run([python, "-m", "pip", "install", "--only-binary=:all:", "sherpa-onnx==2.0.4",
                    "numpy==2.4.3"], check=True, timeout=300)
    for name in dict.fromkeys(models):
        install_model(root, python, name)
    if not speakers:
        return
    archive = root / "segmentation.tar.bz2"
    asset(archive, f"speaker-segmentation-models/{SEGMENTATION}.tar.bz2", 10918585,
          "615761e980be1688da0ef81618c056134d63aa55ea0a5f1494c47393b9398eab")
    with tarfile.open(archive, "r:bz2") as bundle:
        with bundle.extractfile(f"{SEGMENTATION}/model.onnx") as model:
            (root / "segmentation.onnx").write_bytes(model.read())
    asset(root / "embedding.onnx", "speaker-recongition-models/" + EMBEDDING, 39593762,
          "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498")
    shutil.copyfile(Path(__file__).with_name("speaker_turns.py"), root / "speaker_turns.py")
    subprocess.run([python, "-I", root / "speaker_turns.py", "--check"], check=True, timeout=45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--speakers", action="store_true")
    parser.add_argument("--model", action="append", choices=MODELS, default=[])
    args = parser.parse_args()
    if not (args.speakers or args.model):
        parser.error("Choose --speakers or --model.")
    setup(args.directory.resolve(), args.speakers, args.model)
