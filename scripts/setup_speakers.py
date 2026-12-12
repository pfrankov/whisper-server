"""Stage the optional local Parakeet diarization runtime and verified ONNX models."""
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


def asset(path, url, size, digest):
    if path.is_file() and path.stat().st_size == size and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    with urlopen(BASE + url, timeout=90) as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unverified model file: {path.name}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(data)
    Path(out.name).replace(path)


def setup(root):
    root.mkdir(exist_ok=True, parents=True)
    env = root / "venv"
    venv.create(env, with_pip=True, symlinks=True)
    python = env / "bin/python"
    subprocess.run([python, "-m", "pip", "install", "--only-binary=:all:", "sherpa-onnx==2.0.4",
                    "numpy==2.4.3"], check=True, timeout=300)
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
    setup(parser.parse_args().directory.resolve())
