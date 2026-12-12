#!/usr/bin/env bash
# Install a separate, opt-in inference environment; do not change the app or its defaults.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
bundle_id=pfrankov.WhisperServer
container="$HOME/Library/Containers/$bundle_id/Data/Library/Application Support"
root="${GIGAAM_ROOT:-$container/$bundle_id/Models/GigaAM}"

if [[ "${1:-}" == --serve ]]; then
  exec "$root/venv/bin/python" -I "$here/gigaam_worker.py" "$root"
fi
if [[ -z "${GIGAAM_ROOT:-}" && ! -d "$container" ]]; then
  echo "Open WhisperServer once before setting up GigaAM." >&2
  exit 1
fi

python="${PYTHON:-python3}"
revision=e9bbf2e773eedd217c6f0d3b89b9728c41332b7d

umask 077
mkdir -p "$root"
root="$(cd "$root" && pwd)"
if ! mkdir "$root/.setup-lock"; then
  echo "GigaAM setup already running (or left a stale .setup-lock)." >&2
  exit 1
fi
trap 'rmdir "$root/.setup-lock"' EXIT
"$python" -m venv "$root/venv"
if [[ "$(uname -s)" == Linux ]]; then
  "$root/venv/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.10.0" "torchaudio==2.10.0"
fi
"$root/venv/bin/python" -m pip install 'torch==2.10.0' 'torchaudio==2.10.0' \
  "gigaam @ git+https://github.com/salute-developers/GigaAM.git@$revision"

"$root/venv/bin/python" - "$root" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import gigaam
import torch
from gigaam.onnx_utils import OnnxGigaAMStreaming, load_onnx

root = Path(sys.argv[1])
torch.set_num_threads(2)
models = root / "onnx"
if (models / "prefix.txt").is_file():
    print(f"Already exported: {models}")
    raise SystemExit(0)
if models.exists():
    raise SystemExit(f"Remove incomplete export before retrying: {models}")
# The upstream exporter loads a pickle checkpoint. Verify the exact upstream
# bytes before letting it deserialize anything, including a preexisting cache.
checksums = {
    "v4_rnnt.ckpt": "3b44d3f09af3619e5a36efa86debc2807158e077457d41f683b9155ca7bd5f19",
    "v4_rnnt_e2e_tokenizer.model": "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
    "v4_rnnt_raw_tokenizer.model": "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
}
base_url = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise SystemExit(f"Invalid GigaAM checksum: {path}")


def download_verified_weights(weights):
    for filename, expected in checksums.items():
        target = weights / filename
        print(f"Downloading {filename}...", flush=True)
        with urlopen(f"{base_url}/{filename}", timeout=60) as source, target.open("wb") as output:
            shutil.copyfileobj(source, output)
        verify(target, expected)


def retain_streaming_graphs(directory, prefix):
    # The upload API uses the incremental encoder, not the separate whole-file graph.
    files_to_remove = set()
    for path in (directory / f"{prefix}.streaming.json", directory / "streaming.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for key in ("whole", "advance"):
            graph = manifest.pop(key, None)
            if graph:
                files_to_remove.add(Path(graph["file"]).name)
        path.write_text(json.dumps(manifest), encoding="utf-8")
    for filename in files_to_remove:
        (directory / filename).unlink()


with TemporaryDirectory(prefix="export-", dir=root) as staging:
    weights = Path(staging) / "weights"
    weights.mkdir()
    download_verified_weights(weights)
    exported = Path(staging) / "onnx"
    exported.mkdir()
    model = gigaam.load_model(
        "v4_rnnt", streaming=True, future_context_ms=320, device="cpu",
        download_root=str(weights),
    )
    prefix = model.to_onnx(str(exported), dynamic_context=False)
    del model
    retain_streaming_graphs(exported, prefix)
    sessions, config = load_onnx(
        exported, prefix, provider="CPUExecutionProvider", num_threads=2
    )
    check = OnnxGigaAMStreaming(config, sessions, future_context_ms=320)
    check.transcribe_partial(torch.zeros(5120))
    check.flush()
    (exported / "prefix.txt").write_text(prefix + "\n", encoding="utf-8")
    os.rename(exported, models)
print(f"GigaAM ONNX ready: {models}")
PY
