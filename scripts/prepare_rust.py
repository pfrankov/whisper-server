"""Stage the exact TinyASR GPU word filters and the locked Rust sources for a distribution."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "ThirdParty/Cargo.lock"
RANK = ROOT / ".build/tinyasr-rank"
REVISION = "def229ccd068c59a1a0557dee2bc22802fa6d2bb"
TABLES = {
    "de": (640, "ee76a6661754f1069a833239bf2605cd482c9e7e3f84d0786961e0685152df51"),
    "en": (320, "75f4c64696210cf1fa50183ea99211104e848d14ed3af43f619c984eb76b7d84"),
    "fr": (320, "f7e6e5c3ec93d66e3fcc56c0dece6b73b34898b993013137e66162fe03285dfb"),
    "ru": (960, "0f7f98b3d218d568bd3d521ca31b22a2c841346284610caf4295fca186a9d488"),
    "uk": (640, "39370b65b979179639f57921fba720b2418abeb6ea1e49f3f9c64ab199cd7983"),
}


def table(code):
    kib, sha = TABLES[code]
    size = kib * 1024 + 512
    path = RANK / (code + ".bin")
    if path.is_file() and path.stat().st_size == size and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
        return
    if os.environ.get("CARGO_NET_OFFLINE") == "true":
        raise ValueError(f"Missing or damaged offline word table {path.name}")
    url = f"https://raw.githubusercontent.com/pfrankov/tinyasr-gpu/{REVISION}/ranking/tables/{path.name}"
    with urlopen(url, timeout=60) as source:
        data = source.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Unexpected word table {path.name}")
    with tempfile.TemporaryDirectory(dir=RANK) as tmp:
        staged = Path(tmp) / path.name
        staged.write_bytes(data)
        staged.replace(path)


def detector():
    sha = "fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc"
    path = RANK / "tinylid.bin"
    if path.is_file() and path.stat().st_size == 4_443_098 and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
        return
    if os.environ.get("CARGO_NET_OFFLINE") == "true":
        raise ValueError("Missing or damaged offline language detector")
    spec = json.loads((ROOT / "ThirdParty/TinyASRGPU/checkpoint.json").read_text())
    url = "https://raw.githubusercontent.com/dkaraush/tinyasr/" + spec["revision"] + "/models/tinylid.bin.gz"
    with urlopen(url, timeout=60) as source:
        packed = source.read(3_878_013)
    if hashlib.sha256(packed).hexdigest() != "3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79":
        raise ValueError("Unexpected language detector archive")
    data = gzip.decompress(packed)
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Unexpected language detector")
    with tempfile.TemporaryDirectory(dir=RANK) as tmp:
        staged = Path(tmp) / path.name
        staged.write_bytes(data)
        staged.replace(path)


def prepare():
    RANK.mkdir(parents=True, exist_ok=True)
    detector()
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(table, TABLES))
    subprocess.run(["cargo", "fetch", "--locked", "--manifest-path", str(LOCK.with_name("Cargo.toml"))],
                   check=True, cwd=ROOT, timeout=600)


def is_crate_notice(path):
    if path.is_symlink() or not path.is_file():
        return False
    if path.name.upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYING", "COPYRIGHT")):
        return True
    # r-efi ships its full MIT notice and copyright list in AUTHORS.
    # A list of names alone cannot satisfy the distribution check.
    if path.name == "AUTHORS":
        contents = path.read_bytes()
        return (contents.startswith(b"LICENSE:") and b"AUTHORS-MIT:" in contents
                and b"Permission is hereby granted" in contents and b"Copyright (C)" in contents)
    return False


def stage_dependencies(notices):
    """Copy notices from the same archives Cargo verified, including target-specific crates."""
    import tomllib
    source = ROOT / ".build/rust-vendor"
    subprocess.run(["cargo", "vendor", "--locked", "--offline", "--versioned-dirs",
                    "--manifest-path", str(LOCK.with_name("Cargo.toml")), str(source)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL, timeout=300)
    expected = {f"{p['name']}-{p['version']}": p["checksum"]
                for p in tomllib.loads(LOCK.read_text())["package"] if "source" in p}
    if set(expected) != {path.name for path in source.iterdir()}:
        raise ValueError("Vendored Rust package set differs from the lockfile")
    folder = notices / "Rust" / "crates"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "ThirdParty/RustNotices", folder / "upstream", dirs_exist_ok=True)
    summary = []
    for name, digest in sorted(expected.items()):
        crate = source / name
        if json.loads((crate / ".cargo-checksum.json").read_text())["package"] != digest:
            raise ValueError(f"Rust source checksum mismatch for {name}")
        package = tomllib.loads((crate / "Cargo.toml").read_text())["package"]
        summary.append({key: package.get(key) for key in ("name", "version", "license", "repository", "authors")})
        copied = 0
        for path in sorted(crate.rglob("*")):
            if is_crate_notice(path):
                dest = folder / name / path.relative_to(crate)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
                copied += 1
        if not copied and package.get("repository") not in (
            "https://github.com/madsmtm/objc2", "https://github.com/aclysma/profiling", "https://github.com/gfx-rs/rspirv"
        ):
            raise ValueError(f"No license notice for {name}")
    (folder / "packages.json").write_text(json.dumps(summary, indent=2) + "\n")
    return source


if __name__ == "__main__":
    prepare()
