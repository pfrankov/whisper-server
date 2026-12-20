"""Verify and rebuild from an official WhisperServer source archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import zipfile


def unpack(archive, work):
    with zipfile.ZipFile(archive) as source:
        manifest = json.loads(source.read('build-revisions.json'))
        assets = manifest.pop('bundled_assets')
        components = {
            f'{name}.tar.gz': (entry, work / name)
            for name, entry in manifest.items()
            if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name)
        }
        if len(components) != len(manifest) or not {'whisperserver', 'whisper.cpp', 'rust-vendor'} <= manifest.keys():
            raise ValueError('Missing or invalid source component names')
        names = {f'models/{name}' for name in assets if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name)}
        if not names or len(names) != len(assets):
            raise ValueError('Missing or invalid model asset names')
        entries = {name: entry for name, (entry, _) in components.items()}
        entries.update({f'models/{name}': entry for name, entry in assets.items()})
        expected = {*entries, 'build-revisions.json', 'SOURCE.md'}
        if set(source.namelist()) != expected or len(source.namelist()) != len(expected):
            raise ValueError('Source ZIP entries do not match the manifest')
        for name, entry in entries.items():
            with source.open(name) as member:
                if entry['file'] != name or hashlib.file_digest(member, 'sha256').hexdigest() != entry['sha256']:
                    raise ValueError(f'Checksum mismatch: {name}')
        work.mkdir(parents=True, exist_ok=False)
        app = work / 'src/WhisperServer'
        sdk = work / 'calls/whisper.cpp'
        for name, (_, target) in components.items():
            target = {'whisperserver.tar.gz': app, 'whisper.cpp.tar.gz': sdk}.get(name, target)
            with source.open(name) as member, tarfile.open(fileobj=member, mode='r|gz') as tar:
                tar.extractall(target, filter='data')
        for name in names:
            target = work / name
            target.parent.mkdir(exist_ok=True)
            with source.open(name) as member, target.open('xb') as output:
                shutil.copyfileobj(member, output)
        vendor = work / 'rust-vendor'
        lock = app / 'ThirdParty/Cargo.lock'
        if hashlib.sha256(lock.read_bytes()).hexdigest() != manifest['rust-vendor']['revision']:
            raise ValueError('Cargo.lock does not match the archived Rust packages')
        (app / '.build').mkdir(exist_ok=True)
        shutil.copytree(vendor / 'rank', app / '.build/tinyasr-rank')
        (app / '.cargo').mkdir(exist_ok=True)
        (app / '.cargo/config.toml').write_text(
            '[source.crates-io]\nreplace-with = "vendored"\n[source.vendored]\n'
            'directory = "../../rust-vendor/crates"\n[net]\noffline = true\n'
        )
        return app, sdk


def build(app, sdk, work):
    lock = app / 'WhisperServer.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved'
    expected = lock.read_bytes()
    subprocess.run(['bash', str(app / 'scripts/build_whisper_sdk.sh'), str(sdk)], check=True)
    env = dict(os.environ, CARGO_NET_OFFLINE="true", TINYASR_ASSETS_DIR=str(work / 'models'))
    subprocess.run(['bash', 'scripts/build_tinyasr.sh'], cwd=app, env=env, check=True)
    subprocess.run([
        'xcodebuild', 'build', '-project', 'WhisperServer.xcodeproj', '-scheme', 'WhisperServer',
        '-configuration', 'Release', '-destination', 'platform=macOS,arch=arm64',
        '-derivedDataPath', str(work / 'DerivedData'), '-onlyUsePackageVersionsFromResolvedFile',
        'CODE_SIGNING_ALLOWED=NO',
    ], cwd=app, check=True)
    if lock.read_bytes() != expected:
        raise RuntimeError('Xcode modified the pinned Swift package graph')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--build-cli', action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    app, sdk = unpack(args.archive, work)
    if args.build:
        build(app, sdk, work)
    if args.build_cli:
        env = dict(os.environ, CARGO_NET_OFFLINE="true", TINYASR_ASSETS_DIR=str(work / "models"), WHISPER_CPP_SOURCE=str(sdk))
        subprocess.run(["bash", "scripts/build_headless.sh"], cwd=app, env=env, check=True)
        executable = app / ".build/headless/whisper-server"
        subprocess.run([executable, "transcribe", app / "jfk.wav", "--offline", "--language", "en"],
                       env=env, check=True, timeout=60)
