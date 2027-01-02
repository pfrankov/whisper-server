"""Save linked sources at the exact build revisions and install their notices before signing."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import tarfile
import tomllib
import zipfile

from prepare_rust import LOCK, RANK, TABLES, detector, stage_dependencies, table
from prepare_tinyasr_assets import ASSETS, REVISION, prepare


# The exact Apache 2.0 text shipped by the pinned TinyASR release.
APACHE_SHA256 = 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'
# The native ABI implementation retains the previous reviewed source base.
# TZF8 and the embedded formatter are a separately reviewed adaptation.
TINYASR_NATIVE_BASE = 'ded454fb883c967cbb970a866170ada4b7f85fc9'
TINYASR_PNC = '0.2.0'
TINYASR_PNC_SHA = '7a0cfc01e26b2181615c656d724995c92ce12b193ab7099814110a23196ff119'


def check_tinyasr_notices(project):
    for name in ('TinyASR', 'TinyASRGPU'):
        path = project / 'ThirdParty' / name
        manifest = tomllib.loads((path / 'Cargo.toml').read_text())
        package = manifest['package']
        lines = (path / 'UPSTREAM').read_text().splitlines()
        _, revision, license_id = lines[:3]
        if name == 'TinyASR':
            if (revision != TINYASR_NATIVE_BASE
                    or lines[3:5] != [f'model_revision: {REVISION}', f'pnc_crate: tinyasr {TINYASR_PNC}']):
                raise RuntimeError('TinyASR source base and checkpoint adaptation must use reviewed revisions')
            formatter = manifest['dependencies'].get('tinyasr-upstream', {})
            if formatter.get('package') != 'tinyasr' or formatter.get('version') != f'={TINYASR_PNC}':
                raise RuntimeError('Unreviewed native TinyASR punctuation dependency')
        elif manifest['dependencies'].get('tinyasr') != f'={TINYASR_PNC}':
            raise RuntimeError('Unreviewed GPU TinyASR punctuation dependency')
        if (package['license'] != license_id or license_id != 'Apache-2.0'
                or hashlib.sha256((path / 'LICENSE').read_bytes()).hexdigest() != APACHE_SHA256):
            raise RuntimeError(f'{name} is missing its reviewed Apache 2.0 license or metadata')
    lock = tomllib.loads((project / 'ThirdParty/Cargo.lock').read_text())['package']
    formatter = [p for p in lock if p['name'] == 'tinyasr' and p['version'] == TINYASR_PNC]
    if len(formatter) != 1 or formatter[0].get('checksum') != TINYASR_PNC_SHA:
        raise RuntimeError('TinyASR formatter lockfile differs from the reviewed registry artifact')


# Neither package's top-level license describes the vendored copy of BoringSSL.
BORINGSSL = {
    'swift-nio-ssl': ('CNIOBoringSSL', '8eb25be6fa18d475291122887a7bccd3762ff236'),
    'swift-crypto': ('CCryptoBoringSSL', '0226f30467f540a3f62ef48d453f93927da199b6'),
}


def check_boringssl(components):
    packages = {name: repo for name, repo, _ in components}
    for name, (directory, revision) in BORINGSSL.items():
        pin = packages[name] / 'Sources' / directory / 'hash.txt'
        if pin.read_text().split()[-1] != revision:
            raise RuntimeError(f'{name} has an unreviewed BoringSSL revision')


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def install_notices(project, components, notices, rust):
    check_boringssl(components)
    check_tinyasr_notices(project)
    notice_files = (
        'LICENSE', 'docs/distribution-licensing.md',
        'ThirdParty/TinyASR/LICENSE', 'ThirdParty/TinyASR/UPSTREAM', 'ThirdParty/TinyASR/README.md',
        'ThirdParty/TinyASRGPU/LICENSE', 'ThirdParty/TinyASRGPU/UPSTREAM', 'ThirdParty/TinyASRGPU/NOTICE.md',
        'ThirdParty/TinyASRGPU/ranking/README.md',
        'ThirdParty/BoringSSL/LICENSE', 'ThirdParty/BoringSSL/UPSTREAM',
        'ThirdParty/SileroVAD/LICENSE', 'ThirdParty/SileroVAD/UPSTREAM',
    )
    for name in notice_files:
        dst = notices / 'WhisperServer' / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / name, dst)
    vendor = stage_dependencies(notices)
    rust_notice = notices / 'Rust' / 'COPYRIGHT-library.html'
    rust_notice.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rust / 'share/doc/rust/COPYRIGHT-library.html', rust_notice)
    for name, repo, _ in components:
        if name == 'whisperserver':
            continue
        count = 0
        for file in git(repo, 'ls-tree', '-r', '--name-only', 'HEAD').splitlines():
            source = repo / file
            if source.is_symlink() or not source.is_file():
                continue
            if not source.name.upper().startswith(('LICENSE', 'LICENCE', 'COPYING', 'NOTICE', 'COPYRIGHT')):
                continue
            target = notices / name / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            count += 1
        if count == 0:
            raise RuntimeError(f'No license or copyright notices for {name}')
    return vendor


def package(app, output, swift_checkouts, whisper, whisper_revision):
    project = Path(__file__).resolve().parent.parent
    pins = json.loads((project / 'WhisperServer.xcodeproj/project.xcworkspace/'
                      'xcshareddata/swiftpm/Package.resolved').read_text())['pins']
    lookup = {git(p, 'rev-parse', 'HEAD'): p for p in swift_checkouts.iterdir() if (p / '.git').exists()}
    components = [('whisperserver', project, git(project, 'rev-parse', 'HEAD')),
                  ('whisper.cpp', whisper, whisper_revision)]
    components.extend((p['identity'], lookup[p['state']['revision']], p['state']['revision']) for p in pins)
    notices = app / 'Contents/Resources/Open Source Notices'
    rust = Path(subprocess.check_output(['rustc', '+1.91.1', '--print', 'sysroot'], text=True).strip())
    vendor = install_notices(project, components, notices, rust)
    output.mkdir(parents=True, exist_ok=True)
    index = {}
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        path = output / 'WhisperServer-source.zip'
        with zipfile.ZipFile(path, 'w') as destination:
            for name, repo, revision in components:
                if git(repo, 'rev-parse', 'HEAD') != revision:
                    raise RuntimeError(f'{name} does not match the reviewed revision')
                artifact = f'{name}.tar.gz'
                archive = temp / artifact
                subprocess.run(['git', '-C', str(repo), 'archive', '--format=tar.gz',
                                '--output', str(archive), revision], check=True)
                with archive.open('rb') as binary:
                    index[name] = {'revision': revision, 'file': artifact,
                                   'sha256': hashlib.file_digest(binary, 'sha256').hexdigest()}
                destination.write(archive, artifact)
                archive.unlink()
            archive = temp / 'rust-vendor.tar.gz'
            with tarfile.open(archive, 'w:gz', compresslevel=6) as tar:
                tar.add(vendor, arcname='crates')
                detector()
                tar.add(RANK / 'tinylid.bin', arcname='rank/tinylid.bin')
                for code in TABLES:
                    table(code)
                    tar.add(RANK / f'{code}.bin', arcname=f'rank/{code}.bin')
            with archive.open('rb') as binary:
                index['rust-vendor'] = {
                    'revision': hashlib.sha256(LOCK.read_bytes()).hexdigest(),
                    'file': archive.name, 'sha256': hashlib.file_digest(binary, 'sha256').hexdigest(),
                }
            destination.write(archive, archive.name)
            resources = app / 'Contents/Resources/TinyASRModels'
            prepare(resources, None, verify_only=True)
            index['bundled_assets'] = {}
            for name, _, _, size, sha in ASSETS:
                file = f'models/{name}'
                destination.write(resources / name, file, compress_type=zipfile.ZIP_DEFLATED)
                index['bundled_assets'][name] = {
                    'revision': REVISION, 'file': file, 'bytes': size, 'sha256': sha
                }
            destination.writestr('build-revisions.json', json.dumps(index, indent=2) + '\n')
            destination.write(project / 'docs/rebuild-from-source.md', 'SOURCE.md')
        with zipfile.ZipFile(path) as verified:
            if verified.testzip() is not None or len(verified.namelist()) != len(components) + len(ASSETS) + 3:
                raise RuntimeError('Corresponding source archive verification failed')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('app', 'output', 'swift-checkouts', 'whisper'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--whisper-revision', required=True)
    args = parser.parse_args()
    print(package(args.app, args.output, args.swift_checkouts, args.whisper, args.whisper_revision))
