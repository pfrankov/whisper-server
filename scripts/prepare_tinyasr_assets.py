"""Stage pinned offline TinyASR resources before building the signed application."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen


CATALOG = json.loads((Path(__file__).resolve().parents[1] / 'ThirdParty/TinyASRGPU/checkpoint.json').read_text())
REVISION = CATALOG['revision']
BUNDLED = tuple(pack for pack in CATALOG['models'] if pack['name'] in ('en-ru-uk.tzf', 'en.tzf'))
assert len(BUNDLED) == 2
ASSETS = (
    *((pack['name'], pack['gzipSize'], pack['gzipSha256'], pack['size'], pack['sha256']) for pack in BUNDLED),
    ('silero_vad.onnx', 1_936_861,
     '4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13',
     2_204_103, 'f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31'),
)


def checked(stream, size, digest, name):
    data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'TinyASR resource does not match the pinned size and SHA-256: {name}')
    return data


def prepare(output, offline_assets, verify_only=False):
    for name, archive_size, archive_sha, size, sha in ASSETS:
        target = output / name
        if verify_only:
            with target.open('rb') as resource:
                checked(resource, size, sha, name)
            continue
        if target.is_file():
            try:
                with target.open('rb') as resource:
                    checked(resource, size, sha, name)
                continue
            except ValueError:
                pass
        archived_resource = offline_assets / name if offline_assets is not None else None
        if archived_resource is not None and archived_resource.is_file():
            with archived_resource.open('rb') as resource:
                data = checked(resource, size, sha, name)
        else:
            archive = name + '.gz'
            if offline_assets is None:
                url = f'https://raw.githubusercontent.com/dkaraush/tinyasr/{REVISION}/models/{archive}'
                source = urlopen(url, timeout=30)
            else:
                source = (offline_assets / archive).open('rb')
            with source, tempfile.TemporaryFile() as zipped:
                zipped.write(checked(source, archive_size, archive_sha, archive))
                zipped.seek(0)
                with gzip.GzipFile(fileobj=zipped, mode='rb') as decoded:
                    data = checked(decoded, size, sha, name)
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as staged:
            temp = Path(staged.name)
            try:
                staged.write(data)
                staged.flush()
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--offline-assets', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    prepare(args.output, args.offline_assets, args.verify_only)
