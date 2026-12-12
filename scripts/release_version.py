"""Read the same verified version for the app and command-line program."""
from pathlib import Path
import plistlib
import re
import sys


def expected_app_version():
    project = Path('WhisperServer.xcodeproj/project.pbxproj').read_text()
    settings = [
        block for block in re.findall(r'buildSettings = \{[^}]+\};', project)
        if 'PRODUCT_BUNDLE_IDENTIFIER = pfrankov.WhisperServer;' in block
    ]
    versions = {re.search(r'\bMARKETING_VERSION = ([^;]+);', block).group(1).strip() for block in settings}
    builds = {re.search(r'\bCURRENT_PROJECT_VERSION = ([^;]+);', block).group(1).strip() for block in settings}
    if len(versions) != 1 or len(builds) != 1:
        raise ValueError("Inconsistent app version or build")
    version = next(iter(versions))
    build = next(iter(builds))
    source_info = plistlib.loads(Path('WhisperServer/Info.plist').read_bytes())
    if source_info["CFBundleVersion"] != build or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) or not build.isdigit():
        raise ValueError("Invalid version or mismatched build number")
    return version, build


if __name__ == "__main__":
    version, build = expected_app_version()
    path = Path(sys.argv[1])
    header = f'#define WHISPER_SERVER_VERSION "WhisperServer {version} (build {build})"\n'
    if not path.exists() or path.read_text() != header:
        path.write_text(header)
