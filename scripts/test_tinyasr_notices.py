"""Both vendored source and checkpoint adaptation revisions are explicit."""
from pathlib import Path
import shutil
import tempfile
import unittest

from package_corresponding_source import check_tinyasr_notices


class TinyASRNotices(unittest.TestCase):
    def test_exact_pins_and_reject_unreviewed_provenance(self):
        project = Path(__file__).resolve().parents[1]
        check_tinyasr_notices(project)
        with tempfile.TemporaryDirectory() as work:
            copied = Path(work)
            third = copied / "ThirdParty"
            third.mkdir()
            shutil.copyfile(project / "ThirdParty/Cargo.lock", third / "Cargo.lock")
            for name in ("TinyASR", "TinyASRGPU"):
                dst = third / name
                dst.mkdir()
                for file in ("LICENSE", "UPSTREAM", "Cargo.toml"):
                    shutil.copyfile(project / "ThirdParty" / name / file, dst / file)
            check_tinyasr_notices(copied)
            upstream = third / "TinyASR/UPSTREAM"
            old = upstream.read_text()
            upstream.write_text(old.replace("model_revision:", "unreviewed_model_revision:", 1))
            with self.assertRaises(RuntimeError):
                check_tinyasr_notices(copied)
            upstream.write_text(old)
            lock = third / "Cargo.lock"
            lock.write_text(lock.read_text().replace("7a0cfc01e26b2181615c656d724995c92ce12b193ab7099814110a23196ff119", "0" * 64))
            with self.assertRaises(RuntimeError):
                check_tinyasr_notices(copied)


if __name__ == "__main__":
    unittest.main()
