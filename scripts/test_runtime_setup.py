"""Test interrupted and untrusted model downloads without a network or ML runtime."""
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from setup_runtime import asset


class Response(BytesIO):
    def __init__(self, data, offset=0):
        super().__init__(data)
        self.status = 206 if offset else 200
        self.headers = {"Content-Range": f"bytes {offset}-5/6"} if offset else {}


class AssetTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model"

    def download(self):
        asset(self.path, "https://example.org/model", 6, hashlib.sha256(b"abcdef").hexdigest())

    @patch("setup_runtime.urlopen")
    def testResumeAndReuseVerifiedFile(self, fetch):
        fetch.side_effect = [Response(b"abc"), Response(b"def", offset=3)]
        self.download()
        self.assertEqual(fetch.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(self.path.read_bytes(), b"abcdef")
        self.download()
        self.assertEqual(fetch.call_count, 2)

    @patch("setup_runtime.urlopen")
    def testDiscardInvalidData(self, fetch):
        for replies in ([Response(b"abcdefg")], [Response(b"ABCDEF")],
                        [Response(b"abc"), Response(b"def", offset=2)]):
            fetch.side_effect = replies
            with self.assertRaises(ValueError):
                self.download()
            self.assertEqual(list(self.path.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
