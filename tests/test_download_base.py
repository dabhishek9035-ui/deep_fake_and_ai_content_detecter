"""Exercise interrupted, corrupt and resumed downloads without touching the network."""
from hashlib import sha1, sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.humanizer import download_base as setup


class Response(BytesIO):
    def __init__(self, body, content_range=None):
        super().__init__(body)
        self.status = 206 if content_range else 200
        self.headers = {"Content-Range": content_range}

    def geturl(self):
        return "https://example.org/weights"


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = b"abcdefghij"
        self.digest = sha256(self.data).hexdigest()
        self.enterContext(patch.multiple(setup, DEST=self.root, BLOCK=4, RETRIES=2,
                                         FILES={"weights": (len(self.data), self.digest)}))
        self.enterContext(patch.object(setup.time, "sleep"))
        self.open = self.enterContext(patch.object(setup, "urlopen"))
        self.path = self.root / "weights"
        self.tmp = self.root / "weights.partial"
        self.log = self.root / "weights.ranges"

    def ranges(self):
        return [call.args[0].get_header("Range") for call in self.open.call_args_list]

    def test_seed_and_retry_from_next_byte(self):
        cache = self.root / ".cache" / "huggingface" / "download"
        cache.mkdir(parents=True)
        (cache / f"test.{self.digest}.1.incomplete").write_bytes(b"abcd??")
        self.open.side_effect = [
            Response(b"ef", "bytes 4-7/10"), Response(b"gh", "bytes 6-7/10"),
            Response(b"ij", "bytes 8-9/10"),
        ]
        setup.download(1)
        self.assertEqual(self.ranges(), ["bytes=4-7", "bytes=6-7", "bytes=8-9"])
        self.assertEqual(self.path.read_bytes(), self.data)
        self.assertFalse(self.tmp.exists())
        setup.download(1, verify_only=True)
        self.assertEqual(self.open.call_count, 3)

    def test_out_of_order_blocks_and_wrong_range(self):
        self.tmp.write_bytes(b"????efgh??")
        self.log.write_text("4\n")
        self.open.side_effect = [
            Response(b"oops", "bytes 4-7/10"), Response(b"abcd", "bytes 0-3/10"),
            Response(b"ij", "bytes 8-9/10"),
        ]
        setup.download(1)
        self.assertEqual(self.ranges(), ["bytes=0-3", "bytes=0-3", "bytes=8-9"])
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_incomplete_file_never_promoted(self):
        self.open.side_effect = TimeoutError
        with self.assertRaisesRegex(RuntimeError, "resume"):
            setup.download(1)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.log.read_text(), "")
        self.tmp.write_bytes(b"badcontent")
        self.log.write_text("0\n4\n8\n")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            setup.download(1)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.log.read_text(), "")

    def test_offline_verification_and_existing_files(self):
        with self.assertRaises(ValueError):
            setup.download(1, verify_only=True)
        self.path.write_bytes(b"badcontent")
        with self.assertRaises(ValueError):
            setup.download(1)
        self.assertEqual(self.path.read_bytes(), b"badcontent")
        self.open.assert_not_called()

    def test_small_git_blob(self):
        digest = sha1(b"blob 3\0abc").hexdigest()
        self.open.return_value = Response(b"abc")
        with patch.object(setup, "FILES", {"config.json": (3, digest)}):
            setup.download(1)
        self.assertEqual(self.ranges(), [None])
        self.assertEqual((self.root / "config.json").read_bytes(), b"abc")
