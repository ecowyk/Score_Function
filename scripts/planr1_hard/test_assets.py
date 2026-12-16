"""Exercise checkpoint discovery and download with a tiny local ZIP. No network access."""
import hashlib
import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

if __package__:
    from . import r1_assets as assets
else:
    import r1_assets as assets


def torch_zip(include_data=True):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("archive/data.pkl", b"synthetic metadata")
        if include_data:
            archive.writestr("archive/data/0", b"synthetic tensor")
    return buf.getvalue()


class AssetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.repo = self.base / "pkg" / "r1"
        self.root = self.base / "data"
        self.server = self.base / "default"
        self.target = self.repo / "checkpoints" / assets.FILENAME
        self.data = torch_zip()
        self.digest = hashlib.sha256(self.data).hexdigest()
        for context in (
            patch.multiple(assets, REPO=self.repo, SERVER_ROOT=self.server,
                           SIZE=len(self.data), SHA256=self.digest),
            patch.dict(os.environ, {"PLANR1_OFFLINE": "0"}),
        ):
            context.start()
            self.addCleanup(context.stop)
        network = patch.object(assets.urllib.request, "urlopen", return_value=io.BytesIO(self.data))
        self.urlopen = network.start()
        self.addCleanup(network.stop)

    def write(self, path, data=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.data if data is None else data)
        return path.resolve()

    def test_priority(self):
        explicit = self.write(self.base / "given.ckpt")
        name = assets.FILENAME
        for path in (self.server / "Plan-R1" / "ckpts" / name, self.server / name,
                     self.root / "Plan-R1" / "ckpts" / name, self.root / name,
                     self.repo.parent / "Plan-R1" / "ckpts" / name,
                     self.repo.parent / name, self.target):
            expected = self.write(path)
            self.assertEqual(assets.find_checkpoint(self.root), expected)
        self.assertEqual(assets.find_checkpoint(self.root, explicit), explicit)
        self.urlopen.assert_not_called()

    def test_explicit_path_is_authoritative(self):
        self.write(self.target)
        with self.assertRaises(FileNotFoundError):
            assets.find_checkpoint(self.root, self.base / "missing")
        wrong = self.write(self.base / "other", b"x" * len(self.data))
        with self.assertRaisesRegex(ValueError, "SHA256"):
            assets.find_checkpoint(self.root, wrong)
        self.urlopen.assert_not_called()

    def test_bad_existing_file_is_preserved(self):
        self.write(self.target, b"incomplete")
        with self.assertRaisesRegex(ValueError, "bytes"):
            assets.find_checkpoint(self.root)
        self.assertEqual(self.target.read_bytes(), b"incomplete")
        self.urlopen.assert_not_called()

    def test_fetch_publish_reuse(self):
        self.assertEqual(assets.find_checkpoint(self.root), self.target.resolve())
        self.assertEqual(assets.sha(self.target), self.digest)
        self.assertEqual(assets.find_checkpoint(self.root), self.target.resolve())
        self.urlopen.assert_called_once_with(assets.URL, timeout=60)
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_reject_wrong_format_even_with_matching_hash(self):
        for bad in (b"not a zip", torch_zip(include_data=False)):
            self.write(self.target, bad)
            with patch.multiple(assets, SIZE=len(bad), SHA256=hashlib.sha256(bad).hexdigest()):
                with self.assertRaisesRegex(ValueError, "PyTorch ZIP"):
                    assets.find_checkpoint(self.root)
        self.urlopen.assert_not_called()

    def test_network_errors_and_invalid_downloads_leave_no_artifacts(self):
        for bad in (URLError("offline"), io.BytesIO(b"<html>Quota</html>"),
                    io.BytesIO(self.data + b"x"), io.BytesIO(b"x" * len(self.data))):
            self.urlopen.side_effect = [bad]
            with self.assertRaisesRegex(RuntimeError, "--checkpoint"):
                assets.find_checkpoint(self.root)
            self.assertEqual(list(self.target.parent.iterdir()), [])

    def test_offline_missing(self):
        with patch.dict(os.environ, {"PLANR1_OFFLINE": "1"}):
            with self.assertRaisesRegex(FileNotFoundError, "Offline setup"):
                assets.find_checkpoint(self.root)
        self.urlopen.assert_not_called()

    def test_do_not_clobber_concurrent_file(self):
        def other_writer(part, destination):
            self.write(destination, b"sentinel")
            raise FileExistsError()

        with patch.object(assets.os, "link", side_effect=other_writer):
            with self.assertRaisesRegex(RuntimeError, "bytes"):
                assets.find_checkpoint(self.root)
        self.assertEqual(self.target.read_bytes(), b"sentinel")


if __name__ == "__main__":
    unittest.main()
