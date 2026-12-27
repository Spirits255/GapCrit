"""Exercise installation without the full archives or any network access."""
from pathlib import Path
import hashlib
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import assets


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.store = folder / "artifacts"
        self.archive = folder / "inputs.zip"
        self.rel = "training/example.jsonl"
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr(self.rel, b"{}\n")
        self.spec = {
            "file": self.archive.name,
            "sha256": assets.sha256(self.archive),
            "files": {self.rel: hashlib.sha256(b"{}\n").hexdigest()},
        }
        mocks = patch.multiple(assets, STORE=self.store, BUNDLES={"inputs": self.spec})
        mocks.start()
        self.addCleanup(mocks.stop)

    def test_checked_install_does_not_overwrite_local_changes(self):
        with patch("builtins.print"):
            assets.install(self.archive)
            assets.install(self.archive)
        assets.require("inputs", verify=True)
        path = self.store / self.rel
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(SystemExit, "Refusing to overwrite"):
            assets.install(self.archive)
        self.assertEqual(path.read_bytes(), b"changed")

    def test_corrupt_archive_is_rejected_before_extraction(self):
        self.archive.write_bytes(b"corrupt")
        with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch"):
            assets.install(self.archive)
        self.assertFalse(self.store.exists())

    def test_file_checksum_is_checked_before_installation(self):
        self.spec["files"][self.rel] = "0" * 64
        with self.assertRaisesRegex(SystemExit, "Content mismatch"):
            assets.install(self.archive)
        self.assertFalse((self.store / self.rel).exists())


if __name__ == "__main__":
    unittest.main()
