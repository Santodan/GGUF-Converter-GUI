import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import zipfile

import tool_updates as updates


class ToolUpdatesTests(unittest.TestCase):
    def archive(self, name="sd-cli.exe"):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr(name, b"executable")
            archive.writestr("ggml.dll", b"library")
        return output.getvalue()

    def install(self, directory, payload):
        asset = {"browser_download_url": "https://example.invalid/release.zip",
                 "name": "cpu.zip", "digest": "sha256:" + hashlib.sha256(payload).hexdigest()}
        with patch.object(updates, "fetch", return_value=payload), \
             patch.object(updates.platform, "system", return_value="Windows"):
            return updates.install_release(directory, {"tag_name": "test-version"}, asset)

    def test_complete_install_and_version(self):
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(self.install(directory, self.archive()))
            self.assertTrue(exe.exists())
            self.assertTrue((exe.parent / "ggml.dll").exists())
            self.assertEqual(updates.installed_release(exe), "test-version")

    def test_unsafe_archive_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                self.install(directory, self.archive("../escape"))
            self.assertFalse((Path(directory) / "tools/stable-diffusion.cpp/escape").exists())

    def test_digest_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(updates, "fetch", return_value=b"bad"):
            with self.assertRaises(RuntimeError):
                updates.install_release(directory, {}, {
                    "browser_download_url": "https://example.invalid", "digest": "sha256:wrong"})

    def test_helpers_preserve_local_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "convert.py"
            path.write_bytes(b"local edit")
            with patch.object(updates, "fetch", return_value=b"upstream"):
                changes, errors = updates.script_changes(directory, {"convert.py": "https://example.invalid"})
            self.assertFalse(errors)
            backup = updates.install_scripts(directory, changes)
            self.assertEqual(path.read_bytes(), b"upstream")
            self.assertEqual((Path(backup) / "convert.py").read_bytes(), b"local edit")


if __name__ == "__main__":
    unittest.main()
