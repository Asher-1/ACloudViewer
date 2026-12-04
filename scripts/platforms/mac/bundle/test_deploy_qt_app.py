#!/usr/bin/env python3

from pathlib import Path
import tempfile
import unittest

from deploy_qt_app import Deployer


class DeployQtAppTests(unittest.TestCase):
    def test_copies_cocoa_and_offscreen_platform_plugins(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            app = root / "ACloudViewer.app"
            qt_plugins = root / "qt-plugins"
            platforms = qt_plugins / "platforms"
            platforms.mkdir(parents=True)

            for name in (
                "libqcocoa.dylib",
                "libqoffscreen.dylib",
                "libqminimal.dylib",
                "libqvnc.dylib",
            ):
                (platforms / name).write_bytes(b"\xcf\xfa\xed\xfe")

            deployer = Deployer(app, qt_plugins, [], strip=False)
            deployer.qt_modules.add("Gui")
            deployer.deploy_qt_plugins()

            bundled_platforms = app / "Contents" / "PlugIns" / "platforms"
            self.assertTrue((bundled_platforms / "libqcocoa.dylib").is_file())
            self.assertTrue((bundled_platforms / "libqoffscreen.dylib").is_file())
            self.assertFalse((bundled_platforms / "libqminimal.dylib").exists())
            self.assertFalse((bundled_platforms / "libqvnc.dylib").exists())


if __name__ == "__main__":
    unittest.main()
