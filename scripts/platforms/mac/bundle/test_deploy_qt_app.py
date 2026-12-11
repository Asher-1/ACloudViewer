#!/usr/bin/env python3

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bundle_slim import copy_python_stdlib, copy_release_site_packages
from deploy_qt_app import Deployer
from lib_bundle_app import CCAppBundleConfig, CCBundler


class DeployQtAppTests(unittest.TestCase):
    def test_embedded_python_omits_tests_but_keeps_runtime_and_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source, dest = root / "python", root / "embedded"
            keep = (
                "json/__init__.py", "ctypes/__init__.py", "unittest/__init__.py",
                "lib-dynload/_ssl.so", "lib-dynload/_ctypes.so",
                "site-packages/numpy/__init__.py",
                "site-packages/numpy/testing/__init__.py",
                "site-packages/numpy/_core/_multiarray_umath.so",
                "site-packages/numpy/_core/_multiarray_tests.so",
                "site-packages/numpy-2.0.dist-info/METADATA",
                "site-packages/numpy.libs/blas.dylib",
                "site-packages/setuptools/__init__.py",
                "site-packages/setuptools-75.0.dist-info/METADATA",
                "site-packages/_distutils_hack/__init__.py",
                "site-packages/distutils-precedence.pth",
                "site-packages/pip/_internal/operations/build/__init__.py",
                "site-packages/pip/_vendor/test/runtime.py",
                "site-packages/pip-26.0.dist-info/entry_points.txt",
            )
            omit = (
                "test/support/data.dat", "idlelib/idle_test/data.dat",
                "lib-dynload/_testcapi.so", "lib-dynload/_ctypes_test.so",
                "lib-dynload/_xxtestfuzz.so", "json/__pycache__/cache.pyc",
                "site-packages/numpy/_core/tests/test_math.py",
                "site-packages/numpy/random/tests/data/sample.csv",
                "site-packages/numpy/benchmarks/data.dat",
                "site-packages/pytest/__init__.py",
                "site-packages/_pytest/__init__.py",
                "site-packages/pytest-7.4.4.dist-info/METADATA",
            )
            for name in (*keep, *omit):
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            (source / "site-packages/setuptools/__init__.py").write_text(
                "import _distutils_hack\nVERSION = _distutils_hack.VERSION\n",
                encoding="utf-8",
            )
            (source / "site-packages/_distutils_hack/__init__.py").write_text(
                'VERSION = "fixture"\n', encoding="utf-8")
            (source / "site-packages/distutils-precedence.pth").write_text(
                "import _distutils_hack\n", encoding="utf-8")
            with patch("bundle_slim.load_release_packages",
                       return_value=["numpy", "pip", "setuptools"]):
                copy_python_stdlib(source, dest)
                copy_release_site_packages(source / "site-packages", dest / "site-packages")
            special_contents = {
                "site-packages/setuptools/__init__.py": (
                    b"import _distutils_hack\nVERSION = _distutils_hack.VERSION\n"),
                "site-packages/_distutils_hack/__init__.py": b'VERSION = "fixture"\n',
                "site-packages/distutils-precedence.pth": b"import _distutils_hack\n",
            }
            for name in keep:
                self.assertEqual((dest / name).read_bytes(),
                                 special_contents.get(name, b"fixture"), name)
            for name in omit:
                self.assertFalse((dest / name).exists(), name)
                self.assertTrue((source / name).exists(), name)
            result = subprocess.run(
                [sys.executable, "-S", "-c",
                 "import site, sys; site.addsitedir(sys.argv[1]); "
                 "sys.path.insert(0, sys.argv[1]); import setuptools; "
                 "assert setuptools.VERSION == 'fixture'",
                 str(dest / "site-packages")],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse((dest / "site-packages/pytest").exists())
            self.assertFalse((dest / "site-packages/_pytest").exists())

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

    def test_app_relocates_transitive_conda_load_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            conda = root / "conda" / "lib"
            conda.mkdir(parents=True)
            config = CCAppBundleConfig("ACloudViewer", root, conda, False, False)
            config.cc_bin_path.parent.mkdir(parents=True)
            config.frameworks_path.mkdir()
            config.cc_bin_path.write_bytes(b"\xcf\xfa\xed\xfe")
            curses = conda / "libncurses.6.dylib"
            tinfo = conda / "libtinfo.6.dylib"
            curses.write_bytes(b"\xcf\xfa\xed\xfe")
            tinfo.write_bytes(b"\xcf\xfa\xed\xfe")
            archives = [
                config.bundle_abs_path / "Contents/Resources/python/numpy/libnpymath.a",
                config.frameworks_path / "SDK.LIB",
            ]
            for archive in archives:
                archive.parent.mkdir(parents=True, exist_ok=True)
                archive.write_bytes(b"SDK link input")
            source_archive = conda / "libSDK.a"
            source_archive.write_bytes(b"SDK link input")
            linked = {
                "ACloudViewer": ("", ["@rpath/libncurses.6.dylib"], []),
                curses.name: (str(curses), [str(tinfo)], []),
                tinfo.name: (str(tinfo), ["/usr/lib/libSystem.B.dylib"], []),
            }

            with patch("lib_bundle_app.read_load_commands",
                       side_effect=lambda binary: linked[binary.name]), patch(
                           "lib_bundle_app.subprocess.run") as run:
                CCBundler(config).bundle()

            bundled_curses = config.frameworks_path / curses.name
            bundled_tinfo = config.frameworks_path / tinfo.name
            self.assertEqual(bundled_tinfo.read_bytes(), tinfo.read_bytes())
            self.assertTrue(all(not archive.exists() for archive in archives))
            self.assertTrue(source_archive.exists())
            run.assert_any_call([
                "install_name_tool", "-change", str(tinfo),
                "@loader_path/libtinfo.6.dylib", str(bundled_curses),
            ], check=True)

    def test_app_bundles_the_sdl3_library_loaded_by_sdl2_compat(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            conda = root / "conda" / "lib"
            conda.mkdir(parents=True)
            config = CCAppBundleConfig("ACloudViewer", root, conda, False, False)
            config.cc_bin_path.parent.mkdir(parents=True)
            config.frameworks_path.mkdir()
            magic = b"\xcf\xfa\xed\xfe"
            config.cc_bin_path.write_bytes(magic)
            sdl2 = config.frameworks_path / "libSDL2-2.0.0.dylib"
            sdl2.write_bytes(magic)
            bundled_sdl3 = config.frameworks_path / "libSDL3.dylib"

            with patch("lib_bundle_app.read_load_commands", return_value=("", [], [])), patch(
                    "lib_bundle_app.subprocess.run"):
                CCBundler(config).bundle()
                self.assertFalse(bundled_sdl3.exists())

                sdl2.write_bytes(magic + b"@loader_path/libSDL3.dylib\0")
                with self.assertRaisesRegex(FileNotFoundError, r"libSDL3\.dylib"):
                    CCBundler(config).bundle()

                sdl3 = conda / "libSDL3.0.dylib"
                sdl3.write_bytes(magic + b"sdl3")
                (conda / "libSDL3.dylib").symlink_to(sdl3.name)
                CCBundler(config).bundle()

            self.assertEqual(bundled_sdl3.read_bytes(), sdl3.read_bytes())
            self.assertFalse(bundled_sdl3.is_symlink())


if __name__ == "__main__":
    unittest.main()
