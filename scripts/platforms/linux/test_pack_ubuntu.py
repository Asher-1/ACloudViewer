"""Check recursive ELF bundling against the original dependency search paths."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

PACK_SCRIPT = Path(__file__).with_name("pack_ubuntu.sh")


@unittest.skipUnless(
    sys.platform.startswith("linux") and shutil.which("cc"),
    "requires Linux and a C compiler")
class PackUbuntuTest(unittest.TestCase):

    @unittest.skipUnless(
        shutil.which("cmake") and shutil.which("strip") and
        shutil.which("readelf"), "requires CMake and binutils")
    def test_installer_excludes_sdk_archives_and_keeps_relocatable_runtime(
            self):
        script = (PACK_SCRIPT.parents[3] /
                  "cmake/PostInstall.cmake").read_text()
        start = script.index("    file(COPY",
                             script.index("if (UNIX AND NOT APPLE)"))
        block = script[start:script.
                       index("    # Spirula Studio executable", start)]
        cleanup = script.partition(
            "# Runtime components must not contain SDK archives")[2].partition(
                "\n")[2].split("## 3. Package")[0]
        with tempfile.TemporaryDirectory(
                prefix="acv runtime copy ") as directory:
            root = Path(directory)
            prefix, stage = root / "sdk", root / "distributed"
            for name in ("lib/nested", "plugins", "translations"):
                (prefix / name).mkdir(parents=True)
            for name in ("lib/libSDK.a", "lib/nested/libSDK.a"):
                (prefix / name).write_bytes(b"SDK archive")
            (prefix / "plugins/runtime.dat").write_bytes(b"plugin resource")
            (prefix / "translations/app.qm").write_bytes(b"translation")
            for name in ("lib", "plugins"):
                (stage / name).mkdir(parents=True)
                (stage / name / "stale.a").write_bytes(b"previous install")
            (root /
             "runtime.c").write_text("int acv_runtime(void) { return 42; }\n")
            subprocess.run([
                "cc", "-shared", "-fPIC",
                str(root / "runtime.c"), "-Wl,-soname,libacv_runtime.so.1",
                "-o",
                str(prefix / "lib/libacv_runtime.so.1")
            ],
                           check=True)
            (prefix / "lib/libacv_runtime.so").symlink_to("libacv_runtime.so.1")
            python_lib = "libpython3.13.so.1.0"
            subprocess.run([
                "cc", "-g", "-shared", "-fPIC",
                str(root / "runtime.c"), "-Wl,-soname," + python_lib, "-o",
                str(prefix / "lib" / python_lib)
            ],
                           check=True)
            python_home = prefix / "plugins/Python"
            (python_home / "lib").mkdir(parents=True)
            (python_home / "bin").mkdir()
            shutil.copy2(prefix / "lib" / python_lib,
                         python_home / "lib" / python_lib)
            (python_home / "lib/libpython3.13.so").symlink_to(python_lib)
            python_original = (prefix / "lib" / python_lib).read_bytes()
            (root / "main.c").write_text(
                "extern int acv_runtime(void);\n"
                "int main(void) { return acv_runtime() != 42; }\n")
            subprocess.run([
                "cc",
                str(root / "main.c"), "-L" + str(prefix / "lib"),
                "-lacv_runtime", "-Wl,-rpath,$ORIGIN/lib", "-o",
                str(stage / "app")
            ],
                           check=True)
            subprocess.run([
                "cc",
                str(root / "main.c"), "-L" + str(prefix / "lib"),
                "-l:" + python_lib, "-Wl,-rpath,$ORIGIN/../lib", "-o",
                str(python_home / "bin/python")
            ],
                           check=True)
            driver = root / "stage.cmake"
            driver.write_text(
                f'set(CMAKE_INSTALL_PREFIX "{prefix.as_posix()}")\n'
                'set(LIBS_FOLDER_NAME "lib")\n'
                f'set(MAIN_DEPLOY_PATH "{stage.as_posix()}")\n'
                'set(DEPLOY_LIB_PATH "${MAIN_DEPLOY_PATH}/lib")\n'
                'set(CLOUDVIEWER_DEPLOY_PATH "${MAIN_DEPLOY_PATH}/viewer")\n'
                'set(COLMAP_DEPLOY_PATH "${MAIN_DEPLOY_PATH}/colmap")\n' +
                block + cleanup)
            for _ in range(2):
                subprocess.run(["cmake", "-P", str(driver)],
                               check=True,
                               capture_output=True,
                               text=True)
                self.assertEqual(list(stage.rglob("*.a")), [])
                self.assertEqual(len(list(prefix.rglob("*.a"))), 2)
                self.assertTrue((stage / "lib/libacv_runtime.so").is_symlink())
                self.assertTrue(
                    (stage /
                     "plugins/Python/lib/libpython3.13.so").is_symlink())
                for folder in ("lib", "plugins/Python/lib"):
                    library = stage / folder / python_lib
                    sections = subprocess.check_output(
                        ["readelf", "-S", str(library)], text=True)
                    self.assertNotIn(".debug_info", sections)
                    self.assertIn(".dynsym", sections)
                    self.assertLess(library.stat().st_size,
                                    len(python_original))
                    self.assertEqual(
                        (prefix / folder / python_lib).read_bytes(),
                        python_original)
            for name in ("plugins/runtime.dat", "translations/app.qm",
                         "lib/libacv_runtime.so.1"):
                self.assertEqual((prefix / name).read_bytes(),
                                 (stage / name).read_bytes())
            shutil.rmtree(prefix)
            env = os.environ.copy()
            env.pop("LD_LIBRARY_PATH", None)
            env.pop("LD_PRELOAD", None)
            subprocess.run([str(stage / "app")], check=True, env=env, cwd=root)
            subprocess.run([str(stage / "plugins/Python/bin/python")],
                           check=True,
                           env=env,
                           cwd=root)

    def test_explicit_cuda_toolkit_overrides_older_module_runpath(self):
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        env.pop("LD_PRELOAD", None)
        with tempfile.TemporaryDirectory(prefix="acv cuda pack ") as directory:
            root = Path(directory)
            current, older, stage = (
                root / name for name in ("current", "older", "stage"))
            for path in (current, older, stage):
                path.mkdir()
            soname = "libcudart.so.11.0"
            for folder, version in ((current, 118), (older, 111)):
                source = folder / "runtime.c"
                source.write_text(
                    f"int acv_cuda_version(void) {{ return {version}; }}\n")
                subprocess.run([
                    "cc", "-shared", "-fPIC",
                    str(source), "-Wl,-soname," + soname, "-o",
                    str(folder / soname)
                ],
                               check=True,
                               env=env)
            source = root / "module.c"
            source.write_text(
                "extern int acv_cuda_version(void);\n"
                "int acv_module(void) { return acv_cuda_version(); }\n")
            module = root / "libggml-cuda.so"
            subprocess.run([
                "cc", "-shared", "-fPIC",
                str(source), "-L" + str(current), "-l:" + soname,
                "-Wl,-rpath," + str(older), "-o",
                str(module)
            ],
                           check=True,
                           env=env)
            subprocess.run([
                "bash",
                str(PACK_SCRIPT.with_name("bundle_cuda_runtime.sh")),
                str(module),
                str(stage),
                str(current)
            ],
                           check=True,
                           env=env,
                           capture_output=True,
                           text=True)
            self.assertEqual((stage / soname).read_bytes(),
                             (current / soname).read_bytes())

    def test_transitive_origin_keeps_source_library(self):
        self.check_source_library("$ORIGIN", False)

    def test_root_resolution_wins_over_child_runpath(self):
        self.check_source_library("fallback", True)

    def test_staged_runtime_resolves_sibling_from_build_directory(self):
        self.check_source_library("$ORIGIN", False, staged_parent=True)

    def check_source_library(self,
                             parent_runpath,
                             direct_leaf,
                             staged_parent=False):
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        env.pop("LD_PRELOAD", None)
        with tempfile.TemporaryDirectory(prefix="acv pack ") as directory:
            root = Path(directory)
            source, fallback, stage = (
                root / name for name in ("source", "fallback", "stage"))
            for path in (source, fallback, stage):
                path.mkdir()

            def run(command, **kwargs):
                return subprocess.run(command,
                                      check=True,
                                      env=env,
                                      capture_output=True,
                                      text=True,
                                      **kwargs)

            for folder, value in ((source, 42), (fallback, 7)):
                (folder / "leaf.c"
                ).write_text(f"int acv_pack_leaf(void) {{ return {value}; }}\n")
                run([
                    "cc", "-shared", "-fPIC",
                    str(folder / "leaf.c"), "-o",
                    str(folder / "libacv_pack_leaf.so")
                ])
            (source / "parent.c").write_text(
                "extern int acv_pack_leaf(void);\n"
                "int acv_pack_parent(void) { return acv_pack_leaf(); }\n")
            parent_runpath = (str(fallback) if direct_leaf else parent_runpath)
            run([
                "cc", "-shared", "-fPIC",
                str(source / "parent.c"), "-L" + str(source), "-lacv_pack_leaf",
                "-Wl,--enable-new-dtags,-rpath," + parent_runpath, "-o",
                str(source / "libacv_pack_parent.so")
            ])
            (root / "main.c").write_text(
                "extern int acv_pack_parent(void);\n"
                "int main(void) { return acv_pack_parent() != 42; }\n")
            program = root / "program"
            leaf_link = ["-Wl,--no-as-needed", "-lacv_pack_leaf"
                        ] if direct_leaf else []
            run([
                "cc",
                str(root / "main.c"), "-L" + str(source), *leaf_link,
                "-lacv_pack_parent", "-Wl,-rpath," + str(source), "-o",
                str(program)
            ])
            if staged_parent:
                shutil.copy2(source / "libacv_pack_parent.so", stage)
            extra_paths = (str(source) + ":" +
                           str(fallback) if staged_parent else str(fallback))
            run([
                "bash",
                str(PACK_SCRIPT),
                str(program),
                str(stage), extra_paths
            ])
            self.assertEqual((source / "libacv_pack_leaf.so").read_bytes(),
                             (stage / "libacv_pack_leaf.so").read_bytes(),
                             "bundler selected the fallback transitive library")
            # Revisit the staged directory, as canonical wheel packaging does.
            # Its unresolved source RPATHs must not overwrite the selected set.
            run([
                "bash",
                str(PACK_SCRIPT),
                str(stage),
                str(stage),
                str(fallback)
            ])
            self.assertEqual((source / "libacv_pack_leaf.so").read_bytes(),
                             (stage / "libacv_pack_leaf.so").read_bytes())
            subprocess.run([str(program)],
                           check=True,
                           env=dict(env, LD_LIBRARY_PATH=str(stage)))


if __name__ == "__main__":
    unittest.main()
