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
