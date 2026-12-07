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

    def test_transitive_origin_keeps_source_library(self):
        self.check_source_library("$ORIGIN", False)

    def test_root_resolution_wins_over_child_runpath(self):
        self.check_source_library("fallback", True)

    def check_source_library(self, parent_runpath, direct_leaf):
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
            run([
                "bash",
                str(PACK_SCRIPT),
                str(program),
                str(stage),
                str(fallback)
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
