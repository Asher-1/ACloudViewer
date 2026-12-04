#!/usr/bin/env python3
# -----------------
# ACloudViewer - Deployment of an .app bundle on macOS (macdeployqt replacement).
#
# macdeployqt spawns one ``install_name_tool`` process per rpath / dependency of
# every Mach-O inside the bundle, and each call rewrites and re-signs the whole
# file.  For a bundle with ~200 binaries and a large VTK / Qt / ffmpeg closure
# that is ~2500 process spawns (~5 minutes).  This script performs the same
# deployment - copy the non-system dependency closure into ``Contents/Frameworks``,
# copy the Qt plugin sets into ``Contents/PlugIns``, drop stale absolute rpaths,
# point the bundle at ``Contents/Frameworks`` and strip - but with a single
# ``install_name_tool`` invocation per binary and ``otool`` read per binary.
#
# Only dylib-style libraries are supported (conda / homebrew Qt layouts); a
# ``.framework`` dependency aborts the deployment instead of silently breaking it.
# -----------------

from __future__ import annotations

import argparse
import logging
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

logger = logging.getLogger("DeployQtApp")

# Qt plugin categories macdeployqt deploys, keyed by the Qt module whose presence
# in the bundle selects them (Qt 5 and Qt 6; missing categories are skipped).
QT_PLUGIN_CATEGORIES = {
    "Gui": ("imageformats", "iconengines", "platforms", "platforminputcontexts",
            "virtualkeyboard"),
    "Network": ("bearer", "networkinformation", "tls"),
    "Sql": ("sqldrivers",),
    "PrintSupport": ("printsupport",),
    "Widgets": ("styles",),
}
QT_MODULE_RE = re.compile(r"^libQt[56]([A-Za-z]+)\.\d")

FRAMEWORKS_RPATH = "@executable_path/../Frameworks"
SYSTEM_PREFIXES = ("/usr/lib/", "/System/")
MACHO_MAGICS = (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe",
                b"\xbe\xba\xfe\xca")


def is_mach_o(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) in MACHO_MAGICS
    except OSError:
        return False


def is_system(name: str) -> bool:
    return name.startswith(SYSTEM_PREFIXES)


def copy_into(src: Path, dst: Path) -> None:
    """Copy preserving attributes; conda libraries are 0555, so an existing
    destination (re-run in place) must be removed first."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)


def read_load_commands(binary: Path) -> tuple[str, list[str], list[str]]:
    """Return (install id, dependency install names, rpaths) of a Mach-O.

    One ``otool -l -L`` call: load commands (``-l``) are space indented, the
    shared-library list (``-L``) is tab indented with the install id first for
    dylibs / bundles (executables have no LC_ID_DYLIB).
    """
    out = subprocess.run(["otool", "-l", "-L", str(binary)],
                         capture_output=True,
                         text=True,
                         check=True).stdout
    install_id = ""
    deps: list[str] = []
    rpaths: list[str] = []
    section = ""
    has_id = False
    linked: list[str] = []
    for line in out.splitlines():
        if line.startswith("\t"):
            linked.append(line.strip().split(" (compatibility")[0])
            continue
        s = line.strip()
        if s.startswith("cmd "):
            section = s[4:]
            has_id = has_id or section == "LC_ID_DYLIB"
        elif section == "LC_RPATH" and s.startswith("path "):
            rpaths.append(s[5:].split(" (offset")[0])
    if linked:
        if has_id:
            install_id = linked[0]
            deps = linked[1:]
        else:
            deps = linked
    return install_id, deps, rpaths


def expand(path: str, binary: Path, executable_dir: Path) -> str:
    if path.startswith("@loader_path/"):
        return str((binary.parent / path[len("@loader_path/"):]).resolve())
    if path.startswith("@executable_path/"):
        return str((executable_dir / path[len("@executable_path/"):]).resolve())
    return path


class Deployer:

    def __init__(self, app: Path, qt_plugins_dir: Path, lib_paths: list[Path],
                 strip: bool) -> None:
        self.contents = app / "Contents"
        self.macos = self.contents / "MacOS"
        self.frameworks = self.contents / "Frameworks"
        self.plugins = self.contents / "PlugIns"
        self.qt_plugins_dir = qt_plugins_dir
        self.lib_paths = lib_paths
        self.strip = strip
        self.bundle_root = app.resolve()
        # dependency install name -> (resolved source, deployed name); and deployed name -> source
        self.deployed: dict[str, tuple[Path, str]] = {}
        self.sources: dict[str, Path] = {}
        self.qt_modules: set[str] = set()
        self.pending: deque[Path] = deque()
        self.binaries: set[Path] = set()
        self.stats = {
            "copied": 0,
            "int_changed": 0,
            "int_args": 0,
            "stripped": 0
        }

    # -- discovery -------------------------------------------------------------------
    def add_binary(self, path: Path) -> None:
        real = path.resolve()
        if real in self.binaries or not is_mach_o(path):
            return
        self.binaries.add(real)
        self.pending.append(real)

    def seed(self) -> None:
        for f in self.macos.iterdir():
            self.add_binary(f)
        for d in (self.contents / "cvPlugins", self.frameworks, self.plugins):
            if d.is_dir():
                for f in d.rglob("*"):
                    if f.is_file():
                        self.add_binary(f)

    def deploy_qt_plugins(self) -> None:
        categories = {
            c for module, cats in QT_PLUGIN_CATEGORIES.items()
            if module in self.qt_modules for c in cats
        }
        for category in sorted(categories):
            src_dir = self.qt_plugins_dir / category
            if not src_dir.is_dir():
                continue
            dst_dir = self.plugins / category
            dst_dir.mkdir(parents=True, exist_ok=True)
            for f in sorted(src_dir.iterdir()):
                # Cocoa serves the GUI and offscreen serves -SILENT CLI runs.
                if f.is_file() and f.suffix == ".dylib" and (
                        category != "platforms" or any(
                            name in f.name for name in ("cocoa", "offscreen"))):
                    copy_into(f, dst_dir / f.name)
                    self.add_binary(dst_dir / f.name)

    # -- dependency closure ----------------------------------------------------------
    def resolve(self, dep: str, binary: Path) -> Path | None:
        """Resolve a dependency install name of ``binary`` to a file on disk."""
        if is_system(dep):
            return None
        executable_dir = self.macos.resolve()
        candidates: list[Path] = []
        if dep.startswith("@rpath/"):
            name = dep[len("@rpath/"):]
            _, _, rpaths = read_load_commands(binary)
            candidates += [
                Path(expand(rp, binary, executable_dir)) / name for rp in rpaths
            ]
            candidates += [lp / name for lp in self.lib_paths]
        else:
            candidates.append(Path(expand(dep, binary, executable_dir)))
        for c in candidates:
            if c.is_file():
                return c.resolve()
        return None

    def collect(self) -> None:
        while self.pending:
            binary = self.pending.popleft()
            _, deps, _ = read_load_commands(binary)
            for dep in deps:
                m = QT_MODULE_RE.match(Path(dep).name)
                if m:
                    self.qt_modules.add(m.group(1))
                if dep in self.deployed:
                    continue
                src = self.resolve(dep, binary)
                if src is None:
                    if not is_system(dep):
                        logger.warning(
                            "unresolved dependency %s of %s (left untouched)",
                            dep, binary.name)
                    continue
                if self.bundle_root in src.parents:
                    self.deployed[dep] = (src, src.name)
                    continue
                name = Path(dep).name
                if name in self.sources:
                    self.deployed[dep] = (src, name)
                    if self.sources[name] != src:
                        logger.warning(
                            "name collision for %s from %s: keeping first copy",
                            name, src)
                    continue
                self.frameworks.mkdir(parents=True, exist_ok=True)
                if ".framework/" in str(src):
                    logger.fatal(
                        ".framework dependencies are not supported: %s", src)
                    sys.exit(1)
                copy_into(src, self.frameworks / name)
                self.sources[name] = src
                self.deployed[dep] = (src, name)
                self.stats["copied"] += 1
                self.add_binary(self.frameworks / name)
                if self.stats["copied"] % 25 == 0:
                    logger.info("copied %d libraries", self.stats["copied"])

    # -- load command rewrite ---------------------------------------------------------
    def rewrite(self) -> None:
        for binary in sorted(self.binaries):
            install_id, deps, rpaths = read_load_commands(binary)
            args: list[str] = []
            # Copied libraries with an absolute install name get the bundle-relative id
            # macdeployqt uses; @rpath ids (conda) are kept as is - dyld resolves
            # @rpath / @executable_path references by file name, not by id.
            if install_id and not install_id.startswith(
                    "@") and self.frameworks in binary.parents:
                args += ["-id", f"{FRAMEWORKS_RPATH}/{binary.name}"]
            for rp in rpaths:
                if not rp.startswith("@") and self.bundle_root not in Path(
                        rp).resolve().parents:
                    args += ["-delete_rpath", rp]
            # Absolute non-system dependencies are redirected into Frameworks; @rpath/
            # entries keep their install name (the copied file keeps the referenced
            # name) and @executable_path/@loader_path entries already point inside.
            for dep in deps:
                if dep in self.deployed and not dep.startswith("@"):
                    args += [
                        "-change", dep,
                        f"{FRAMEWORKS_RPATH}/{self.deployed[dep][1]}"
                    ]
            if any(d.startswith("@rpath/") for d in deps) and self._wanted_rpath(binary) not in rpaths \
                    and FRAMEWORKS_RPATH not in rpaths:
                args = ["-add_rpath", self._wanted_rpath(binary)] + args
            if not args:
                continue
            self.stats["int_changed"] += 1
            self.stats["int_args"] += len(args) // 2
            subprocess.run(["install_name_tool", *args,
                            str(binary)],
                           check=True)

    def _wanted_rpath(self, binary: Path) -> str:
        if self.frameworks in binary.parents:
            return "@loader_path/"
        if self.plugins in binary.parents:
            return "@loader_path/../../Frameworks"
        return FRAMEWORKS_RPATH

    def strip_binaries(self) -> None:
        """Strip what macdeployqt strips: the copied libraries and Qt plugins, not
        the application's own executables and cvPlugins (their symbols are kept
        for debugging)."""
        if not self.strip:
            return
        targets = [self.frameworks / name for name in self.sources]
        targets += [b for b in self.binaries if self.plugins in b.parents]
        for b in targets:
            subprocess.run(["strip", "-x", str(b)],
                           check=False,
                           capture_output=True)
        self.stats["stripped"] = len(targets)

    def write_qt_conf(self) -> None:
        """Same qt.conf macdeployqt writes for the bundle."""
        resources = self.contents / "Resources"
        resources.mkdir(parents=True, exist_ok=True)
        (resources / "qt.conf").write_text(
            "[Paths]\nPlugins = PlugIns\nImports = Resources/qml\nQmlImports = Resources/qml\n"
        )

    # -- driver -----------------------------------------------------------------------
    def run(self) -> None:
        t0 = time.time()
        self.seed()
        # first pass: dependency closure of the application binaries also tells
        # which Qt modules (and therefore Qt plugin categories) are needed
        self.collect()
        self.deploy_qt_plugins()
        self.write_qt_conf()
        self.collect()
        t1 = time.time()
        self.rewrite()
        t2 = time.time()
        self.strip_binaries()
        logger.info(
            "deployed %s: %d binaries, %d libraries copied, install_name_tool x%d (%d edits), stripped %d",
            self.contents.parent.name, len(self.binaries), self.stats["copied"],
            self.stats["int_changed"], self.stats["int_args"],
            self.stats["stripped"])
        logger.info(
            "timing: closure %.1fs, rewrite %.1fs, strip %.1fs, total %.1fs",
            t1 - t0, t2 - t1,
            time.time() - t2,
            time.time() - t0)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("app",
                        type=Path,
                        help="the .app bundle to deploy in place")
    parser.add_argument("--qt-plugins-dir",
                        type=Path,
                        required=True,
                        help="Qt plugins directory (QT_PLUGINS_PATH)")
    parser.add_argument("--lib-path",
                        type=Path,
                        action="append",
                        default=[],
                        help="extra library search directory")
    parser.add_argument("--no-strip",
                        action="store_true",
                        help="do not run strip -x on deployed binaries")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format=" DeployQtApp::%(levelname)-7s:: %(message)s")
    if not (args.app / "Contents" / "MacOS").is_dir():
        logger.error("not an .app bundle: %s", args.app)
        return 1
    lib_paths = [p.resolve() for p in args.lib_path]
    Deployer(args.app.resolve(), args.qt_plugins_dir.resolve(), lib_paths,
             not args.no_strip).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
