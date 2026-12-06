#!/usr/bin/env python3
"""Compile the selection owners and their gates against real upstream VTK headers.

The repo declares VTK 9.1 as its floor (see
3rdparty/vtk/vtk_build_or_download.cmake) while the Conda CI environments
resolve 9.2.6 / 9.4.2 and developer machines carry 9.3.
A single local build therefore cannot prove the declared range. This gate
compiles the same translation units against each configured upstream VTK tree
so an API that only exists above the floor fails here instead of on a user's
older VTK.

Syntax-only by design: it proves header/API compatibility, not a runtime
matrix. Nothing in the installed VTK or the application build is modified.

    python3 libs/VtkEngine/tests/check_vtk_compat.py --build build_app
    python3 libs/VtkEngine/tests/check_vtk_compat.py \
        --sdk 9.1.0=/path/to/VTK-9.1.0-build --sdk 9.7.2=/path/to/other

Each --sdk points at a *configured* upstream VTK build tree (it must contain
compile_commands.json, which is where the generated headers live). Without
--sdk the trees under <build>/Testing/vtk-compat-review/sdk-* are used.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
TESTS = Path(__file__).resolve().parent

OWNERS = [
    "libs/VtkEngine/Tools/AnnotationTools/Annotaion.cpp",
    "libs/VtkEngine/Tools/AnnotationTools/VtkAnnotationTool.cpp",
    "libs/VtkEngine/Tools/AnnotationTools/vtkBoxWidgetAnnotationCallback.cpp",
    "libs/VtkEngine/Tools/SelectionTools/cvSelectionPipeline.cpp",
    "libs/VtkEngine/Tools/SelectionTools/cvSelectionAlgebra.cpp",
    "libs/VtkEngine/Tools/SelectionTools/cvSelectionHighlighter.cpp",
    "libs/VtkEngine/Tools/SelectionTools/cvViewSelectionManager.cpp",
    "libs/VtkEngine/Tools/SelectionTools/cvHardwareSelector.cpp",
    "libs/VtkEngine/Tools/SelectionTools/cvSelectionExporter.cpp",
    "libs/VtkEngine/Tools/SelectionTools/cvRenderViewSelectionReaction.cpp",
    "libs/VtkEngine/VtkRendering/Core/CompositeBlockRegistry.cpp",
    "libs/VtkEngine/VtkUtils/vtkutils.cpp",
    "libs/VtkEngine/VTKExtensions/Views/vtkOrthoSliceRepresentation.cpp",
]
# Owner-relative paths: tests/<Owner>/test_<subject>.cpp.
GATES = sorted(str(p.relative_to(TESTS)) for p in TESTS.rglob("test_*.cpp"))


def parse_flags(path):
    result = {}
    for line in path.read_text().splitlines():
        if " = " in line:
            key, value = line.split(" = ", 1)
            result[key] = shlex.split(value)
    return result


def include_paths(tokens):
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in ("-I", "-isystem", "-iquote"):
            yield tokens[i + 1]
            i += 2
        elif token.startswith("-I"):
            yield token[2:]
            i += 1
        else:
            i += 1


def is_installed_vtk(path):
    """True for any path under an installed VTK tree (.../include/vtk-9.3/...).

    Nested subdirectories such as vtk-9.3/vtkfreetype/include count too:
    leaving them in would silently satisfy an include from the wrong version.
    """
    return any(re.match(r"vtk-\d", part) for part in Path(path).parts)


def strip_installed_vtk(tokens):
    result = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in ("-I", "-isystem", "-iquote"):
            if not is_installed_vtk(tokens[i + 1]):
                result.extend((token, tokens[i + 1]))
            i += 2
        elif token.startswith("-I") and is_installed_vtk(token[2:]):
            i += 1
        elif token.startswith("-DVTK_VERSION="):
            i += 1
        else:
            result.append(token)
            i += 1
    return result


def sdk_includes(sdk):
    """Every include dir of the upstream build, generated ones included.

    A configured VTK tree splits headers between the build tree (generated)
    and its source tree, so both appear in compile_commands.json.
    """
    commands = json.loads((sdk / "compile_commands.json").read_text())
    dirs = [str(sdk)]
    for entry in commands:
        tokens = entry.get("arguments") or shlex.split(entry["command"])
        for directory in include_paths(tokens):
            if directory not in dirs and Path(directory).is_dir():
                dirs.append(directory)
    assert not any(is_installed_vtk(p) for p in dirs)
    return [token for path in dirs for token in ("-isystem", path)]


def flags_for(build, source):
    relative = Path(source)
    # Tests live in owner subdirectories (tests/<Owner>/test_<subject>.cpp);
    # CMake still emits one flat flags.make per executable target.
    if TESTS.relative_to(ROOT) in relative.parents:
        target = relative.stem
        return (build / "libs/VtkEngine/tests/CMakeFiles" / f"{target}.dir" /
                "flags.make")
    return build / "libs/VtkEngine/CMakeFiles/QVTK_ENGINE_LIB.dir/flags.make"


def check_one(job):
    version, sdk, build, source, output_dir = job
    flags = parse_flags(flags_for(build, source))
    options = []
    for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS"):
        options.extend(strip_installed_vtk(flags[key]))
    command = [
        "/usr/bin/c++", *sdk_includes(sdk), *options, "-O0", "-fsyntax-only",
        "-fmax-errors=8",
        str(ROOT / source)
    ]
    assert not any(is_installed_vtk(a) for a in command)
    stem = source.replace("/", "__").removesuffix(".cpp")
    log = output_dir / f"{version}-{stem}.log"
    with log.open("w") as out:
        out.write(shlex.join(command) + "\n\n")
        out.flush()
        code = subprocess.run(command,
                              cwd=ROOT,
                              stdout=out,
                              stderr=subprocess.STDOUT).returncode
    result = {
        "version": version,
        "source": source,
        "exit_code": code,
        "log": str(log)
    }
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", default="build_app")
    parser.add_argument("--sdk",
                        action="append",
                        default=[],
                        metavar="VERSION=PATH")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    build = (ROOT / args.build).resolve()
    output_dir = build / "Testing/vtk-compat"
    output_dir.mkdir(parents=True, exist_ok=True)

    sdks = {}
    if args.sdk:
        for item in args.sdk:
            version, _, path = item.partition("=")
            sdks[version] = Path(path).resolve()
    else:
        for sdk in sorted((build / "Testing/vtk-compat-review").glob("sdk-*")):
            if (sdk / "compile_commands.json").exists():
                sdks[sdk.name.removeprefix("sdk-")] = sdk
    if not sdks:
        print("no configured upstream VTK tree found; pass --sdk VERSION=PATH",
              file=sys.stderr)
        return 2

    sources = OWNERS + [str(TESTS.relative_to(ROOT) / name) for name in GATES]
    jobs = [(v, sdk, build, source, output_dir)
            for v, sdk in sorted(sdks.items())
            for source in sources]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check_one, jobs))
    report = args.output or str(output_dir / "results.json")
    Path(report).write_text(json.dumps(results, indent=2) + "\n")
    failed = [r for r in results if r["exit_code"] != 0]
    print(f"{len(results) - len(failed)}/{len(results)} "
          "translation units compatible")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
