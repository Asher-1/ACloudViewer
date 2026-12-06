#!/usr/bin/env python3
"""Check upstream_pointcloud_test_map.json against the plugin tests.

Without arguments every owner must resolve to a plugin gtest case or a
comparison script in this directory. With --upstream <checkout> the map must
also contain exactly the test functions of the pinned upstream files.
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATUSES = {"covered", "adapted", "gap", "excluded"}


def plugin_cases():
    # source stem -> gtest cases, e.g. test_pointcloud_ui.cpp
    cases = {}
    for source in sorted(HERE.glob("test_*.cpp")):
        text = source.read_text(encoding="utf-8", errors="replace")
        for match in re.finditer(
                r"\bTEST(?:_F)?\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*\{", text):
            cases.setdefault(source.stem, set()).add(
                match.group(1) + "." + match.group(2))
    return cases


def upstream_tests(root):
    tests = set()
    folder = root / "tests" / "test_pointcloud"
    sources = sorted(folder.glob("test_*.py"))
    sources.append(root / "tests" / "test_canvas" / "test_cuboid_interaction.py")
    for source in sources:
        if not source.is_file():
            raise SystemExit("missing upstream file: %s" % source)
        class_name = ""
        for line in source.read_text(encoding="utf-8").splitlines():
            class_match = re.match(r"class\s+(\w+)\s*\(", line)
            if class_match:
                class_name = class_match.group(1)
            match = re.match(r"\s*def\s+(test_\w+)\s*\(", line)
            if match:
                name = match.group(1)
                tests.add((source.name, class_name + "." + name
                           if class_name else name))
    return tests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path,
                        help="upstream checkout to compare the test list with")
    parser.add_argument("--fail-on-gap", action="store_true",
                        help="fail when any row is a gap")
    options = parser.parse_args()
    data = json.loads((HERE / "upstream_pointcloud_test_map.json")
                      .read_text(encoding="utf-8"))
    cases = plugin_cases()
    scripts = {path.name for path in HERE.glob("compare_*.py")}
    rows = data["rows"]
    errors = []
    seen = set()
    for row in rows:
        key = (row["file"], row["test"])
        if key in seen:
            errors.append("duplicate row %s" % (key,))
        seen.add(key)
        if row["status"] not in STATUSES:
            errors.append("unknown status %s" % (key,))
        if not row["note"].strip():
            errors.append("empty note %s" % (key,))
        owner = row["owner"]
        if row["status"] in ("gap", "excluded"):
            if owner:
                errors.append("%s row has an owner %s" % (row["status"], key))
            continue
        if not owner:
            errors.append("%s row without an owner %s" % (row["status"], key))
        elif owner.endswith(".py"):
            if owner not in scripts:
                errors.append("missing comparison script %s" % owner)
        else:
            # A gtest owner names its test target: test_qanylabeling_<stem>.
            target, _, case = owner.partition(":")
            stem = target.replace("test_qanylabeling_", "test_", 1)
            if case not in cases.get(stem, set()):
                errors.append("missing plugin case %s" % owner)
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    if options.upstream:
        mapped = {(row["file"], row["test"]) for row in rows}
        expected = upstream_tests(options.upstream)
        for missing in sorted(expected - mapped):
            errors.append("upstream test is not mapped: %s" % (missing,))
        for stale in sorted(mapped - expected):
            errors.append("map row is not an upstream test: %s" % (stale,))
    if options.fail_on_gap and counts.get("gap"):
        errors.append("%d gap rows" % counts["gap"])
    for error in errors:
        print("ERROR:", error)
    print("rows=%d %s" % (len(rows), json.dumps(counts, sort_keys=True)))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
