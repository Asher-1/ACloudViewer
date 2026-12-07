# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Restore compiler pools and publish complete Linux snapshots without clobbering.

Linux releases keep two immutable generations per pool. Native stash names and
contents stay compatible with apache/infrastructure-actions/stash/save.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import quote

REPOSITORY = "Asher-1/cloudViewer_downloads"
RELEASE = "ci-ccache"
MIN_SIZE = 50 * 1024 * 1024
MAX_SIZE = 2 * 1024 * 1024 * 1024


def gh(*args, attempts=3, timeout=120):
    """Retry reads only; preserve the CLI's actual diagnostic on every failure."""
    for attempt in range(attempts):
        if attempt and args[:2] in (("run", "download"),
                                    ("release", "download")):
            # These callers own temporary destinations. gh refuses to overwrite
            # files left by an interrupted download/extraction on its next try.
            directory = Path(args[args.index("--dir") + 1])
            shutil.rmtree(directory)
            directory.mkdir()
        try:
            result = subprocess.run(["gh", *args],
                                    capture_output=True,
                                    text=True,
                                    timeout=timeout)
            if result.returncode == 0:
                return result.stdout
            error = result.stderr.strip() or result.stdout.strip()
        except subprocess.TimeoutExpired:
            error = f"timed out after {timeout}s"
        print(f"[cache] gh {' '.join(args)}: {error}", file=sys.stderr)
        if attempt + 1 < attempts:
            time.sleep(2**(attempt + 1))
    raise RuntimeError(f"gh {args[0]} failed after {attempts} attempt(s)")


def pages(endpoint):
    return json.loads(
        gh("api", "--method", "GET", "--paginate", "--slurp", endpoint))


def release_assets():
    release = pages(f"repos/{REPOSITORY}/releases/tags/{RELEASE}")[0]
    return [
        asset for page in pages(
            f"repos/{REPOSITORY}/releases/{release['id']}/assets?per_page=100")
        for asset in page
    ]


def generations(assets, asset):
    pattern = re.compile(re.escape(asset[:-7]) + r"-run-\d+-\d+\.tar\.gz$")
    return sorted(
        (a for a in assets if pattern.fullmatch(a["name"]) and
         a["state"] == "uploaded" and MIN_SIZE <= a["size"] < MAX_SIZE),
        key=lambda a: (a["created_at"], a["id"]),
        reverse=True)


def extract_pool(archive, destination):
    # Compiler entries are regular files. Reject links/traversal before each
    # extraction; stream gzip once instead of reading the entire archive twice.
    with tarfile.open(archive, "r|gz") as pool:
        for member in pool:
            if (Path(member.name).is_absolute() or
                    ".." in Path(member.name).parts or
                    not (member.isfile() or member.isdir())):
                raise ValueError(f"invalid cache member: {member.name}")
            options = {
                "filter": "data"
            } if hasattr(tarfile, "data_filter") else {}
            pool.extract(member, destination, **options)


def restore_directory(source, destination):
    if destination.exists():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), destination)


def release_restore(asset, path):
    assets = release_assets()
    candidates = generations(assets, asset)[:2]
    candidates += [
        a for a in assets if a["name"] == asset and a["state"] == "uploaded"
    ]  # migration from fixed names
    for candidate in candidates:
        try:
            with tempfile.TemporaryDirectory() as temporary:
                temporary = Path(temporary)
                gh("release",
                   "download",
                   RELEASE,
                   "--repo",
                   REPOSITORY,
                   "--pattern",
                   candidate["name"],
                   "--dir",
                   str(temporary),
                   timeout=600)
                extracted = temporary / "pool"
                extracted.mkdir()
                extract_pool(temporary / candidate["name"], extracted)
                # Only merge after download/extraction succeeded; a corrupt
                # newest generation must not poison the older fallback.
                restore_directory(extracted, path)
            print(
                f"[cache] restored {candidate['name']} ({candidate['size']} bytes)"
            )
            return
        except (RuntimeError, OSError, tarfile.TarError, ValueError) as error:
            print(f"[cache] restore {candidate['name']}: {error}",
                  file=sys.stderr)
    print(f"[cache] no usable release pool for {asset}; cold build")


def release_save(asset, archive):
    if not archive.is_file():
        print(
            "[cache] no completed container export; keep previous generations")
        return
    size = archive.stat().st_size
    if not MIN_SIZE <= size < MAX_SIZE:
        raise ValueError(
            f"export is {size} bytes, outside [{MIN_SIZE}, {MAX_SIZE}); "
            "previous generations retained")
    run = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    if not run.isdigit() or not attempt.isdigit():
        raise ValueError("invalid GitHub run identity")
    name = f"{asset[:-7]}-run-{run}-{attempt}.tar.gz"
    with tempfile.TemporaryDirectory(dir=archive.parent) as temporary:
        upload = Path(temporary) / name
        os.link(archive, upload)  # same filesystem: no second tar/gzip or copy
        try:
            gh("release",
               "upload",
               RELEASE,
               str(upload),
               "--repo",
               REPOSITORY,
               attempts=1,
               timeout=600)
        except RuntimeError:
            # An interrupted response can follow a successful upload. Reconcile
            # with GET instead of deleting anything or repeating an ambiguous write.
            pass
    assets = release_assets()
    if not any(
            a["name"] == name and a["state"] == "uploaded" and a["size"] == size
            for a in assets):
        raise RuntimeError(
            f"upload {name} not verified; previous generations retained")
    print(f"[cache] verified {name} ({size} bytes)")
    # Retain two complete snapshots. Concurrent writers can only remove older
    # generations after observing a verified replacement; no --clobber gap.
    for old in generations(assets, asset)[2:]:
        gh("api",
           "--method",
           "DELETE",
           f"repos/{REPOSITORY}/releases/assets/{old['id']}",
           attempts=1)


def stash_restore(key, path):
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repository = os.environ["GITHUB_REPOSITORY"]
    pull = event.get("pull_request")
    head = pull["head"] if pull else None
    scopes = [(os.environ["GITHUB_REF_NAME"],
               head["ref"] if head else os.environ["GITHUB_REF_NAME"],
               head["repo"]["id"] if head else event["repository"]["id"])]
    base = event["repository"]["default_branch"]
    if pull:
        base = pull["base"]["ref"]
    fallback = (base, base, event["repository"]["id"])
    if fallback != scopes[0]:
        scopes.append(fallback)
    hit = False
    for ref, branch, repo_id in scopes:
        name = re.sub(r"[^_\-.\w]", "_", f"{key}-{ref}")
        try:
            artifacts = [
                a for page in pages(
                    f"repos/{repository}/actions/artifacts?name={quote(name)}&per_page=100"
                ) for a in page["artifacts"]
                if a["name"] == name and not a["expired"] and
                a["workflow_run"]["head_branch"] == branch and
                a["workflow_run"]["head_repository_id"] == repo_id
            ]
        except RuntimeError as error:
            print(f"[cache] lookup {name}: {error}; trying next scope",
                  file=sys.stderr)
            continue
        for artifact in sorted(artifacts, key=lambda a: a["id"],
                               reverse=True)[:2]:
            try:
                with tempfile.TemporaryDirectory() as temporary:
                    gh("run",
                       "download",
                       str(artifact["workflow_run"]["id"]),
                       "--repo",
                       repository,
                       "--name",
                       name,
                       "--dir",
                       temporary,
                       timeout=600)
                    restore_directory(temporary, path)
                print(f"[cache] restored {name}, artifact {artifact['id']}")
                hit = True
                break
            except (RuntimeError, OSError) as error:
                print(f"[cache] download {name}: {error}; trying fallback",
                      file=sys.stderr)
        if hit:
            break
    if not hit:
        print(f"[cache] no usable stash for {key}; cold build")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"stash-hit={str(hit).lower()}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("release-restore", "release-save", "stash-restore"):
        sub = commands.add_parser(command)
        sub.add_argument("--key" if command == "stash-restore" else "--asset",
                         required=True)
        sub.add_argument("--archive" if command == "release-save" else "--path",
                         type=Path,
                         required=True)
    args = parser.parse_args()
    try:
        if args.command == "stash-restore":
            stash_restore(args.key, args.path)
        elif not re.fullmatch(r"ccache-[\w.-]+\.tar\.gz", args.asset):
            raise ValueError("invalid compiler pool asset name")
        elif args.command == "release-save":
            release_save(args.asset, args.archive)
        else:
            release_restore(args.asset, args.path)
    except (RuntimeError, OSError, ValueError) as error:
        print(f"[cache] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
