# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Failure-path regressions for compiler-cache publication and fallback."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ci_cache as cache

ASSET = "ccache-ubuntu-cpu-focal.tar.gz"


def asset(run, size=100):
    return dict(id=run,
                name=f"{ASSET[:-7]}-run-{run}-1.tar.gz",
                state="uploaded",
                size=size,
                created_at=f"2026-12-{run:02}T00:00:00Z")


class CacheTests(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.archive = self.root / "export.tgz"
        self.archive.write_bytes(b"snapshot")
        self.env = patch.dict(os.environ,
                              GITHUB_RUN_ID="3",
                              GITHUB_RUN_ATTEMPT="1")
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_oversize_or_empty_export_never_mutates_remote(self):
        for size in (0, cache.MAX_SIZE):
            with self.subTest(size=size):
                with self.archive.open("wb") as stream:
                    stream.truncate(size)  # sparse file, no 2 GiB allocation
                with patch.object(cache, "gh") as gh:
                    with self.assertRaises(ValueError):
                        cache.release_save(ASSET, self.archive)
                    gh.assert_not_called()

    def test_failed_build_has_no_export_and_does_not_reupload_old_pool(self):
        with patch.object(cache, "gh") as gh:
            cache.release_save(ASSET, self.root / "missing")
            gh.assert_not_called()

    def test_failed_upload_retains_every_previous_generation(self):
        with patch.object(cache, "MIN_SIZE", 1), \
             patch.object(cache, "release_assets", return_value=[asset(1), asset(2)]), \
             patch.object(cache, "gh", side_effect=RuntimeError("HTTP 422")) as gh:
            with self.assertRaisesRegex(RuntimeError, "not verified"):
                cache.release_save(ASSET, self.archive)
            self.assertEqual(gh.call_count, 1)
            self.assertEqual(gh.call_args.args[:2], ("release", "upload"))
            self.assertNotIn("--clobber", gh.call_args.args)

    def test_success_and_ambiguous_upload_verify_before_cleanup(self):
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                calls = []

                def gh(*args, **kwargs):
                    calls.append(args)
                    if args[:2] == ("release", "upload"):
                        self.assertEqual(
                            Path(args[3]).read_bytes(), b"snapshot")
                        if interrupted:
                            raise RuntimeError("response lost after upload")

                def verified():
                    calls.append(("verified",))
                    return [
                        asset(1),
                        asset(2),
                        asset(3,
                              self.archive.stat().st_size)
                    ]
                with patch.object(cache, "MIN_SIZE", 1), \
                     patch.object(cache, "gh", side_effect=gh), \
                     patch.object(cache, "release_assets", side_effect=verified):
                    cache.release_save(ASSET, self.archive)
                self.assertEqual(calls[1], ("verified",))
                self.assertEqual(calls[2][:3], ("api", "--method", "DELETE"))
                self.assertTrue(calls[2][3].endswith("/1"))
                self.assertEqual(len(calls), 3)

    def test_incomplete_and_other_keys_cannot_evict_working_generations(self):
        incomplete = asset(4)
        incomplete["state"] = "starter"
        other = asset(5)
        other["name"] = other["name"].replace("focal", "jammy")
        with patch.object(cache, "MIN_SIZE", 1):
            self.assertEqual([
                a["id"] for a in cache.generations(
                    [asset(1), incomplete, other,
                     asset(2)], ASSET)
            ], [2, 1])

    def test_api_reads_retry_and_preserve_real_stderr(self):
        results = [
            subprocess.CompletedProcess([], 1, "", "HTTP 503: unavailable"),
            subprocess.CompletedProcess([], 0, "[]", "")
        ]
        stderr = io.StringIO()
        with patch.object(cache.subprocess, "run", side_effect=results) as run, \
             patch.object(cache.time, "sleep"), contextlib.redirect_stderr(stderr):
            self.assertEqual(cache.pages("repos/example/artifacts"), [])
        self.assertEqual(run.call_count, 2)
        self.assertIn("HTTP 503: unavailable", stderr.getvalue())

    def test_release_asset_pages_are_all_read(self):
        with patch.object(cache,
                          "pages",
                          side_effect=[[{
                              "id": 10
                          }], [[asset(1)], [asset(2)]]]):
            self.assertEqual(len(cache.release_assets()), 2)

    def test_download_retry_discards_partial_files_before_retry(self):
        for kind in ("run", "release"):
            with self.subTest(kind=kind):
                directory = self.root / kind
                directory.mkdir()
                calls = []

                def download(args, **kwargs):
                    self.assertEqual(list(directory.iterdir()), [])
                    calls.append(args)
                    (directory / "partial").write_bytes(b"incomplete")
                    return subprocess.CompletedProcess(
                        args, 1 if len(calls) == 1 else 0, "", "interrupted")

                with patch.object(cache.subprocess, "run", side_effect=download), \
                     patch.object(cache.time, "sleep"):
                    cache.gh(kind, "download", "123", "--dir", str(directory))
                self.assertEqual(len(calls), 2)

    def test_corrupt_newest_snapshot_falls_back_without_partial_overlay(self):
        source = self.root / "source"
        source.mkdir()
        (source / "object").write_text("cached object")
        good = self.root / "good.tgz"
        with tarfile.open(good, "w:gz") as archive:
            archive.add(source / "object", arcname="object")

        def download(*args, **kwargs):
            destination = Path(args[args.index("--dir") +
                                    1]) / args[args.index("--pattern") + 1]
            destination.write_bytes(b"broken" if "run-2-" in
                                    destination.name else good.read_bytes())
        with patch.object(cache, "MIN_SIZE", 1), \
             patch.object(cache, "release_assets", return_value=[asset(1), asset(2)]), \
             patch.object(cache, "gh", side_effect=download):
            cache.release_restore(ASSET, self.root / "pool")
        self.assertEqual((self.root / "pool/object").read_text(),
                         "cached object")

    def test_archive_cannot_escape_pool(self):
        with tarfile.open(self.archive, "w:gz") as archive:
            info = tarfile.TarInfo("../escaped")
            archive.addfile(info, io.BytesIO())
        with self.assertRaises(ValueError):
            cache.extract_pool(self.archive, self.root / "pool")
        self.assertFalse((self.root / "escaped").exists())

    def test_stash_query_failure_still_looks_up_main_and_merges_seed(self):
        event = self.root / "event.json"
        event.write_text(
            json.dumps({
                "repository": {
                    "id": 1,
                    "default_branch": "main"
                },
                "pull_request": {
                    "head": {
                        "ref": "feature",
                        "repo": {
                            "id": 2
                        }
                    },
                    "base": {
                        "ref": "main"
                    }
                }
            }))
        output = self.root / "output"
        pool = self.root / "pool"
        pool.mkdir()
        (pool / "first-seed").write_text("keep")
        queries = []

        def pages(endpoint):
            queries.append(endpoint)
            if "169_merge" in endpoint:
                raise RuntimeError("metadata query exhausted retries")
            candidate = dict(id=9,
                             name="sccache-main",
                             expired=False,
                             workflow_run=dict(id=10,
                                               head_branch="main",
                                               head_repository_id=1))
            expired = dict(candidate, id=11, expired=True)
            foreign = dict(candidate,
                           id=12,
                           workflow_run=dict(id=12,
                                             head_branch="main",
                                             head_repository_id=2))
            return [{
                "artifacts": [expired, foreign]
            }, {
                "artifacts": [candidate]
            }]

        def download(*args, **kwargs):
            self.assertEqual(args[:3], ("run", "download", "10"))
            (Path(args[args.index("--dir") + 1]) /
             "second-seed").write_text("new")
        with patch.dict(os.environ, GITHUB_EVENT_PATH=str(event),
                        GITHUB_REPOSITORY="owner/repo", GITHUB_REF_NAME="169/merge",
                        GITHUB_OUTPUT=str(output)), \
             patch.object(cache, "pages", side_effect=pages), \
             patch.object(cache, "gh", side_effect=download):
            cache.stash_restore("sccache", pool)
        self.assertEqual(len(queries), 2)
        self.assertEqual(output.read_text(), "stash-hit=true\n")
        self.assertEqual((pool / "first-seed").read_text(), "keep")
        self.assertEqual((pool / "second-seed").read_text(), "new")


if __name__ == "__main__":
    unittest.main()
