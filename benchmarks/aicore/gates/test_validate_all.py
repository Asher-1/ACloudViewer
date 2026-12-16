#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

import importlib.util
import dataclasses
import functools
import http.server
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
import tarfile
import io
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

MODULE_PATH = Path(__file__).resolve().with_name("validate_all.py")
REPO_ROOT = MODULE_PATH.parents[3]
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location("validate_all", MODULE_PATH)
assert SPEC and SPEC.loader
VALIDATE_ALL = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = VALIDATE_ALL
SPEC.loader.exec_module(VALIDATE_ALL)


class DfineOriginalFixtureTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        ids = ('dfine-internimage-original-f32', 'dfine-clrnet-original-f32',
               'dfine-rtmdet-pose-original-f32')
        cls.rows = [row for row in manifest['scenarios'] if row['id'] in ids]
        if len(cls.rows) != len(ids):
            raise AssertionError(
                'all original D-FINE family gates are required')
        cls.probes = {}
        for row in cls.rows:
            path = REPO_ROOT / row['args'][0].replace('{repo}/', '')
            spec = importlib.util.spec_from_file_location(row['id'], path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            cls.probes[row['id']] = module
        path = (REPO_ROOT / 'benchmarks/aicore/tasks/dfine/'
                'probe_chinese_clip_parity.py')
        spec = importlib.util.spec_from_file_location('chinese_clip', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.probes['chinese_clip'] = module

    def test_registered_reports_fail_on_missing_nonfinite_and_failed_metrics(
            self):
        for row in self.rows:
            with self.subTest(scenario=row['id']):
                self.assertEqual(row['accuracy']['reference'], 'golden')
                args = row['args']
                reference = args[args.index('--manifest-sha256') + 1]
                self.assertRegex(reference, r'^[0-9a-f]{64}$')
                self.assertTrue(
                    row['accuracy']['reference_id'].startswith(reference))
                self.assertEqual(args.count('--model-sha256'),
                                 len(row['covered_globs']))
                self.assertEqual(args[args.index('--threads') + 1], '{threads}')
                gate = VALIDATE_ALL.normalize_accuracy_gate(row)
                values = {
                    check['metric'].split('/')[-1]: check['value']
                    for check in row['accuracy']['checks']
                }
                with tempfile.TemporaryDirectory() as directory:
                    report = Path(directory) / 'probe.json'

                    def evaluate(metrics):
                        report.write_text(json.dumps({'metrics': metrics}))
                        parsed, _ = VALIDATE_ALL.parse_output(
                            'fixture passed\n', 'generic', report,
                            VALIDATE_ALL.gate_metric_names(gate))
                        return VALIDATE_ALL.evaluate_accuracy_gate(gate, parsed)

                    self.assertEqual(evaluate(values), [])
                    for check in row['accuracy']['checks']:
                        name = check['metric'].split('/')[-1]
                        bad = dict(values)
                        del bad[name]
                        self.assertTrue(evaluate(bad), name)
                        for value in (float('nan'), float('inf'),
                                      -float('inf')):
                            self.assertTrue(
                                evaluate(dict(values, **{name: value})), name)
                        value = check['value']
                        value += -1 if check['op'] == '>=' else 1
                        self.assertTrue(evaluate(dict(values, **{name: value})),
                                        name)

    def test_comparators_reject_nonfinite_values_on_either_side_and_shape(self):
        for name, probe in self.probes.items():
            with self.subTest(scenario=name):
                self.assertEqual(probe.max_abs([1., 2.], [1., 2.]), 0.)
                self.assertEqual(probe.max_abs([], []), 0.)
                for value in (float('nan'), float('inf'), -float('inf')):
                    for actual, reference in (([1., value], [1., 2.]),
                                              ([1., 2.], [1., value])):
                        with self.assertRaises(ValueError):
                            probe.max_abs(actual, reference)
                with self.assertRaises(ValueError):
                    probe.max_abs([1., 2.], [[1., 2.]])

    def test_reference_and_model_identity_fail_before_native_loading(self):
        for row in self.rows:
            probe = self.probes[row['id']]
            with self.subTest(scenario=row['id']), tempfile.TemporaryDirectory(
            ) as directory:
                root = Path(directory)
                manifest = root / 'manifest.json'
                for model in row['covered_globs']:
                    (root / Path(model).name).write_bytes(b'model fixture')
                base = [
                    'probe', '--lib',
                    str(root / 'absent.so'), '--cache',
                    str(root), '--manifest',
                    str(manifest), '--backend', 'vulkan', '--report',
                    str(root / 'report.json')
                ]
                cases = [([], [], 'at least one'),
                         ([{
                             'name': 'fixture'
                         }], ['--manifest-sha256',
                              '0' * 64], 'manifest SHA-256 mismatch'),
                         ([{
                             'name': 'fixture'
                         }], ['--model-sha256',
                              '0' * 64], 'model SHA-256 mismatch')]
                for fixtures, extra, message in cases:
                    manifest.write_text(json.dumps({'cases': fixtures}))
                    with mock.patch.object(sys, 'argv', base + extra), \
                            mock.patch.object(probe.C, 'CDLL') as library, \
                            mock.patch('sys.stderr', new_callable=io.StringIO) as errors:
                        with self.assertRaises(SystemExit) as failure:
                            probe.main()
                        self.assertEqual(failure.exception.code, 2)
                        self.assertIn(message, errors.getvalue())
                        library.assert_not_called()

    def test_chinese_clip_rejects_empty_and_wrong_identity_before_loading(self):
        probe = self.probes['chinese_clip']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'manifest.json'
            for role in ('image', 'text'):
                (root / ('chinese_clip_vit_b16_' + role + '-source-f32.gguf')
                ).write_bytes(role.encode())
            base = [
                'probe', '--lib',
                str(root / 'absent.so'), '--cache',
                str(root), '--manifest',
                str(manifest), '--backend', 'cuda', '--report',
                str(root / 'report.json')
            ]
            valid = dict(fixture_classes=['fixture'],
                         cases=[dict(name='image')])
            cases = [({}, [], 'at least one'),
                     (dict(valid, cases=[]), [], 'at least one'),
                     (dict(valid, fixture_classes=[]), [], 'at least one'),
                     (valid, ['--manifest-sha256',
                              '0' * 64], 'manifest SHA-256 mismatch'),
                     (valid, ['--model-sha256',
                              '0' * 64], 'model SHA-256 mismatch'),
                     (valid, ['--threads', '0'], 'must be positive')]
            for fixtures, extra, message in cases:
                manifest.write_text(json.dumps(fixtures))
                with self.subTest(message=message), \
                        mock.patch.object(sys, 'argv', base + extra), \
                        mock.patch.object(probe.C, 'CDLL') as library, \
                        mock.patch('sys.stderr', new_callable=io.StringIO) as errors:
                    with self.assertRaises(SystemExit) as failure:
                        probe.main()
                    self.assertEqual(failure.exception.code, 2)
                    self.assertIn(message, errors.getvalue())
                    library.assert_not_called()


class SamFamilyCapabilityTests(unittest.TestCase):

    def test_geco_original_gpu_report_cannot_hide_a_missing_or_failed_gate(
            self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        scenario = next(row for row in manifest["scenarios"]
                        if row["id"] == "sam3-geco-original-gpu")
        native = next(
            row for row in manifest["scenarios"] if row["id"] == "sam3")
        self.assertIn("sam3_models/geco-*.gguf", native["model_glob_exclude"])
        gate = VALIDATE_ALL.normalize_accuracy_gate(scenario)
        metrics = dict(encoder_feature_max_abs=0.0,
                       encoder_feature_min_cosine=1.0,
                       candidate_box_error=0.0,
                       candidate_score_error=0.0,
                       final_box_error_px=0.0,
                       exact_case_count=3)
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "geco.json"

            def evaluate(values):
                report.write_text(json.dumps({"metrics": values}))
                parsed, _ = VALIDATE_ALL.parse_output(
                    "", "generic", report, VALIDATE_ALL.gate_metric_names(gate))
                return VALIDATE_ALL.evaluate_accuracy_gate(gate, parsed)

            self.assertEqual(evaluate(metrics), [])
            for name in metrics:
                with self.subTest(metric=name, failure="missing"):
                    self.assertTrue(
                        evaluate({
                            key: value
                            for key, value in metrics.items()
                            if key != name
                        }))
                for value in (float("nan"), float("inf")):
                    with self.subTest(metric=name, failure=value):
                        self.assertTrue(evaluate(dict(metrics,
                                                      **{name: value})))
            for name, value in dict(encoder_feature_max_abs=0.00101,
                                    encoder_feature_min_cosine=0.999998,
                                    candidate_box_error=0.000101,
                                    candidate_score_error=0.000101,
                                    final_box_error_px=0.0101,
                                    exact_case_count=2).items():
                with self.subTest(metric=name, failure="threshold"):
                    self.assertTrue(evaluate(dict(metrics, **{name: value})))

    def test_querysplat_rows_use_the_supported_python_launcher(self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        rows = [
            row for row in manifest["scenarios"] if row["task"] == "querysplat"
        ]
        self.assertEqual(len(rows), 3)
        for row in rows:
            with self.subTest(scenario=row["id"]):
                self.assertEqual(row["executable"], "python")
                self.assertEqual(
                    row["args"][0],
                    "{repo}/core/AICore/tests/querysplat/compare_upstream_bins.py"
                )

    def test_grid32_source_golden_is_repository_owned_and_pinned(self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        scenario = next(row for row in manifest["scenarios"]
                        if row["id"] == "sam3-sam2-1-tiny-amg-grid-32-source")
        args = scenario["args"]
        capture_index = args.index(
            "{repo}/core/AICore/tests/data/references/sam2_amg/grid-32.json")
        capture = Path(
            VALIDATE_ALL.resolve_token(args[capture_index],
                                       {"repo": str(VALIDATE_ALL.REPO_ROOT)},
                                       Path("/nonexistent/build")))
        self.assertTrue(capture.is_file())
        digest = hashlib.sha256(capture.read_bytes()).hexdigest()
        self.assertEqual(digest, args[capture_index + 1])
        self.assertEqual(scenario["accuracy"]["reference_id"],
                         digest + ":grid-32")
        golden = json.loads(capture.read_text())
        self.assertEqual(golden["schema"], "aicore.sam2.amg-source.v1")
        self.assertEqual(golden["source_revision"],
                         "52017c623014d5c8f23bce90761d9f1df9a8a9e1")

    def test_hq_and_geco_use_source_gates_instead_of_video_tracking(self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        rows = manifest["scenarios"]
        native = next(row for row in rows if row["id"] == "sam3")
        hq = next(
            row for row in rows if row["id"] == "sam3-samhq-source-bus-box")
        geco = next(
            row for row in rows if row["id"] == "sam3-geco-original-gpu")
        self.assertIn("sam3_models/sam-hq-*.gguf", native["model_glob_exclude"])
        self.assertEqual(hq["task"], "sam3")
        self.assertEqual(hq["covered_globs"],
                         ["sam3_models/sam-hq-vit-l-source-q8-f32.gguf"])
        self.assertEqual(hq["executable"], "binary:test_grounding_probe")
        self.assertEqual(hq["accuracy"]["reference"], "golden")
        self.assertIn("min_mask_iou", hq["accuracy"]["require_metrics"])
        self.assertIn("max_mask_score_error", hq["accuracy"]["require_metrics"])
        # Exercise expansion: each family needs an inference consumer without
        # ever reaching the probe that unconditionally creates a video tracker.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets = root / "assets"
            for name in ("sam3_models/sam-hq-vit-l-source-q8-f32.gguf",
                         "sam3_models/geco-sam-hq-vit-h-source-f32.gguf",
                         "sam3_models/sam2.1_hiera_tiny_q8_0.gguf",
                         "grounding_models/groundingdino-fused-f32.gguf"):
                path = assets / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            args = SimpleNamespace(
                tasks="sam3",
                assets=assets,
                repo=root,
                build=root / "build",
                backend="cuda",
                image="image",
                image2="image2",
                face_image="face",
                sam_image="sam",
                yolo_image="yolo",
                threads=1,
                warmup_runs=1,
                inference_runs=1,
                trellis_steps=1,
                gpu_idle_timeout=60.0,
                full=True,
                models="",
                references={"grounding_goldens": str(root / "reference")})
            probe_manifest = dict(manifest)
            probe_manifest["scenarios"] = [native, hq, geco]
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                probe_manifest, args, root / "reports")
            args.full = False
            light_specs, light_diagnostics = VALIDATE_ALL.expand_specs(
                probe_manifest, args, root / "light-reports")
        self.assertEqual(diagnostics["missing_assets"], [])
        self.assertEqual(diagnostics["uncovered_assets"], [])
        self.assertEqual(
            {spec.scenario_id for spec in specs},
            {"sam3", "sam3-samhq-source-bus-box", "sam3-geco-original-gpu"})
        tracker = next(spec for spec in specs if spec.scenario_id == "sam3")
        self.assertNotIn("sam-hq", " ".join(tracker.command))
        self.assertNotIn("geco", " ".join(tracker.command))
        self.assertEqual({spec.scenario_id for spec in light_specs}, {"sam3"})
        self.assertEqual(light_diagnostics["missing_assets"], [])
        self.assertEqual(light_diagnostics["uncovered_assets"], [])


class CandidateAssetsTests(unittest.TestCase):

    def setUp(self):
        self.assertTrue(
            callable(getattr(VALIDATE_ALL, "apply_candidate_assets", None)),
            "Explicit isolated candidate assets are not implemented")
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path = self.root / "ocr_models/tiny-q8_0.gguf"
        self.path.parent.mkdir()
        self.path.write_bytes(b"candidate bytes")
        self.original = VALIDATE_ALL.ModelAsset(
            "ocr", VALIDATE_ALL.PurePosixPath("ocr_models/tiny-q8_0.gguf"),
            "https://example.org/original.gguf", "a" * 64, 99)
        self.row = {
            "relative_path": "ocr_models/tiny-q8_0.gguf",
            "original_sha256": "a" * 64,
            "sha256": hashlib.sha256(b"candidate bytes").hexdigest(),
            "size_bytes": 15
        }

    def apply(self, rows):
        return VALIDATE_ALL.apply_candidate_assets([self.original], rows,
                                                   self.root)

    def test_explicit_candidate_keeps_the_original_catalog_unchanged(self):
        catalog = self.apply([self.row])
        self.assertEqual(catalog[0].sha256, self.row["sha256"])
        self.assertEqual(catalog[0].size_bytes, 15)
        self.assertEqual(catalog[0].url, self.path.resolve().as_uri())
        self.assertEqual(self.original.sha256, "a" * 64)
        self.assertEqual(self.original.url, "https://example.org/original.gguf")
        summary, failures = VALIDATE_ALL.ensure_model_assets(catalog,
                                                             self.root,
                                                             offline=True,
                                                             timeout=1,
                                                             retries=1,
                                                             jobs=1)
        self.assertEqual(failures, [])
        self.assertEqual(summary["downloaded"], 0)
        self.assertEqual(summary["verified_cached"], 1)

    def test_wrong_original_identity_never_accepts_a_candidate(self):
        with self.assertRaisesRegex(ValueError, "original SHA-256"):
            self.apply([dict(self.row, original_sha256="b" * 64)])

    def test_duplicate_and_unknown_overrides_fail_closed(self):
        for rows in [[self.row, self.row],
                     [dict(self.row, relative_path="ocr_models/other.gguf")]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.apply(rows)

    def test_corrupt_or_truncated_candidate_is_rejected_before_execution(self):
        for contents in [b"wrong same size", b"truncated"]:
            self.path.write_bytes(contents)
            with self.subTest(contents=contents), self.assertRaisesRegex(
                    ValueError, "candidate asset"):
                self.apply([self.row])

    def test_missing_and_symlinked_candidate_are_rejected(self):
        self.path.unlink()
        with self.assertRaises(ValueError):
            self.apply([self.row])
        other = self.root / "shared.gguf"
        other.write_bytes(b"candidate bytes")
        try:
            self.path.symlink_to(other)
        except OSError as exc:
            self.skipTest(f"symlink creation unavailable: {exc}")
        with self.assertRaisesRegex(ValueError, "isolated"):
            self.apply([self.row])

    def test_hardlinked_candidate_cannot_alias_shared_or_frozen_model_bytes(
            self):
        shared = self.root / "shared.gguf"
        shared.write_bytes(self.path.read_bytes())
        self.path.unlink()
        os.link(shared, self.path)
        self.assertEqual(self.path.stat().st_ino, shared.stat().st_ino)
        with self.assertRaisesRegex(ValueError, "isolated"):
            self.apply([self.row])
        self.assertEqual(shared.read_bytes(), b"candidate bytes")

    def test_invalid_digest_size_or_destination_is_rejected(self):
        for key, value in [("sha256", ""), ("sha256", "A" * 64),
                           ("size_bytes", 0), ("size_bytes", True),
                           ("relative_path", "../ocr_models/tiny-q8_0.gguf")]:
            with self.subTest(key=key,
                              value=value), self.assertRaises(ValueError):
                self.apply([dict(self.row, **{key: value})])


class CandidateCliTests(unittest.TestCase):

    def test_candidate_assets_require_offline_developer_without_runtime_ab(
            self):
        with tempfile.TemporaryDirectory() as directory:
            common = [
                "--candidate-assets",
                str(Path(directory) / "candidates.json"), "--assets",
                str(Path(directory) / "extract")
            ]
            for flags in [[], ["--offline", "--profile", "release"],
                          ["--offline", "--baseline-build", directory]]:
                with self.subTest(flags=flags):
                    result = subprocess.run(
                        [sys.executable,
                         str(MODULE_PATH), *common, *flags],
                        capture_output=True,
                        text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("candidate assets require", result.stderr)

    def test_candidate_assets_never_use_the_public_cache(self):
        result = subprocess.run([
            sys.executable,
            str(MODULE_PATH), "--offline", "--candidate-assets",
            "candidates.json", "--assets",
            str(Path.home() / "cloudViewer_data/extract")
        ],
                                capture_output=True,
                                text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("isolated", result.stderr)


class MinimalTierTests(unittest.TestCase):
    """Default-tier narrowing: one cheapest runnable scenario per task.

    A scenario's default-tier cost is the summed catalog size of every
    model file matched by its model_glob/covered_globs/required_globs
    patterns; for_each_model and local_only rows are never candidates and
    a task whose cheapest scenario exceeds the per-task model budget is
    skipped with a reason instead of pulling unbounded downloads.
    """

    @staticmethod
    def catalog(*pairs):
        return "\n".join(
            json.dumps({
                "relative_path": path,
                "size_bytes": size
            }) for path, size in pairs) + "\n"

    @staticmethod
    def manifest():

        def scenario(sid, task, **extra):
            row = {"id": sid, "task": task}
            row.update(extra)
            return row

        return {
            "scenarios": [
                scenario("alpha-big",
                         "alpha",
                         required_globs=["alpha_models/*.gguf"]),
                scenario("alpha-small",
                         "alpha",
                         model_glob="alpha_models/tiny-*.gguf"),
                scenario("beta-loop",
                         "beta",
                         for_each_model=True,
                         model_glob="beta_models/*.gguf"),
                scenario("gamma-huge",
                         "gamma",
                         required_globs="gamma_models/*.gguf"),
                scenario("delta-local", "delta", local_only=True),
            ]
        }

    def test_default_tier_keeps_only_the_cheapest_runnable_scenario_per_task(
            self):
        catalog = self.catalog(("alpha_models/a.gguf", 600 << 20),
                               ("alpha_models/tiny-q8.gguf", 100 << 20),
                               ("beta_models/b.gguf", 10 << 20))
        narrowed, skipped = VALIDATE_ALL.minimal_tier_narrow(
            self.manifest(), catalog, {"alpha", "beta"}, 500 << 20)
        self.assertEqual([s["id"] for s in narrowed["scenarios"]],
                         ["alpha-small"])
        self.assertEqual(
            skipped, ["beta: no bundle scenario runnable in the default tier"])

    def test_default_tier_skips_tasks_over_budget_or_without_bundle_scenarios(
            self):
        catalog = self.catalog(("gamma_models/g.gguf", 900 << 20))
        narrowed, skipped = VALIDATE_ALL.minimal_tier_narrow(
            self.manifest(), catalog, {"gamma", "delta"}, 500 << 20)
        self.assertEqual(narrowed["scenarios"], [])
        self.assertEqual(skipped, [
            "delta: no bundle scenario runnable in the default tier",
            "gamma: cheapest scenario gamma-huge needs 900 MiB of models "
            "(budget 500 MiB)"
        ])

    def test_default_tier_does_not_treat_unknown_model_size_as_free(self):
        manifest = {
            "scenarios": [{
                "id": "unknown-size",
                "task": "unknown",
                "model_glob": "unknown_models/*.gguf",
            }]
        }
        catalog = self.catalog(("unknown_models/model.gguf", 0))
        narrowed, skipped = VALIDATE_ALL.minimal_tier_narrow(
            manifest, catalog, {"unknown"}, 500 << 20)
        self.assertEqual(narrowed["scenarios"], [])
        self.assertEqual(len(skipped), 1)
        self.assertIn("catalog size is unknown", skipped[0])

    def test_narrowed_catalog_preflight_stays_with_selected_scenario_models(
            self):

        def row(task, relative, size):
            return {
                "task": task,
                "relative_path": relative,
                "url": f"https://example.invalid/{relative}",
                "sha256": "a" * 64,
                "size_bytes": size,
            }

        catalog = "\n".join(
            json.dumps(item) for item in (
                row("sam3", "sam3_models/tiny.gguf", 1 << 20),
                row("sam3", "sam3_models/large.gguf", 800 << 20),
                row("instantmesh", "instantmesh_models/large.gguf", 900 << 20),
            )) + "\n"
        manifest = {
            "tasks": ["instantmesh", "sam3"],
            "scenarios": [{
                "id": "instantmesh-scheduler-reference",
                "task": "instantmesh",
                "model_free": True,
            }, {
                "id": "sam3-tiny-amg",
                "task": "sam3",
                "covered_globs": ["sam3_models/tiny.gguf"],
            }, {
                "id": "sam3-family",
                "task": "sam3",
                "for_each_model": True,
                "model_glob": "sam3_models/*.gguf",
            }],
        }
        narrowed, skipped = VALIDATE_ALL.minimal_tier_narrow(
            manifest, catalog, {"instantmesh", "sam3"}, 500 << 20)
        self.assertEqual(skipped, [])
        self.assertEqual({row["id"] for row in narrowed["scenarios"]},
                         {"instantmesh-scheduler-reference", "sam3-tiny-amg"})

        args = SimpleNamespace(full=False, models="", scenarios="")
        assets = VALIDATE_ALL.load_model_catalog(args, narrowed,
                                                 {"instantmesh", "sam3"},
                                                 catalog)
        self.assertEqual([str(asset.relative_path) for asset in assets],
                         ["sam3_models/tiny.gguf"])

        args.full = True
        full_assets = VALIDATE_ALL.load_model_catalog(args, manifest,
                                                      {"instantmesh", "sam3"},
                                                      catalog)
        self.assertEqual({str(asset.relative_path) for asset in full_assets},
                         {"sam3_models/tiny.gguf", "sam3_models/large.gguf"})


class ValidateAllTests(unittest.TestCase):

    def test_explicit_threads_reach_legacy_probes_and_override_inherited_budget(
            self):
        with tempfile.TemporaryDirectory() as directory:
            spec = SimpleNamespace(env={"AICORE_TEST_THREADS": "12"})
            args = SimpleNamespace(build=Path(directory), threads=2)
            with mock.patch.dict(os.environ, {"AICORE_TEST_THREADS": "24"}):
                env = VALIDATE_ALL.runtime_env(spec, args)
                self.assertEqual(env["AICORE_TEST_THREADS"], "2")
                self.assertEqual(os.environ["AICORE_TEST_THREADS"], "24")

    def test_default_threads_are_accepted_by_framework_probes(self):
        with mock.patch.object(sys, "argv", ["validate_all.py"]):
            args = VALIDATE_ALL.parse_args()
        self.assertEqual(args.threads, 4)

    def test_nonpositive_threads_are_rejected_before_asset_preparation(self):
        for value in ("-1", "0"):
            with self.subTest(threads=value), \
                    mock.patch.object(sys, "argv", ["validate_all.py", "--threads", value]), \
                    mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                with self.assertRaises(SystemExit) as error:
                    VALIDATE_ALL.parse_args()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("--threads must be positive", stderr.getvalue())

    def test_failed_preflight_replaces_stale_success_without_running_probes(
            self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "report.json"
            manifest = {
                "tasks": {
                    "demo": {}
                },
                "scenarios": [{
                    "id": "demo",
                    "task": "demo",
                    "accuracy": {
                        "reference": "probe_invariant",
                        "reference_id": "shape-only",
                        "checks": []
                    }
                }]
            }
            for task, phase, failure in (
                ("demo", "accuracy_contract", "numeric threshold"),
                ("unknown", "selection", "unknown tasks"),
            ):
                with self.subTest(task=task):
                    argv = [
                        "validate_all.py", "--repo",
                        str(root), "--build",
                        str(root / "build"), "--full", "--offline", "--threads",
                        "4", "--output",
                        str(output), "--tasks", task
                    ]
                    output.write_text(
                        '{"verdict":"PASS","results":[{"status":"pass"}]}')
                    with mock.patch.object(sys, "argv", argv), \
                         mock.patch.object(VALIDATE_ALL, "load_manifest", return_value=manifest), \
                         mock.patch.object(VALIDATE_ALL, "load_model_catalog", return_value=[]), \
                         mock.patch.object(VALIDATE_ALL, "NativeAssets") as assets, \
                         mock.patch.object(VALIDATE_ALL, "run_attempt") as probe:
                        self.assertEqual(VALIDATE_ALL.main(), 1)
                    report = json.loads(output.read_text())
                    self.assertEqual(report["verdict"], "FAIL")
                    self.assertEqual(report["phase"], phase)
                    self.assertFalse(report["execution_started"])
                    self.assertEqual(report["selection"]["tasks"], task)
                    self.assertEqual(report["results"], [])
                    self.assertIn(failure, report["failures"][0])
                    self.assertIn("not started",
                                  output.with_suffix(".md").read_text())
                    assets.assert_not_called()
                    probe.assert_not_called()

    def publish_fixture(self, path):

        class QuietHandler(http.server.SimpleHTTPRequestHandler):

            def log_message(self, *args):
                pass

        handler = functools.partial(QuietHandler, directory=str(path.parent))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/{path.name}"

    def extract_archive(self, asset, archive, root):
        asset = dataclasses.replace(asset,
                                    sha256=hashlib.sha256(
                                        archive.read_bytes()).hexdigest())
        VALIDATE_ALL.extract_input_archive(asset, archive, root)

    def test_ocr_multi_fixture_commands_pin_every_consumed_image(self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        failures = []
        for scenario in manifest["scenarios"]:
            if scenario["task"] != "ocr" or not any(
                    str(value).endswith("run_ocr_onnx_probe.py")
                    for value in scenario.get("args", [])):
                continue
            inputs = VALIDATE_ALL.parse_input_assets(manifest, {"ocr"},
                                                     {scenario["id"]})
            pinned = {
                str(asset.relative_path)
                for asset in inputs
                if not asset.archive
            }
            pinned.update(
                str(path)
                for asset in inputs
                for path, _, _ in asset.extracted_files)
            args = scenario["args"]
            for index, value in enumerate(args[:-1]):
                if value in ("--image", "--extra-image", "--extra-crop"):
                    image = args[index + 1]
                    if not image.startswith("{assets}/"):
                        continue
                    relative = image[len("{assets}/"):]
                    orientation = "--role" in args and args[
                        args.index("--role") + 1] == "orientation"
                    if (relative not in pinned and not (orientation and any(
                            name.startswith(relative.rstrip("/") + "/")
                            for name in pinned))):
                        failures.append((scenario["id"], image))
        self.maxDiff = None
        self.assertEqual(
            failures, [],
            "Extra accuracy inputs must be pinned, not supplied by a warm cache"
        )

    def test_ocr_explicit_input_preflight_rejects_missing_extra_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            primary = Path(directory) / "primary.jpg"
            primary.write_bytes(b"metadata-only primary fixture")
            extra = Path(directory) / "book.jpg"
            spec = SimpleNamespace(key="ocr/det/f32",
                                   command=("python", "run_ocr_onnx_probe.py",
                                            "--image", str(primary),
                                            "--extra-image", str(extra)))
            self.assertTrue(
                callable(getattr(VALIDATE_ALL, "ocr_probe_input_failures",
                                 None)),
                "OCR explicit input preflight is missing")
            failures = VALIDATE_ALL.ocr_probe_input_failures([spec])
            self.assertEqual(len(failures), 1)
            self.assertIn("book.jpg", failures[0])
            extra.write_bytes(b"metadata-only extra fixture")
            self.assertEqual(VALIDATE_ALL.ocr_probe_input_failures([spec]), [])

    def test_ocr_input_paths_include_extra_crop_page_and_equals_options(self):
        self.assertTrue(
            callable(getattr(VALIDATE_ALL, "ocr_probe_input_paths", None)),
            "OCR explicit input enumeration is missing")
        paths = VALIDATE_ALL.ocr_probe_input_paths(
            ("python", "run_ocr_onnx_probe.py", "--image=primary.jpg",
             "--extra-image", "extra.jpg", "--extra-crop", "crop-page.jpg", "0",
             "0", "1", "0", "1", "1", "0", "1", "--report", "generated.json"))
        self.assertEqual(
            paths,
            [Path("primary.jpg"),
             Path("extra.jpg"),
             Path("crop-page.jpg")])
        self.assertEqual(
            VALIDATE_ALL.ocr_probe_input_paths(
                ("other-tool", "--image", "custom")), [])

    def test_ocr_orientation_input_preflight_requires_its_word_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            words = Path(directory) / "words"
            spec = SimpleNamespace(key="ocr/orientation/f32",
                                   command=("python", "run_ocr_onnx_probe.py",
                                            "--role", "orientation", "--image",
                                            str(words)))
            self.assertTrue(
                callable(getattr(VALIDATE_ALL, "ocr_probe_input_failures",
                                 None)))
            self.assertTrue(VALIDATE_ALL.ocr_probe_input_failures([spec]))
            words.mkdir()
            self.assertEqual(VALIDATE_ALL.ocr_probe_input_failures([spec]), [])

    def test_ocr_extra_word_images_are_resolved_as_verified_archive_dependencies(
            self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        inputs = VALIDATE_ALL.parse_input_assets(manifest, {"ocr"},
                                                 {"ppocrv6-tiny-rec-onnx-q8_0"})
        members = {
            str(path): (digest, size) for asset in inputs
            for path, digest, size in asset.extracted_files
        }
        expected = {
            "ppocr_testdata/imgs_words_ch/word_1.jpg": (
                "05921c624274eedbfc1208d12eba5b06acbdd1291d1b1a2129770199f430d6ae",
                12474),
            "ppocr_testdata/imgs_words_ch/word_2.jpg": (
                "2e42555e7e699d05b929c189d2870c1775dd0fbb20a5cf3fd00912e2da2a164f",
                6114),
            "ppocr_testdata/imgs_words_ch/word_3.jpg": (
                "ede4de4a2fd37d70ef2005279ceaa5c31e3cf8bdb66d4b95bd450811b7e238f7",
                7937),
        }
        for name, pin in expected.items():
            with self.subTest(member=name):
                self.assertEqual(
                    members.get(name), pin,
                    "An empty cache would omit an original probability fixture")

    def test_facedetect_bnkps_default_and_quantized_catalog_rows_have_consumers(
            self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        names = [
            "scrfd_10g_bnkps.gguf", "scrfd_10g_bnkps-f32.gguf",
            "scrfd_10g_bnkps-q8_0.gguf"
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets = root / "assets"
            models = assets / "facedetect_models"
            models.mkdir(parents=True)
            for name in names:
                (models / name).write_bytes(b"fixture")
            # Keep the embedding and landmark consumers present as well: they
            # must not accidentally claim a detection-only default model.
            (models / "buffalo_l.gguf").write_bytes(b"fixture")
            (models / "landmarks-2d106-1k3d68.gguf").write_bytes(b"fixture")
            args = self.relation_args(assets, root, full=True)
            args.tasks = "facedetect"
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, args, root / "reports")
        self.assertEqual(diagnostics["missing_assets"], [])
        self.assertEqual(diagnostics["uncovered_assets"], [])
        for name in names:
            consumers = [s for s in specs if s.model_id == name]
            invariant = [
                s for s in consumers if s.scenario_id == "facedetect-bnkps"
            ]
            self.assertEqual(len(invariant), 1, name)
            self.assertEqual(
                Path(invariant[0].command[0]).stem,
                "test_facedetect_detect_only")
            source_ids = {
                s.scenario_id
                for s in consumers
                if s.scenario_id != "facedetect-bnkps"
            }
            self.assertEqual(
                source_ids, {
                    "facedetect-scrfd-source-" + suffix
                    for suffix in ("default", "low-confidence", "low-iou",
                                   "empty")
                } if "-f" in name else set(), name)

    def test_execution_artifacts_identify_commands_runtime_and_build_options(
            self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build = root / "build"
            binary = build / "bin"
            binary.mkdir(parents=True)
            expected = [
                binary / "test_probe", binary / "AICore.dll",
                binary / "libggml-cuda.so", binary / "libggml.1.dylib",
                root / "probe.py", build / "CMakeCache.txt"
            ]
            for path in expected:
                path.write_bytes(b"original executable or configuration")
            model = binary / "fixture.gguf"
            model.write_bytes(b"model is recorded separately")
            spec = SimpleNamespace(command=(str(expected[0]), str(expected[4]),
                                            str(model)))
            artifacts = VALIDATE_ALL.execution_artifacts([spec], build)
            self.assertTrue(
                {str(p.resolve()) for p in expected} <= artifacts.keys())
            self.assertNotIn(str(model.resolve()), artifacts)
            for path in expected:
                self.assertEqual(artifacts[str(path.resolve())]["sha256"],
                                 hashlib.sha256(path.read_bytes()).hexdigest())

    def test_execution_artifact_changes_fail_even_with_successful_probe_outputs(
            self):
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            binary = build / "bin"
            binary.mkdir()
            library = binary / "libAICore.so"
            library.write_bytes(b"original")
            before = VALIDATE_ALL.execution_artifacts([], build)
            self.assertEqual(
                VALIDATE_ALL.execution_artifact_failures(
                    before, before, "candidate"), [])
            library.write_bytes(b"rebuilt")
            after = VALIDATE_ALL.execution_artifacts([], build)
            self.assertEqual(
                len(
                    VALIDATE_ALL.execution_artifact_failures(
                        before, after, "candidate")), 1)
            library.unlink()
            after = VALIDATE_ALL.execution_artifacts([], build)
            self.assertEqual(
                len(
                    VALIDATE_ALL.execution_artifact_failures(
                        before, after, "baseline")), 1)
            extra = binary / "ggml-vulkan.dll"
            extra.write_bytes(b"new backend")
            after = VALIDATE_ALL.execution_artifacts([], build)
            self.assertEqual(
                len(
                    VALIDATE_ALL.execution_artifact_failures(
                        before, after, "candidate")), 2)

    def test_controlled_ab_rejects_different_cpu_variant_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline"
            candidate = root / "candidate"
            for build in (baseline, candidate):
                (build / "bin").mkdir(parents=True)
            (baseline / "bin/libggml-cpu.so").touch()
            (baseline / "bin/libggml-cpu-haswell.so").touch()
            (candidate / "bin/libggml-cpu.so").touch()
            (baseline / "CMakeCache.txt").write_text(
                "AICore_CPU_ALL_VARIANTS:BOOL=ON\n"
                "GGML_CPU_ALL_VARIANTS:BOOL=ON\n")
            (candidate /
             "CMakeCache.txt").write_text("GGML_CPU_ALL_VARIANTS:BOOL=OFF\n")
            baseline_profile = VALIDATE_ALL.cpu_backend_profile(baseline)
            candidate_profile = VALIDATE_ALL.cpu_backend_profile(candidate)
            failures = VALIDATE_ALL.cpu_backend_profile_failures(
                candidate_profile, baseline_profile)
            self.assertIn("CPU backend configuration mismatch",
                          " ".join(failures))
            self.assertIn("candidate missing ['haswell']", " ".join(failures))

    def test_controlled_ab_accepts_matching_cpu_variant_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            builds = [root / "baseline", root / "candidate"]
            for build in builds:
                (build / "bin").mkdir(parents=True)
                (build / "bin/libggml-cpu.so").touch()
                (build / "bin/libggml-cpu-haswell.so").touch()
            profiles = [
                VALIDATE_ALL.cpu_backend_profile(build) for build in builds
            ]
            self.assertEqual(
                VALIDATE_ALL.cpu_backend_profile_failures(
                    profiles[1], profiles[0]), [])

    def test_staged_candidate_reads_cpu_variants_from_llama_externalproject(
            self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "build_app"
            candidate = root / "stride-fix/validation-v5"
            for build in (baseline, candidate):
                (build / "bin").mkdir(parents=True)
                (build / "bin/libggml-cpu.so").touch()
                (build / "bin/libggml-cpu-haswell.so").touch()
            (baseline /
             "CMakeCache.txt").write_text("AICore_CPU_ALL_VARIANTS:BOOL=ON\n")
            external = root / "llama/src/ext_llama-build"
            external.mkdir(parents=True)
            (external /
             "CMakeCache.txt").write_text("GGML_CPU_ALL_VARIANTS:BOOL=ON\n")

            baseline_profile = VALIDATE_ALL.cpu_backend_profile(baseline)
            candidate_profile = VALIDATE_ALL.cpu_backend_profile(candidate)
            self.assertEqual(candidate_profile["all_variants_settings"],
                             {"GGML_CPU_ALL_VARIANTS": "ON"})
            self.assertEqual(
                VALIDATE_ALL.cpu_backend_profile_failures(
                    candidate_profile, baseline_profile), [])

    def test_report_comparison_accepts_equivalent_cpu_settings_with_different_keys(
            self):
        baseline = {
            "modules": ["generic", "haswell"],
            "all_variants_settings": {
                "AICore_CPU_ALL_VARIANTS": "ON",
                "GGML_CPU_ALL_VARIANTS": "ON"
            },
            "all_variants_consistent": True
        }
        candidate = {
            "modules": ["generic", "haswell"],
            "all_variants_settings": {
                "GGML_CPU_ALL_VARIANTS": "TRUE"
            },
            "all_variants_consistent": True
        }
        self.assertEqual(
            VALIDATE_ALL.cpu_backend_profile_failures(candidate, baseline), [])

    def test_controlled_ab_accepts_renamed_base_module_with_same_dispatch_score(
            self):
        baseline = {
            "modules": ["generic", "haswell", "x64"],
            "module_scores": {
                "generic": 64,
                "haswell": 64,
                "x64": 1
            },
            "best_dispatch_score": 64,
            "all_variants_settings": {
                "GGML_CPU_ALL_VARIANTS": "ON"
            },
            "all_variants_consistent": True,
        }
        candidate = {
            "modules": ["haswell", "x64"],
            "module_scores": {
                "haswell": 64,
                "x64": 1
            },
            "best_dispatch_score": 64,
            "all_variants_settings": {
                "GGML_CPU_ALL_VARIANTS": "ON"
            },
            "all_variants_consistent": True,
        }
        self.assertEqual(
            VALIDATE_ALL.cpu_backend_profile_failures(candidate, baseline), [])

    def test_controlled_ab_rejects_different_cpu_dispatch_scores(self):
        baseline = {
            "modules": ["generic", "haswell"],
            "best_dispatch_score": 64,
            "all_variants_settings": {
                "GGML_CPU_ALL_VARIANTS": "ON"
            },
            "all_variants_consistent": True,
        }
        candidate = {
            "modules": ["generic", "x64"],
            "best_dispatch_score": 1,
            "all_variants_settings": {
                "GGML_CPU_ALL_VARIANTS": "ON"
            },
            "all_variants_consistent": True,
        }
        failures = VALIDATE_ALL.cpu_backend_profile_failures(
            candidate, baseline)
        self.assertIn("CPU backend dispatch capability mismatch",
                      " ".join(failures))

    def test_manifest_identity_describes_consumed_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            original = VALIDATE_ALL.DEFAULT_MANIFEST.read_bytes()
            path.write_bytes(original)
            identity = {}
            parsed = VALIDATE_ALL.load_manifest(path, identity=identity)
            path.write_bytes(original + b"\n")
            self.assertTrue(parsed["scenarios"])
            self.assertEqual(identity["bytes"], len(original))
            self.assertEqual(identity["sha256"],
                             hashlib.sha256(original).hexdigest())
            self.assertNotEqual(identity, VALIDATE_ALL.file_identity(path))

    def test_manifest_identity_rechecks_native_sample_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root / "core/AICore/data/sample_assets.json"
            catalog.parent.mkdir(parents=True)
            manifest = root / "manifest.json"
            probe = root / "probe.py"
            probe.write_text(
                "from pathlib import Path\nimport sys\n"
                "if sys.argv[1] != '-':\n"
                "    path = Path(sys.argv[1])\n"
                "    path.write_bytes(path.read_bytes() + b'\\n')\n"
                "print('{\"fixture_error\": 0, \"output_hash\": \"fixture\"}')\n"
            )
            for target in (None, manifest, catalog):
                with self.subTest(changed=target):
                    manifest.write_text(
                        json.dumps({
                            "schema":
                                2,
                            "tasks": ["demo"],
                            "input_assets_catalog":
                                "aicore_samples_v1",
                            "scenarios": [{
                                "id": "demo",
                                "task": "demo",
                                "local_only": True,
                                "executable": "python",
                                "args": [
                                    str(probe),
                                    str(target) if target else "-"
                                ],
                                "input_ids": [],
                                "accuracy_gate": "fixture error",
                                "accuracy": {
                                    "reference":
                                        "golden",
                                    "reference_id":
                                        "fixture",
                                    "checks": [{
                                        "metric": "fixture_error",
                                        "op": "==",
                                        "value": 0
                                    }]
                                },
                                "metric_parser": "generic"
                            }]
                        }))
                    catalog.write_text(
                        json.dumps({
                            "schema": 1,
                            "assets": [{
                                "id": "unused"
                            }]
                        }))
                    output = root / "report.json"
                    argv = [
                        "validate_all.py", "--repo",
                        str(root), "--build",
                        str(root / "build"), "--assets",
                        str(root / "assets"), "--manifest",
                        str(manifest), "--output",
                        str(output), "--backend", "cpu", "--full", "--offline",
                        "--repeats", "1"
                    ]
                    # Keep the mocked asset service in this process; the
                    # isolated worker reloads without these fixture mocks.
                    with mock.patch.dict(os.environ), \
                         mock.patch.object(sys, "argv", argv), \
                         mock.patch.object(VALIDATE_ALL, "REPO_ROOT", root), \
                         mock.patch.object(VALIDATE_ALL, "read_catalog_stdout", return_value=""), \
                         mock.patch.object(VALIDATE_ALL, "NativeAssets"), \
                         mock.patch.object(VALIDATE_ALL, "_ASSET_SERVICE"), \
                         mock.patch.object(VALIDATE_ALL, "prepare_validation_assets_isolated", side_effect=VALIDATE_ALL.prepare_validation_assets), \
                         mock.patch("sys.stdout", new_callable=io.StringIO):
                        result = VALIDATE_ALL.main()
                    report = json.loads(output.read_text())
                    self.assertEqual(report["results"][0]["status"], "pass")
                    self.assertTrue(report["execution_artifacts"]["unchanged"])
                    self.assertEqual(result, 1 if target else 0)
                    self.assertEqual(report["verdict"],
                                     "FAIL" if target else "PASS")
                    self.assertEqual(
                        report["failures"],
                        ["validation manifest changed during execution"]
                        if target else [])

    def test_published_ocr_table_scope_does_not_download_local_onnx_sources(
            self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        published_ids = {
            s["id"]
            for s in manifest["scenarios"]
            if s["task"] in {"ocr", "table"} and not s.get("local_only")
        }
        inputs = VALIDATE_ALL.parse_input_assets(manifest, {"ocr", "table"},
                                                 published_ids)
        input_ids = {asset.asset_id for asset in inputs}
        self.assertIn("ppocr-testdata", input_ids)
        self.assertIn("table-fixtures-index", input_ids)
        self.assertIn("ocr-rec-reference", input_ids)
        self.assertFalse(any(a.startswith("ocr-onnx-") for a in input_ids))
        local_ids = {
            s["id"]
            for s in manifest["scenarios"]
            if "run_ocr_onnx_probe.py" in str(s.get("args", []))
        }
        local_inputs = VALIDATE_ALL.parse_input_assets(manifest, {"ocr"},
                                                       local_ids)
        self.assertEqual(
            len([a for a in local_inputs if a.asset_id.startswith("ocr-onnx-")
                ]), 12)

    def test_ocr_local_onnx_rows_own_pinned_sources_and_numeric_gates(self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        rows = [
            s for s in manifest["scenarios"]
            if "run_ocr_onnx_probe.py" in str(s.get("args", []))
        ]
        # The tiny Q8_0 containers and the tiny-detector F16 container are
        # retired (measured single-tensor residual / DB-boundary rounding),
        # so 6 stems x 3 quants x roles minus those four rows.
        self.assertEqual(len(rows), 50)
        sources = {a["id"]: a for a in manifest["input_assets"]}
        self.assertEqual(len([a for a in sources if a.startswith("ocr-onnx-")]),
                         13)
        original = sources["ocr-onnx-ppocr-v022-cls"]
        self.assertEqual(original["sha256"],
                         sources["ocr-onnx-ppocr-cls"]["sha256"])
        self.assertIn("/v0.2.2/", original["url"])
        for row in rows:
            self.assertTrue(
                row["local_only"])  # no invented published GGUF URLs
            self.assertEqual(row["executable"], "python")
            self.assertIn("{scenario_report}", row["args"])
            self.assertIn("{warmup_runs}", row["args"])
            source = sources[row["input_ids"][0]]
            self.assertEqual(
                row["args"][row["args"].index("--source-sha256") + 1],
                source["sha256"])
            self.assertEqual(source["size_bytes"] > 0, True)
            self.assertTrue(source["url"].endswith(".onnx"))
            gate = VALIDATE_ALL.normalize_accuracy_gate(row)
            orientation = "orientation" in row["id"]
            if not orientation:
                self.assertIn("--measurement-profile", row["args"])
                self.assertEqual(
                    row["args"][row["args"].index("--measurement-profile") + 1],
                    "{profile}")
                self.assertIn("{gpu_idle_timeout}", row["args"])
                if row["id"].startswith("ppocr-cls-onnx-"):
                    self.assertIn("--include-rotated", row["args"])
                if "-det-onnx-" in row["id"]:
                    self.assertEqual(
                        row["args"][row["args"].index("--max-side") + 1], "960")
            if orientation:
                source_path = row["args"][row["args"].index("--rec-source") + 1]
                rec_source = next(a for a in sources.values()
                                  if source_path.endswith(a["relative_path"]))
                self.assertIn(rec_source["id"], row["input_ids"])
                self.assertEqual(
                    row["args"][row["args"].index("--rec-source-sha256") + 1],
                    rec_source["sha256"])
                self.assertEqual(
                    len(row["args"][row["args"].index("--dictionary-sha256") +
                                    1]), 64)
            good = ({
                "orientation_rows": 10,
                "failures": 0,
                "thresholds": 2,
                "repeats": 2
            } if orientation else {
                "max_diff":
                    0,
                "mean_diff":
                    0,
                "argmax_match":
                    1,
                "stored_max_diff":
                    0,
                "stored_argmax_match":
                    1,
                "cpu_max_diff":
                    0,
                "cpu_argmax_match":
                    1,
                "accuracy_fixture_count":
                    (1 + row["args"].count("--extra-image")) *
                    (2 if "--include-rotated" in row["args"] else 1) +
                    row["args"].count("--extra-crop")
            })
            if row["id"].startswith("ppocrv5-mobile-rec-onnx-"):
                self.assertIn("ocr-detection-labelled-50", row["input_ids"])
                self.assertEqual(good["accuracy_fixture_count"], 5)
            with tempfile.TemporaryDirectory() as temp:
                report = Path(temp) / "report.json"
                report.write_text(
                    json.dumps(
                        good if orientation else dict(good, fixtures=[good])))
                metrics, _ = VALIDATE_ALL.parse_output(
                    "OCR probe report", "generic", report,
                    VALIDATE_ALL.gate_metric_names(gate))
                self.assertEqual(
                    VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics), [])
            bad = dict(good)
            bad["failures" if orientation else "max_diff"] = 1
            self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, bad))
            self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, {}))

    def test_ocr_dataset_top_level_metrics_remain_unambiguous_with_nested_metrics(
            self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        for row in manifest["scenarios"]:
            if row["task"] != "ocr" or "--ground-truth" not in row.get(
                    "args", []):
                continue
            gate = VALIDATE_ALL.normalize_accuracy_gate(row)
            payload = {
                "cer": .1,
                "wer": .2,
                "hmean": .9,
                "cer_delta": 0,
                "wer_delta": 0,
                "hmean_delta": 0,
                "e2e_cer_delta": 0,
                "e2e_wer_delta": 0,
                "passes_source_gt_gate": 1,
                "aggregates": {
                    "recognition": {
                        "cer": .1,
                        "wer": .2
                    },
                    "source_recognition": {
                        "cer": .1,
                        "wer": .2
                    },
                    "detection": {
                        "hmean": .9
                    }
                }
            }
            with tempfile.TemporaryDirectory() as temp:
                report = Path(temp) / "report.json"
                report.write_text(json.dumps(payload))
                metrics, _ = VALIDATE_ALL.parse_output(
                    "", "generic", report, VALIDATE_ALL.gate_metric_names(gate))
            self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics),
                             [])
            del metrics["json0/cer"]
            # Source/nested CER must not substitute for a missing native CER.
            self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics))

    def test_ocr_source_pipeline_requires_complete_real_page_comparison(self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        rows = [
            s for s in manifest["scenarios"]
            if "run_ocr_source_pipeline.py" in str(s.get("args", [])) and
            "--ground-truth" not in s["args"]
        ]
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertTrue(row["local_only"])
            self.assertIn("{reference:xanylabeling}", row["args"])
            if row["args"][row["args"].index("--stem") +
                           1] in ("ppocrv4-source", "ppocrv3-japan"):
                self.assertIn("ocr-onnx-ppocr-v022-cls", row["input_ids"])
                self.assertNotIn("ocr-onnx-ppocr-cls", row["input_ids"])
            if row["id"].startswith("ppocrv6-"):
                tiny = row["id"].startswith("ppocrv6-tiny-")
                dictionary_id = "ppocrv6-tiny-dictionary" if tiny else "ppocrv6-dictionary"
                dictionary = next(asset for asset in manifest["input_assets"]
                                  if asset["id"] == dictionary_id)
                self.assertIn(dictionary_id, row["input_ids"])
                self.assertEqual(
                    row["args"][row["args"].index("--dictionary") + 1],
                    "{assets}/" + dictionary["relative_path"])
                self.assertEqual(len(row["input_ids"]), 5)
            else:
                self.assertEqual(len(row["input_ids"]), 4)
            gate = VALIDATE_ALL.normalize_accuracy_gate(row)
            selected = "--selected-regions" in row["args"]
            good = {
                "json0/source_count": 10 if selected else 73,
                "json0/missing_or_extra": 0,
                "json0/text_mismatches": 0,
                "json0/quad_error": 0,
                "json0/repeats": 2
            }
            self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, good),
                             [])
            for count in ((9, 11, 73) if selected else (0, 10, 69)):
                bad_count = dict(good, **{"json0/source_count": count})
                self.assertTrue(
                    VALIDATE_ALL.evaluate_accuracy_gate(gate, bad_count))
            for metric in ("missing_or_extra", "text_mismatches", "quad_error"):
                bad = dict(good)
                bad["json0/" + metric] = 3
                self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, bad))
            self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, {}))

    def test_ocr_labelled_gates_cover_all_presets_and_quants_without_using_source_as_gt(
            self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        rows = [
            s for s in manifest["scenarios"]
            if "--ground-truth" in s.get("args", []) and
            "run_ocr_source_pipeline.py" in str(s["args"])
        ]
        self.assertEqual(len(rows), 51)
        coverage = {(row["args"][row["args"].index("--stem") + 1],
                     row["args"][row["args"].index("--quant") + 1],
                     "receipts" if "-sroie-receipts-" in row["id"] else
                     "xfund" if "--evaluation" in row["args"] else "scenes")
                    for row in rows}
        # Tiny Q8_0 rows are retired and the tiny F16 rows run the F32
        # detector graph (--det-quant), so tiny carries f32+f16 only.
        self.assertEqual(
            coverage,
            {(stem, quant, dataset)
             for stem in ("ppocrv4-source", "ppocrv3-japan", "ppocrv5-mobile",
                          "ppocrv6-small", "ppocrv6-medium")
             for quant in ("f32", "f16", "q8_0")
             for dataset in ("scenes", "xfund", "receipts")} |
            {("ppocrv6-tiny", quant, dataset)
             for quant in ("f32", "f16")
             for dataset in ("scenes", "xfund", "receipts")})
        assets = {a["id"]: a for a in manifest["input_assets"]}
        scenes = assets["ocr-detection-labelled-50"]
        self.assertTrue(scenes["archive"])
        self.assertEqual(len(scenes["extracted_files"]), 51)
        for row in rows:
            args = row["args"]
            self.assertTrue(row["local_only"])
            self.assertIn(args[args.index("--quant") + 1],
                          ("f32", "f16", "q8_0"))
            label_path = args[args.index("--ground-truth") + 1]
            digest = args[args.index("--ground-truth-sha256") + 1]
            candidates = [
                item for asset_id in row["input_ids"] for item in
                assets[asset_id].get("extracted_files", [assets[asset_id]])
            ]
            if "-sroie-receipts-" in row["id"]:
                labels = sorted((item for item in candidates
                                 if item["relative_path"].endswith(".csv")),
                                key=lambda item: item["relative_path"])
                images = [
                    item for item in candidates
                    if item["relative_path"].endswith(".jpg")
                ]
                self.assertEqual(
                    {Path(item["relative_path"]).name for item in labels},
                    {f"{i:03d}.csv" for i in range(50)})
                self.assertEqual(
                    {Path(item["relative_path"]).name for item in images},
                    {f"{i:03d}.jpg" for i in range(50)})
                combined = hashlib.sha256()
                for item in labels:
                    self.assertTrue(
                        label_path.endswith(
                            str(
                                VALIDATE_ALL.PurePosixPath(
                                    item["relative_path"]).parent)))
                    combined.update(
                        Path(item["relative_path"]).name.encode() + b"\0")
                    combined.update(bytes.fromhex(item["sha256"]))
                self.assertEqual(digest, combined.hexdigest())
            else:
                pin = next(item for item in candidates
                           if label_path.endswith(item["relative_path"]))
                self.assertEqual(digest, pin["sha256"])
            gate = VALIDATE_ALL.normalize_accuracy_gate(row)
            names = VALIDATE_ALL.gate_metric_names(gate)
            self.assertIn("cer_delta", names)
            self.assertIn("wer_delta", names)
            recognition = "--evaluation" in args
            self.assertEqual("hmean_delta" in names, not recognition)
            good = {name: 0 for name in names}
            good.update({"json0/hmean": 1, "json0/cer": 0, "json0/wer": 0})
            good["passes_source_gt_gate"] = 1
            self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, good),
                             [])
            for metric in ("cer_delta", "wer_delta"):
                self.assertTrue(
                    VALIDATE_ALL.evaluate_accuracy_gate(
                        gate, dict(good, **{metric: .006})))
            self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, {}))

    def test_relation_summary_reaches_numeric_and_performance_gates(self):
        report = {
            "metrics": {
                "native_max_diff": 0.0,
                "performance_ratio": 1.06
            },
            "fingerprint": "12345678901234567890",
            "rows": [{
                "native_max_diff": 0.0
            }, {
                "native_max_diff": 0.0
            }]
        }
        parsed, hashes = VALIDATE_ALL.parse_output(json.dumps(report),
                                                   "relation", Path("/absent"))
        self.assertEqual(parsed["native_max_diff"], 0.0)
        self.assertEqual(hashes["relation_output"], report["fingerprint"])
        gate = {
            "require_metrics": ["native_max_diff", "performance_ratio"],
            "checks": [{
                "metric": "performance_ratio",
                "op": "<=",
                "value": 1.05
            }]
        }
        failures = VALIDATE_ALL.evaluate_accuracy_gate(gate, parsed)
        self.assertEqual(len(failures), 1)
        self.assertIn("performance_ratio", failures[0])

    @staticmethod
    def report(rows):
        return {
            "backend": "cuda",
            "repeats": 2,
            "warmup_runs": 2,
            "inference_runs": 10,
            "threads": 0,
            "trellis_steps": 12,
            "manifest": {
                "sha256": "manifest"
            },
            "inputs": {},
            "host": {
                "machine": "x86_64",
                "cpu_count": 8,
                "nvidia": "gpu"
            },
            "revision": "",
            "results": rows,
        }

    def test_parse_validation_json_and_rmbg_summary(self):
        output = "\n".join([
            '{"suite":"aicore-validation","task":"depth",'
            '"inference_ms":12.5,"e2e_ms":15.0,'
            '"output_hash":"abc123"}',
            "[rmbg-perf] device=cuda profile=strict median_ms=561.5 "
            "p95_ms=580.4 output_hash=12345",
        ])
        metrics, fingerprints = VALIDATE_ALL.parse_output(
            output, "rmbg", Path("/does/not/exist"))
        self.assertEqual(metrics["inference_p50_ms"], 561.5)
        self.assertEqual(metrics["inference_p95_ms"], 580.4)
        self.assertEqual(metrics["json0/inference_ms"], 12.5)
        self.assertEqual(fingerprints["output_hash"], "12345")
        self.assertEqual(fingerprints["json0/output_hash"], "abc123")

    def test_runtime_library_path_preserves_configured_qt_directory(self):
        env = {"AICORE_QT_LIBRARY_DIR": "/opt/qt/lib"}
        build = Path("/tmp/aicore-build")
        VALIDATE_ALL.add_runtime_library_path(env, build)
        variable = ("PATH" if VALIDATE_ALL.os.name == "nt" else
                    "DYLD_LIBRARY_PATH" if VALIDATE_ALL.sys.platform == "darwin"
                    else "LD_LIBRARY_PATH")
        # The Windows fallback resolves the nonexistent build root; POSIX
        # keeps the lexical bin entry.
        bin_dir = (str(build.resolve() /
                       "bin") if VALIDATE_ALL.os.name == "nt" else str(build /
                                                                       "bin"))
        self.assertEqual(env[variable].split(VALIDATE_ALL.os.pathsep),
                         [bin_dir, "/opt/qt/lib"])

    def test_ram_dataset_and_caption_metrics_enforce_structured_gates(self):
        report = {
            "cross_f1": 0.995,
            "upstream_cross_f1": 1.0,
            "latency_over_upstream": 1.06,
            "mAP": 0.21,
            "CP": 0.12,
            "CR": 0.15,
            "caption_exact": 1.0,
            "caption_word_f1": 1.0,
            "pytorch_caption_exact": 0.98,
            "pytorch_caption_word_f1": 0.99,
            "datasets": [{
                "cross_f1": 0.995,
                "mAP": 0.21
            }],
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe.json"
            path.write_text(json.dumps(report))
            metrics, _ = VALIDATE_ALL.parse_output("RAM report ready",
                                                   "generic", path)
        gate = {
            "require_metrics": ["json0/mAP", "json0/CP", "json0/CR"],
            "checks": [
                {
                    "metric": "json0/latency_over_upstream",
                    "op": "<=",
                    "value": 1.05
                },
                {
                    "metric": "json0/pytorch_caption_exact",
                    "op": ">=",
                    "value": 0.99
                },
            ]
        }
        failures = VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics)
        self.assertEqual(len(failures), 2)
        self.assertIn("latency_over_upstream", failures[0])
        self.assertIn("pytorch_caption_exact", failures[1])

    def test_ram_new_arithmetic_contracts_are_candidate_only_after_normalization(
            self):
        manifest = json.loads(
            MODULE_PATH.with_name("validation_manifest.json").read_text())
        expected = {
            "ram-upstream-datasets": {
                "json0/arithmetic_probability_max_error",
                "json0/arithmetic_probability_mae",
                "json0/latency_over_upstream",
            },
            "ram-upstream-caption": {"json0/latency_over_upstream"},
        }
        for scenario_id, metrics_to_check in expected.items():
            scenario = next(row for row in manifest["scenarios"]
                            if row["id"] == scenario_id)
            gate = VALIDATE_ALL.normalize_accuracy_gate(scenario)
            checks = {check["metric"]: check for check in gate["checks"]}
            for metric in metrics_to_check:
                check = checks[metric]
                self.assertTrue(check.get("candidate_only"),
                                f"{scenario_id}: {metric}")
                isolated_gate = {"require_metrics": [metric], "checks": [check]}
                expected_value = float(check["value"])
                failing_value = (expected_value + 1.0 if check["op"]
                                 in ("<", "<=") else expected_value - 1.0)
                values = {metric: failing_value}
                self.assertEqual(
                    VALIDATE_ALL.evaluate_accuracy_gate(isolated_gate,
                                                        values,
                                                        backend="cuda",
                                                        baseline=True), [])
                failures = VALIDATE_ALL.evaluate_accuracy_gate(isolated_gate,
                                                               values,
                                                               backend="cuda")
                self.assertTrue(any(metric in failure for failure in failures),
                                f"{scenario_id}: {metric}")

    def test_quantization_alignment_metrics_reach_the_accuracy_gate(self):
        report = {
            "pytorch_probability_max_error": 0.06,
            "pytorch_probability_error_excess": 0.0,
            "pytorch_cross_f1_drop": 0.0,
            "pytorch_annotation_error_excess": 0.0,
            "upstream_pytorch_cross_f1": 0.989,
            "upstream_pytorch_probability_mae": 0.0005,
            "upstream_pytorch_probability_max_error": 0.06,
            "upstream_logit_max_error": 0.0,
            "upstream_probability_max_error": 0.0,
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe.json"
            path.write_text(json.dumps(report))
            metrics, _ = VALIDATE_ALL.parse_output("probe complete", "generic",
                                                   path)
        for key, value in report.items():
            self.assertEqual(metrics[f"json0/{key}"], value)
        gate = {
            "require_metrics": [f"json0/{key}" for key in report],
            "checks": [{
                "metric": "json0/pytorch_probability_error_excess",
                "op": "<=",
                "value": 1e-6
            }]
        }
        self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics), [])
        metrics["json0/pytorch_probability_error_excess"] = 0.001
        failures = VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics)
        self.assertEqual(len(failures), 1)
        self.assertIn("probability_error_excess", failures[0])

    def test_ram_cpu_q8_gate_keeps_independent_pytorch_probability_checks(self):
        manifest = json.loads(
            MODULE_PATH.with_name("validation_manifest.json").read_text())
        gate = next(row["accuracy"]
                    for row in manifest["scenarios"]
                    if row["id"] == "ram-upstream-demo1")
        report = {
            "max_diff": 0.15,
            "mean_diff": 0.008,
            "accuracy_max_diff": 0.0,
            "upstream_cpu_max_diff": 0.0,
            "compatibility_accuracy_max_diff": 0.0,
            "cpu_arithmetic_probability_max_diff": 0.0,
            "cpu_arithmetic_probability_mean_diff": 0.0,
            "probability_max_diff": 0.03,
            "probability_mean_diff": 0.001
        }
        metrics, _ = VALIDATE_ALL.parse_output(json.dumps(report), "generic",
                                               Path("/absent"))
        failures = VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics)
        self.assertEqual(len(failures), 1)
        self.assertIn("probability_max_diff", failures[0])
        report["probability_max_diff"] = 0.011
        report["compatibility_accuracy_max_diff"] = 0.03
        metrics, _ = VALIDATE_ALL.parse_output(json.dumps(report), "generic",
                                               Path("/absent"))
        failures = VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics)
        self.assertEqual(len(failures), 1)
        self.assertIn("accuracy_max_diff", failures[0])

    def test_ram_dataset_gate_rejects_upstream_matching_f1_below_original_truth_bound(
            self):
        manifest = json.loads(
            MODULE_PATH.with_name("validation_manifest.json").read_text())
        gate = next(row["accuracy"]
                    for row in manifest["scenarios"]
                    if row["id"] == "ram-upstream-datasets")
        # Every other bound is met, including exact upstream agreement. That
        # agreement cannot make a failed original-checkpoint F1 pass.
        metrics = {key: 0.0 for key in gate["require_metrics"]}
        metrics.update({
            "json0/cross_f1": 0.989010989010989,
            "json0/upstream_cross_f1": 1.0,
            "json0/compatibility_upstream_cross_f1": 1.0,
            "json0/latency_over_upstream": 1.0
        })
        failures = VALIDATE_ALL.evaluate_accuracy_gate(gate,
                                                       metrics,
                                                       backend="cuda")
        self.assertEqual(len(failures), 1)
        self.assertIn("cross_f1", failures[0])
        metrics["json0/cross_f1"] = 0.99
        self.assertEqual(
            VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics, backend="cuda"),
            [])

    def test_backend_specific_accuracy_check_only_applies_to_declared_backend(
            self):
        gate = {
            "require_metrics": [],
            "checks": [{
                "metric": "compatibility_upstream_logit_max_error",
                "op": "<=",
                "value": 1e-4,
                "backends": ["cpu"],
            }],
        }
        metrics = {"compatibility_upstream_logit_max_error": 0.05}
        self.assertEqual(
            VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics, backend="cuda"),
            [])
        failures = VALIDATE_ALL.evaluate_accuracy_gate(gate,
                                                       metrics,
                                                       backend="cpu")
        self.assertEqual(len(failures), 1)
        self.assertIn("compatibility_upstream_logit_max_error", failures[0])

    def test_candidate_only_accuracy_check_is_observational_for_baseline(self):
        gate = {
            "require_metrics": ["new_contract_error"],
            "checks": [{
                "metric": "new_contract_error",
                "op": "<=",
                "value": 0.02,
                "candidate_only": True,
            }],
        }
        metrics = {"new_contract_error": 0.12}
        self.assertEqual(
            VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics, baseline=True),
            [])
        failures = VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics)
        self.assertEqual(len(failures), 1)
        self.assertIn("new_contract_error", failures[0])

    def test_scenario_selection_narrows_without_mutating_manifest(self):
        manifest = {
            "tasks": {
                "tagging": {}
            },
            "scenarios": [
                {
                    "id": "demo",
                    "task": "tagging"
                },
                {
                    "id": "datasets",
                    "task": "tagging"
                },
                {
                    "id": "caption",
                    "task": "tagging"
                },
            ],
        }
        narrowed = VALIDATE_ALL.select_scenarios(manifest, "datasets,caption")
        self.assertEqual([row["id"] for row in narrowed["scenarios"]],
                         ["datasets", "caption"])
        self.assertEqual(len(manifest["scenarios"]), 3)
        with self.assertRaisesRegex(ValueError, "unknown scenarios: missing"):
            VALIDATE_ALL.select_scenarios(manifest, "missing")

    def test_cpu_accuracy_improvement_cannot_hide_failed_upstream_compatibility(
            self):
        manifest = json.loads(
            MODULE_PATH.with_name("validation_manifest.json").read_text())
        gate = next(row["accuracy"]
                    for row in manifest["scenarios"]
                    if row["id"] == "ram-upstream-datasets")
        metrics = {key: 0.0 for key in gate["require_metrics"]}
        metrics.update({
            "json0/cross_f1": 1.0,
            "json0/compatibility_upstream_cross_f1": 1.0,
            "json0/compatibility_upstream_probability_max_error": 0.0,
            "json0/compatibility_pytorch_probability_error_excess": 0.0,
            "json0/compatibility_pytorch_cross_f1_drop": 0.0,
            "json0/compatibility_pytorch_annotation_error_excess": 0.0,
            "json0/latency_over_upstream": 1.0,
            "json0/compatibility_upstream_logit_max_error": 0.001,
        })
        failures = VALIDATE_ALL.evaluate_accuracy_gate(gate,
                                                       metrics,
                                                       backend="cpu")
        self.assertEqual(len(failures), 1)
        self.assertIn("compatibility_upstream_logit_max_error", failures[0])
        metrics["json0/compatibility_upstream_logit_max_error"] = 0
        metrics["json0/arithmetic_probability_max_error"] = .03
        failures = VALIDATE_ALL.evaluate_accuracy_gate(gate,
                                                       metrics,
                                                       backend="cpu")
        self.assertEqual(len(failures), 1)
        self.assertIn("arithmetic_probability_max_error", failures[0])
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "probe.json"
            report = {
                key.removeprefix("json0/"): value
                for key, value in metrics.items()
            }
            output.write_text(json.dumps(report))
            parsed, _ = VALIDATE_ALL.parse_output("probe complete", "generic",
                                                  output)
        self.assertEqual(parsed, metrics)

    def test_runtime_library_path_recovers_qt_from_cmake_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            build = Path(temp) / "build"
            qt_lib = Path(temp) / "qt/lib"
            qt_core_dir = qt_lib / "cmake/Qt5Core"
            qt_core_dir.mkdir(parents=True)
            expected = qt_lib.parent / "bin" if VALIDATE_ALL.os.name == "nt" \
                else qt_lib
            expected.mkdir(parents=True, exist_ok=True)
            build.mkdir()
            (build / "CMakeCache.txt").write_text(
                f"Qt5Core_DIR:PATH={qt_core_dir}\n", encoding="utf-8")
            env = {}
            VALIDATE_ALL.add_runtime_library_path(env, build)
            variable = ("PATH" if VALIDATE_ALL.os.name == "nt" else
                        "DYLD_LIBRARY_PATH" if VALIDATE_ALL.sys.platform
                        == "darwin" else "LD_LIBRARY_PATH")
            self.assertEqual(env[variable].split(VALIDATE_ALL.os.pathsep), [
                str(build.resolve() / "bin")
                if VALIDATE_ALL.os.name == "nt" else str(build / "bin"),
                str(expected.resolve())
            ])

    def test_windows_runtime_layout_finds_configured_exe_and_prepends_config_dir(
            self):
        with tempfile.TemporaryDirectory() as temp:
            build = Path(temp) / "build"
            runtime = build / "bin" / "Release"
            debug_runtime = build / "bin" / "Debug"
            runtime.mkdir(parents=True)
            debug_runtime.mkdir(parents=True)
            executable = runtime / "test_catalog_dump_urls.exe"
            executable.write_bytes(b"MZ")
            (build / "CMakeCache.txt").write_text(
                "CMAKE_CONFIGURATION_TYPES:STRING=Debug;Release\n",
                encoding="utf-8")
            with mock.patch.object(VALIDATE_ALL.os, "name", "nt"), \
                    mock.patch.object(VALIDATE_ALL.os, "pathsep", ";"):
                self.assertEqual(
                    VALIDATE_ALL.find_binary(build, "test_catalog_dump_urls"),
                    executable.resolve())
                env = {"PATH": "C:\\runner\\bin"}
                VALIDATE_ALL.add_runtime_library_path(env, build)
                paths = env["PATH"].split(";")
                self.assertIn(str(runtime), paths)
                self.assertLess(paths.index(str(runtime)),
                                paths.index(str(debug_runtime)))
                self.assertLess(paths.index(str(runtime)),
                                paths.index("C:\\runner\\bin"))

    def test_fingerprint_stability_requires_every_attempt_to_match(self):
        Attempt = VALIDATE_ALL.Attempt
        stable, failures = VALIDATE_ALL.stable_fingerprints([
            Attempt(0, 1.0, fingerprints={"output": "aa"}),
            Attempt(0, 1.0, fingerprints={"output": "bb"}),
        ])
        self.assertFalse(stable)
        self.assertEqual(len(failures), 1)

    def test_stability_only_policy_skips_cross_attempt_hash_gate(self):
        # GPU generators with parallel extractors (e.g. trellis mesh hashmap
        # insertion) have no run-stable vertex order: byte hashes must not
        # gate stability, the probe's own finite/degeneracy checks do.
        Attempt = VALIDATE_ALL.Attempt
        spec = VALIDATE_ALL.RunSpec(
            scenario_id="s",
            task="trellis",
            model_id="m",
            model_paths=(),
            command=(),
            env={},
            accuracy_gate="fixed-seed finite mesh geometry",
            metric_parser="trellis",
            fingerprint_policy="stability_only",
            require_fingerprint=True,
            report_path=VALIDATE_ALL.Path("/tmp/r"),
        )
        stable, failures = VALIDATE_ALL.stable_fingerprints([
            Attempt(0, 1.0, fingerprints={"json0/geometry_sha12": "aaa"}),
            Attempt(0, 1.0, fingerprints={"json0/geometry_sha12": "bbb"}),
        ], spec)
        self.assertEqual((stable, failures), ({}, []))

    def test_exact_policy_still_fails_on_changing_fingerprint(self):
        Attempt = VALIDATE_ALL.Attempt
        spec = VALIDATE_ALL.RunSpec(
            scenario_id="s",
            task="depth",
            model_id="m",
            model_paths=(),
            command=(),
            env={},
            accuracy_gate="finite depth",
            metric_parser="generic",
            fingerprint_policy="exact",
            require_fingerprint=True,
            report_path=VALIDATE_ALL.Path("/tmp/r"),
        )
        stable, failures = VALIDATE_ALL.stable_fingerprints([
            Attempt(0, 1.0, fingerprints={"output_hash": "aa"}),
            Attempt(0, 1.0, fingerprints={"output_hash": "bb"}),
        ], spec)
        self.assertFalse(stable)
        self.assertEqual(len(failures), 1)

    def test_compare_uses_asset_content_not_absolute_path(self):
        asset_a = {
            "path": "/baseline/model.gguf",
            "bytes": 10,
            "sha256": "feed"
        }
        asset_b = {
            "path": "/candidate/model.gguf",
            "bytes": 10,
            "sha256": "feed"
        }
        baseline = self.report([{
            "key": "depth/depth/model.gguf",
            "model_assets": [asset_a],
            "metrics": {
                "inference_ms": 100.0
            },
            "fingerprints": {
                "output": "a"
            },
        }])
        current = self.report([{
            "key": "depth/depth/model.gguf",
            "model_assets": [asset_b],
            "metrics": {
                "inference_ms": 106.0
            },
            "fingerprints": {
                "output": "b"
            },
            "fingerprint_policy": "stability_only",
        }])
        failures = VALIDATE_ALL.compare_report(current, baseline, 5.0, 3.0)
        self.assertEqual(len(failures), 1)
        self.assertIn("regressed 6.00%", failures[0])

    def test_accuracy_metrics_are_not_treated_as_latency(self):
        row = {
            "key": "sam3/sam3/model.gguf",
            "model_assets": [],
            "metrics": {
                "mask_iou": 0.98,
                "json0/cuda/total/p50_ms": 10.0
            },
            "fingerprints": {
                "output": "a"
            },
            "fingerprint_policy": "stability_only",
        }
        baseline = self.report([{
            **row,
            **{
                "metrics": {
                    "mask_iou": 1.0,
                    "json0/cuda/total/p50_ms": 10.0
                }
            }
        }])
        current = self.report([row])
        self.assertEqual(
            VALIDATE_ALL.compare_report(current, baseline, 5.0, 3.0), [])

    def test_exact_policy_rejects_changed_output(self):
        base_row = {
            "key": "depth/depth/model.gguf",
            "model_assets": [],
            "metrics": {
                "inference_ms": 10.0
            },
            "fingerprints": {
                "output": "a"
            },
            "fingerprint_policy": "exact",
        }
        current_row = {**base_row, **{"fingerprints": {"output": "b"}}}
        failures = VALIDATE_ALL.compare_report(self.report([current_row]),
                                               self.report([base_row]), 5.0,
                                               3.0)
        self.assertEqual(failures,
                         ["depth/depth/model.gguf: output fingerprint changed"])

    def test_explicitly_failed_baseline_is_rejected(self):
        row = {
            "key": "depth/depth/model.gguf",
            "model_assets": [],
            "metrics": {
                "inference_ms": 10.0
            },
            "fingerprints": {
                "output": "a"
            },
            "fingerprint_policy": "exact",
        }
        failures = VALIDATE_ALL.compare_report(
            self.report([row]), self.report([{
                **row,
                **{
                    "status": "fail"
                }
            }]), 5.0, 3.0)
        self.assertEqual(failures,
                         ["depth/depth/model.gguf: baseline status is fail"])

    def test_nested_timing_report_is_flattened(self):
        metrics, _ = VALIDATE_ALL.flatten_json(
            {"graph_ms": {
                "p50": 12.0,
                "p90": 14.0
            }})
        self.assertEqual(metrics, {"graph_ms/p50": 12.0, "graph_ms/p90": 14.0})

    def test_ab_compares_candidate_timings_and_peak_not_reference_or_pid_samples(
            self):
        row = {
            "key": "table/table/model.gguf",
            "model_assets": [],
            "metrics": {
                "json0/native/p50_ms": 10.0,
                "json0/gpu_sampled_process_peak_mib": 100.0,
                "json0/source_p50_ms": 20.0,
                "json0/sources/0/metadata/forward_ms/0": 20.0,
                "json0/sources/0/audit/samples/0/used_mib": 100.0
            },
            "fingerprints": {}
        }
        candidate = {
            **row, "metrics": {
                "json0/native/p50_ms": 14.0,
                "json0/gpu_sampled_process_peak_mib": 120.0,
                "json0/source_p50_ms": 50.0,
                "json0/sources/0/metadata/forward_ms/0": 50.0,
                "json0/sources/0/audit/samples/1/used_mib": 300.0
            }
        }
        failures = VALIDATE_ALL.compare_report(self.report([candidate]),
                                               self.report([row]), 5.0, 3.0)
        self.assertEqual(len(failures), 2)
        self.assertTrue(any("native/p50_ms regressed" in f for f in failures))
        self.assertTrue(
            any("gpu_sampled_process_peak_mib regressed" in f
                for f in failures))

    def test_raw_measured_samples_do_not_add_indexwise_performance_gates(self):
        row = {
            "key": "llm/chat/model.gguf",
            "model_assets": [],
            "metrics": {
                "json0/e2e_p50_ms": 100.0,
                "json0/e2e_p95_ms": 200.0,
                "json0/e2e_samples_ms/0": 100.0,
                "json0/process_cpu_samples_ms/0": 20.0
            },
            "fingerprints": {},
            "fingerprint_policy": "stability_only"
        }
        current = {
            **row, "metrics": {
                "json0/e2e_p50_ms": 100.0,
                "json0/e2e_p95_ms": 220.0,
                "json0/e2e_samples_ms/0": 500.0,
                "json0/process_cpu_samples_ms/0": 100.0
            }
        }
        failures = VALIDATE_ALL.compare_report(self.report([current]),
                                               self.report([row]), 5.0, 3.0)
        self.assertEqual(len(failures), 1, failures)
        self.assertIn("e2e_p95_ms regressed 10.00%", failures[0])

    def test_raw_measured_samples_retain_zero_without_changing_scalar_timing_rules(
            self):
        metrics, _ = VALIDATE_ALL.flatten_json({
            "prefill_samples_ms": [0.0, 4.0],
            "e2e_ms": 0.0
        })
        self.assertEqual(metrics, {
            "prefill_samples_ms/0": 0.0,
            "prefill_samples_ms/1": 4.0
        })

    def test_metrics_named_by_structured_gate_are_flattened(self):
        gate = VALIDATE_ALL.normalize_accuracy_gate({
            "id": "depth-backend-parity",
            "accuracy_gate": "prose",
            "accuracy": {
                "reference":
                    "cpu_reference",
                "reference_id":
                    "probe",
                "require_metrics": ["depth_relative_mae"],
                "checks": [{
                    "metric": "pose_relative_mae",
                    "op": "<=",
                    "value": 0.02
                }],
            }
        })
        line = ('{"cpu_output_hash":"ab","depth_relative_mae":0.001,'
                '"pose_relative_mae":0.0001,"faces":6}')
        bare, _ = VALIDATE_ALL.parse_output(line, "generic",
                                            Path("/nonexistent"))
        self.assertEqual(bare, {})
        metrics, fingerprints = VALIDATE_ALL.parse_output(
            line, "generic", Path("/nonexistent"),
            VALIDATE_ALL.gate_metric_names(gate))
        self.assertEqual(metrics, {
            "json0/depth_relative_mae": 0.001,
            "json0/pose_relative_mae": 0.0001
        })
        self.assertEqual(fingerprints, {"json0/cpu_output_hash": "ab"})
        self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics), [])

    def test_declared_boolean_accuracy_metric_preserves_true_false_and_missing(
            self):
        gate = VALIDATE_ALL.normalize_accuracy_gate({
            "id": "boolean-quality",
            "accuracy": {
                "reference": "upstream",
                "reference_id": "fixture",
                "checks": [{
                    "metric": "stable",
                    "op": "==",
                    "value": 1
                }],
            }
        })
        for value, expected in ((True, 1.0), (False, 0.0)):
            with self.subTest(value=value):
                payload = json.dumps({
                    "stable": value,
                    "informational": True,
                    "e2e_ms": True,
                    "output_hash": "ab"
                })
                metrics, fingerprints = VALIDATE_ALL.parse_output(
                    payload, "generic", Path("/nonexistent"),
                    VALIDATE_ALL.gate_metric_names(gate))
                self.assertEqual(metrics, {"json0/stable": expected})
                self.assertEqual(fingerprints, {"json0/output_hash": "ab"})
                failures = VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics)
                self.assertEqual(
                    failures,
                    [] if value else ["accuracy gate failed: stable 0 == 1.0"])
        missing, _ = VALIDATE_ALL.parse_output(
            '{}', "generic", Path("/nonexistent"),
            VALIDATE_ALL.gate_metric_names(gate))
        self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, missing),
                         ["accuracy metric missing/non-finite: stable"])

    def test_declared_boolean_quality_is_consumed_from_probe_report(self):
        gate = {
            "checks": [{
                "metric": "quality/stable",
                "op": "==",
                "value": 1
            }]
        }
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "probe.json"
            report.write_text(
                '{"quality":{"stable":true},"informational":false}')
            metrics, _ = VALIDATE_ALL.parse_output(
                "", "generic", report, VALIDATE_ALL.gate_metric_names(gate))
        self.assertEqual(metrics, {"json0/quality/stable": 1.0})
        self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics), [])
        undeclared, _ = VALIDATE_ALL.flatten_json({
            "stable": True,
            "e2e_ms": True
        })
        self.assertEqual(undeclared, {})

    def test_ocr_original_gpu_metrics_keep_zero_and_unqualified_timing(self):
        metrics, _ = VALIDATE_ALL.parse_output(
            '{"source_gpu_max_diff":0,"source_gpu_mean_diff":0,'
            '"source_gpu_argmax_match":1,"source_performance_qualified":0,'
            '"source_performance_pass":0,"source_gpu_audit_pass":0,'
            '"gpu_sampled_process_peak_mib":120,"frames":2}', "generic",
            Path("/nonexistent"))
        self.assertEqual(
            metrics, {
                "json0/source_gpu_max_diff": 0.0,
                "json0/source_gpu_mean_diff": 0.0,
                "json0/source_gpu_argmax_match": 1.0,
                "json0/source_performance_qualified": 0.0,
                "json0/source_performance_pass": 0.0,
                "json0/source_gpu_audit_pass": 0.0,
                "json0/gpu_sampled_process_peak_mib": 120.0,
            })

    def test_lingbot_parity_metrics_are_flattened(self):
        metrics, _ = VALIDATE_ALL.flatten_json({
            "pose_t_rmse": 3.3e-05,
            "pose_quat_maxdiff": 1.9e-05,
            "intr_maxdiff": 0.012,
            "depth_pool_rel_rmse": 2.4e-04,
            "conf_mean_maxdiff": 8.1e-04,
            "frames": 12,  # informational leaf: not whitelisted
        })
        self.assertEqual(
            metrics, {
                "pose_t_rmse": 3.3e-05,
                "pose_quat_maxdiff": 1.9e-05,
                "intr_maxdiff": 0.012,
                "depth_pool_rel_rmse": 2.4e-04,
                "conf_mean_maxdiff": 8.1e-04
            })

    def test_structured_accuracy_gate_resolves_leaf_metric_and_rejects_threshold(
            self):
        gate = {
            "reference": "cpu_reference",
            "checks": [{
                "metric": "kpt_median_px",
                "op": "<=",
                "value": 0.005
            }],
            "require_metrics": ["descriptor_cosine_median"],
        }
        self.assertEqual(
            VALIDATE_ALL.evaluate_accuracy_gate(
                gate, {
                    "json0/kpt_median_px": 0.006,
                    "json0/descriptor_cosine_median": 0.9999
                }), ["accuracy gate failed: kpt_median_px 0.006 <= 0.005"])
        self.assertIn(
            "required accuracy metric missing/non-finite: descriptor_cosine_median",
            VALIDATE_ALL.evaluate_accuracy_gate(gate,
                                                {"json0/kpt_median_px": 0.001}))

    def test_finite_accuracy_check_has_no_numeric_threshold(self):
        gate = VALIDATE_ALL.normalize_accuracy_gate({
            "id": "finite-only",
            "accuracy": {
                "reference": "probe_invariant",
                "reference_id": "finite-contract",
                "checks": [{
                    "metric": "score",
                    "op": "finite"
                }]
            }
        })
        for value in (-1.0, 0.0, 1.0):
            with self.subTest(value=value):
                self.assertEqual(
                    VALIDATE_ALL.evaluate_accuracy_gate(gate,
                                                        {"json0/score": value}),
                    [])
        for value in (None, float("nan"), float("inf"), -float("inf")):
            metrics = {} if value is None else {"score": value}
            with self.subTest(value=value):
                self.assertEqual(
                    VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics),
                    ["accuracy metric missing/non-finite: score"])

    def test_legacy_accuracy_gate_is_explicitly_probe_owned(self):
        scenario = {"id": "demo", "accuracy_gate": "finite output"}
        normalized = VALIDATE_ALL.normalize_accuracy_gate(scenario)
        self.assertFalse(normalized["structured"])
        self.assertEqual(normalized["reference"], "probe_legacy")

    def test_structured_accuracy_requires_metrics_unless_probe_invariant(self):
        invalid = {
            "id": "demo",
            "accuracy": {
                "reference": "upstream",
                "reference_id": "fixture-v1",
                "checks": [],
                "require_metrics": []
            }
        }
        with self.assertRaisesRegex(ValueError, "checks or require_metrics"):
            VALIDATE_ALL.normalize_accuracy_gate(invalid)

        probe_owned = {
            "id": "demo",
            "accuracy": {
                "reference": "probe_invariant",
                "reference_id": "probe-v1",
                "checks": [],
                "require_metrics": []
            }
        }
        normalized = VALIDATE_ALL.normalize_accuracy_gate(probe_owned)
        self.assertTrue(normalized["structured"])
        self.assertEqual(normalized["reference"], "probe_invariant")

    def test_summary_fails_when_structured_accuracy_check_fails(self):
        spec = VALIDATE_ALL.RunSpec(scenario_id="s",
                                    task="demo",
                                    model_id="m",
                                    model_paths=(),
                                    command=(),
                                    env={},
                                    accuracy_gate="numeric",
                                    metric_parser="generic",
                                    fingerprint_policy="none",
                                    require_fingerprint=False,
                                    report_path=Path("/tmp/report"),
                                    accuracy={
                                        "reference": "cpu_reference",
                                        "checks": [{
                                            "metric": "mask_iou",
                                            "op": ">=",
                                            "value": 0.9
                                        }],
                                        "require_metrics": [],
                                        "structured": True,
                                    })
        row, failures = VALIDATE_ALL.summarize_attempts(
            spec, [VALIDATE_ALL.Attempt(0, 1.0, metrics={"mask_iou": 0.8})],
            False)
        self.assertEqual(row["status"], "fail")
        self.assertEqual(row["accuracy_failures"],
                         ["accuracy gate failed: mask_iou 0.8 >= 0.9"])
        self.assertIn("accuracy gate failed", row["error_summary"])
        self.assertTrue(any(
            "accuracy gate failed" in item for item in failures))

    def test_summary_checks_every_attempt_before_taking_medians(self):
        spec = VALIDATE_ALL.RunSpec(scenario_id="s",
                                    task="demo",
                                    model_id="m",
                                    model_paths=(),
                                    command=(),
                                    env={},
                                    accuracy_gate="numeric",
                                    metric_parser="generic",
                                    fingerprint_policy="none",
                                    require_fingerprint=False,
                                    report_path=Path("/tmp/report"),
                                    accuracy={
                                        "checks": [{
                                            "metric": "mask_iou",
                                            "op": ">=",
                                            "value": 0.9
                                        }],
                                        "require_metrics": ["mask_iou"],
                                        "structured": True,
                                    })
        for bad_metrics in ({"mask_iou": 0.8}, {}):
            with self.subTest(bad_metrics=bad_metrics):
                attempts = [
                    VALIDATE_ALL.Attempt(0, 1.0, metrics=value) for value in ({
                        "mask_iou": 1.0
                    }, bad_metrics, {
                        "mask_iou": 1.0
                    })
                ]
                row, failures = VALIDATE_ALL.summarize_attempts(
                    spec, attempts, False)
                self.assertEqual(row["metrics"]["mask_iou"], 1.0)
                self.assertEqual(row["status"], "fail")
                self.assertIn("attempt 2:", row["error_summary"])
                self.assertTrue(row["attempts"][1]["accuracy_failures"])
                self.assertTrue(any("attempt 2:" in item for item in failures))

    def test_summary_preserves_error_from_an_earlier_failed_attempt(self):
        spec = VALIDATE_ALL.RunSpec(scenario_id="s",
                                    task="demo",
                                    model_id="m",
                                    model_paths=(),
                                    command=(),
                                    env={},
                                    accuracy_gate="probe",
                                    metric_parser="generic",
                                    fingerprint_policy="none",
                                    require_fingerprint=False,
                                    report_path=Path("/tmp/report"))
        row, failures = VALIDATE_ALL.summarize_attempts(spec, [
            VALIDATE_ALL.Attempt(
                1, 1.0, output_tail="FAIL native latency ratio"),
            VALIDATE_ALL.Attempt(0, 1.0, output_tail="PASS"),
        ], False)
        self.assertEqual(row["status"], "fail")
        self.assertEqual(row["error_summary"],
                         "attempt 1: FAIL native latency ratio")
        self.assertTrue(failures)

    def test_profile_defaults_and_release_baseline_requirement(self):
        with mock.patch.object(sys, "argv", ["validate_all.py"]):
            args = VALIDATE_ALL.parse_args()
        self.assertEqual(
            (args.profile, args.repeats, args.warmup_runs, args.inference_runs),
            ("developer", 2, 1, 2))
        self.assertEqual(args.download_timeout, 7200)
        with mock.patch.object(
                sys, "argv", ["validate_all.py", "--download-timeout", "120"]):
            self.assertEqual(VALIDATE_ALL.parse_args().download_timeout, 120)
        with mock.patch.object(sys, "argv",
                               ["validate_all.py", "--profile", "release"]):
            with self.assertRaises(SystemExit) as error:
                VALIDATE_ALL.parse_args()
        self.assertEqual(error.exception.code, 2)

    def test_release_sampling_cannot_be_weaker_than_declared_protocol(self):
        command = [
            "validate_all.py", "--profile", "release", "--baseline-build",
            "baseline"
        ]
        with mock.patch.object(sys, "argv", command):
            args = VALIDATE_ALL.parse_args()
        self.assertEqual((args.repeats, args.warmup_runs, args.inference_runs),
                         (3, 2, 10))
        for option, value in (("--repeats", "2"), ("--warmup-runs", "1"),
                              ("--inference-runs", "5"), ("--inference-runs",
                                                          "9")):
            with self.subTest(option=option, value=value):
                with mock.patch.object(sys, "argv", command + [option, value]):
                    with self.assertRaises(SystemExit) as error:
                        VALIDATE_ALL.parse_args()
                self.assertEqual(error.exception.code, 2)

    def test_scenario_timeout_must_be_positive(self):
        for value in ("0", "-1"):
            with self.subTest(value=value), mock.patch.object(
                    sys, "argv", ["validate_all.py", "--timeout", value]):
                with self.assertRaises(SystemExit) as error:
                    VALIDATE_ALL.parse_args()
                self.assertEqual(error.exception.code, 2)

    def test_gpu_idle_timeout_defaults_and_positive_validation(self):
        with mock.patch.object(sys, "argv", ["validate_all.py"]):
            args = VALIDATE_ALL.parse_args()
        self.assertEqual(args.gpu_idle_timeout, 60.0)
        with mock.patch.object(
                sys, "argv", ["validate_all.py", "--gpu-idle-timeout", "900"]):
            args = VALIDATE_ALL.parse_args()
        self.assertEqual(args.gpu_idle_timeout, 900.0)
        with mock.patch.object(sys, "argv",
                               ["validate_all.py", "--gpu-idle-timeout", "0"]):
            with self.assertRaises(SystemExit) as error:
                VALIDATE_ALL.parse_args()
        self.assertEqual(error.exception.code, 2)

    def test_gpu_idle_timeout_reaches_dataset_and_caption_probe_args(self):
        """The shared-host tolerance reaches only the probes that accept it:
        the two upstream dataset/caption scenarios declare the placeholder,
        while the demo1 wrapper forwards unknown arguments it does not
        understand and therefore must not declare it."""
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        declared = {
            scenario["id"]: scenario["args"]
            for scenario in manifest["scenarios"]
            if scenario["id"].startswith("ram-upstream-")
        }
        self.assertIn("--gpu-idle-timeout", declared["ram-upstream-datasets"])
        self.assertIn("--gpu-idle-timeout", declared["ram-upstream-caption"])
        self.assertNotIn("--gpu-idle-timeout", declared["ram-upstream-demo1"])
        self.assertEqual(
            VALIDATE_ALL.resolve_token("{gpu_idle_timeout}",
                                       {"gpu_idle_timeout": "600"},
                                       Path("/build")), "600")

    def test_release_profile_rejects_allow_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.json"
            baseline.write_text("{}", encoding="utf-8")
            with mock.patch.object(sys, "argv", [
                    "validate_all.py", "--profile", "release", "--baseline",
                    str(baseline), "--allow-incomplete"
            ]):
                with self.assertRaises(SystemExit) as error:
                    VALIDATE_ALL.parse_args()
        self.assertEqual(error.exception.code, 2)

    def test_release_accuracy_contract_rejects_legacy_prose(self):
        common = dict(scenario_id="s",
                      task="demo",
                      model_id="m",
                      model_paths=(),
                      command=(),
                      env={},
                      accuracy_gate="finite output",
                      metric_parser="generic",
                      fingerprint_policy="none",
                      require_fingerprint=False,
                      report_path=Path("/tmp/report"))
        legacy = VALIDATE_ALL.RunSpec(**common,
                                      accuracy={
                                          "reference": "probe_legacy",
                                          "structured": False
                                      })
        structured = VALIDATE_ALL.RunSpec(**common,
                                          accuracy={
                                              "reference": "pytorch",
                                              "reference_id": "commit:fixture",
                                              "checks": [{
                                                  "metric": "mae",
                                                  "op": "<=",
                                                  "value": 0.01
                                              }],
                                              "require_metrics": [],
                                              "structured": True
                                          })
        failures = VALIDATE_ALL.release_accuracy_contract_failures(
            [legacy, structured])
        self.assertEqual(len(failures), 1)
        self.assertIn(legacy.key, failures[0])

    def test_strict_accuracy_contract_rejects_probe_invariants_without_thresholds(
            self):
        common = dict(scenario_id="s",
                      task="demo",
                      model_id="m",
                      model_paths=(),
                      command=(),
                      env={},
                      accuracy_gate="structural only",
                      metric_parser="generic",
                      fingerprint_policy="none",
                      require_fingerprint=False,
                      report_path=Path("/tmp/report"))
        invariant = VALIDATE_ALL.RunSpec(**common,
                                         accuracy={
                                             "reference": "probe_invariant",
                                             "reference_id": "probe:v1",
                                             "checks": [],
                                             "require_metrics": [],
                                             "structured": True
                                         })
        finite_only = VALIDATE_ALL.RunSpec(**common,
                                           accuracy={
                                               "reference": "golden",
                                               "reference_id": "golden:v1",
                                               "checks": [{
                                                   "metric": "output_finite",
                                                   "op": "finite"
                                               }],
                                               "require_metrics": [],
                                               "structured": True
                                           })
        authenticated_only = VALIDATE_ALL.RunSpec(
            **common,
            accuracy={
                "reference": "upstream",
                "reference_id": "source:revision",
                "checks": [{
                    "metric": "reference_authenticated",
                    "op": "==",
                    "value": 1
                }],
                "require_metrics": [],
                "structured": True
            })
        presence_only = VALIDATE_ALL.RunSpec(**common,
                                             accuracy={
                                                 "reference":
                                                     "upstream",
                                                 "reference_id":
                                                     "source:revision",
                                                 "checks": [{
                                                     "metric": "detections",
                                                     "op": ">=",
                                                     "value": 1
                                                 }],
                                                 "require_metrics": [
                                                     "detections"
                                                 ],
                                                 "structured":
                                                     True
                                             })
        numeric = VALIDATE_ALL.RunSpec(**common,
                                       accuracy={
                                           "reference": "golden",
                                           "reference_id": "golden:v1",
                                           "checks": [{
                                               "metric": "mae",
                                               "op": "<=",
                                               "value": 0.01
                                           }],
                                           "require_metrics": ["mae"],
                                           "structured": True
                                       })
        failures = VALIDATE_ALL.release_accuracy_contract_failures([
            invariant, finite_only, authenticated_only, presence_only, numeric
        ])
        self.assertEqual(len(failures), 4)
        self.assertTrue(
            all("numeric threshold" in failure for failure in failures))
        for reference in ("cpu_reference", "backend_parity"):
            with self.subTest(reference=reference):
                parity = dataclasses.replace(
                    numeric,
                    accuracy={
                        **numeric.accuracy, "reference": reference
                    })
                failures = VALIDATE_ALL.release_accuracy_contract_failures(
                    [parity])
                self.assertEqual(len(failures), 1)
                self.assertIn("independent", failures[0])
        for field, value in (("reference", ""), ("reference_id", "  ")):
            with self.subTest(missing_reference_field=field):
                unidentified = dataclasses.replace(
                    numeric, accuracy={
                        **numeric.accuracy, field: value
                    })
                failures = VALIDATE_ALL.release_accuracy_contract_failures(
                    [unidentified])
                self.assertEqual(len(failures), 1)
                self.assertIn("named independent reference", failures[0])
        # A numeric shape/count assertion is still only an invariant. A
        # threshold for another backend cannot certify the selected backend.
        invariant.accuracy["checks"] = [{
            "metric": "count",
            "op": ">=",
            "value": 1
        }]
        numeric = dataclasses.replace(numeric, backend="vulkan")
        numeric.accuracy["checks"][0]["backends"] = ["cpu"]
        failures = VALIDATE_ALL.release_accuracy_contract_failures(
            [invariant, numeric])
        self.assertEqual(len(failures), 2)

    def test_accuracy_delegation_requires_selected_full_model_coverage(self):
        common = dict(task="demo",
                      command=(),
                      env={},
                      accuracy_gate="gate",
                      metric_parser="generic",
                      fingerprint_policy="none",
                      require_fingerprint=False,
                      report_path=Path("/tmp/report"),
                      backend="cpu")
        target = VALIDATE_ALL.RunSpec(**common,
                                      scenario_id="structural",
                                      model_id="bundle",
                                      model_paths=(Path("demo_models/a.gguf"),
                                                   Path("demo_models/b.gguf")),
                                      accuracy={
                                          "reference": "probe_invariant",
                                          "reference_id": "probe:v1",
                                          "checks": [],
                                          "require_metrics": [],
                                          "structured": True
                                      },
                                      accuracy_owner_scenarios=("upstream",))
        owner = VALIDATE_ALL.RunSpec(**common,
                                     scenario_id="upstream",
                                     model_id="bundle",
                                     model_paths=(Path("demo_models/a.gguf"),
                                                  Path("demo_models/b.gguf")),
                                     accuracy={
                                         "reference": "upstream",
                                         "reference_id": "rev:1",
                                         "checks": [{
                                             "metric": "mae",
                                             "op": "<=",
                                             "value": 0.01
                                         }],
                                         "require_metrics": ["mae"],
                                         "structured": True
                                     })
        self.assertEqual(
            VALIDATE_ALL.release_accuracy_contract_failures([target, owner]),
            [])

        missing = VALIDATE_ALL.release_accuracy_contract_failures([target])
        self.assertEqual(len(missing), 1)
        self.assertIn("not in the selected run", missing[0])

        partial_owner = dataclasses.replace(
            owner, model_paths=(Path("demo_models/a.gguf"),))
        partial = VALIDATE_ALL.release_accuracy_contract_failures(
            [target, partial_owner])
        self.assertEqual(len(partial), 1)
        self.assertIn("do not cover every scenario model asset", partial[0])

        cross_task = dataclasses.replace(owner, task="other")
        failures = VALIDATE_ALL.release_accuracy_contract_failures(
            [target, cross_task])
        self.assertEqual(len(failures), 1)
        self.assertIn("same task and backend", failures[0])

        cross_backend = dataclasses.replace(owner, backend="vulkan")
        failures = VALIDATE_ALL.release_accuracy_contract_failures(
            [target, cross_backend])
        self.assertEqual(len(failures), 1)
        self.assertIn("same task and backend", failures[0])

    def test_manifest_accuracy_delegation_rejects_missing_or_partial_owner(
            self):
        target = {
            "id": "structural",
            "task": "demo",
            "covered_globs": ["demo_models/a.gguf", "demo_models/b.gguf"],
            "accuracy_owner_scenarios": ["upstream"],
            "accuracy": {
                "reference": "probe_invariant",
                "reference_id": "probe:v1",
                "checks": [],
                "require_metrics": []
            },
        }
        owner = {
            "id": "upstream",
            "task": "demo",
            "model_glob": "demo_models/*.gguf",
            "accuracy": {
                "reference": "upstream",
                "reference_id": "rev:1",
                "checks": [{
                    "metric": "mae",
                    "op": "<=",
                    "value": 0.01
                }],
                "require_metrics": ["mae"]
            },
        }
        manifest = {"tasks": {"demo": {}}, "scenarios": [target, owner]}
        assets = [
            VALIDATE_ALL.ModelAsset(
                "demo", VALIDATE_ALL.PurePosixPath(f"demo_models/{name}.gguf"),
                f"https://example.invalid/{name}.gguf", "a" * 64)
            for name in ("a", "b")
        ]
        args = SimpleNamespace(models="", full=True, backend="cpu")
        self.assertEqual(
            VALIDATE_ALL.release_manifest_accuracy_contract_failures(
                manifest, args, {"demo"}, assets), [])

        selected_target = VALIDATE_ALL.select_scenarios(manifest, "structural")
        missing_owner = VALIDATE_ALL.release_manifest_accuracy_contract_failures(
            selected_target, args, {"demo"}, assets)
        self.assertEqual(len(missing_owner), 1)
        self.assertIn("unknown owner upstream", missing_owner[0])

        partial_manifest = dict(manifest)
        partial_manifest["scenarios"] = [
            target, {
                **owner, "model_glob": "demo_models/a.gguf"
            }
        ]
        partial = VALIDATE_ALL.release_manifest_accuracy_contract_failures(
            partial_manifest, args, {"demo"}, assets)
        self.assertEqual(len(partial), 1)
        self.assertIn("do not cover model assets", partial[0])

    def test_strict_scope_fails_local_only_uncovered_and_unexecuted_scenarios(
            self):
        diagnostics = {
            "missing_assets": [],
            "uncovered_assets": ["demo: orphan.gguf"],
            "local_only_scenarios": ["demo-private: not published"],
            "skipped_model_assets": [],
            "skipped_scenarios": [],
        }
        spec = SimpleNamespace(key="demo/demo/published.gguf")
        failures = VALIDATE_ALL.strict_scope_failures([spec],
                                                      diagnostics, [],
                                                      strict=True)
        self.assertTrue(
            any("uncovered_assets" in failure for failure in failures))
        self.assertTrue(
            any("local_only_scenarios" in failure for failure in failures))
        self.assertTrue(
            any("scenario execution incomplete" in failure
                for failure in failures))
        self.assertFalse(
            VALIDATE_ALL.strict_scope_failures([spec],
                                               diagnostics, [],
                                               strict=False))

    def test_strict_scope_requires_every_result_to_pass_and_rejects_empty_scope(
            self):
        spec = SimpleNamespace(key="demo/demo/model.gguf")
        diagnostics = {}
        failures = VALIDATE_ALL.strict_scope_failures(
            [spec],
            diagnostics, [{
                "key": spec.key,
                "status": "vram_skipped"
            }],
            strict=True)
        self.assertTrue(
            any("scenario did not pass" in failure for failure in failures))
        empty_failures = VALIDATE_ALL.strict_scope_failures([],
                                                            diagnostics, [],
                                                            strict=True)
        self.assertIn("selected validation scope expanded to zero scenarios",
                      empty_failures)

    def test_explicit_task_selection_is_a_strict_scope(self):
        self.assertTrue(
            VALIDATE_ALL.strict_validation_scope(
                SimpleNamespace(profile="developer",
                                full=False,
                                tasks="da3",
                                models="",
                                scenarios="")))
        self.assertFalse(
            VALIDATE_ALL.strict_validation_scope(
                SimpleNamespace(profile="developer",
                                full=False,
                                tasks="",
                                models="",
                                scenarios="")))

    def test_release_manifest_contract_fails_before_download_and_honors_model_selection(
            self):
        manifest = {
            "tasks": {
                "demo": {}
            },
            "scenarios": [
                {
                    "id": "old",
                    "task": "demo",
                    "for_each_model": True,
                    "model_glob": "demo_models/old*.gguf",
                    "accuracy_gate": "legacy invariant"
                },
                {
                    "id": "new",
                    "task": "demo",
                    "for_each_model": True,
                    "model_glob": "demo_models/new*.gguf",
                    "accuracy_gate": "numeric invariant",
                    "accuracy": {
                        "reference": "golden",
                        "reference_id": "fixture-v1",
                        "checks": [{
                            "metric": "mae",
                            "op": "<=",
                            "value": 0.01
                        }],
                        "require_metrics": ["mae"]
                    }
                },
            ],
        }
        assets = [
            VALIDATE_ALL.ModelAsset(
                "demo", VALIDATE_ALL.PurePosixPath("demo_models/new-f16.gguf"),
                "https://example.invalid/new-f16.gguf", "a" * 64)
        ]
        selected = {"demo"}
        full_args = SimpleNamespace(models="", full=True)
        failures = VALIDATE_ALL.release_manifest_accuracy_contract_failures(
            manifest, full_args, selected, assets)
        self.assertEqual(len(failures), 1)
        self.assertIn("demo/old", failures[0])

        selected_args = SimpleNamespace(models="new-f16", full=False)
        self.assertEqual(
            VALIDATE_ALL.release_manifest_accuracy_contract_failures(
                manifest, selected_args, selected, assets), [])
        selected_args.backend = "vulkan"
        gate = manifest["scenarios"][1]["accuracy"]
        for reference, backends in (("probe_invariant",
                                     ["vulkan"]), ("cpu_reference", ["vulkan"]),
                                    ("backend_parity", ["vulkan"]), ("golden",
                                                                     ["cpu"])):
            with self.subTest(reference=reference, backends=backends):
                gate["reference"] = reference
                gate["checks"][0]["backends"] = backends
                self.assertEqual(
                    len(
                        VALIDATE_ALL.
                        release_manifest_accuracy_contract_failures(
                            manifest, selected_args, selected, assets)), 1)

    def test_catalog_parser_requires_every_selected_task(self):
        row = {
            "task": "depth",
            "relative_path": "da3_models/model.gguf",
            "url": "https://example.invalid/model.gguf",
            "sha256": "a" * 64,
            "size_bytes": 123,
        }
        assets = VALIDATE_ALL.parse_catalog_output(
            json.dumps(row) + "\n", {"depth"})
        self.assertEqual(len(assets), 1)
        self.assertEqual(str(assets[0].relative_path), "da3_models/model.gguf")
        with self.assertRaisesRegex(ValueError, "no assets for tasks: yolo"):
            VALIDATE_ALL.parse_catalog_output(
                json.dumps(row) + "\n", {"depth", "yolo"})

    def test_unpublished_only_task_runs_without_inventing_download_catalog(
            self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            catalog = root / 'catalog'
            row = {
                'task': 'depth',
                'relative_path': 'da3_models/model.gguf',
                'url': 'https://example.invalid/model.gguf',
                'sha256': 'a' * 64,
                'size_bytes': 123
            }
            # The production catalog is a native executable.  A shebang file
            # is not executable through CreateProcess on Windows, so this
            # unit test supplies the catalog stdout at the subprocess boundary
            # while still asserting that the configured binary is invoked.
            catalog.write_bytes(b"catalog fixture")
            args = SimpleNamespace(build=root,
                                   catalog_binary=catalog,
                                   full=True,
                                   models='')
            manifest = {
                'tasks': ['attribute', 'depth'],
                'scenarios': [{
                    'id': 'local',
                    'task': 'attribute',
                    'local_only': True,
                    'covered_globs': ['attribute_models/person-f32.gguf']
                }, {
                    'id': 'published',
                    'task': 'depth',
                    'model_glob': 'da3_models/model.gguf'
                }]
            }

            def catalog_run(command, **kwargs):
                self.assertEqual(command, [str(catalog.resolve()), "--json"])
                return SimpleNamespace(returncode=0,
                                       stdout=json.dumps(row) + "\n",
                                       stderr="")

            with mock.patch.object(VALIDATE_ALL.subprocess,
                                   "run",
                                   side_effect=catalog_run):
                try:
                    assets = VALIDATE_ALL.load_model_catalog(
                        args, manifest, {'attribute'})
                except ValueError as error:
                    self.fail(
                        'A local-only task must not require a fictitious download catalog: '
                        + str(error))
                self.assertEqual(assets, [])
                args.models = 'person-f32.gguf'
                self.assertEqual(
                    VALIDATE_ALL.load_model_catalog(args, manifest,
                                                    {'attribute'}), [])
                with self.assertRaisesRegex(ValueError,
                                            'matched no catalog rows'):
                    VALIDATE_ALL.load_model_catalog(args, {'scenarios': []},
                                                    {'empty'})
                args.models = ''
                assets = VALIDATE_ALL.load_model_catalog(
                    args, manifest, {'attribute', 'depth'})
                self.assertEqual([str(asset.relative_path) for asset in assets],
                                 ['da3_models/model.gguf'])
                # No non-local_only scenario and no empty task may waive the
                # published-catalog obligation.
                manifest['scenarios'].append({
                    'id': 'must-publish',
                    'task': 'attribute',
                    'model_glob': 'da3_models/model.gguf'
                })
                with self.assertRaisesRegex(ValueError,
                                            'no assets for tasks: attribute'):
                    VALIDATE_ALL.load_model_catalog(args, manifest,
                                                    {'attribute'})
                args.models = 'person-f32.gguf'
                with self.assertRaisesRegex(ValueError,
                                            'matched no catalog rows'):
                    VALIDATE_ALL.load_model_catalog(args, manifest,
                                                    {'attribute'})
                args.models = ''
                with self.assertRaisesRegex(ValueError,
                                            'no assets for tasks: empty'):
                    VALIDATE_ALL.load_model_catalog(args, {'scenarios': []},
                                                    {'empty'})

    def test_model_free_task_requires_explicit_weightless_scenarios(self):
        args = SimpleNamespace(full=True, models='')
        row = dict(id='tracking', task='tracking', model_free=True)
        manifest = dict(tasks=['tracking'], scenarios=[row])
        self.assertEqual(
            VALIDATE_ALL.load_model_catalog(args, manifest, {'tracking'}, ''),
            [])
        row['for_each_model'] = True
        with self.assertRaisesRegex(ValueError, 'model-free.*declares models'):
            VALIDATE_ALL.load_model_catalog(args, manifest, {'tracking'}, '')
        row.pop('for_each_model')
        row['model_free'] = False
        with self.assertRaisesRegex(ValueError,
                                    'no assets for tasks: tracking'):
            VALIDATE_ALL.load_model_catalog(args, manifest, {'tracking'}, '')

    def test_catalog_parser_rejects_path_traversal(self):
        row = {
            "task": "depth",
            "relative_path": "../model.gguf",
            "url": "https://example.invalid/model.gguf",
            "sha256": "a" * 64,
            "size_bytes": 0,
        }
        with self.assertRaisesRegex(ValueError, "unsafe model catalog"):
            VALIDATE_ALL.parse_catalog_output(json.dumps(row) + "\n", {"depth"})

    def test_catalog_parser_deduplicates_shared_model_destination(self):
        rows = [
            {
                "task": "rmbg",
                "relative_path": "rmbg_models/rmbg.gguf",
                "url": "https://example.invalid/rmbg.gguf",
                "sha256": "a" * 64,
                "size_bytes": 0,
            },
            {
                "task": "rmbg",
                "relative_path": "rmbg_models/rmbg.gguf",
                "url": "https://example.invalid/rmbg.gguf",
                "sha256": "a" * 64,
                "size_bytes": 0,
            },
        ]
        assets = VALIDATE_ALL.parse_catalog_output(
            "\n".join(json.dumps(row) for row in rows), {"rmbg"})
        self.assertEqual({str(asset.relative_path) for asset in assets},
                         {"rmbg_models/rmbg.gguf"})

    def test_manifest_pattern_naming_unpublished_asset_is_drift(self):
        catalog = "\n".join(
            json.dumps({
                "task": "yolo",
                "relative_path": f"yolo_models/{name}",
                "url": "https://example.invalid/m.gguf",
                "sha256": "a" * 64,
                "size_bytes": 0,
            }) for name in ("yolov8s-world-q8_0.gguf", "clip-f16.gguf"))
        manifest = {
            "scenarios": [
                {
                    "id": "yolo",
                    "task": "yolo",
                    "owned_globs": ["yolo_models/yolo*.gguf"],
                    "light_globs": ["yolo_models/yolov8s-worldv2-q8_0.gguf"],
                    "required_globs": ["yolo_models/clip-f16.gguf"]
                },
                {
                    "id": "user",
                    "task": "yolo",
                    "local_only": True,
                    "model_glob": "yolo_models/private.gguf"
                },
                {
                    "id": "other",
                    "task": "depth",
                    "model_glob": "da3_models/absent.gguf"
                },
            ]
        }
        self.assertEqual(
            VALIDATE_ALL.manifest_catalog_drift(manifest, catalog, {"yolo"}),
            ["yolo.light_globs: yolo_models/yolov8s-worldv2-q8_0.gguf"])
        manifest["scenarios"][0]["light_globs"] = [
            "yolo_models/yolov8s-world-q8_0.gguf"
        ]
        self.assertEqual(
            VALIDATE_ALL.manifest_catalog_drift(manifest, catalog, {"yolo"}),
            [])

    def test_missing_model_is_downloaded_to_task_cache_and_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "published.gguf"
            payload = b"official model bytes"
            source.write_bytes(payload)
            asset = VALIDATE_ALL.ModelAsset(
                "depth", VALIDATE_ALL.PurePosixPath("da3_models/model.gguf"),
                self.publish_fixture(source),
                hashlib.sha256(payload).hexdigest(), len(payload))
            summary, failures = VALIDATE_ALL.ensure_model_assets([asset],
                                                                 root /
                                                                 "extract",
                                                                 offline=False,
                                                                 timeout=5,
                                                                 retries=1,
                                                                 jobs=1)
            self.assertEqual(failures, [])
            self.assertEqual(summary["downloaded"], 1)
            self.assertEqual(
                (root / "extract/da3_models/model.gguf").read_bytes(), payload)
            self.assertEqual(list((root / "extract/da3_models").glob("*.part")),
                             [])

    def test_missing_input_fixture_is_downloaded_and_archive_member_extracted(
            self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "fixture.zip"
            payload = b"pinned input image"
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("images/input.jpg", payload)
            archive_bytes = source.read_bytes()
            asset = VALIDATE_ALL.InputAsset(
                "fixture", frozenset({"depth"}),
                VALIDATE_ALL.PurePosixPath("fixture.zip"),
                self.publish_fixture(source),
                hashlib.sha256(archive_bytes).hexdigest(), len(archive_bytes),
                True, ((VALIDATE_ALL.PurePosixPath("images/input.jpg"),
                        hashlib.sha256(payload).hexdigest(), len(payload)),))
            summary, failures = VALIDATE_ALL.ensure_input_assets([asset],
                                                                 root /
                                                                 "extract",
                                                                 offline=False,
                                                                 timeout=5,
                                                                 retries=1,
                                                                 jobs=1)
            self.assertEqual(failures, [])
            self.assertEqual(summary["downloaded"], 1)
            self.assertEqual((root / "extract/images/input.jpg").read_bytes(),
                             payload)

    def test_verified_extraction_does_not_require_retained_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"verified extracted input"
            target = root / "extract/images/input.jpg"
            target.parent.mkdir(parents=True)
            target.write_bytes(payload)
            asset = VALIDATE_ALL.InputAsset(
                "fixture", frozenset({"ocr"}),
                VALIDATE_ALL.PurePosixPath("fixture.zip"),
                "https://invalid.example/no-download-needed.zip",
                hashlib.sha256(b"archive").hexdigest(), 7, True,
                ((VALIDATE_ALL.PurePosixPath("images/input.jpg"),
                  hashlib.sha256(payload).hexdigest(), len(payload)),))
            native_service = mock.Mock()
            native_service.verified.return_value = True
            with mock.patch.object(VALIDATE_ALL,
                                   "asset_service",
                                   return_value=native_service):
                summary, failures = VALIDATE_ALL.ensure_input_assets(
                    [asset],
                    root / "extract",
                    offline=True,
                    timeout=1,
                    retries=1,
                    jobs=1)
            self.assertEqual(failures, [])
            self.assertEqual(summary["verified_cached"], 1)
            self.assertEqual(summary["downloaded"], 0)
            self.assertFalse((root / "download/fixture.zip").exists())
            native_service.verified.assert_called_once_with(
                target,
                hashlib.sha256(payload).hexdigest(), len(payload))

    def test_offline_retained_archive_restores_missing_or_corrupt_members(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "download/fixture.zip"
            archive_path.parent.mkdir()
            payload = b"original pinned image"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("images/input.jpg", payload)
            archive_bytes = archive_path.read_bytes()
            asset = VALIDATE_ALL.InputAsset(
                "fixture", frozenset({"ocr"}),
                VALIDATE_ALL.PurePosixPath("fixture.zip"),
                "https://invalid.example/no-network-allowed.zip",
                hashlib.sha256(archive_bytes).hexdigest(), len(archive_bytes),
                True, ((VALIDATE_ALL.PurePosixPath("images/input.jpg"),
                        hashlib.sha256(payload).hexdigest(), len(payload)),))
            for initial in [None, b"damaged extraction"]:
                target = root / "extract/images/input.jpg"
                if initial is not None:
                    target.write_bytes(initial)
                summary, failures = VALIDATE_ALL.ensure_input_assets(
                    [asset],
                    root / "extract",
                    offline=True,
                    timeout=1,
                    retries=1,
                    jobs=1)
                self.assertEqual(failures, [])
                self.assertEqual(summary["downloaded"], 0)
                self.assertEqual(target.read_bytes(), payload)
                self.assertEqual(archive_path.read_bytes(), archive_bytes)

    def test_offline_corrupt_retained_archive_is_not_used_for_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "download/fixture.zip"
            archive_path.parent.mkdir()
            archive_path.write_bytes(b"not a valid archive")
            asset = VALIDATE_ALL.InputAsset(
                "fixture", frozenset({"ocr"}),
                VALIDATE_ALL.PurePosixPath("fixture.zip"),
                "https://invalid.example/no-network-allowed.zip", "a" * 64, 0,
                True, ((VALIDATE_ALL.PurePosixPath("images/input.jpg"),
                        "b" * 64, 2),))
            summary, failures = VALIDATE_ALL.ensure_input_assets([asset],
                                                                 root /
                                                                 "extract",
                                                                 offline=True,
                                                                 timeout=1,
                                                                 retries=1,
                                                                 jobs=1)
            self.assertTrue(failures)
            self.assertEqual(summary["downloaded"], 0)
            self.assertFalse((root / "extract/images/input.jpg").exists())

    def test_tar_fixture_extracts_only_pinned_regular_members(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "fixture.tar"
            payload = b"pinned labels"
            member = VALIDATE_ALL.PurePosixPath("dataset/val.txt")
            asset = VALIDATE_ALL.InputAsset(
                "tar-fixture", frozenset({"ocr"}),
                VALIDATE_ALL.PurePosixPath("fixture.tar"),
                self.publish_fixture(source), "0" * 64, 0, True,
                ((member, hashlib.sha256(payload).hexdigest(), len(payload)),))
            with tarfile.open(source, "w") as archive:
                entry = tarfile.TarInfo(str(member))
                entry.size = len(payload)
                archive.addfile(entry, io.BytesIO(payload))
                # Safe unpinned files must never be published.
                extra = tarfile.TarInfo("unselected.txt")
                extra.size = len(payload)
                archive.addfile(extra, io.BytesIO(payload))
            self.extract_archive(asset, source, root / "extract")
            self.assertEqual((root / "extract" / str(member)).read_bytes(),
                             payload)
            self.assertFalse((root / "extract/unselected.txt").exists())
            with tarfile.open(source, "w") as archive:
                link = tarfile.TarInfo(str(member))
                link.type, link.linkname = tarfile.SYMTYPE, "/outside"
                archive.addfile(link)
            with self.assertRaisesRegex(RuntimeError, "unsafe archive"):
                self.extract_archive(asset, source, root / "extract")
            self.assertEqual((root / "extract" / str(member)).read_bytes(),
                             payload)

    def test_archive_dot_prefix_normalization_and_duplicate_rejection(self):
        for kind in ("tar", "zip"):
            for names, error in ((["./dataset/input"],
                                  None), (["dataset/input",
                                           "./dataset/input"], "duplicate"),
                                 (["dataset/input",
                                   "dataset/input"], "duplicate"),
                                 (["../dataset/input",
                                   "/dataset/input"], "unsafe")):
                with self.subTest(
                        kind=kind,
                        names=names), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    source = root / ("fixture." + kind)
                    payload = b"original source tensor"
                    asset = VALIDATE_ALL.InputAsset(
                        "fixture", frozenset({"table"}),
                        VALIDATE_ALL.PurePosixPath(source.name),
                        self.publish_fixture(source), "0" * 64, 0, True,
                        ((VALIDATE_ALL.PurePosixPath("dataset/input"),
                          hashlib.sha256(payload).hexdigest(), len(payload)),))
                    if kind == "tar":
                        with tarfile.open(source, "w") as archive:
                            for name in names:
                                entry = tarfile.TarInfo(name)
                                entry.size = len(payload)
                                archive.addfile(entry, io.BytesIO(payload))
                    else:
                        with zipfile.ZipFile(source, "w") as archive:
                            for name in names:
                                archive.writestr(name, payload)
                    if error:
                        with self.assertRaisesRegex(RuntimeError, error):
                            self.extract_archive(asset, source,
                                                 root / "extract")
                        self.assertFalse(
                            (root / "extract/dataset/input").exists())
                    else:
                        self.extract_archive(asset, source, root / "extract")
                        self.assertEqual(
                            (root / "extract/dataset/input").read_bytes(),
                            payload)

    def test_dot_prefixed_archive_links_are_rejected_even_with_matching_payload(
            self):
        for kind in ("tar", "zip"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = root / ("fixture." + kind)
                payload = b"link-target"
                asset = VALIDATE_ALL.InputAsset(
                    "fixture", frozenset({"table"}),
                    VALIDATE_ALL.PurePosixPath(source.name),
                    self.publish_fixture(source), "0" * 64, 0, True,
                    ((VALIDATE_ALL.PurePosixPath("dataset/input"),
                      hashlib.sha256(payload).hexdigest(), len(payload)),))
                if kind == "tar":
                    with tarfile.open(source, "w") as archive:
                        entry = tarfile.TarInfo("./dataset/input")
                        entry.type, entry.linkname = tarfile.SYMTYPE, payload.decode(
                        )
                        archive.addfile(entry)
                else:
                    with zipfile.ZipFile(source, "w") as archive:
                        entry = zipfile.ZipInfo("./dataset/input")
                        entry.create_system = 3
                        entry.external_attr = (0o120777 << 16)
                        archive.writestr(entry, payload)
                with self.assertRaisesRegex(RuntimeError, "unsafe archive"):
                    self.extract_archive(asset, source, root / "extract")
                self.assertFalse((root / "extract/dataset/input").exists())

    def test_corrupt_model_is_replaced_but_offline_mode_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "published.gguf"
            payload = b"verified replacement"
            source.write_bytes(payload)
            destination = root / "extract/yolo_models/model.gguf"
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"corrupt")
            asset = VALIDATE_ALL.ModelAsset(
                "yolo", VALIDATE_ALL.PurePosixPath("yolo_models/model.gguf"),
                self.publish_fixture(source),
                hashlib.sha256(payload).hexdigest(), len(payload))
            offline_summary, offline_failures = VALIDATE_ALL.ensure_model_assets(
                [asset],
                root / "extract",
                offline=True,
                timeout=5,
                retries=1,
                jobs=1)
            self.assertEqual(len(offline_failures), 1)
            self.assertEqual(offline_summary["unavailable"],
                             ["yolo_models/model.gguf"])
            summary, failures = VALIDATE_ALL.ensure_model_assets([asset],
                                                                 root /
                                                                 "extract",
                                                                 offline=False,
                                                                 timeout=5,
                                                                 retries=1,
                                                                 jobs=1)
            self.assertEqual(failures, [])
            self.assertEqual(summary["downloaded"], 1)
            self.assertEqual(destination.read_bytes(), payload)

    def test_download_failure_is_returned_as_preflight_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            asset = VALIDATE_ALL.ModelAsset(
                "depth", VALIDATE_ALL.PurePosixPath("da3_models/missing.gguf"),
                (root / "does-not-exist.gguf").as_uri(), "a" * 64, 1)
            summary, failures = VALIDATE_ALL.ensure_model_assets([asset],
                                                                 root /
                                                                 "extract",
                                                                 offline=False,
                                                                 timeout=1,
                                                                 retries=1,
                                                                 jobs=1)
            self.assertEqual(summary["downloaded"], 0)
            self.assertEqual(len(failures), 1)
            self.assertIn("download failed", failures[0])
            self.assertEqual(summary["unavailable"],
                             ["da3_models/missing.gguf"])

    def test_allow_incomplete_filters_scenarios_using_unavailable_models(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "extract"
            available = root / "demo_models/available.gguf"
            unavailable = root / "demo_models/unavailable.gguf"
            available.parent.mkdir(parents=True)
            available.write_bytes(b"available")
            unavailable.write_bytes(b"corrupt")
            common = {
                "task": "demo",
                "command": ("probe",),
                "env": {},
                "accuracy_gate": "demo",
                "metric_parser": "generic",
                "fingerprint_policy": "exact",
                "require_fingerprint": True,
                "report_path": root / "report.json",
            }
            specs = [
                VALIDATE_ALL.RunSpec(scenario_id="available",
                                     model_id="available",
                                     model_paths=(available,),
                                     **common),
                VALIDATE_ALL.RunSpec(scenario_id="unavailable",
                                     model_id="unavailable",
                                     model_paths=(unavailable,),
                                     **common),
            ]
            runnable, skipped = VALIDATE_ALL.filter_unavailable_specs(
                specs, root, ["demo_models/unavailable.gguf"])
            self.assertEqual([spec.scenario_id for spec in runnable],
                             ["available"])
            self.assertEqual(len(skipped), 1)
            self.assertIn("demo_models/unavailable.gguf", skipped[0])

    def test_allow_incomplete_comparison_ignores_missing_model_rows(self):
        row = {
            "key": "demo/model/present",
            "model_assets": [],
            "metrics": {
                "inference_ms": 10.0
            },
            "fingerprints": {
                "output": "a"
            },
            "fingerprint_policy": "exact",
            "status": "pass",
        }
        missing = {**row, **{"key": "demo/model/missing"}}
        current = self.report([row])
        baseline = self.report([row, missing])
        self.assertEqual(
            VALIDATE_ALL.compare_report(current,
                                        baseline,
                                        5.0,
                                        3.0,
                                        allow_incomplete=True), [])
        self.assertEqual(
            VALIDATE_ALL.compare_report(current, baseline, 5.0, 3.0),
            ["missing candidate row: demo/model/missing"])

    def test_expand_flags_uncovered_model_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            models = assets / "demo_models"
            models.mkdir(parents=True)
            (models / "covered.gguf").write_bytes(b"covered")
            (models / "new.gguf").write_bytes(b"new")
            manifest = {
                "schema":
                    1,
                "tasks": ["demo"],
                "scenarios": [{
                    "id": "demo",
                    "task": "demo",
                    "model_glob": "demo_models/covered.gguf",
                    "covered_globs": ["demo_models/*.gguf"],
                    "for_each_model": True,
                    "executable": "binary:probe",
                    "env": {},
                    "accuracy_gate": "demo",
                }],
            }
            args = SimpleNamespace(
                tasks="",
                assets=assets,
                repo=root,
                build=root / "build",
                backend="cpu",
                image="image",
                image2="image2",
                face_image="face",
                sam_image="sam",
                yolo_image="yolo",
                threads=1,
                warmup_runs=1,
                inference_runs=1,
                trellis_steps=1,
                gpu_idle_timeout=60.0,
            )
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, args, root / "reports")
            self.assertEqual(len(specs), 1)
            self.assertEqual(diagnostics["uncovered_assets"],
                             ["demo: demo_models/new.gguf"])

    def test_same_model_in_multiple_scenarios_keeps_distinct_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            (assets / "demo_models").mkdir(parents=True)
            (assets / "demo_models/model.gguf").write_bytes(b"model")
            manifest = {
                "tasks": ["demo"],
                "scenarios": [{
                    "id": scenario,
                    "task": "demo",
                    "model_glob": "demo_models/*.gguf",
                    "for_each_model": True,
                    "executable": "python",
                    "args": ["--output", "{scenario_report}"],
                    "accuracy_gate": "demo"
                } for scenario in ("tags", "caption")]
            }
            args = SimpleNamespace(tasks="",
                                   assets=assets,
                                   repo=root,
                                   build=root / "build",
                                   backend="cpu",
                                   image="image",
                                   image2="image2",
                                   face_image="face",
                                   sam_image="sam",
                                   yolo_image="yolo",
                                   threads=1,
                                   warmup_runs=1,
                                   inference_runs=1,
                                   trellis_steps=1,
                                   gpu_idle_timeout=60.0)
            specs, _ = VALIDATE_ALL.expand_specs(manifest, args,
                                                 root / "reports")
            self.assertEqual(len(specs), 2)
            self.assertNotEqual(specs[0].report_path, specs[1].report_path)
            self.assertEqual(specs[0].report_path.parent.name, "tags")
            self.assertEqual(specs[1].report_path.parent.name, "caption")

    # ------------------------------------------------------------------
    # Tiering: default light subset for tasks that declare one, --full
    # restores the complete matrix; preflight and coverage audit shrink
    # with the tier.
    # ------------------------------------------------------------------

    @staticmethod
    def tier_manifest():
        return {
            "schema":
                1,
            "tasks": ["demo", "plain"],
            "scenarios": [
                {
                    "id": "demo",
                    "task": "demo",
                    "model_glob": "demo_models/*.gguf",
                    "light_globs": ["demo_models/tiny_q8.gguf"],
                    "for_each_model": True,
                    "executable": "binary:probe",
                    "env": {},
                    "accuracy_gate": "demo",
                },
                {
                    "id": "plain",
                    "task": "plain",
                    "model_glob": "plain_models/ok.gguf",
                    "for_each_model": True,
                    "executable": "binary:probe",
                    "env": {},
                    "accuracy_gate": "plain",
                },
            ],
        }

    @staticmethod
    def tier_args(assets, root, full):
        return SimpleNamespace(tasks="",
                               assets=assets,
                               repo=root,
                               build=root / "build",
                               backend="cpu",
                               image="image",
                               image2="image2",
                               face_image="face",
                               sam_image="sam",
                               yolo_image="yolo",
                               threads=1,
                               warmup_runs=1,
                               inference_runs=1,
                               trellis_steps=1,
                               gpu_idle_timeout=60.0,
                               full=full)

    def test_asset_preparation_isolated_worker_leaves_parent_runtime_unloaded(
            self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self.tier_args(root / "assets", root, full=True)
            args.candidate_assets = None
            args.output = root / "report.json"
            args.offline = True
            args.download_timeout = 1
            args.download_retries = 0
            args.download_jobs = 1
            with mock.patch.object(VALIDATE_ALL, "_ASSET_SERVICE", None), \
                    mock.patch.dict(os.environ, {"AICORE_LIBRARY": "parent-value"}):
                prepared = VALIDATE_ALL.prepare_validation_assets_isolated(
                    args, {
                        "tasks": [],
                        "scenarios": []
                    }, set(), [])
                self.assertIsNone(VALIDATE_ALL._ASSET_SERVICE)
                self.assertEqual(os.environ["AICORE_LIBRARY"], "parent-value")
            self.assertEqual(len(prepared), 8)
            self.assertEqual(prepared[0], [])
            self.assertEqual(prepared[4], [])

    def test_asset_preparation_worker_failure_or_missing_result_fails_closed(
            self):
        for code, message in ((7, "exited 7"), (0, "produced no result")):
            with self.subTest(code=code), mock.patch.object(
                    VALIDATE_ALL.subprocess,
                    "run",
                    return_value=SimpleNamespace(returncode=code)):
                with self.assertRaisesRegex(RuntimeError, message):
                    VALIDATE_ALL.prepare_validation_assets_isolated(
                        SimpleNamespace(), {}, set(), [])

    def test_list_model_globs_expand_owned_assets_without_nested_patterns(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            (assets / "demo_models").mkdir(parents=True)
            for name in ("tiny_q8.gguf", "heavy_f16.gguf"):
                (assets / "demo_models" / name).write_bytes(b"GGUF")
            manifest = self.tier_manifest()
            manifest["scenarios"] = manifest["scenarios"][:1]
            manifest["scenarios"][0]["model_glob"] = [
                "demo_models/tiny_q8.gguf", "demo_models/heavy_f16.gguf"
            ]
            args = self.tier_args(assets, root, full=True)
            args.tasks = "demo"
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, args, root / "reports")
            self.assertEqual(
                {spec.key for spec in specs},
                {"demo/demo/tiny_q8.gguf", "demo/demo/heavy_f16.gguf"})
            self.assertEqual(diagnostics["missing_assets"], [])
            self.assertEqual(diagnostics["uncovered_assets"], [])

    def test_light_tier_runs_only_declared_light_subset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            (assets / "demo_models").mkdir(parents=True)
            (assets / "plain_models").mkdir(parents=True)
            (assets / "demo_models/tiny_q8.gguf").write_bytes(b"tiny")
            (assets / "demo_models/heavy_f16.gguf").write_bytes(b"heavy")
            (assets / "plain_models/ok.gguf").write_bytes(b"ok")
            manifest = self.tier_manifest()
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, self.tier_args(assets, root, full=False),
                root / "reports")
            self.assertEqual([spec.key for spec in specs],
                             ["demo/demo/tiny_q8.gguf", "plain/plain/ok.gguf"])
            # The heavy model is deliberately not executed in the light
            # tier, so it must not be reported as an uncovered asset.
            self.assertEqual(diagnostics["uncovered_assets"], [])
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, self.tier_args(assets, root, full=True),
                root / "reports")
            self.assertEqual([spec.key for spec in specs], [
                "demo/demo/heavy_f16.gguf", "demo/demo/tiny_q8.gguf",
                "plain/plain/ok.gguf"
            ])
            self.assertEqual(diagnostics["uncovered_assets"], [])

    def test_yolo_official_runtime_locator_handles_platform_layouts(self):
        source = (REPO_ROOT /
                  "core/AICore") / "tests/yolo/test_yolo_official_reference.py"
        spec = importlib.util.spec_from_file_location("yolo_reference", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(hasattr(module, "runtime_library"),
                        "Missing cross-platform runtime library resolution")
        for name, folder in (("libAICore.so", "bin"), ("libAICore.dylib",
                                                       "bin"), ("AICore.dll",
                                                                "bin/Release")):
            with tempfile.TemporaryDirectory() as directory:
                build = Path(directory)
                library = build / folder / name
                library.parent.mkdir(parents=True)
                library.write_bytes(b"fixture")
                self.assertEqual(module.runtime_library(build), library)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                module.runtime_library(Path(directory))

    def test_yolo_official_source_audit_rejects_changed_python_reference(self):
        source = (REPO_ROOT /
                  "core/AICore") / "tests/yolo/test_yolo_official_reference.py"
        spec = importlib.util.spec_from_file_location("yolo_reference", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(hasattr(module, "source_identity"),
                        "Missing reference source audit")
        revision = "a" * 40
        responses = [
            revision.encode(), b"", b" m cpp_ggml/third_party/ggml\n",
            b" submodule-revision\n", b"submodule diff"
        ]
        with mock.patch.object(module.subprocess,
                               "check_output",
                               side_effect=responses):
            identity = module.source_identity(Path("reference"), revision)
        self.assertTrue(identity["consumed_python_clean"])
        self.assertEqual(identity["source_revision"], revision)
        self.assertEqual(identity["working_tree_diff_sha256"],
                         hashlib.sha256(b"submodule diff").hexdigest())
        with mock.patch.object(module.subprocess,
                               "check_output",
                               side_effect=[
                                   revision.encode(),
                                   b" M ultralytics/engine/predictor.py\n"
                               ]):
            with self.assertRaisesRegex(RuntimeError, "modified.*Python"):
                module.source_identity(Path("reference"), revision)
        with mock.patch.object(module.subprocess,
                               "check_output",
                               return_value=b"b" * 40):
            with self.assertRaisesRegex(RuntimeError, "revision"):
                module.source_identity(Path("reference"), revision)

    def test_yolo_official_manifest_preserves_independent_numeric_gates(self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        ids = ("yolo26n-official-f32", "yolo26n-official-quantized")
        rows = [row for row in manifest["scenarios"] if row["id"] in ids]
        self.assertEqual({row["id"] for row in rows}, set(ids))
        for row in rows:
            self.assertEqual(row["accuracy"]["reference"], "upstream")
            bounds = {
                check["metric"]: check["value"]
                for check in row["accuracy"]["checks"]
            }
            self.assertEqual(bounds["unmatched_reference"], 0)
            self.assertEqual(bounds["unmatched_candidate"], 0)
            self.assertEqual(bounds["stable"], 1)
            self.assertEqual(bounds["maximum_score_error"],
                             0.005 if row["id"].endswith("f32") else 0.02)
            self.assertEqual(bounds["maximum_center_error_px"],
                             1.0 if row["id"].endswith("f32") else 2.5)
            self.assertNotIn("--canonical-canvas", row["args"])
            self.assertIn("{reference:ultralytics}", row["args"])
            self.assertIn("{inference_runs}", row["args"])
            self.assertIn("{warmup_runs}", row["args"])

    def test_yolo_official_matching_preserves_class_and_per_box_errors(self):
        source = (REPO_ROOT /
                  "core/AICore") / "tests/yolo/test_yolo_official_reference.py"
        spec = importlib.util.spec_from_file_location("yolo_reference", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reference = [[0, 0, 100, 100, 0.9, 0], [200, 200, 300, 300, 0.8, 1]]
        candidate = [[201, 200, 301, 300, 0.84, 1], reference[0]]
        metrics = module.compare(reference, candidate)
        self.assertEqual(metrics["unmatched_reference"], 0)
        self.assertEqual(metrics["unmatched_candidate"], 0)
        self.assertAlmostEqual(metrics["maximum_score_error"], 0.04)
        self.assertEqual(metrics["maximum_center_error_px"], 1.0)
        self.assertEqual(metrics["per_detection"][0]["candidate_index"], 1)
        wrong_class = module.compare(
            reference, [reference[0], [200, 200, 300, 300, 0.8, 0]])
        self.assertEqual(wrong_class["unmatched_reference"], 1)
        self.assertEqual(wrong_class["unmatched_candidate"], 1)
        duplicate = module.compare(reference, reference + [reference[0]])
        self.assertEqual(duplicate["unmatched_candidate"], 1)
        self.assertEqual(
            module.compare(reference, [])["unmatched_reference"], 2)
        # Clipped source boxes may collapse at an image edge. Their IoU is
        # undefined; only the same collapsed axes and submillipixel corners
        # qualify. Ordinary box IoU, class, count and score gates stay intact.
        line = [810., 100., 810., 200., .02, 0]
        for candidate, matches in ((line, True), ([
                810., 100.0002, 810., 200.0002, .02, 0
        ], True), ([809., 100., 809., 200., .02,
                    0], False), ([810., 101., 810., 201., .02,
                                  0], False), ([810., 100., 810., 200., .02,
                                                1], False),
                                   ([809.9, 100., 810., 200., .02,
                                     0], False), ([0., 0., 100., 100., .02,
                                                   0], False)):
            with self.subTest(candidate=candidate):
                result = module.compare([line], [candidate])
                self.assertEqual(result["unmatched_reference"],
                                 0 if matches else 1)
                self.assertEqual(result["unmatched_candidate"],
                                 0 if matches else 1)
                if matches:
                    self.assertIsNone(result["per_detection"][0]["iou"])
                    self.assertLessEqual(
                        result["per_detection"][0]
                        ["degenerate_coordinate_error_px"], .001)
        self.assertEqual(
            module.compare([line], [line, line])["unmatched_candidate"], 1)
        self.assertEqual(
            module.compare([[0, 0, 100, 100, .9, 0]],
                           [[10, 0, 110, 100, .9, 0]])["unmatched_reference"],
            1)

    def test_yolo_pose_gate_reads_summary_and_checks_occluded_keypoints(self):
        source = (REPO_ROOT /
                  "core/AICore") / "tests/yolo/test_yolo_official_reference.py"
        spec = importlib.util.spec_from_file_location("yolo_reference", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        rows = [
            row for row in manifest["scenarios"]
            if row["id"].startswith(("yolo26s-pose-xanylabeling-",
                                     "yolo11s-pose-source-xanylabeling-"))
        ]
        self.assertEqual(len(rows), 12)
        reference = [[0, 0, 100, 100, .9, 0] + [10, 20, .1] * 17]
        for row in rows:
            with self.subTest(scenario=row["id"]):
                self.assertFalse(row.get("local_only"))
                gate = VALIDATE_ALL.normalize_accuracy_gate(row)
                empty = "-empty-" in row["id"]
                for corrupt in (False, True):
                    candidate = [list(reference[0])]
                    if corrupt:
                        candidate[0][-3] += 100
                    payload = module.compare([] if empty else reference,
                                             [] if empty else candidate,
                                             pose=True)
                    payload["stable"] = True
                    with tempfile.TemporaryDirectory() as temp:
                        report = Path(temp) / "report.json"
                        report.write_text(json.dumps(payload))
                        metrics, _ = VALIDATE_ALL.parse_output(
                            "", "generic", report,
                            VALIDATE_ALL.gate_metric_names(gate))
                    failures = VALIDATE_ALL.evaluate_accuracy_gate(
                        gate, metrics)
                    self.assertEqual(bool(failures), corrupt and not empty)
                    if not empty:
                        del metrics["json0/maximum_keypoint_error_px"]
                        # Per-detection diagnostics cannot replace the summary.
                        self.assertTrue(
                            VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics))

    def test_yolo_seg_gate_rejects_missing_or_bad_summary_despite_instance_metrics(
            self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        rows = [
            row for row in manifest["scenarios"] if row["id"].startswith(
                tuple(family + "-seg-xanylabeling-"
                      for family in ("yolov8n", "yolov8s", "yolov8m", "yolov8l",
                                     "yolov8x", "yolo26s")) +
                ("yolo11s-seg-source-xanylabeling-",))
        ]
        self.assertEqual(len(rows), 42)
        for row in rows:
            with self.subTest(scenario=row["id"]):
                self.assertFalse(row.get("local_only"))
                self.assertIn("{binary:test_qanylabeling_mask_polygon}",
                              row["args"])
                gate = VALIDATE_ALL.normalize_accuracy_gate(row)
                payload = {
                    "reference_count":
                        0 if "-empty-" in row["id"] else 4,
                    "unmatched_reference":
                        0,
                    "unmatched_candidate":
                        0,
                    "minimum_iou":
                        1,
                    "maximum_score_error":
                        0,
                    "maximum_center_error_px":
                        0,
                    "stable":
                        True,
                    "minimum_mask_iou":
                        1,
                    "maximum_polygon_distance_px":
                        0,
                    "unmatched_polygons":
                        0,
                    "per_detection": [{
                        "minimum_mask_iou": 1,
                        "maximum_polygon_distance_px": 0,
                        "unmatched_polygons": 0
                    }]
                }
                with tempfile.TemporaryDirectory() as temp:
                    report = Path(temp) / "report.json"
                    for key, corrupt in ((None, None), ("minimum_mask_iou", 0),
                                         ("maximum_polygon_distance_px",
                                          10), ("unmatched_polygons", 1)):
                        data = dict(payload)
                        if key:
                            data[key] = corrupt
                        report.write_text(json.dumps(data))
                        metrics, _ = VALIDATE_ALL.parse_output(
                            "", "generic", report,
                            VALIDATE_ALL.gate_metric_names(gate))
                        self.assertEqual(
                            bool(
                                VALIDATE_ALL.evaluate_accuracy_gate(
                                    gate, metrics)), key is not None)
                        if key:
                            del metrics["json0/" + key]
                            self.assertTrue(
                                VALIDATE_ALL.evaluate_accuracy_gate(
                                    gate, metrics))

    def test_llm_reference_preserves_production_toolchain_and_arithmetic(self):
        source = (REPO_ROOT /
                  "core/AICore") / "tests/llm/prepare_upstream_reference.py"
        spec = importlib.util.spec_from_file_location("llm_reference", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            cache = build / "llama/src/ext_llama-build/CMakeCache.txt"
            cache.parent.mkdir(parents=True)
            expected = {
                "GGML_CUDA": "ON",
                "GGML_VULKAN": "ON",
                "CMAKE_CUDA_ARCHITECTURES": "86-real",
                "CMAKE_CUDA_COMPILER": "/fixture/toolkit/bin/nvcc",
                "GGML_CUDA_FAST_MATH": "ON",
                "GGML_CUDA_GRAPHS": "ON",
                "GGML_CPU_ALL_VARIANTS": "ON",
                "GGML_NATIVE": "OFF",
                "GGML_BACKEND_DL": "ON",
                "GGML_AVX2": "ON",
                "GGML_AVX512": "OFF",
                "GGML_F16C": "ON",
            }
            cache.write_text("\n".join(f"{key}:UNINITIALIZED={value}"
                                       for key, value in expected.items()))
            self.assertEqual(module.production_backends(build), expected)
            self.assertEqual(module.production_backends(build / "absent"), {})

    def test_llm_rows_cover_every_catalog_file_and_tier(self):
        # The shipped llm rows: every catalog GGUF (models and projectors) is
        # consumed, the light tier is the upstream-gated SmolVLM-500M Q8 plus
        # Qwen q8, vision rows pair the projector through the catalog and
        # read the pinned image, and an unconfigured upstream reference
        # expands to "" (the probe then exits 77, never passes silently).
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        catalog = [
            f"SmolVLM-{size}-Instruct-{quant}.gguf" for size in ("256M", "500M")
            for quant in ("Q8_0", "f16")
        ]
        catalog += ["mmproj-" + name for name in catalog]
        catalog += [
            "qwen2.5-0.5b-instruct-q8_0.gguf", "qwen2.5-0.5b-instruct-fp16.gguf"
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            (assets / "llm_models").mkdir(parents=True)
            (assets / "llm_test_images").mkdir(parents=True)
            for name in catalog:
                (assets / "llm_models" / name).write_bytes(b"GGUF")
            (assets / "llm_test_images/test-1.jpeg").write_bytes(b"jpg")
            args = self.tier_args(assets, root, full=False)
            args.tasks = "llm"
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, args, root / "reports")
            self.assertEqual(sorted(spec.key for spec in specs), [
                "llm/llm-chat-capital/qwen2.5-0.5b-instruct-q8_0.gguf",
                "llm/llm-chat-poem/qwen2.5-0.5b-instruct-q8_0.gguf",
                "llm/llm-vqa-describe-500m-q8_0/SmolVLM-500M-Instruct-Q8_0.gguf",
                "llm/llm-vqa-newspaper-500m-q8_0/SmolVLM-500M-Instruct-Q8_0.gguf"
            ])
            self.assertEqual(diagnostics["uncovered_assets"], [])
            for spec in specs:
                command = spec.command
                upstream = command[command.index("--upstream-dir") + 1]
                self.assertEqual(upstream, "")
                vision = "SmolVLM" in spec.key
                self.assertEqual("--mmproj" in command, vision)
                if vision:
                    self.assertEqual(command[command.index("--mmproj") + 1],
                                     "auto")
                    self.assertTrue(
                        command[command.index("--image") +
                                1].endswith("llm_test_images/test-1.jpeg"))
                self.assertEqual(spec.accuracy["require_metrics"][0],
                                 "upstream_text_match")
            args = self.tier_args(assets, root, full=True)
            args.tasks = "llm"
            args.references = {"llama_upstream": str(root / "bin")}
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, args, root / "reports")
            # 4 vision models x 2 VQA rows + 2 text models x 2 chat rows;
            # each vision row names its exact projector as a dependency.
            self.assertEqual(len(specs), 12)
            for spec in specs:
                if "SmolVLM" in spec.key:
                    model = spec.key.rsplit("/", 1)[1]
                    self.assertEqual({path.name for path in spec.model_paths},
                                     {model, "mmproj-" + model})
            self.assertEqual(diagnostics["uncovered_assets"], [])
            for spec in specs:
                self.assertEqual(
                    spec.command[spec.command.index("--upstream-dir") + 1],
                    str(root / "bin"))

    def test_light_tier_reports_missing_light_models_like_any_asset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            (assets / "demo_models").mkdir(parents=True)
            manifest = self.tier_manifest()
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, self.tier_args(assets, root, full=False),
                root / "reports")
            self.assertEqual(diagnostics["missing_assets"], [
                "demo: demo_models/tiny_q8.gguf", "plain: plain_models/ok.gguf"
            ])
            self.assertEqual(specs, [])

    def test_manifest_model_patterns_shrink_to_light_subset(self):
        manifest = self.tier_manifest()
        tiered = VALIDATE_ALL.tiered_tasks(manifest)
        self.assertEqual(tiered, {"demo"})
        selected = {"demo", "plain"}
        light = VALIDATE_ALL.manifest_model_patterns(manifest,
                                                     selected,
                                                     full=False,
                                                     tiered=tiered)
        self.assertEqual(light,
                         {"demo_models/tiny_q8.gguf", "plain_models/ok.gguf"})
        complete = VALIDATE_ALL.manifest_model_patterns(manifest,
                                                        selected,
                                                        full=True,
                                                        tiered=tiered)
        self.assertIn("demo_models/*.gguf", complete)

    def test_light_catalog_preflight_keeps_only_light_rows(self):

        def row(task, relative):
            return {
                "task": task,
                "relative_path": relative,
                "url": f"https://example.invalid/{relative}",
                "sha256": "a" * 64,
                "size_bytes": 1,
            }

        output = "\n".join(
            json.dumps(item) for item in (
                row("demo", "demo_models/tiny_q8.gguf"),
                row("demo", "demo_models/heavy_f16.gguf"),
                row("plain", "plain_models/ok.gguf"),
            ))
        selected = {"demo", "plain"}
        patterns = VALIDATE_ALL.manifest_model_patterns(self.tier_manifest(),
                                                        selected,
                                                        full=False)
        light_rows = VALIDATE_ALL.parse_catalog_output(
            output,
            selected,
            patterns,
            task_light_patterns={"demo": {"demo_models/tiny_q8.gguf"}})
        self.assertEqual({str(asset.relative_path) for asset in light_rows},
                         {"demo_models/tiny_q8.gguf", "plain_models/ok.gguf"})
        complete_rows = VALIDATE_ALL.parse_catalog_output(
            output, selected,
            VALIDATE_ALL.manifest_model_patterns(self.tier_manifest(),
                                                 selected,
                                                 full=True))
        self.assertEqual(len(complete_rows), 3)

    # ------------------------------------------------------------------
    # Per-task probe-output cleanup: intermediate files are deleted as
    # soon as a task's rows are summarized.
    # ------------------------------------------------------------------

    def test_sweep_task_probe_outputs_removes_only_that_task(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            probes = root / "probes"
            baseline_probes = root / "baseline-probes"
            probes.mkdir()
            baseline_probes.mkdir()
            (probes / "demo-a.json").write_text("{}")
            (probes / "demo-b.json").write_text("{}")
            (probes / "plain-a.json").write_text("{}")
            (baseline_probes / "demo-a.json").write_text("{}")
            removed = VALIDATE_ALL.sweep_task_probe_outputs("demo", root)
            self.assertEqual(removed, 3)
            self.assertTrue((probes / "plain-a.json").exists())
            self.assertEqual(list(probes.glob("demo-*.json")), [])
            self.assertEqual(list(baseline_probes.glob("demo-*.json")), [])

    def test_sweep_task_probe_outputs_tolerates_missing_directories(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(
                VALIDATE_ALL.sweep_task_probe_outputs("demo", Path(temp)), 0)

    def test_sweep_task_owned_scenarios_removes_raw_sidecars(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scenario = root / "probes" / "demo" / "caption"
            scenario.mkdir(parents=True)
            (scenario / "demo-model.json").write_text("{}")
            (scenario / "logits.f32").write_bytes(b"raw")
            work = scenario / "raw-run"
            work.mkdir()
            (work / "timing.log").write_text("timing")
            unrelated = root / "probes" / "other"
            unrelated.mkdir()
            (unrelated / "other-model.json").write_text("{}")
            self.assertEqual(
                VALIDATE_ALL.sweep_task_probe_outputs("demo", root), 1)
            self.assertFalse((root / "probes" / "demo").exists())
            self.assertTrue((unrelated / "other-model.json").exists())

    def test_sweep_task_probe_outputs_removes_probe_scratch_directories(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scratch = root / "probes" / "demo-a.json.upstream.d"
            (scratch / "ref").mkdir(parents=True)
            (scratch / "ref" / "up.depth.bin").write_bytes(b"\0" * 4)
            other = root / "probes" / "plain-a.json.upstream.d"
            other.mkdir()
            self.assertEqual(
                VALIDATE_ALL.sweep_task_probe_outputs("demo", root), 1)
            self.assertFalse(scratch.exists())
            self.assertTrue(other.exists())

    # ------------------------------------------------------------------
    # External truth references: {reference:NAME} tokens resolve from
    # --reference NAME=PATH; an unconfigured reference expands empty so the
    # consuming probe exits 77 and the row fails unless --allow-incomplete.
    # ------------------------------------------------------------------

    def test_reference_token_resolves_configured_and_empties_missing(self):
        build = Path("/nonexistent/build")
        references = {"upstream": "/opt/upstream"}
        self.assertEqual(
            VALIDATE_ALL.resolve_token(
                "--reference={reference:upstream} --b {backend}",
                {"backend": "cuda"}, build, references),
            "--reference=/opt/upstream --b cuda")
        self.assertEqual(
            VALIDATE_ALL.resolve_token("{reference:absent}", {}, build,
                                       references), "")
        self.assertEqual(
            VALIDATE_ALL.resolve_token("{reference:upstream}", {}, build), "")

    def test_parse_references_rejects_malformed_items(self):
        parsed = VALIDATE_ALL.parse_references(["up=/tmp/x"])
        self.assertEqual(parsed, {"up": str(Path("/tmp/x").resolve())})
        for bad in ("up", "=/tmp/x", "up="):
            with self.assertRaisesRegex(ValueError, "NAME=PATH"):
                VALIDATE_ALL.parse_references([bad])

    def test_reference_interpreter_preserves_virtual_environment(self):
        import venv
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "reference-env"
            venv.EnvBuilder(with_pip=False, symlinks=os.name
                            != "nt").create(root)
            python = root / ("Scripts/python.exe"
                             if os.name == "nt" else "bin/python")
            references = VALIDATE_ALL.parse_references([f"python={python}"])
            actual = subprocess.check_output(
                [references["python"], "-c", "import sys; print(sys.prefix)"],
                text=True).strip()
            self.assertEqual(Path(actual), root.resolve())

    def test_reference_row_without_reference_is_a_gate_failure(self):
        spec = VALIDATE_ALL.RunSpec(
            scenario_id="upstream",
            task="demo",
            model_id="m",
            model_paths=(),
            command=(),
            env={},
            accuracy_gate="bit-exact",
            metric_parser="generic",
            fingerprint_policy="exact",
            require_fingerprint=True,
            report_path=Path("/tmp/report"),
            accuracy={
                "reference": "upstream_cli",
                "reference_id": "rev",
                "checks": [{
                    "metric": "max_diff",
                    "op": "<=",
                    "value": 0.0
                }],
                "require_metrics": ["raw_files_compared"],
                "structured": True
            })
        skipped = [VALIDATE_ALL.Attempt(77, 1.0)]
        row, failures = VALIDATE_ALL.summarize_attempts(spec, skipped, False)
        self.assertEqual(row["status"], "skipped")
        self.assertEqual(len(failures), 1)
        _, failures = VALIDATE_ALL.summarize_attempts(spec, skipped, True)
        self.assertEqual(failures, [])
        # A passing probe that compared no files is not evidence.
        empty = [
            VALIDATE_ALL.Attempt(0,
                                 1.0,
                                 metrics={"max_diff": 0.0},
                                 fingerprints={"output_hash": "1"})
        ]
        row, failures = VALIDATE_ALL.summarize_attempts(spec, empty, False)
        self.assertEqual(row["status"], "fail")
        self.assertTrue(any("raw_files_compared" in item for item in failures))
        metrics, _ = VALIDATE_ALL.flatten_json({
            "upstream_parity": {
                "max_diff": 0.0,
                "raw_files_compared": 3,
                "views": 3
            }
        })
        self.assertEqual(
            metrics, {
                "upstream_parity/max_diff": 0.0,
                "upstream_parity/raw_files_compared": 3.0
            })

    # ------------------------------------------------------------------
    # Per-task cleanup: probe outputs and consumed model-cache files are
    # released only when explicitly enabled and only after the task's last
    # spec; shared models wait for their last referencing task.
    # ------------------------------------------------------------------

    @staticmethod
    def cleanup_args(root, clean_probe_outputs=False, clean_model_cache=False):
        return SimpleNamespace(output=SimpleNamespace(parent=root),
                               assets=root / "assets",
                               clean_probe_outputs=clean_probe_outputs,
                               clean_model_cache=clean_model_cache)

    def test_baseline_model_identity_is_summarized_before_cache_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "assets/demo_models/m.gguf"
            model.parent.mkdir(parents=True)
            model.write_bytes(b"verified model")

            def make_spec():
                return VALIDATE_ALL.RunSpec(scenario_id="s",
                                            task="demo",
                                            model_id="m",
                                            model_paths=(model,),
                                            command=(),
                                            env={},
                                            accuracy_gate="probe",
                                            metric_parser="generic",
                                            fingerprint_policy="none",
                                            require_fingerprint=False,
                                            report_path=root / "report.json")

            attempt = [VALIDATE_ALL.Attempt(0, 1.0)]
            row, failures, baseline_row, baseline_failures = (
                VALIDATE_ALL.summarize_attempt_pair(make_spec(), attempt,
                                                    make_spec(), attempt,
                                                    False))
            self.assertEqual((row["status"], baseline_row["status"]),
                             ("pass", "pass"))
            self.assertEqual(failures, [])
            self.assertEqual(baseline_failures, [])
            self.assertEqual(row["model_assets"], baseline_row["model_assets"])

            VALIDATE_ALL.release_finished_task_outputs(
                "demo", {"demo": 1}, {"demo": {model}}, {model: {"demo"}},
                self.cleanup_args(root, clean_model_cache=True))
            self.assertFalse(model.exists())
            self.assertEqual(row["model_assets"][0]["sha256"],
                             baseline_row["model_assets"][0]["sha256"])

    def test_task_outputs_are_kept_unless_cleanup_is_explicitly_enabled(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            probes = root / "probes"
            probes.mkdir()
            (probes / "demo-a.json").write_text("{}")
            model = root / "assets/demo_models/m.gguf"
            model.parent.mkdir(parents=True)
            model.write_bytes(b"m")
            specs_left = {"demo": 1}
            consumed = {"demo": {model}}
            holders = {model: {"demo"}}
            # Default policy: everything survives the run for inspection.
            self.assertEqual(
                VALIDATE_ALL.release_finished_task_outputs(
                    "demo", specs_left, consumed, holders,
                    self.cleanup_args(root)), (0, []))
            self.assertTrue((probes / "demo-a.json").exists())
            self.assertTrue(model.exists())
            # Explicit opt-in (--clean-probe-outputs --clean-model-cache):
            # the task's last summarized spec releases both.
            probe_removed, model_removed = VALIDATE_ALL.release_finished_task_outputs(
                "demo", specs_left, consumed, holders,
                self.cleanup_args(root,
                                  clean_probe_outputs=True,
                                  clean_model_cache=True))
            self.assertEqual(probe_removed, 1)
            self.assertEqual(model_removed, ["demo_models/m.gguf"])
            self.assertFalse((probes / "demo-a.json").exists())
            self.assertFalse(model.exists())

    def test_task_output_cleanup_waits_for_the_task_last_spec(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            probes = root / "probes"
            probes.mkdir()
            (probes / "demo-a.json").write_text("{}")
            (probes / "demo-b.json").write_text("{}")
            specs_left = {"demo": 2}
            args = self.cleanup_args(root, clean_probe_outputs=True)
            self.assertEqual(
                VALIDATE_ALL.release_finished_task_outputs(
                    "demo", specs_left, {}, {}, args), (0, []))
            self.assertEqual(len(list(probes.glob("demo-*.json"))), 2)
            self.assertEqual(
                VALIDATE_ALL.release_finished_task_outputs(
                    "demo", specs_left, {}, {}, args), (2, []))
            self.assertEqual(list(probes.glob("demo-*.json")), [])
            # Unknown tasks (e.g. filtered out by --allow-incomplete) are inert.
            self.assertEqual(
                VALIDATE_ALL.release_finished_task_outputs(
                    "ghost", specs_left, {}, {}, args), (0, []))

    def test_model_cache_prune_keeps_shared_models_until_last_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shared = root / "assets/shared_models/dep.gguf"
            shared.parent.mkdir(parents=True)
            shared.write_bytes(b"dep")
            holders = {shared: {"demo", "other"}}
            consumed = {"demo": {shared}, "other": {shared}}
            args = self.cleanup_args(root, clean_model_cache=True)
            self.assertEqual(
                VALIDATE_ALL.release_finished_task_outputs(
                    "demo", {
                        "demo": 1,
                        "other": 1
                    }, consumed, holders, args), (0, []))
            self.assertTrue(shared.exists())
            self.assertEqual(
                VALIDATE_ALL.release_finished_task_outputs(
                    "other", {
                        "demo": 1,
                        "other": 1
                    }, consumed, holders, args),
                (0, ["shared_models/dep.gguf"]))
            self.assertFalse(shared.exists())

    def test_model_cache_prune_only_touches_conforming_consumed_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            conforming = assets / "demo_models/m.gguf"
            conforming.parent.mkdir(parents=True)
            conforming.write_bytes(b"m")
            decoys = {
                assets / "other_dir/a.gguf": b"x",  # not *_models
                assets / "demo_models/notes.txt": b"x",  # not .gguf
                root / "outside.gguf": b"x",  # outside assets root
            }
            for path, payload in decoys.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            consumed_paths = {conforming, *decoys}
            holders = {path: {"demo"} for path in consumed_paths}
            removed = VALIDATE_ALL.prune_consumed_model_cache(
                "demo", consumed_paths, holders, assets)
            self.assertEqual(removed, ["demo_models/m.gguf"])
            self.assertFalse(conforming.exists())
            for path in decoys:
                self.assertTrue(path.exists())

    # ------------------------------------------------------------------
    # Explicit --models selection: narrows the run to named models (or
    # bundle scenario ids), bypasses the tier, and shrinks the audit and
    # the preflight to the selection.
    # ------------------------------------------------------------------

    def test_model_id_matches_names_stems_and_globs(self):
        matches = VALIDATE_ALL.model_id_matches
        self.assertTrue(matches("sam3-f16.gguf", ["sam3-f16"]))
        self.assertTrue(matches("sam3-f16.gguf", ["sam3-f16.gguf"]))
        self.assertTrue(matches("sam3-f16.gguf", ["sam3*"]))
        self.assertFalse(matches("sam2_hiera_tiny.gguf", ["sam3*"]))
        self.assertTrue(matches("trellis-coarse-q8", ["trellis-coarse-q8"]))
        self.assertTrue(matches("trellis-coarse-q8", ["*-q8"]))

    def test_models_filter_selects_named_models_bypassing_tier(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            (assets / "demo_models").mkdir(parents=True)
            (assets / "plain_models").mkdir(parents=True)
            (assets / "demo_models/tiny_q8.gguf").write_bytes(b"t")
            (assets / "demo_models/heavy_f16.gguf").write_bytes(b"h")
            (assets / "plain_models/ok.gguf").write_bytes(b"o")
            manifest = self.tier_manifest()
            args = self.tier_args(assets, root, full=False)
            args.models = "heavy_f16"
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, args, root / "reports")
            # The explicit selection bypasses the tier (heavy model runs) and
            # the unselected plain task drops out entirely.
            self.assertEqual([spec.key for spec in specs],
                             ["demo/demo/heavy_f16.gguf"])
            self.assertEqual(diagnostics["uncovered_assets"], [])
            self.assertEqual(diagnostics["missing_assets"], [])

    def test_models_filter_rejects_patterns_that_match_nothing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            (assets / "demo_models").mkdir(parents=True)
            (assets / "demo_models/tiny_q8.gguf").write_bytes(b"t")
            args = self.tier_args(assets, root, full=False)
            args.models = "tiny_q8,does-not-exist"
            with self.assertRaisesRegex(ValueError, "does-not-exist"):
                VALIDATE_ALL.expand_specs(self.tier_manifest(), args,
                                          root / "reports")

    def test_models_filter_runs_matching_bundle_scenario(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            (assets / "bundle_models").mkdir(parents=True)
            for name in ("dino_q8.gguf", "dino_f16.gguf"):
                (assets / f"bundle_models/{name}").write_bytes(b"m")
            manifest = {
                "schema":
                    1,
                "tasks": ["bundle"],
                "scenarios": [
                    {
                        "id": "bundle-coarse-q8",
                        "task": "bundle",
                        "covered_globs": ["bundle_models/dino_q8.gguf"],
                        "executable": "binary:probe",
                        "env": {},
                        "accuracy_gate": "bundle",
                    },
                    {
                        "id": "bundle-coarse-f16",
                        "task": "bundle",
                        "covered_globs": ["bundle_models/dino_f16.gguf"],
                        "executable": "binary:probe",
                        "env": {},
                        "accuracy_gate": "bundle",
                    },
                ],
            }
            args = self.tier_args(assets, root, full=False)
            args.models = "bundle-coarse-q8"
            specs, _ = VALIDATE_ALL.expand_specs(manifest, args,
                                                 root / "reports")
            self.assertEqual([spec.key for spec in specs],
                             ["bundle/bundle-coarse-q8/bundle-coarse-q8"])

    def test_catalog_selection_prefetches_named_models_and_dependencies(self):

        def row(task, relative):
            return {
                "task": task,
                "relative_path": relative,
                "url": f"https://example.invalid/{relative}",
                "sha256": "a" * 64,
                "size_bytes": 1,
            }

        output = "\n".join(
            json.dumps(item) for item in (
                row("yolo", "yolo_models/yolo26n-obb-q8_0.gguf"),
                row("yolo", "yolo_models/yolo26l-cls-f32.gguf"),
                # A shared catalog owner may describe the selected physical file.
                row("reid", "yolo_models/yolo26n-obb-q8_0.gguf"),
                row("reid", "yolo_models/yolo26l-cls-f32.gguf"),
            ))
        selection = {
            "*/yolo26n-obb-q8_0.gguf",
        }
        assets = VALIDATE_ALL.parse_catalog_output(
            output, {"yolo"},
            dependency_patterns=selection,
            task_selection={"yolo": selection})
        self.assertEqual({str(asset.relative_path) for asset in assets},
                         {"yolo_models/yolo26n-obb-q8_0.gguf"})
        with self.assertRaisesRegex(ValueError, "matched no catalog rows"):
            VALIDATE_ALL.parse_catalog_output(
                output, {"yolo"}, task_selection={"yolo": {"*/nothing"}})

    def test_load_catalog_explicit_model_excludes_unrelated_task_models(self):

        def row(task, relative):
            return {
                "task": task,
                "relative_path": relative,
                "url": f"https://example.invalid/{relative}",
                "sha256": "a" * 64,
                "size_bytes": 1,
            }

        output = "\n".join(
            json.dumps(item) for item in (
                row("demo", "demo_models/selected.gguf"),
                row("demo", "demo_models/sibling.gguf"),
                row("other", "shared_models/common.gguf"),
                row("other", "other_models/unrelated.gguf"),
            ))
        manifest = {
            "tasks": ["demo", "other"],
            "scenarios": [
                {
                    "id": "demo-selected",
                    "task": "demo",
                    "owned_globs": ["demo_models/selected.gguf"],
                    "required_globs": ["shared_models/common.gguf"],
                    "for_each_model": True
                },
                {
                    "id": "demo-sibling",
                    "task": "demo",
                    "owned_globs": ["demo_models/sibling.gguf"],
                    "for_each_model": True
                },
                {
                    "id": "other",
                    "task": "other",
                    "owned_globs": ["other_models/unrelated.gguf"],
                    "for_each_model": True
                },
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "test_catalog_dump_urls"
            binary.touch()
            args = SimpleNamespace(catalog_binary=binary,
                                   build=root,
                                   models="selected",
                                   full=False)
            completed = SimpleNamespace(returncode=0, stdout=output, stderr="")
            with mock.patch.object(VALIDATE_ALL.subprocess,
                                   "run",
                                   return_value=completed):
                assets = VALIDATE_ALL.load_model_catalog(
                    args, manifest, {"demo"})
        self.assertEqual(
            {str(asset.relative_path) for asset in assets},
            {"demo_models/selected.gguf", "shared_models/common.gguf"})

    def test_bundle_partial_selection_prefetches_fixed_dependencies(self):
        manifest = {
            "tasks": ["ocr"],
            "scenarios": [{
                "id":
                    "ocr-layout-regions-f32",
                "task":
                    "ocr",
                "covered_globs": ["ocr_models/pplcnet-layout-f32.gguf"],
                "required_globs": [
                    "ocr_models/ppocr-det-ch-f32.gguf",
                    "ocr_models/ppocr-rec-ch-f32.gguf",
                ],
            }],
        }
        selection = VALIDATE_ALL.model_selection_globs(manifest, {"ocr"},
                                                       ["pplcnet-layout-f32"])
        self.assertEqual(selection, {
            "ocr_models/ppocr-det-ch-f32.gguf",
            "ocr_models/ppocr-rec-ch-f32.gguf",
        })

    def test_input_assets_shrink_to_declared_selected_scenarios(self):

        def input_row(asset_id):
            return {
                "id": asset_id,
                "tasks": ["ocr"],
                "relative_path": f"fixtures/{asset_id}.npy",
                "url": f"https://example.invalid/{asset_id}.npy",
                "sha256": "a" * 64,
                "size_bytes": 1,
            }

        manifest = {
            "tasks": ["ocr"],
            "scenarios": [
                {
                    "id": "layout",
                    "task": "ocr",
                    "input_ids": ["layout"]
                },
                {
                    "id": "regions",
                    "task": "ocr",
                    "input_ids": ["regions"]
                },
            ],
            "input_assets": [input_row("layout"),
                             input_row("regions")],
        }
        assets = VALIDATE_ALL.parse_input_assets(manifest, {"ocr"}, {"layout"})
        self.assertEqual([asset.asset_id for asset in assets], ["layout"])
        manifest["input_assets"][0]["tasks"] = ["dfine"]
        with self.assertRaisesRegex(ValueError, "omits the consuming task"):
            VALIDATE_ALL.parse_input_assets(manifest, {"ocr"}, {"layout"})
        # Explicit dependencies also remain checked beside legacy scenarios.
        del manifest["scenarios"][1]["input_ids"]
        with self.assertRaisesRegex(ValueError, "omits the consuming task"):
            VALIDATE_ALL.parse_input_assets(manifest, {"ocr"})

    def test_registered_input_assets_cover_every_consuming_task(self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        inputs = {asset["id"]: asset for asset in manifest["input_assets"]}
        for scenario in manifest["scenarios"]:
            for asset_id in scenario.get("input_ids", []):
                with self.subTest(scenario=scenario["id"], asset=asset_id):
                    self.assertIn(asset_id, inputs)
                    self.assertIn(scenario["task"], inputs[asset_id]["tasks"])

    def test_legacy_task_does_not_expand_other_task_inputs(self):

        def row(asset_id, task):
            return {
                "id": asset_id,
                "tasks": [task],
                "relative_path": asset_id,
                "size_bytes": 1,
                "url": f"https://example.invalid/{asset_id}",
                "sha256": "a" * 64
            }

        manifest = {
            "scenarios": [{
                "id": "scoped",
                "task": "a",
                "input_ids": ["needed"]
            }, {
                "id": "legacy",
                "task": "b"
            }],
            "input_assets": [
                row("needed", "a"),
                row("menu-only", "a"),
                row("legacy-input", "b")
            ],
        }
        assets = VALIDATE_ALL.parse_input_assets(manifest, {"a", "b"})
        self.assertEqual({asset.asset_id for asset in assets},
                         {"needed", "legacy-input"})

    def test_input_assets_keep_task_fallback_for_legacy_scenarios(self):
        manifest = {
            "tasks": ["ocr"],
            "scenarios": [{
                "id": "legacy",
                "task": "ocr"
            }],
            "input_assets": [{
                "id": "fixture",
                "tasks": ["ocr"],
                "relative_path": "fixtures/input.npy",
                "url": "https://example.invalid/input.npy",
                "sha256": "a" * 64,
                "size_bytes": 1,
            }],
        }
        assets = VALIDATE_ALL.parse_input_assets(manifest, {"ocr"}, {"legacy"})
        self.assertEqual([asset.asset_id for asset in assets], ["fixture"])

    def test_sample_catalog_addresses_renamed_assets_canonically(self):
        """The compiled catalog is the URL source of truth for GUI and probes
        alike. The release tag was renamed server-side and GitHub does not
        redirect a renamed tag, so the pre-rename endpoint answers 404: a row
        that still named it would turn a healthy cache into a download
        failure. Every scene row must agree with the group directory it
        downloads into."""
        path = (REPO_ROOT / "core/AICore") / "data" / "sample_assets.json"
        catalog = json.loads(path.read_text(encoding="utf-8"))
        scenes = [
            row for row in catalog["assets"]
            if "multi_view_recon_test_data" in row["relative_path"]
        ]
        self.assertTrue(scenes)
        for row in scenes:
            with self.subTest(asset=row["id"]):
                self.assertIn("/multi_view_recon_test_data/", row["url"])
                self.assertEqual(
                    Path(row["url"]).name,
                    Path(row["relative_path"]).name)

    def test_light_yolo_matrix_receives_light_model_globs(self):
        assets = Path.home() / "cloudViewer_data" / "extract"
        models = assets / "yolo_models"
        if not models.is_dir():
            self.skipTest("local AICore assets are not installed")
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        args = SimpleNamespace(tasks="yolo",
                               assets=assets,
                               repo=MODULE_PATH.parents[3],
                               build=MODULE_PATH.parents[3] / "build_app",
                               backend="cuda",
                               image="image",
                               image2="image2",
                               face_image="face",
                               sam_image="sam",
                               yolo_image="yolo",
                               threads=1,
                               warmup_runs=1,
                               inference_runs=1,
                               trellis_steps=1,
                               gpu_idle_timeout=60.0,
                               full=False)
        specs, _ = VALIDATE_ALL.expand_specs(manifest, args,
                                             args.build / "Testing")
        matrix = [spec for spec in specs if spec.scenario_id == "yolo"]
        self.assertEqual(len(matrix), 1)
        command = " ".join(matrix[0].command)
        self.assertIn("--model-globs", command)
        self.assertIn("yolo26n-q8_0.gguf", command)
        self.assertNotIn("yolo26x", command)  # heavy scales stay out
        # full tier passes the complete covered glob instead
        args.full = True
        specs, _ = VALIDATE_ALL.expand_specs(manifest, args,
                                             args.build / "Testing")
        matrix = [spec for spec in specs if spec.scenario_id == "yolo"]
        self.assertIn("yolo*.gguf", " ".join(matrix[0].command))

    def test_local_only_scenario_is_optional_when_bundle_is_unpublished(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            models = assets / "demo_models"
            models.mkdir(parents=True)
            (models / "published_q8.gguf").write_bytes(b"published")
            manifest = {
                "schema":
                    1,
                "tasks": ["demo"],
                "scenarios": [
                    {
                        "id": "demo-local-f16",
                        "task": "demo",
                        "local_only": True,
                        "covered_globs": ["demo_models/unpublished_f16.gguf"],
                        "executable": "binary:probe",
                        "env": {},
                        "accuracy_gate": "developer-local bundle",
                    },
                    {
                        "id": "demo-published-q8",
                        "task": "demo",
                        "covered_globs": ["demo_models/published_q8.gguf"],
                        "executable": "binary:probe",
                        "env": {},
                        "accuracy_gate": "published bundle",
                    },
                ],
            }
            args = SimpleNamespace(
                tasks="",
                assets=assets,
                repo=root,
                build=root / "build",
                backend="cpu",
                image="image",
                image2="image2",
                face_image="face",
                sam_image="sam",
                yolo_image="yolo",
                threads=1,
                warmup_runs=1,
                inference_runs=1,
                trellis_steps=1,
                gpu_idle_timeout=60.0,
            )
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, args, root / "reports")
            self.assertEqual([spec.scenario_id for spec in specs],
                             ["demo-published-q8"])
            self.assertEqual(diagnostics["missing_assets"], [])
            self.assertEqual(diagnostics["uncovered_assets"], [])
            self.assertEqual(len(diagnostics["local_only_scenarios"]), 1)

    def test_complete_manifest_expands_installed_yolo_text_towers(self):
        assets = Path.home() / "cloudViewer_data" / "extract"
        models = assets / "yolo_models"
        if not models.is_dir():
            self.skipTest("local AICore assets are not installed")
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        args = SimpleNamespace(
            tasks="yolo",
            assets=assets,
            repo=MODULE_PATH.parents[3],
            build=MODULE_PATH.parents[3] / "build_app",
            backend="cuda",
            image="image",
            image2="image2",
            face_image="face",
            sam_image="sam",
            yolo_image="yolo",
            threads=1,
            warmup_runs=1,
            inference_runs=1,
            trellis_steps=1,
            gpu_idle_timeout=60.0,
        )
        specs, diagnostics = VALIDATE_ALL.expand_specs(manifest, args,
                                                       args.build / "Testing")
        expected = {
            path.name
            for path in models.glob("*.gguf")
            if path.name.startswith(("clip-", "mobileclip", "mclip-"))
        }
        expanded = {
            spec.model_id
            for spec in specs
            if spec.scenario_id.startswith("yolo-text-")
        }
        self.assertEqual(expanded, expected)
        self.assertEqual(diagnostics["uncovered_assets"], [])

    # ------------------------------------------------------------------
    # VRAM gate: estimate, fail-open, skip row synthesis, reporting
    # ------------------------------------------------------------------

    @staticmethod
    def make_spec(tmp, **overrides):
        model = Path(tmp) / "demo_models/model.gguf"
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b"x" * (16 * 1024 * 1024))  # 16 MiB
        fields = {
            "scenario_id": "demo",
            "task": "demo",
            "model_id": "model.gguf",
            "model_paths": (model,),
            "command": ("probe",),
            "env": {},
            "accuracy_gate": "demo",
            "metric_parser": "generic",
            "fingerprint_policy": "exact",
            "require_fingerprint": True,
            "report_path": Path(tmp) / "probe.json",
        }
        fields.update(overrides)
        return VALIDATE_ALL.RunSpec(**fields)

    @staticmethod
    def gate_args(backend="cuda", overhead=1024.0):
        return SimpleNamespace(backend=backend, vram_overhead_mib=overhead)

    def test_vram_estimate_prefers_declared_value_over_model_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            declared = self.make_spec(temp, vram_estimate_mib=8192.0)
            self.assertEqual(
                VALIDATE_ALL.estimate_spec_vram_mib(declared, 1024.0), 8192.0)
            derived = self.make_spec(temp, vram_overhead_mib=512.0)
            self.assertAlmostEqual(
                VALIDATE_ALL.estimate_spec_vram_mib(derived, 1024.0),
                16.0 + 512.0)
            # Scenario without an override falls back to the runner default.
            defaulted = self.make_spec(temp)
            self.assertAlmostEqual(
                VALIDATE_ALL.estimate_spec_vram_mib(defaulted, 2048.0),
                16.0 + 2048.0)

    def test_vram_gate_fails_open_without_nvidia_smi(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = self.make_spec(temp)
            original = VALIDATE_ALL.command_output
            VALIDATE_ALL.command_output = lambda command: ""
            try:
                self.assertIsNone(
                    VALIDATE_ALL.vram_gate_decision(spec, self.gate_args()))
            finally:
                VALIDATE_ALL.command_output = original

    def test_vram_gate_skips_only_when_need_exceeds_free(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = self.make_spec(temp)
            original = VALIDATE_ALL.command_output
            VALIDATE_ALL.command_output = lambda command: "2048\n"  # MiB
            try:
                gate = VALIDATE_ALL.vram_gate_decision(
                    spec, self.gate_args(overhead=256.0))
                self.assertIsNone(gate)  # 16 + 256 fits in 2048
                gate = VALIDATE_ALL.vram_gate_decision(
                    spec, self.gate_args(overhead=512.0))
                self.assertIsNone(gate)  # 16 + 512 still fits
            finally:
                VALIDATE_ALL.command_output = original
            VALIDATE_ALL.command_output = lambda command: "1024\n"
            try:
                gate = VALIDATE_ALL.vram_gate_decision(
                    spec, self.gate_args(overhead=4096.0))
                self.assertIsNotNone(gate)
                self.assertAlmostEqual(gate["needed_mib"], 16.0 + 4096.0)
                self.assertAlmostEqual(gate["free_mib"], 1024.0)
            finally:
                VALIDATE_ALL.command_output = original

    def test_vram_gate_never_runs_on_cpu_backend(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = self.make_spec(temp)
            original = VALIDATE_ALL.command_output
            VALIDATE_ALL.command_output = lambda command: "64\n"
            try:
                self.assertIsNone(
                    VALIDATE_ALL.vram_gate_decision(
                        spec, self.gate_args(backend="cpu")))
            finally:
                VALIDATE_ALL.command_output = original

    def test_vram_skipped_row_reports_need_free_and_keeps_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = self.make_spec(temp)
            row = VALIDATE_ALL.vram_skipped_row(spec, {
                "needed_mib": 9000.0,
                "free_mib": 4000.0
            })
            self.assertEqual(row["status"], "vram_skipped")
            self.assertEqual(row["return_codes"], [])
            self.assertEqual(len(row["model_assets"]), 1)
            self.assertAlmostEqual(row["metrics"]["vram_needed_mib"], 9000.0)
            self.assertIn("9000", row["error_summary"])
            self.assertIn("4000", row["error_summary"])

    def test_vram_budget_reserves_and_releases(self):
        original = VALIDATE_ALL.command_output
        VALIDATE_ALL.command_output = lambda command: "8000\n"
        try:
            budget = VALIDATE_ALL.VramBudget(8000.0)
            gate, reserved = budget.admit(5000.0)
            self.assertIsNone(gate)
            self.assertEqual(reserved, 5000.0)
            self.assertEqual(budget.reserved_mib, 5000.0)
            budget.release(reserved)
            self.assertEqual(budget.reserved_mib, 0.0)
            gate, reserved = budget.admit(5000.0)
            self.assertIsNone(gate)
            budget.release(reserved)
            self.assertEqual(budget.reserved_mib, 0.0)
        finally:
            VALIDATE_ALL.command_output = original

    def test_vram_budget_skips_row_larger_than_the_gpu(self):
        original = VALIDATE_ALL.command_output
        VALIDATE_ALL.command_output = lambda command: "8000\n"
        try:
            budget = VALIDATE_ALL.VramBudget(8000.0)
            gate, reserved = budget.admit(9000.0)
            self.assertEqual(gate, {"needed_mib": 9000.0, "free_mib": 8000.0})
            self.assertEqual(reserved, 0.0)
            self.assertEqual(budget.reserved_mib, 0.0)
        finally:
            VALIDATE_ALL.command_output = original

    def test_vram_budget_queues_peer_until_release(self):
        original = VALIDATE_ALL.command_output
        VALIDATE_ALL.command_output = lambda command: "8000\n"
        try:
            budget = VALIDATE_ALL.VramBudget(8000.0)
            _, first = budget.admit(5000.0)
            outcome = []
            peer = threading.Thread(
                target=lambda: outcome.append(budget.admit(5000.0)))
            peer.start()
            peer.join(timeout=0.3)
            # The peer must queue for the reservation, not skip or over-admit.
            self.assertTrue(peer.is_alive())
            self.assertEqual(outcome, [])
            budget.release(first)
            peer.join(timeout=5.0)
            self.assertFalse(peer.is_alive())
            gate, reserved = outcome[0]
            self.assertIsNone(gate)
            self.assertEqual(reserved, 5000.0)
            budget.release(reserved)
            self.assertEqual(budget.reserved_mib, 0.0)
        finally:
            VALIDATE_ALL.command_output = original

    def test_vram_budget_fails_open_without_capacity(self):
        budget = VALIDATE_ALL.VramBudget(None)
        gate, reserved = budget.admit(99999.0)
        self.assertIsNone(gate)
        self.assertEqual(reserved, 0.0)
        budget.release(reserved)
        self.assertEqual(budget.reserved_mib, 0.0)

    def test_vram_budget_skips_on_external_pressure_when_idle(self):
        original = VALIDATE_ALL.command_output
        VALIDATE_ALL.command_output = lambda command: "2000\n"
        try:
            budget = VALIDATE_ALL.VramBudget(8000.0)
            gate, reserved = budget.admit(5000.0)
            self.assertEqual(gate, {"needed_mib": 5000.0, "free_mib": 2000.0})
            self.assertEqual(reserved, 0.0)
        finally:
            VALIDATE_ALL.command_output = original

    def test_adaptive_jobs_clamps_to_card_capacity(self):
        with tempfile.TemporaryDirectory() as temp:
            heavy = self.make_spec(temp, vram_estimate_mib=9216.0)
            light = self.make_spec(temp, vram_estimate_mib=4096.0)
            specs = [heavy, light]
            # Worst unit = 9216 + 1024 = 10240 MiB. A 12 GiB card with
            # ~11000 MiB free fits exactly one such row -> serial.
            self.assertEqual(
                VALIDATE_ALL.adaptive_gpu_jobs(3, specs, 1024.0, 11000.0), 1)
            # A 24 GiB card with ~23000 MiB free fits two -> concurrency 2.
            self.assertEqual(
                VALIDATE_ALL.adaptive_gpu_jobs(3, specs, 1024.0, 23000.0), 2)
            # Never exceeds the requested concurrency even on a huge card.
            self.assertEqual(
                VALIDATE_ALL.adaptive_gpu_jobs(2, specs, 1024.0, 99000.0), 2)

    def test_adaptive_jobs_never_below_one_and_fails_open(self):
        with tempfile.TemporaryDirectory() as temp:
            heavy = self.make_spec(temp, vram_estimate_mib=9216.0)
            # Tiny free VRAM still yields a serial run, never zero jobs.
            self.assertEqual(
                VALIDATE_ALL.adaptive_gpu_jobs(3, [heavy], 1024.0, 4000.0), 1)
            # Unknown free VRAM (no nvidia-smi) fails open to requested.
            self.assertEqual(
                VALIDATE_ALL.adaptive_gpu_jobs(3, [heavy], 1024.0, None), 3)
            # No selected specs: nothing to size, keep requested.
            self.assertEqual(
                VALIDATE_ALL.adaptive_gpu_jobs(3, [], 1024.0, 11000.0), 3)
            # A serial request is untouched.
            self.assertEqual(
                VALIDATE_ALL.adaptive_gpu_jobs(1, [heavy], 1024.0, 11000.0), 1)

    def test_compare_report_ignores_vram_skipped_rows(self):
        row = {
            "key": "demo/demo/model.gguf",
            "model_assets": [],
            "metrics": {},
            "fingerprints": {},
            "fingerprint_policy": "exact",
            "status": "vram_skipped",
        }
        baseline = self.report([{
            **row,
            **{
                "status": "pass",
                "metrics": {
                    "inference_ms": 10.0
                }
            }
        }])
        current = self.report([row])
        self.assertEqual(
            VALIDATE_ALL.compare_report(current, baseline, 5.0, 3.0), [])

    def test_error_summary_extracts_probe_root_cause_lines(self):
        tail = "\n".join([
            "ggml_cuda_init: found 1 CUDA devices",
            "failed to load image: /data/missing.jpg",
            "",
            "FAIL /path/test.cpp:47: depth != nullptr",
            "FAIL /path/test.cpp:48: height > 0 && width > 0",
            '{"suite":"aicore-validation","valid_fields":0}',
            '"official_max_error": 0.0,',
            '"official_error_excess": 0.0,',
        ])
        summary = VALIDATE_ALL.extract_error_summary(tail)
        self.assertIn("failed to load image", summary)
        self.assertIn("FAIL /path/test.cpp:48", summary)
        self.assertNotIn("ggml_cuda_init", summary)
        self.assertNotIn("suite", summary)
        self.assertNotIn("official_", summary)

    def test_gpu_audit_failure_summary_distinguishes_waiting_from_failure(self):
        tail = "\n".join([
            "waiting for transient GPU activity: [42]",
            "Discarding GPU-overlapped sample [42]; audit: /tmp/sample.overlap-1.log",
            "GPU overlap persisted after 4 attempts: /tmp/sample.log",
        ])
        self.assertEqual(
            VALIDATE_ALL.extract_error_summary(tail),
            "GPU overlap persisted after 4 attempts: /tmp/sample.log")
        self.assertIn(
            "/tmp/idle.log",
            VALIDATE_ALL.extract_error_summary(
                "GPU preflight timed out with foreign compute activity; audit: /tmp/idle.log"
            ))

    def test_markdown_reports_totals_and_vram_section(self):
        report = self.report([
            {
                "key": "demo/demo/ok.gguf",
                "task": "demo",
                "scenario_id": "demo",
                "model_id": "ok.gguf",
                "model_assets": [],
                "accuracy_gate": "demo",
                "fingerprint_policy": "exact",
                "status": "pass",
                "return_codes": [0],
                "metrics": {
                    "e2e_ms": 1.0
                },
                "fingerprints": {},
                "error_summary": ""
            },
            {
                "key": "demo/demo/bad.gguf",
                "task": "demo",
                "scenario_id": "demo",
                "model_id": "bad.gguf",
                "model_assets": [],
                "accuracy_gate": "demo",
                "fingerprint_policy": "exact",
                "status": "fail",
                "return_codes": [1],
                "metrics": {},
                "fingerprints": {},
                "error_summary": "FAIL test.cpp:9: inference failed"
            },
            {
                "key": "demo/demo/huge.gguf",
                "task": "demo",
                "scenario_id": "demo",
                "model_id": "huge.gguf",
                "model_assets": [],
                "accuracy_gate": "demo",
                "fingerprint_policy": "exact",
                "status": "vram_skipped",
                "return_codes": [],
                "metrics": {
                    "vram_needed_mib": 18432.0,
                    "vram_free_mib": 11000.0
                },
                "fingerprints": {},
                "error_summary": "skipped before launch: estimated VRAM need "
                                 "18432 MiB exceeds 11000 MiB free (OOM guard)"
            },
        ])
        report["verdict"] = "INCOMPLETE"
        report["failures"] = ["demo/demo/bad.gguf: fail, return codes=[1]"]
        report["incomplete_reasons"] = [
            "vram insufficient: demo/demo/huge.gguf"
        ]
        report["coverage"] = {"models_by_task": {"demo": 1}}
        text = VALIDATE_ALL.render_markdown(report)
        self.assertIn("- total scenarios: **3**", text)
        self.assertIn("PASS **1**", text)
        self.assertIn("FAIL **1**", text)
        self.assertIn("VRAM-SKIP **1**", text)
        self.assertIn("pass rate: **33.3%**", text)
        self.assertIn("fail rate: **33.3%**", text)
        self.assertIn("skip rate: **33.3%**", text)
        self.assertIn("## Failure details", text)
        self.assertIn("FAIL test.cpp:9: inference failed", text)
        self.assertIn("## VRAM-gated skips", text)
        self.assertIn("| 18432 | 11000 |", text)
        self.assertIn("vram insufficient: demo/demo/huge.gguf", text)
        self.assertIn("█", text)  # distribution bars present

    # ------------------------------------------------------------------
    # relation: manifest consumers for every catalog model
    # ------------------------------------------------------------------

    REPO = MODULE_PATH.parents[3]

    @classmethod
    def relation_catalog_files(cls):
        source = (cls.REPO / "core/AICore/src/tasks/relation/"
                  "model_catalog.cpp").read_text(encoding="utf-8")
        names = re.findall(r'^\s*\{"([^"]+\.(?:gguf|json))",\s*$', source,
                           re.MULTILINE)
        return names

    @staticmethod
    def relation_args(assets, root, full):
        return SimpleNamespace(tasks="relation",
                               assets=assets,
                               repo=root,
                               build=root / "build",
                               backend="cpu",
                               image="image",
                               image2="image2",
                               face_image="face",
                               sam_image="sam",
                               yolo_image="yolo",
                               threads=1,
                               warmup_runs=1,
                               inference_runs=1,
                               trellis_steps=1,
                               gpu_idle_timeout=60.0,
                               full=full)

    def expand_relation(self, full):
        names = self.relation_catalog_files()
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            (assets / "relation_models").mkdir(parents=True)
            for name in names:
                (assets / "relation_models" / name).write_bytes(b"x")
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, self.relation_args(assets, root, full),
                root / "reports")
        return names, specs, diagnostics

    def test_relation_catalog_has_twenty_five_published_entries(self):
        names = self.relation_catalog_files()
        self.assertEqual(len(names), 25)
        self.assertEqual(
            len([n for n in names if n.startswith("relsgg-convnext-")]), 12)

    def test_relation_manifest_consumes_every_catalog_model_in_full_matrix(
            self):
        names, specs, diagnostics = self.expand_relation(full=True)
        self.assertEqual(diagnostics["missing_assets"], [])
        self.assertEqual(diagnostics["uncovered_assets"], [])
        for name in names:
            if name.endswith("-text-student-f32.gguf") or \
                    name.endswith("tokenizer.json"):
                continue
            plain = {s.scenario_id for s in specs if s.model_id == name}
            self.assertIn("relation-" + name[len("relsgg-"):-len(".gguf")],
                          plain, name)
            self.assertIn(
                "relation-" + name[len("relsgg-"):-len(".gguf")] + "-default",
                plain, name)

    def test_relation_convnext_rows_mirror_vit_storage_gates_and_tiering(self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        rows = {s["id"]: s for s in manifest["scenarios"]}
        for size in ("tiny", "small", "base", "large"):
            for quant in ("f16", "f32", "q8_0"):
                for suffix in ("", "-default"):
                    row = rows[f"relation-convnext-{size}-{quant}{suffix}"]
                    ref = rows[f"relation-vitb16-{quant}{suffix}"]
                    name = f"relation_models/relsgg-convnext-{size}-{quant}.gguf"
                    self.assertEqual(row["owned_globs"], [name])
                    self.assertEqual(row["model_glob"], name)
                    self.assertTrue(row["for_each_model"])
                    self.assertEqual(row["light"], ref["light"])
                    self.assertEqual(row["args"], ref["args"])
                    self.assertEqual(row["accuracy"], ref["accuracy"])

    def test_relation_light_tier_runs_default_rows_for_all_twelve_convnext(
            self):
        names, specs, diagnostics = self.expand_relation(full=False)
        self.assertEqual(diagnostics["missing_assets"], [])
        self.assertEqual(diagnostics["uncovered_assets"], [])
        convnext = {n for n in names if n.startswith("relsgg-convnext-")}
        light = {
            s.model_id
            for s in specs
            if s.scenario_id.startswith("relation-convnext-")
        }
        self.assertEqual(light, convnext)
        self.assertTrue(
            all(
                s.scenario_id.endswith("-default")
                for s in specs
                if s.scenario_id.startswith("relation-convnext-")))
        # Plugin-only tracker tests belong to the plugin's own CTest gate.
        self.assertFalse(
            [s for s in specs if s.scenario_id.startswith("relation-temporal")])

    def test_relation_numeric_matrix_does_not_depend_on_plugin_tests(self):
        _, specs, diagnostics = self.expand_relation(full=True)
        self.assertEqual(diagnostics["missing_assets"], [])
        self.assertEqual(diagnostics["uncovered_assets"], [])
        for spec in specs:
            self.assertFalse(spec.scenario_id.startswith("relation-temporal"))
            self.assertTrue(spec.model_paths, spec.key)
            self.assertFalse(
                any("test_relate_temporal" in str(arg) or
                    "qRelateAnything" in str(arg)
                    for arg in spec.command), spec.key)

    def test_find_binary_searches_plugin_test_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            build = Path(temp)
            folder = build / "bin" / "plugin_test"
            folder.mkdir(parents=True)
            (folder / "test_relate_temporal").write_bytes(b"")
            self.assertEqual(
                VALIDATE_ALL.find_binary(build, "test_relate_temporal"),
                (folder / "test_relate_temporal").resolve())

    @unittest.skipUnless(sys.platform == "linux",
                         "Linux descendant-state audit")
    def test_timeout_stops_native_children_before_the_next_attempt(self):
        import ctypes
        import signal

        libc = ctypes.CDLL(None, use_errno=True)
        previous = ctypes.c_int()
        self.assertEqual(libc.prctl(37, ctypes.byref(previous), 0, 0, 0), 0)
        self.assertEqual(libc.prctl(36, 1, 0, 0, 0), 0)
        self.addCleanup(libc.prctl, 36, previous.value, 0, 0, 0)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            child_pid = root / "child.pid"
            child = ("import os,time; from pathlib import Path; "
                     f"Path({str(child_pid)!r}).write_text(str(os.getpid())); "
                     "time.sleep(30)")
            # Leave reaping to this subreaper; p.wait() could consume the
            # child's exit status before the adapter receives SIGKILL.
            adapter = (
                "import subprocess,sys,time; "
                f"p=subprocess.Popen([sys.executable,'-c',{child!r}]); "
                "print('native child started',flush=True); time.sleep(30)")
            spec = self.make_spec(temp,
                                  command=(sys.executable, "-c", adapter),
                                  report_path=root / "probe.json")
            args = SimpleNamespace(repo=root, build=root, timeout=2, threads=1)
            pid = None
            try:
                started = time.monotonic()
                attempt = VALIDATE_ALL.run_attempt(spec, args)
                self.assertEqual(attempt.returncode, 124)
                self.assertIn("native child started", attempt.output_tail)
                self.assertIn("TIMEOUT", attempt.output_tail)
                self.assertLess(time.monotonic() - started, 10)
                pid = int(child_pid.read_text())
                # Own and reap the deliberately killed fixture instead of
                # leaking its exit status to an enclosing test supervisor.
                deadline = time.monotonic() + 1
                while True:
                    reaped, status = os.waitpid(pid, os.WNOHANG)
                    if reaped or time.monotonic() >= deadline:
                        break
                    time.sleep(0.01)
                self.assertEqual(reaped, pid)
                pid = None
                self.assertTrue(os.WIFSIGNALED(status))
                self.assertEqual(os.WTERMSIG(status), signal.SIGKILL)
            finally:
                if pid is None and child_pid.exists():
                    pid = int(child_pid.read_text())
                if pid is not None:
                    try:
                        reaped, _ = os.waitpid(pid, os.WNOHANG)
                        if not reaped:
                            os.kill(pid, signal.SIGKILL)
                            os.waitpid(pid, 0)
                    except ChildProcessError:
                        pass

    def test_timeout_uses_windows_owned_process_tree_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = self.make_spec(temp,
                                  command=("adapter.exe",),
                                  report_path=root / "probe.json")
            args = SimpleNamespace(repo=root, build=root, timeout=2, threads=1)
            process = mock.MagicMock(pid=1234)
            process.__enter__.return_value = process
            process.communicate.side_effect = [
                subprocess.TimeoutExpired("adapter.exe", 2),
                ("partial log", None)
            ]
            with mock.patch.object(VALIDATE_ALL, "is_windows", return_value=True), \
                    mock.patch.object(VALIDATE_ALL, "runtime_env", return_value={}), \
                    mock.patch.object(VALIDATE_ALL.subprocess, "Popen", return_value=process), \
                    mock.patch.object(VALIDATE_ALL.subprocess, "run") as cleanup:
                attempt = VALIDATE_ALL.run_attempt(spec, args)
            self.assertEqual(attempt.returncode, 124)
            self.assertEqual(cleanup.call_args.args[0],
                             ["taskkill", "/PID", "1234", "/T", "/F"])
            self.assertTrue(cleanup.call_args.kwargs["check"])

    def test_missing_probe_executable_is_a_row_failure_not_a_crash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = self.make_spec(temp,
                                  command=(str(root / "absent_probe"),),
                                  report_path=root / "probe.json")
            args = SimpleNamespace(repo=root, build=root, timeout=5, threads=1)
            attempt = VALIDATE_ALL.run_attempt(spec, args)
            self.assertEqual(attempt.returncode, 127)
            self.assertIn("cannot execute probe", attempt.output_tail)


class WeVisOneManifestRowTests(unittest.TestCase):
    """wevisone catalog <-> manifest contract: every published gguf has an
    inference consumer in the full matrix, the light tier keeps only the
    recommended-set anchors, and the parity rows carry the upstream
    reference / GT decode_masks / batch tokens."""

    REPO = MODULE_PATH.parents[3]
    TASKS = ("detection", "referring", "point", "count_box", "count_point",
             "ocr", "ocr_grounding", "segmentation", "matting", "visual_prompt",
             "freeform")

    @classmethod
    def catalog_files(cls):
        source = (cls.REPO / "core/AICore/src/tasks/wevisone/"
                  "wevisone_model_catalog.cpp").read_text(encoding="utf-8")
        return re.findall(r'^\s*\{"([^"]+\.gguf)",\s*$', source, re.MULTILINE)

    @staticmethod
    def wevisone_args(assets, root, full, models=""):
        return SimpleNamespace(
            tasks="wevisone",
            assets=assets,
            repo=root,
            build=root / "build",
            backend="cuda",
            image="image",
            image2="image2",
            face_image="face",
            sam_image="sam",
            yolo_image="yolo",
            threads=1,
            warmup_runs=1,
            inference_runs=1,
            trellis_steps=1,
            gpu_idle_timeout=60.0,
            full=full,
            models=models,
            references={"wevisone_upstream": str(root / "ref")})

    def expand(self, full, models=""):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        names = self.catalog_files()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "assets"
            (assets / "wevisone_models").mkdir(parents=True)
            for name in names:
                (assets / "wevisone_models" / name).write_bytes(b"fixture")
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, self.wevisone_args(assets, root, full, models),
                root / "reports")
        return names, specs, diagnostics

    def test_catalog_has_twelve_published_entries(self):
        names = self.catalog_files()
        self.assertEqual(len(names), 12)
        self.assertEqual(
            len([n for n in names if n.startswith("wevisone-vlm-")]), 6)
        self.assertEqual(len([n for n in names if n.startswith("mmproj-")]), 2)
        self.assertEqual(
            len([n for n in names if n.startswith("wevisone-mask-decoder-")]),
            4)

    def test_full_matrix_consumes_every_catalog_model(self):
        names, specs, diagnostics = self.expand(full=True)
        self.assertEqual(diagnostics["missing_assets"], [])
        self.assertEqual(diagnostics["uncovered_assets"], [])
        # 2 light anchors + 66 task/tier/family parity rows + 2 decoder-f16
        # owners + 2 GT decode_masks rows + 2 batch rows.
        self.assertEqual(len(specs), 74)
        for name in names:
            consumers = [
                s for s in specs if any(p.name == name for p in s.model_paths)
            ]
            self.assertTrue(consumers, name)
            for spec in consumers:
                self.assertEqual(
                    Path(spec.command[0]).stem, "test_wevisone_probe")

    def test_light_tier_keeps_only_the_recommended_set_anchors(self):
        _, specs, diagnostics = self.expand(full=False)
        self.assertEqual(diagnostics["missing_assets"], [])
        self.assertEqual(diagnostics["uncovered_assets"], [])
        self.assertEqual(
            {s.scenario_id for s in specs},
            {"wevisone-detection-2b-q8_0", "wevisone-matting-2b-q8_0"})
        for spec in specs:
            self.assertNotIn("--upstream-dir", spec.command)

    def test_parity_rows_carry_upstream_gt_and_batch_tokens(self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        rows = {
            s["id"]: s for s in manifest["scenarios"] if s["task"] == "wevisone"
        }
        upstream = [r for r in rows.values() if not r.get("light")]
        self.assertEqual(len(upstream), 72)
        for row in upstream:
            self.assertIn("{reference:wevisone_upstream}", row["args"])
            self.assertEqual(row["accuracy"]["reference"],
                             "upstream_wevisone_cli")
        for family in ("2b", "4b"):
            for precision in ("f16", "q8_0", "q4_K_M"):
                for task in self.TASKS:
                    self.assertIn(
                        f"wevisone-{task}-{family}-{precision}-upstream", rows)
            gt = rows[f"wevisone-matting-{family}-f16-gt-upstream"]["args"]
            self.assertIn("--response", gt)
            self.assertIn("--gt-boxes", gt)
            self.assertIn("--prompt", gt)
            batch = rows[f"wevisone-detection-{family}-q8_0-batch-upstream"][
                "args"]
            self.assertIn("--image2", batch)
            decoder = rows[
                f"wevisone-segmentation-{family}-f16-decoder-f16-upstream"]
            self.assertIn(
                f"wevisone_models/wevisone-mask-decoder-"
                f"{family}-f16.gguf", decoder["owned_globs"])

    def test_models_selection_narrows_to_one_vlm(self):
        _, specs, _ = self.expand(full=False,
                                  models="wevisone-vlm-4b-q4_K_M.gguf")
        self.assertTrue(specs)
        for spec in specs:
            self.assertIn("wevisone-vlm-4b-q4_K_M.gguf", " ".join(spec.command))

    def test_generation_coordinate_gate_and_gt_strict_gate(self):
        # Generation parity is coordinate-aware: labels/OCR/structure/count
        # exact (upstream_text_match) plus a coordinate-bin band, NOT a strict
        # pixel box band (a cross-ggml bin flip legitimately moves the box and
        # the matte edge). GT-conditioned rows isolate the decoder and keep
        # the strict pixel box + matte bands.
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        rows = [s for s in manifest["scenarios"] if s["task"] == "wevisone"]

        def checks(row):
            return {
                c["metric"]: (c["op"], c["value"])
                for c in row["accuracy"]["checks"]
            }

        gen = gt = 0
        for row in rows:
            if row.get("light") or not row["accuracy"]["checks"]:
                continue
            ck = checks(row)
            is_gt = "--response" in row["args"]
            if is_gt:
                gt += 1
                self.assertEqual(ck["upstream_box_max_delta_px"], ("<=", 0.05))
                self.assertEqual(ck["upstream_matte_max_delta"], ("<=", 0.05))
                self.assertEqual(ck["upstream_text_match"], ("==", 1))
                self.assertNotIn("upstream_coord_max_bin_delta", ck)
            else:
                gen += 1
                self.assertEqual(ck["upstream_coord_max_bin_delta"], ("<=", 2))
                self.assertEqual(ck["upstream_text_match"], ("==", 1))
                self.assertNotIn("upstream_box_max_delta_px", ck)
                self.assertNotIn("upstream_matte_max_delta", ck)
                if "--image2" in row["args"]:
                    self.assertEqual(ck["batch_coord_max_bin_delta"], ("<=", 2))
                    self.assertEqual(ck["batch_text_match"], ("==", 1))
                    self.assertNotIn("batch_box_max_delta_px", ck)
                # Matte-producing generation rows still require the matte
                # structurally; the numeric band is conditional in the probe.
                task = row["args"][row["args"].index("--task") + 1]
                if task in ("matting", "segmentation"):
                    self.assertIn("matte_count",
                                  row["accuracy"]["require_metrics"])
        self.assertEqual(gen, 70)
        self.assertEqual(gt, 2)


class RmbgReleaseReferenceManifestTests(unittest.TestCase):

    def test_supported_release_variants_use_pinned_birefnet_accuracy_owner(
            self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        rows = {
            row["id"]: row
            for row in manifest["scenarios"]
            if row["task"] == "rmbg"
        }
        owner = rows["rmbg-release-variants-birefnet"]
        inputs = VALIDATE_ALL.parse_input_assets(manifest, {"rmbg"}, {
            "rmbg",
            "rmbg-strict",
            "rmbg-release-variants-birefnet",
            "rmbg-release-variants-birefnet-strict",
        })
        self.assertEqual({asset.asset_id for asset in inputs},
                         {"objects-detection-samples"})
        self.assertTrue(owner["for_each_model"])
        self.assertEqual(owner["model_glob"], [
            "rmbg_models/rmbg_f*.gguf",
            "rmbg_models/rmbg_q8_corrected.gguf",
        ])
        self.assertIn("{repo}/core/AICore/tests/rmbg/probe_rmbg_birefnet.py",
                      owner["args"])
        self.assertNotIn(
            "{assets}/framework_references/bria-rmbg-2.0-xanylabeling.onnx",
            owner["args"])
        self.assertEqual(owner["accuracy"]["reference"], "upstream")
        self.assertIn(
            "ZhengPeng7/BiRefNet@e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
            owner["accuracy"]["reference_id"])
        checks = {
            check["metric"]: (check["op"], check["value"])
            for check in owner["accuracy"]["checks"]
        }
        self.assertEqual(checks["json0/max_alpha_delta"], ("<=", 8))
        self.assertEqual(checks["json0/mean_alpha_delta"], ("<=", 0.25))
        self.assertEqual(checks["json0/mask_iou"], (">=", 0.995))
        for scenario_id, owner_id, profile in (
            ("rmbg", "rmbg-release-variants-birefnet", "optimized"),
            ("rmbg-strict", "rmbg-release-variants-birefnet-strict", "strict")):
            self.assertIn(owner_id,
                          rows[scenario_id]["accuracy_owner_scenarios"])
            args = rows[owner_id]["args"]
            self.assertEqual(args[args.index("--math-profile") + 1], profile)
            gate = rows[owner_id]["accuracy"]
            summary = dict(max_alpha_delta=1,
                           mean_alpha_delta=0.00005,
                           mask_iou=1,
                           steady=1,
                           input_unchanged=1)
            with tempfile.TemporaryDirectory() as directory:
                report = Path(directory) / "report.json"
                report.write_text(json.dumps(summary), encoding="utf-8")
                metrics, _ = VALIDATE_ALL.parse_output(
                    json.dumps(summary), "generic", report,
                    VALIDATE_ALL.gate_metric_names(gate))
            self.assertIsNone(
                VALIDATE_ALL.resolve_metric(metrics, "max_alpha_delta"))
            self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics),
                             [])
            metrics["json0/max_alpha_delta"] = 9
            self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics))


class NativeModelPortManifestTests(unittest.TestCase):
    """Native model variants keep complete consumers and external source truth."""

    def setUp(self):
        self.rows = VALIDATE_ALL.load_manifest(
            VALIDATE_ALL.DEFAULT_MANIFEST)["scenarios"]

    def test_reid_variants_require_their_own_original_rgb_numeric_truth(self):
        manifest = VALIDATE_ALL.load_manifest(VALIDATE_ALL.DEFAULT_MANIFEST)
        row = next(
            row for row in self.rows if row["id"] == "reid-native-original-rgb")
        self.assertTrue(row["for_each_model"])
        self.assertEqual(row["model_glob"],
                         "yolo_models/reid-yolo26[nsmlx]-*.gguf")
        self.assertFalse(row.get("local_only"))
        self.assertIn("--assets", row["args"])
        for scale in "nsmlx":
            identity = f"reid-yolo26{scale}-official-onnx"
            self.assertIn(identity, row["input_ids"])
            source = next(asset for asset in manifest["input_assets"]
                          if asset["id"] == identity)
            self.assertEqual(source["relative_path"],
                             f"framework_references/yolo26{scale}-reid.onnx")
            self.assertEqual(len(source["sha256"]), 64)
        self.assertEqual(row["accuracy"]["reference"], "upstream")
        gate = VALIDATE_ALL.normalize_accuracy_gate(row)
        good = dict(minimum_cosine=.995, stable=1)
        self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, good), [])
        for bad in ({}, dict(good, minimum_cosine=.99),
                    dict(good, minimum_cosine=float("nan")), dict(good,
                                                                  stable=0)):
            with self.subTest(metrics=bad):
                self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, bad))
        classify = next(row for row in self.rows
                        if row["id"] == "reid-classify-original-rgb")
        self.assertTrue(classify["for_each_model"])
        self.assertEqual(classify["model_glob"], "yolo_models/*-cls-*.gguf")
        self.assertEqual(classify["accuracy"]["reference"], "upstream")
        self.assertEqual(len(classify["input_ids"]), 8)
        for scale in "nsmlx":
            self.assertIn(f"reid-yolo26{scale}-cls-official-checkpoint",
                          classify["input_ids"])
        for scenario in (row, classify):
            self.assertEqual(
                scenario["args"][scenario["args"].index("--backend") + 1],
                "{backend}")
            gate = VALIDATE_ALL.normalize_accuracy_gate(scenario)
            self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, {}))
            self.assertTrue(
                VALIDATE_ALL.evaluate_accuracy_gate(
                    gate, dict(good, minimum_cosine=.99)))
        source = next(asset for asset in manifest["input_assets"]
                      if asset["id"] == classify["input_ids"][0])
        self.assertEqual(source["relative_path"],
                         "framework_references/yolo26n-cls.pt")
        self.assertEqual(len(source["sha256"]), 64)

    def test_dfine_variants_cannot_reuse_the_small_model_oracle(self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        sources = json.loads(((REPO_ROOT / "core/AICore") / "tools" /
                              "dfine_sources.json").read_text())["models"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for variant, source in sources.items():
                filename = variant + (
                    "-source-f32.gguf" if source.get("adapter")
                    in ("rtdetrv2", "deimv2", "damo_yolo", "u_rtdetr", "rtdetr",
                        "yolox", "yolo_nas", "rio_detr") else ".gguf")
                path = root / "assets" / "dfine_models" / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"expansion fixture")
            args = SimpleNamespace(tasks="dfine",
                                   assets=root / "assets",
                                   repo=root,
                                   build=root / "build",
                                   backend="cpu",
                                   image="image",
                                   image2="image2",
                                   face_image="face",
                                   sam_image="sam",
                                   yolo_image="yolo",
                                   threads=1,
                                   warmup_runs=1,
                                   inference_runs=2,
                                   trellis_steps=1,
                                   gpu_idle_timeout=60.,
                                   full=True,
                                   models="")
            specs, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, args, root / "reports")
        self.assertEqual(diagnostics["missing_assets"], [])
        self.assertEqual(diagnostics["uncovered_assets"], [])
        self.assertEqual(len(specs), 165)
        for spec in specs:
            command = spec.command
            model = Path(command[command.index("--model") + 1]).stem
            source = sources[model.removesuffix("-source-f32")]
            reference = (model.removesuffix("-source-f32") +
                         "-xanylabeling.onnx" if source.get("adapter")
                         in ("rtdetrv2", "deimv2", "damo_yolo", "u_rtdetr",
                             "rtdetr", "yolox", "yolo_nas",
                             "rio_detr") else source["file"])
            self.assertEqual(
                Path(command[command.index("--onnx") + 1]).name, reference)
            self.assertEqual(command[command.index("--onnx-sha256") + 1],
                             source["sha256"])
            if source.get("adapter") in ("rtdetrv2", "deimv2", "damo_yolo",
                                         "u_rtdetr", "rtdetr", "yolox",
                                         "yolo_nas", "rio_detr"):
                self.assertEqual(command[command.index("--reference-kind") + 1],
                                 source["adapter"])
                row = next(
                    row for row in self.rows if row["id"] == spec.scenario_id)
                sample = ("xanylabeling-obb-harbor-image" if source.get("task")
                          == "obb" else "objects-detection-samples")
                self.assertIn(sample, row["input_ids"])

    def test_rfdetr_exact_sources_have_positive_negative_and_topk_consumers(
            self):
        spec = importlib.util.spec_from_file_location(
            "rfdetr_converter", (REPO_ROOT / "core/AICore") / "tools" /
            "convert_rfdetr_onnx_gguf.py")
        converter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(converter)
        sources = converter.SOURCES
        for variant, source in sources.items():
            rows = [
                row for row in self.rows
                if row["id"].startswith(f"rfdetr-{variant}-source-")
            ]
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(
                    row["model_glob"],
                    f"rfdetr_models/rfdetr-{variant}-xanylabeling-f32.gguf")
                self.assertIn(f"rfdetr-onnx-{variant}", row["input_ids"])
                self.assertEqual(
                    row["args"][row["args"].index("--onnx-sha256") + 1],
                    source["sha256"])
                checks = {
                    check["metric"]: (check["op"], check["value"])
                    for check in row["accuracy"]["checks"]
                }
                self.assertEqual(checks["label_match"], ("==", 1))
                if row["id"].endswith("-gate-image"):
                    self.assertEqual(checks["detections"], ("==", 0))
                    self.assertEqual(checks["reference_detections"], ("==", 0))
                else:
                    self.assertEqual(checks["detections"], (">=", 1))
            low = next(row for row in rows if "--threshold" in row["args"])
            self.assertEqual(low["args"][low["args"].index("--threshold") + 1],
                             "0.01")
            self.assertEqual(low["args"][low["args"].index("--top-k") + 1],
                             "300")

    def test_rfdetr_source_gate_pairs_instances_without_weakening_errors(self):
        source = (REPO_ROOT /
                  "core/AICore") / "tests/rfdetr/probe_rfdetr_source.py"
        spec = importlib.util.spec_from_file_location("rfdetr_reference",
                                                      source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        row = next(row for row in self.rows
                   if row["id"] == "rfdetr-nano-source-bus-low-threshold")
        gate = VALIDATE_ALL.normalize_accuracy_gate(row)
        # Near-equal scores can exchange rank across backends. Include two
        # instances of one class so correspondence must preserve geometry too.
        reference = [(27, .033412, [88., 466., 190., 706.]),
                     (31, .033417, [288., 488., 312., 626.]),
                     (27, .032, [400., 200., 500., 300.])]
        reordered = [reference[2], reference[1], reference[0]]
        cases = [(reordered, True),
                 ([reordered[0], (30, *reordered[1][1:]), reordered[2]], False),
                 (reordered[:-1], False), (reordered + [reordered[0]], False),
                 ([reordered[0], reordered[1], reordered[0]], False),
                 ([*reordered[:2], (27, .033412, [90., 466., 192.,
                                                  706.])], False),
                 ([*reordered[:2], (27, .043412, reference[0][2])], False)]
        for candidate, passed in cases:
            with self.subTest(candidate=candidate):
                payload = module.compare_detections(reference, candidate)
                payload.update(steady=1, detections=len(candidate))
                with tempfile.TemporaryDirectory() as temp:
                    report = Path(temp) / "report.json"
                    report.write_text(json.dumps(payload))
                    metrics, _ = VALIDATE_ALL.parse_output(
                        "", "generic", report,
                        VALIDATE_ALL.gate_metric_names(gate))
                failures = VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics)
                self.assertEqual(not failures, passed, failures)
                if passed:
                    self.assertEqual([
                        pair["candidate_index"]
                        for pair in payload["correspondence"]["per_detection"]
                    ], [2, 1, 0])
        for value in (float("nan"), float("inf")):
            for corrupt in ((27, value, reference[0][2]),
                            (27, .033412, [value, 466., 190., 706.])):
                with self.subTest(corrupt=corrupt):
                    with self.assertRaisesRegex(RuntimeError,
                                                "invalid source detection"):
                        module.compare_detections(reference,
                                                  [*reordered[:2], corrupt])

    def test_florence_storage_image_task_matrix_and_external_reference(self):
        rows = [row for row in self.rows if row["task"] == "florence2"]
        self.assertEqual(len(rows), 56)
        cases = {}
        for row in rows:
            args = row["args"]
            self.assertEqual(row["executable"],
                             "binary:test_vision_language_probe")
            self.assertFalse(row.get("local_only"))
            self.assertEqual(args[args.index("--reference") + 1],
                             "{reference:florence2_golden}")
            self.assertEqual(len(args[args.index("--reference-sha256") + 1]),
                             64)
            self.assertEqual(len(args[args.index("--model-sha256") + 1]), 64)
            case = args[args.index("--reference-case") + 1]
            cases.setdefault(case, set()).add(args[args.index("--model") + 1])
            self.assertEqual(
                {check["metric"] for check in row["accuracy"]["checks"]}, {
                    "tokens_equal", "raw_text_equal", "text_equal",
                    "regions_equal"
                })
        self.assertEqual(len(cases), 28)
        self.assertTrue(all(len(models) == 2 for models in cases.values()))

    def test_grounding_variants_enforce_every_declared_numeric_metric(self):
        rows = [
            row for row in self.rows
            if row["task"] == "grounding" and "--segmenter" not in row["args"]
        ]
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({row["covered_globs"][0] for row in rows}), 4)
        for row in rows:
            with self.subTest(scenario=row["id"]):
                self.assertFalse(row.get("local_only"))
                self.assertEqual(row["executable"],
                                 "binary:test_grounding_probe")
                gate = VALIDATE_ALL.normalize_accuracy_gate(row)
                good = {key: 0.0 for key in row["accuracy"]["require_metrics"]}
                good.update(ordered_labels_equal=1,
                            e2e_p50_ms=10,
                            e2e_p95_ms=12)
                self.assertEqual(
                    VALIDATE_ALL.evaluate_accuracy_gate(gate, good), [])
                for check in row["accuracy"]["checks"]:
                    bad = dict(good)
                    bad[check["metric"]] = (0 if check["metric"]
                                            == "ordered_labels_equal" else
                                            check["value"] + 1)
                    self.assertTrue(
                        VALIDATE_ALL.evaluate_accuracy_gate(gate, bad))

    def test_original_segmenter_prompt_and_pipeline_consumers_keep_source_gates(
            self):
        rows = [
            row for row in self.rows
            if row["task"] == "grounding" and "--segmenter" in row["args"]
        ]
        self.assertEqual(len(rows), 31)
        self.assertEqual(sum("groundingsam-hq" in row["id"] for row in rows), 1)
        sam2_rows = [
            row for row in rows
            if "samhq" not in row["id"] and "groundingsam-hq" not in row["id"]
        ]
        expected_sam2_ids = {
            "grounding-sam2-street-point", "grounding-sam2-street-center",
            "grounding-sam2-street-box", "grounding-sam2-bus-crop-inner",
            "grounding-sam2-bus-crop-edge", "grounding-groundingsam2-bus",
            "grounding-openvision-sam2-exemplar-bus",
            "grounding-sam2-tiny-bus-negative-point-q8-source"
        }
        for variant in ("tiny", "small", "base-plus"):
            expected_sam2_ids.update(f"grounding-sam2-{variant}-{prompt}"
                                     for prompt in ("street-point",
                                                    "street-box",
                                                    "bus-crop-edge"))
        for variant in ("small", "base-plus", "large"):
            expected_sam2_ids.update(
                f"grounding-sam2-{variant}-bus-negative-point-{quant}-source"
                for quant in ("f16", "q8"))
        self.assertEqual({row["id"] for row in sam2_rows}, expected_sam2_ids)
        detector_models = {
            row["args"][row["args"].index("--model") + 1]
            for row in self.rows
            if row["task"] == "grounding" and "--segmenter" not in row["args"]
        }
        for row in rows:
            args = row["args"]
            self.assertIn(args[args.index("--model") + 1], detector_models)
            self.assertFalse(row.get("local_only"))
            self.assertEqual(len(args[args.index("--segmenter-sha256") + 1]),
                             64)
            variant = next(
                (variant for variant in ("tiny", "small", "base-plus")
                 if row["id"].startswith(f"grounding-sam2-{variant}-")),
                "large")
            quant = "q8_0" if row["id"].endswith("-q8-source") else "f16"
            segmenter = (
                f"sam2.1_hiera_{variant.replace('-', '_')}_{quant}.gguf"
                if row in sam2_rows else "sam-hq-vit-l-source-q8-f32.gguf")
            self.assertIn(segmenter, args[args.index("--segmenter") + 1])
            if row in sam2_rows:
                for role in ("encoder", "decoder"):
                    self.assertIn(f"sam2-{variant}-source-{role}",
                                  row["input_ids"])
            gate = VALIDATE_ALL.normalize_accuracy_gate(row)
            good = {key: 0. for key in gate["require_metrics"]}
            good.update(ordered_labels_equal=1,
                        min_mask_iou=1,
                        e2e_p50_ms=10,
                        e2e_p95_ms=12)
            self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, good),
                             [])
            for bad in (dict(good, min_mask_iou=.979),
                        dict(good, max_mask_score_error=.00501),
                        dict(good,
                             count_delta=1), dict(good,
                                                  ordered_labels_equal=0)):
                self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, bad))


class AttributeManifestRowTests(unittest.TestCase):
    """The published PULC attribute rows own pinned ONNX sources, the shared
    pinned input, and a structured gate that actually reads probe metrics."""

    def setUp(self):
        self.manifest = VALIDATE_ALL.load_manifest(
            VALIDATE_ALL.DEFAULT_MANIFEST)
        self.rows = {
            s["id"]: s
            for s in self.manifest["scenarios"]
            if s["task"] == "attribute"
        }
        self.sources = {a["id"]: a for a in self.manifest["input_assets"]}

    def test_rows_are_published_with_pinned_sources_and_shared_input(self):
        self.assertEqual(
            sorted(self.rows),
            ["pulc-attribute-person-f32", "pulc-attribute-vehicle-f32"])
        bus_sha = next(member["sha256"]
                       for member in self.sources["objects-detection-samples"]
                       ["extracted_files"]
                       if member["relative_path"].endswith("bus.jpg"))
        for family in ("person", "vehicle"):
            row = self.rows[f"pulc-attribute-{family}-f32"]
            self.assertFalse(row.get("local_only"))
            self.assertEqual(row["executable"], "python")
            self.assertIn("run_attribute_pulc_probe.py", str(row["args"]))
            source_id = f"attr-onnx-pulc-{family}"
            self.assertIn(source_id, row["input_ids"])
            self.assertIn("objects-detection-samples", row["input_ids"])
            source = self.sources[source_id]
            self.assertTrue(source["url"].endswith(".onnx"))
            self.assertGreater(source["size_bytes"], 0)
            self.assertEqual(
                row["args"][row["args"].index("--source-sha256") + 1],
                source["sha256"])
            self.assertEqual(
                row["args"][row["args"].index("--image-sha256") + 1], bus_sha)
            self.assertEqual(row["args"][row["args"].index("--family") + 1],
                             family)
            self.assertIn("{scenario_report}", row["args"])
            self.assertIn("{warmup_runs}", row["args"])

    def test_every_attribute_scenario_requires_catalog_preflight(self):
        # Both pinned F32 assets are published; selected scenarios must enter
        # the ordinary verified-download preflight before executing probes.
        self.assertTrue(self.rows)
        for row in self.rows.values():
            self.assertFalse(row.get("local_only"))

    def test_structured_gate_reads_probe_metrics(self):
        gate = VALIDATE_ALL.normalize_accuracy_gate(
            self.rows["pulc-attribute-person-f32"])
        good = {
            "maximum_output_error": 0.0,
            "attributes_match": 1,
            "e2e_p50_ms": 10.0,
            "e2e_p95_ms": 12.0
        }
        self.assertEqual(VALIDATE_ALL.evaluate_accuracy_gate(gate, good), [])
        bad = dict(good, maximum_output_error=0.01)
        self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, bad))
        self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(gate, {}))


class InstantMeshProbeTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        path = REPO_ROOT / "benchmarks/aicore/tasks/instantmesh/instantmesh_backend_ab.py"
        spec = importlib.util.spec_from_file_location("instantmesh_probe", path)
        cls.probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.probe)

    def expand_instantmesh(self, full):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        names = [
            f"{stem}_{quant}.gguf" for stem in ("dino", "lrm_transformer",
                                                "synthesizer")
            for quant in ("f32", "f16", "q8")
        ]
        names += ["zero123pp_cond_f32.gguf"] + [
            f"zero123pp_{stem}_{quant}.gguf" for stem in ("unet", "vae")
            for quant in ("f32", "f16")
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "assets/instantmesh_models"
            models.mkdir(parents=True)
            for name in names:
                (models /
                 name).write_bytes(b"consumer expansion only, never loaded")
            args = ValidateAllTests.relation_args(root / "assets", root, full)
            args.tasks = "instantmesh"
            expanded, diagnostics = VALIDATE_ALL.expand_specs(
                manifest, args, root / "reports")
            specs = [spec for spec in expanded if "--preset" in spec.command]
            consumers = {}
            for spec in specs:
                command = spec.command
                preset = command[command.index("--preset") + 1]
                quant = command[command.index("--quant") + 1]
                consumers[spec.scenario_id] = {
                    Path(path).name for path in self.probe.build_paths(
                        str(models), preset, quant) if path
                }
        return names, specs, diagnostics, consumers

    def test_full_matrix_consumes_fourteen_models_in_six_real_chains(self):
        names, specs, diagnostics, consumers = self.expand_instantmesh(True)
        self.assertEqual({spec.scenario_id for spec in specs}, {
            f"instantmesh-{preset}-{quant}" for preset in ("geometry", "full")
            for quant in ("f32", "f16", "q8")
        })
        self.assertEqual(set().union(*consumers.values()), set(names))
        for spec in specs:
            self.assertEqual({path.name for path in spec.model_paths},
                             consumers[spec.scenario_id])
        self.assertEqual(diagnostics["missing_assets"], [])
        self.assertEqual(diagnostics["uncovered_assets"], [])
        self.assertIn("zero123pp_unet_f16.gguf",
                      consumers["instantmesh-full-q8"])
        self.assertNotIn("zero123pp_unet_q8.gguf",
                         consumers["instantmesh-full-q8"])

    def test_light_matrix_exercises_full_q8_and_shared_sampling_protocol(self):
        _, specs, _, _ = self.expand_instantmesh(False)
        self.assertIn("instantmesh-full-q8",
                      {spec.scenario_id for spec in specs})
        for spec in specs:
            command = spec.command
            self.assertEqual(command[command.index("--warmups") + 1], "1")
            self.assertEqual(command[command.index("--iterations") + 1], "1")
            self.assertFalse(command[command.index("--lib") +
                                     1].endswith(".so"))

    def test_scheduler_component_preserves_all_original_numeric_gates(self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        row = next((row for row in manifest["scenarios"]
                    if row["id"] == "instantmesh-scheduler-reference"), None)
        self.assertIsNotNone(row, "Scheduler must use the same shared runner")
        accuracy = row["accuracy"]
        metrics = {
            "timesteps_max_abs": 0.0,
            "sigmas_max_abs": 0.0,
            "add_noise_max_abs": 0.0,
            "scale_input_max_abs": 0.0,
            "walk75_max_abs": 0.0
        }
        self.assertEqual(
            VALIDATE_ALL.evaluate_accuracy_gate(accuracy, metrics, "cpu"), [])
        for name, limit in (("timesteps_max_abs",
                             1e-6), ("sigmas_max_abs",
                                     1e-6), ("add_noise_max_abs", 1e-5),
                            ("scale_input_max_abs", 1e-5), ("walk75_max_abs",
                                                            1e-4)):
            bad = dict(metrics, **{name: limit})
            self.assertTrue(
                VALIDATE_ALL.evaluate_accuracy_gate(accuracy, bad, "cpu"), name)
        self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(
            accuracy, {}, "cpu"))

    def test_clip_and_vae_components_preserve_original_absolute_gates(self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        for component, metrics, limits in (("clip", {
                "reference_authenticated": 1,
                "clip_max_abs": 0,
                "clip_rmse": 0
        }, (("clip_max_abs", 1e-3),)), ("vae", {
                "reference_authenticated": 1,
                "vae_encode_max_abs": 0,
                "vae_decode_max_abs": 0,
                "vae_encode_rmse": 0,
                "vae_decode_rmse": 0
        }, (("vae_encode_max_abs", 5e-4), ("vae_decode_max_abs", 5e-3)))):
            row = next((row for row in manifest["scenarios"]
                        if row["id"] == f"instantmesh-{component}-reference"),
                       None)
            self.assertIsNotNone(
                row, "Original component gates must use the shared runner")
            gate = row["accuracy"]
            self.assertEqual(
                VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics, "cpu"), [])
            for key, limit in limits:
                self.assertTrue(
                    VALIDATE_ALL.evaluate_accuracy_gate(
                        gate, dict(metrics, **{key: limit}), "cpu"))
            self.assertTrue(
                VALIDATE_ALL.evaluate_accuracy_gate(
                    gate, dict(metrics, reference_authenticated=0), "cpu"))
            self.assertTrue(VALIDATE_ALL.evaluate_accuracy_gate(
                gate, {}, "cpu"))

    def test_unet_reference_preserves_f16_original_gate_and_required_errors(
            self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        row = next((row for row in manifest["scenarios"]
                    if row["id"] == "instantmesh-unet-reference"), None)
        self.assertIsNotNone(
            row, "Original UNet RefOnly gates must use the shared runner")
        gate = row["accuracy"]
        valid = {
            "reference_authenticated": 1,
            "unet_max_abs": 0.349,
            "unet_rmse": 0.01,
            "unet_mean_abs": 0.009
        }
        self.assertEqual(
            VALIDATE_ALL.evaluate_accuracy_gate(gate, valid, "cpu"), [])
        for invalid in (
                dict(valid,
                     unet_max_abs=0.35), dict(valid, reference_authenticated=0),
            {
                key: value for key, value in valid.items() if key != "unet_rmse"
            }, {}):
            self.assertTrue(
                VALIDATE_ALL.evaluate_accuracy_gate(gate, invalid, "cpu"))
        self.assertEqual(row["args"][0], "unet")
        self.assertIn("zero123pp_unet_f16.gguf", row["args"][1])

    def test_geometry_components_gate_every_view_and_plane_without_averaging(
            self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        for component, parts in (("dino", 6), ("lrm", 3)):
            row = next((item for item in manifest["scenarios"]
                        if item["id"] == f"instantmesh-{component}-reference"),
                       None)
            self.assertIsNotNone(
                row,
                "Four-image components must use the existing shared runner")
            gate = row["accuracy"]
            metrics = {key: 0 for key in gate["require_metrics"]}
            metrics.update(reference_authenticated=1,
                           frozen_limits_authenticated=1)
            self.assertEqual(
                VALIDATE_ALL.evaluate_accuracy_gate(gate, metrics, "cpu"), [])
            for scenario in ("blue_cat", "cute_horse", "fox", "robot"):
                for part in range(parts):
                    prefix = f'{scenario}_{component}_{"view" if component == "dino" else "plane"}{part}'
                    for metric in ("max_abs_ratio", "rmse_ratio",
                                   "added_max_abs_ratio", "added_rmse_ratio"):
                        name = prefix + "_" + metric
                        self.assertTrue(
                            VALIDATE_ALL.evaluate_accuracy_gate(
                                gate, dict(metrics, **{name: 1.001}), "cpu"),
                            name)
                    for metric in ("max_abs", "rmse", "sign_changes",
                                   "added_max_abs", "upstream_max_abs"):
                        name = prefix + "_" + metric
                        missing = {
                            key: value
                            for key, value in metrics.items()
                            if key != name
                        }
                        self.assertTrue(
                            VALIDATE_ALL.evaluate_accuracy_gate(
                                gate, missing, "cpu"), name)
            self.assertIn("{reference:instantmesh_geometry}", row["args"])
            self.assertIn("{reference:instantmesh_geometry_baseline}",
                          row["args"])

    def test_geometry_numeric_limits_are_fixed_in_manifest_before_candidate(
            self):
        manifest = VALIDATE_ALL.load_manifest(
            MODULE_PATH.with_name("validation_manifest.json"))
        limits = manifest.get("instantmesh_geometry_component_accuracy", {})
        self.assertTrue(
            limits.get("locked_before_candidate_component_sampling"))
        self.assertEqual(len(limits["cases"]), 24)
        self.assertEqual(limits["missing_baseline_backends"], ["cuda", "metal"])
        for key, case in limits["cases"].items():
            for metric, value in case["absolute_bounds"].items():
                self.assertAlmostEqual(
                    value, 1.10 * case["upstream_errors"][metric] + 1e-5)
                self.assertAlmostEqual(
                    case["added_error_bounds"][metric],
                    0.10 * case["upstream_errors"][metric] + 1e-5)
                self.assertGreater(value, 0)

    def test_no_independent_reference_cannot_pass_full_accuracy_gate(self):
        _, specs, _, _ = self.expand_instantmesh(True)
        for spec in specs:
            with self.subTest(scenario=spec.scenario_id):
                # Upstream-anchored gates must require a reference attestation
                # metric: an unattested run - the probe reports the attestation
                # as 0, or omits it - can never pass the gate, whichever
                # framework the row uses. probe_invariant rows deliberately
                # delegate their non-numeric invariants to the probe's failing
                # exit code (same stable-type contract as sam3/trellis), so
                # their runner-side gate is intentionally empty and only the
                # probe-anchored identity is asserted here.
                if spec.accuracy.get("reference") == "probe_invariant":
                    self.assertTrue(
                        str(spec.accuracy.get("reference_id",
                                              "")).startswith("probe:"),
                        "probe_invariant gate must declare a probe: reference_id"
                    )
                    self.assertFalse(spec.accuracy.get("require_metrics"))
                    self.assertFalse(spec.accuracy.get("checks"))
                    continue
                required = spec.accuracy["require_metrics"]
                self.assertTrue(
                    required,
                    "gate must require a reference attestation metric")
                name = required[0]
                metrics, _ = VALIDATE_ALL.parse_output(
                    '{"independent_reference_complete":0,'
                    '"reference_authenticated":0,"total_ms":10}', "generic",
                    Path("/nonexistent/instantmesh-probe.json"),
                    VALIDATE_ALL.gate_metric_names(spec.accuracy))
                failures = VALIDATE_ALL.evaluate_accuracy_gate(
                    spec.accuracy, metrics, "cpu")
                self.assertTrue(failures)
                self.assertTrue(any(name in failure for failure in failures))

    def test_public_timing_bits_not_progress_callback_define_measurements(self):
        # Unexecuted serialization must not be marked valid even with nonzero storage; E2E is not a stage sum.
        value = SimpleNamespace(abi_version=1,
                                valid_fields=19,
                                preprocess_ms=2.0,
                                inference_ms=7.0,
                                postprocess_ms=800.0,
                                serialization_ms=900.0,
                                e2e_ms=10.0)
        self.assertEqual(self.probe.public_timings(value), {
            "preprocess_ms": 2.0,
            "inference_ms": 7.0,
            "e2e_ms": 10.0
        })
        value.valid_fields = 1
        with self.assertRaisesRegex(ValueError, "inference.*e2e"):
            self.probe.public_timings(value)
        value.valid_fields = 19
        value.inference_ms = float("nan")
        with self.assertRaisesRegex(ValueError, "inference_ms"):
            self.probe.public_timings(value)
        value.inference_ms = 7.0
        value.abi_version = 99
        with self.assertRaisesRegex(ValueError, "ABI"):
            self.probe.public_timings(value)

    def test_explicit_backend_cannot_report_cpu_fallback_as_gpu_success(self):
        self.probe.validate_backend("auto", "CPU")
        self.probe.validate_backend("vulkan:1", "Vulkan1")
        self.probe.validate_backend("cuda", "CUDA0")
        for requested, actual in (("vulkan", "CPU"), ("cuda", "Vulkan0"),
                                  ("vulkan:1", "Vulkan0"), ("auto", "")):
            with self.subTest(requested=requested, actual=actual):
                with self.assertRaises(ValueError):
                    self.probe.validate_backend(requested, actual)

    def test_diffusion_output_metrics_preserve_unscale_nchw_and_each_view(self):
        import numpy as np

        latents = np.array([0.0, 1.5, -0.75], dtype=np.float32)
        decoder_input = latents / np.float32(0.75) + np.float32(0.22)
        decoded = np.zeros((3, 960, 640), dtype=np.float32)
        expected = np.full((960, 640, 3), 128, dtype=np.uint8)
        metrics = self.probe.diffusion_output_metrics(decoder_input, latents,
                                                      decoded, expected)
        self.assertEqual(metrics["decoder_input_max_abs"], 0)
        self.assertLess(metrics["final_latents_max_abs"], 1e-6)
        self.assertEqual(metrics["view0_rgb_max_abs_bytes"], 0)
        decoded[1, 321, 1] = np.float32(0.25)
        metrics = self.probe.diffusion_output_metrics(decoder_input, latents,
                                                      decoded, expected)
        # round-half-up(0.7 * 255) is 179; the unmodified pixel is 128.
        self.assertEqual(metrics["view2_rgb_max_abs_bytes"], 51)
        self.assertGreater(metrics["view2_rgb_rmse_bytes"], 0)
        for view in (0, 1, 3, 4, 5):
            self.assertEqual(metrics[f"view{view}_rgb_max_abs_bytes"], 0)
        self.assertEqual(metrics["independent_reference_complete"], 0)
        self.assertEqual(metrics["accuracy_status"], "INCOMPLETE")

    def test_diffusion_output_metrics_reject_shape_and_nonfinite_data(self):
        import numpy as np

        latent = np.zeros(3, dtype=np.float32)
        decoded = np.zeros((3, 960, 640), dtype=np.float32)
        expected = np.zeros((960, 640, 3), dtype=np.uint8)
        for actual in (np.zeros((960, 640, 3)), np.full((3, 960, 640), np.nan)):
            with self.assertRaises(ValueError):
                self.probe.diffusion_output_metrics(latent, latent, actual,
                                                    expected)
        with self.assertRaises(ValueError):
            self.probe.diffusion_output_metrics(np.array([np.nan] * 3), latent,
                                                decoded, expected)
        with self.assertRaises(ValueError):
            self.probe.diffusion_output_metrics(latent, latent, decoded,
                                                expected[:320])

    def test_hot_forward_summary_keeps_raw_samples_and_separate_load_cost(self):
        rows = [{
            "preprocess_ms": 1.0,
            "inference_ms": v,
            "e2e_ms": v + 2.0
        } for v in (10.0, 20.0, 30.0)]
        summary = self.probe.summarize_timings(rows)
        self.assertEqual(summary["inference_samples_ms"], [10.0, 20.0, 30.0])
        self.assertEqual(summary["inference_p50_ms"], 20.0)
        self.assertEqual(summary["inference_p95_ms"], 29.0)
        self.assertEqual(summary["total_ms"], 22.0)
        self.assertNotIn("load_ms", summary)
        with self.assertRaises(ValueError):
            self.probe.summarize_timings([])

    def test_library_argument_resolves_build_or_exact_path_and_fails_closed(
            self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            filename = ("AICore.dll" if os.name == "nt" else "libAICore.dylib"
                        if sys.platform == "darwin" else "libAICore.so")
            library = root / "bin" / filename
            library.write_bytes(b"path resolution only, never loaded")
            # resolve_aicore_library keeps the lexical (abspath) identity so
            # symlinked backend staging stays discoverable; it must not
            # resolve symlinks or 8.3 short names.
            lexical = Path(os.path.abspath(library))
            self.assertEqual(self.probe.resolve_library(root), lexical)
            self.assertEqual(self.probe.resolve_library(library), lexical)
            with self.assertRaises(FileNotFoundError):
                self.probe.resolve_library(root / "absent")

    def test_cli_rejects_invalid_sampling_and_seed_before_loading(self):
        script = REPO_ROOT / "benchmarks/aicore/tasks/instantmesh/instantmesh_backend_ab.py"
        for option, value in (("--warmups", "-1"), ("--iterations", "0"),
                              ("--seed", "-1"), ("--seed",
                                                 "18446744073709551616")):
            result = subprocess.run([
                sys.executable,
                str(script), "--models", "absent", "--image", "absent", "--lib",
                "absent", option, value
            ],
                                    capture_output=True,
                                    text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(option.removeprefix("--"), result.stderr)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
