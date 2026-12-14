"""Regressions for the mandatory QuerySplat numeric acceptance boundary."""

import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


class QuerySplatComparison(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "querysplat_comparator",
            Path(__file__).with_name("compare_upstream_bins.py"))
        cls.comparator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.comparator)
        # A buffer that satisfies every selfcheck invariant, so each negative
        # case only has to introduce the single violation it asserts.
        cls.base_gaussians = np.zeros(
            (cls.comparator.REGISTERED_GAUSSIAN_COUNT, 14), dtype="<f4")
        cls.base_gaussians[:, 0:3] = 0.5
        cls.base_gaussians[:, 3] = 0.5
        cls.base_gaussians[:, 4:7] = 0.1
        cls.base_gaussians[:, 7:14] = 0.5

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.paths = [
            Path(self.directory.name) / name
            for name in ("ours-g", "ref-g", "ours-r", "ref-r")
        ]
        self.gaussians = np.arange(14 * 32, dtype="<f4").reshape(32, 14) / 100
        self.renders = np.full((4, 3, 512, 512), 0.25, dtype="<f4")

    def compare(self, gaussians=None, renders=None):
        for path, value in zip(
                self.paths,
            (self.gaussians if gaussians is None else gaussians, self.gaussians,
             self.renders if renders is None else renders, self.renders)):
            value.tofile(path)
        return self.comparator.compare(*self.paths)

    def test_identical_outputs_include_all_render_views(self):
        report = self.compare()
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["renders"]["views"], 4)
        self.assertEqual(report["gaussians"]["pearson"], 1)

    def test_one_bad_view_cannot_be_hidden_by_three_good_views(self):
        renders = self.renders.copy()
        renders[3] += 0.11
        report = self.compare(renders=renders)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertLess(report["renders"]["per_view_psnr_db"][3]["psnr_db"], 20)
        self.assertIn("render_psnr_below_threshold", report["failures"])

    def test_finite_shapes_do_not_replace_gaussian_accuracy(self):
        report = self.compare(gaussians=self.gaussians[::-1])
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn("gaussian_pearson_below_threshold", report["failures"])
        invalid = self.gaussians.copy()
        invalid[0, 0] = np.nan
        report = self.compare(gaussians=invalid)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["failures"], ["non_finite_gaussian_values"])
        self.assertEqual(report["gaussians"]["ours_non_finite_values"], 1)

    def test_non_finite_reference_is_a_serializable_numeric_failure(self):
        reference_gaussians = self.gaussians.copy()
        reference_gaussians[3, 2] = np.nan
        for path, value in zip(
                self.paths,
            (self.gaussians, reference_gaussians, self.renders, self.renders)):
            value.tofile(path)
        report = self.comparator.compare(*self.paths)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["failures"], ["non_finite_gaussian_values"])
        self.assertEqual(report["gaussians"]["reference_non_finite_values"], 1)
        self.assertNotIn("gaussian_pearson", report)
        self.assertEqual(report["render_min_psnr_db"], 99.0)
        self.comparator.json.dumps(report, allow_nan=False)

    def test_cli_writes_numeric_failure_report_and_returns_nonzero(self):
        reference_gaussians = self.gaussians.copy()
        reference_gaussians[0, 0] = np.nan
        for path, value in zip(
                self.paths,
            (self.gaussians, reference_gaussians, self.renders, self.renders)):
            value.tofile(path)
        output = Path(self.directory.name) / "failure-report.json"
        arguments = [
            "compare_upstream_bins.py",
            "--ours-gaussians",
            str(self.paths[0]),
            "--ref-gaussians",
            str(self.paths[1]),
            "--ours-renders",
            str(self.paths[2]),
            "--ref-renders",
            str(self.paths[3]),
            "--json",
            str(output),
        ]
        with patch.object(self.comparator.sys, "argv", arguments):
            self.assertEqual(self.comparator.main(), 1)
        report = self.comparator.json.loads(output.read_text())
        self.assertEqual(report["verdict"], "FAIL")
        self.assertNotIn("gaussian_pearson", report)
        self.assertEqual(report["render_min_psnr_db"], 99.0)

    def self_check(self, gaussians, renders=None, views=4):
        path_g = Path(self.directory.name) / "selfcheck-g"
        path_r = Path(self.directory.name) / "selfcheck-r"
        gaussians.tofile(path_g)
        (self.renders if renders is None else renders).tofile(path_r)
        return self.comparator.self_check(path_g, path_r, views)

    def test_self_check_passes_the_registered_structural_invariants(self):
        report = self.self_check(self.base_gaussians)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["gaussians"]["count"],
                         self.comparator.REGISTERED_GAUSSIAN_COUNT)
        self.assertEqual(report["renders"]["views"], 4)

    def test_self_check_rejects_each_structural_violation(self):
        cases = {}
        opacity = self.base_gaussians.copy()
        opacity[0, 3] = 1.5
        cases["opacity_out_of_range"] = opacity
        scale = self.base_gaussians.copy()
        scale[0, 4] = 0.0
        cases["scale_not_positive"] = scale
        position = self.base_gaussians.copy()
        position[0, 0] = np.nan
        cases["non_finite_gaussian_positions"] = position
        for failure, gaussians in cases.items():
            with self.subTest(failure=failure):
                report = self.self_check(gaussians)
                self.assertEqual(report["verdict"], "FAIL")
                self.assertIn(failure, report["failures"])

    def test_self_check_rejects_a_foreign_gaussian_count(self):
        report = self.self_check(self.base_gaussians[:16])
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn("gaussian_count_mismatch", report["failures"])

    def test_self_check_rejects_non_finite_and_missing_render_views(self):
        renders = self.renders.copy()
        renders[0, 0, 0, 0] = np.nan
        report = self.self_check(self.base_gaussians, renders=renders)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn("non_finite_render_values", report["failures"])
        report = self.self_check(self.base_gaussians, views=3)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn("render_view_count_mismatch", report["failures"])

    def test_missing_independent_reference_uses_the_self_contained_gate(self):
        with self.assertRaisesRegex(ValueError, "models and four pinned images"):
            self.comparator.run_probe(
                SimpleNamespace(reference_root="",
                                reference_binary="",
                                tto_steps=0,
                                views=4,
                                encoder="",
                                decoder="",
                                images=[]))

    def test_cli_rejects_missing_declared_render_views(self):
        for path, value in zip(self.paths,
                               (self.gaussians, self.gaussians,
                                self.renders[:1], self.renders[:1])):
            value.tofile(path)
        output = Path(self.directory.name) / "view-report.json"
        for views, code in ((1, 0), (4, 1)):
            with self.subTest(views=views):
                arguments = [
                    "compare_upstream_bins.py", "--ours-gaussians",
                    str(self.paths[0]), "--ref-gaussians",
                    str(self.paths[1]), "--ours-renders",
                    str(self.paths[2]), "--ref-renders",
                    str(self.paths[3]), "--views",
                    str(views), "--json",
                    str(output)
                ]
                with patch.object(self.comparator.sys, "argv", arguments):
                    self.assertEqual(self.comparator.main(), code)
                report = self.comparator.json.loads(output.read_text())
                self.assertEqual(report["views"], views)
                self.assertEqual(report["verdict"],
                                 "PASS" if code == 0 else "FAIL")
                if code:
                    self.assertIn("every selected render view",
                                  report["failures"][0])

    def test_preflight_failures_replace_stale_success_receipts(self):
        output = Path(self.directory.name) / "report.json"
        for extra, code, verdict in ((["--probe", "missing-probe"], 1,
                                      "FAIL"), (["--probe", "missing-probe",
                                                 "--tto-steps", "2"], 1,
                                                "FAIL"), ([], 1, "FAIL")):
            with self.subTest(extra=extra):
                output.write_text('{"verdict":"PASS"}')
                with patch.object(self.comparator.sys, "argv", [
                        "compare_upstream_bins.py", "--json",
                        str(output), "--threads", "4", *extra
                ]):
                    self.assertEqual(self.comparator.main(), code)
                report = self.comparator.json.loads(output.read_text())
                self.assertEqual(report["verdict"], verdict)
                self.assertTrue(report["failures"])
                self.assertEqual(report["threads"], 4)
                self.assertNotIn("gaussian_pearson", report)

    def test_tto_requires_metric_weights_before_running_inference(self):
        with self.assertRaisesRegex(ValueError, "LPIPS"):
            self.comparator.run_probe(
                SimpleNamespace(tto_steps=2,
                                views=1,
                                lpips_model="missing-metric-model.gguf"))

    def test_reference_binary_must_be_built_from_the_pinned_checkout(self):
        root = Path(self.directory.name)
        source = root / "source"
        (source / ".git").mkdir(parents=True)
        build = root / "reference-build"
        (build / "bin").mkdir(parents=True)
        binary = build / "bin/querysplat-cli"
        binary.write_bytes(b"unrelated executable")
        (build / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=" +
                                              str(root / "other-source") + "\n")
        with self.assertRaisesRegex(ValueError, "another source tree"):
            self.comparator.run_probe(
                SimpleNamespace(reference_root=str(source),
                                reference_binary=str(binary),
                                tto_steps=0,
                                views=4))

    def test_freshness_ignores_build_outputs_but_checks_submodule_sources(self):
        root = Path(self.directory.name)
        source = root / "source"
        (source / ".git").mkdir(parents=True)
        ggml = source / "cpp_ggml/third_party/map-anything-ggml/cpp_ggml/third_party/ggml"
        ggml.mkdir(parents=True)
        tracked = ggml / "ggml.c"
        tracked.write_text("/* pinned source */\n")
        build = source / "cpp_ggml/build-other"
        (build / "bin").mkdir(parents=True)
        binary = build / "bin/querysplat-cli"
        binary.write_bytes(b"reference executable")
        (build / "CMakeCache.txt").write_text(
            "CMAKE_HOME_DIRECTORY:INTERNAL=" + str(source / "cpp_ggml") + "\n")
        generated = build / "cmake_install.cmake"
        generated.write_text("# generated after the reference build\n")
        timestamp = binary.stat().st_mtime_ns
        os.utime(tracked, ns=(timestamp - 1, timestamp - 1))
        os.utime(generated, ns=(timestamp + 1, timestamp + 1))
        submodules = " pinned " + str(ggml.relative_to(source)) + "\n"
        responses = [
            self.comparator.REFERENCE_REVISION, "", submodules, b"", "",
            (str(tracked.relative_to(source)) + "\0").encode()
        ]
        args = SimpleNamespace(reference_root=str(source),
                               reference_binary=str(binary),
                               tto_steps=0,
                               views=4,
                               encoder=None)
        for stale in (False, True):
            if stale:
                os.utime(tracked, ns=(timestamp + 1, timestamp + 1))
            message = "older than source" if stale else "requires models"
            with self.subTest(stale=stale), patch.object(
                    self.comparator, "REFERENCE_GGML_DIFF",
                    self.comparator.hashlib.sha256(b"").hexdigest()), patch.object(
                        self.comparator.subprocess, "check_output",
                        side_effect=responses) as check, self.assertRaisesRegex(
                            ValueError, message):
                self.comparator.run_probe(args)
            self.assertIn("--recurse-submodules", check.call_args.args[0])

    def test_tto_compares_refined_outputs_with_matching_reference_inputs(self):
        root = Path(self.directory.name)
        source = root / "source"
        (source / ".git").mkdir(parents=True)
        build = root / "reference-build"
        (build / "bin").mkdir(parents=True)
        binary, metric = build / "bin/querysplat-cli", root / "metric.gguf"
        binary.write_bytes(b"independent executable")
        (build / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=" +
                                              str(source / "cpp_ggml") + "\n")
        metric.write_bytes(b"pinned metric weights")
        images = []
        for index in range(4):
            image = root / ("view" + str(index + 1) + ".png")
            image.write_bytes(b"\xff\xd8\xff" + b"jpeg fixture")
            images.append(str(image))
        (build / "compile_commands.json").write_text(
            self.comparator.json.dumps([{
                "file": str(source / "cpp_ggml/src/image_io.cpp"),
                "command": "cl.exe /DQS_USE_LIBJPEG=1 /c image_io.cpp",
            }]))
        args = SimpleNamespace(reference_root=str(source),
                               reference_binary=str(binary),
                               probe="candidate",
                               encoder="encoder.gguf",
                               decoder="decoder.gguf",
                               images=images,
                               backend="cpu",
                               runs=3,
                               warmup=2,
                               views=1,
                               tto_steps=2,
                               lpips_model=str(metric),
                               json=str(root / "report.json"),
                               threads=4)
        commands = []

        def run(command, **kwargs):
            commands.append((command, kwargs))
            if command[0] == "candidate":
                gaussians = command[command.index("--dump-tto-gaussians") + 1]
                renders = command[command.index("--dump-tto-renders") + 1]
                kwargs["stdout"].write(
                    '{"querysplat_tto_sampling":{"warmup_runs":2,'
                    '"measured_runs":3,"median_ms":500.0,"p95_ms":510.0}}\n')
            else:
                prefix = command[command.index("--out-prefix") + 1]
                gaussians, renders = prefix + "_gaussians.bin", prefix + "_render_images.bin"
                self.assertEqual(
                    (kwargs["cwd"] /
                     "models/gguf/lpips-vgg-f32.gguf").read_bytes(),
                    metric.read_bytes())
            self.gaussians.tofile(gaussians)
            self.renders[:1].tofile(renders)
            return SimpleNamespace(returncode=0, stdout="")

        ggml = source / "cpp_ggml/third_party/map-anything-ggml/cpp_ggml/third_party/ggml"
        ggml.mkdir(parents=True)
        submodules = " pinned cpp_ggml/third_party/map-anything-ggml/cpp_ggml/third_party/ggml\n"
        correction = Path(__file__).with_name(
            "reference-tto-linear-vjp.patch").read_bytes()
        self.assertEqual(
            self.comparator.hashlib.sha256(correction).hexdigest(),
            self.comparator.REFERENCE_TTO_VJP_DIFF)
        for dirty in ("", " M cpp_ggml/src/querysplat_graph.cpp"):
            commands.clear()
            responses = [self.comparator.REFERENCE_REVISION, dirty, submodules]
            if dirty:
                responses.append(correction)
            responses += [b"", "", b""]
            with self.subTest(corrected=bool(dirty)), patch.object(
                    self.comparator, "REFERENCE_GGML_DIFF",
                    self.comparator.hashlib.sha256(
                        b"").hexdigest()), patch.object(
                            self.comparator.subprocess,
                            "check_output",
                            side_effect=responses), patch.object(
                                self.comparator.subprocess,
                                "run",
                                side_effect=run):
                report = self.comparator.run_probe(args)
                diff_calls = [
                    call.args[0]
                    for call in
                    self.comparator.subprocess.check_output.call_args_list
                    if "diff" in call.args[0]
                ]
                self.assertTrue(
                    all("--full-index" in command for command in diff_calls))
                self.assertEqual(
                    report["reference"]["tto_linear_vjp_correction"],
                    bool(dirty))
                self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["renders"]["views"], 1)
        self.assertEqual(report["tto_steps"], 2)
        self.assertEqual(report["tto_lr"], 0.005)
        self.assertEqual(report["tto_lpips_weight"], 0.05)
        self.assertEqual(report["candidate_tto_sampling"]["measured_runs"], 3)
        self.assertEqual(report["candidate_tto_sampling"]["warmup_runs"], 2)
        self.assertEqual(report["threads"], 4)
        self.assertEqual(report["reference"]["image_decode_defines"],
                         ["QS_USE_LIBJPEG"])
        self.assertEqual(len(report["output_sha256"]), 64)
        candidate, reference = (item[0] for item in commands)
        self.assertEqual(candidate[8:10], ["3", "2"])
        for command in (candidate, reference):
            self.assertEqual(command[command.index("--threads") + 1], "4")
        self.assertNotIn("--dump-gaussians", candidate)
        self.assertEqual(candidate[candidate.index("--tto-steps") + 1], "2")
        self.assertEqual(candidate[candidate.index("--tto-lpips-weight") + 1],
                         "0.05")
        self.assertEqual(candidate[candidate.index("--tto-lr") + 1], "0.005")
        self.assertEqual(candidate[candidate.index("--tto-lpips-model") + 1],
                         str(metric))
        self.assertEqual(reference[reference.index("--tto_n_steps") + 1], "2")
        self.assertEqual(reference[reference.index("--tto_lpips_weight") + 1],
                         "0.05")
        self.assertEqual(reference[reference.index("--tto_lr") + 1], "0.005")
        self.assertIn("--use_tto", reference)
        self.assertEqual(reference[reference.index("--images") + 1], images[0])

    def test_tto_sampling_requires_actual_counts_and_valid_timings(self):
        valid = dict(warmup_runs=2, measured_runs=10, median_ms=500, p95_ms=510)

        def log(row):
            return self.comparator.json.dumps({"querysplat_tto_sampling": row},
                                              separators=(",", ":"))

        self.assertEqual(
            self.comparator.validate_tto_sampling(log(valid), 10, 2), valid)
        for key, value in (("measured_runs", 1), ("measured_runs", True),
                           ("warmup_runs", 0), ("median_ms", 0),
                           ("median_ms", float("nan")), ("p95_ms", 499),
                           ("p95_ms", float("inf")), ("p95_ms", "510")):
            with self.subTest(key=key,
                              value=value), self.assertRaises(ValueError):
                self.comparator.validate_tto_sampling(
                    log(dict(valid, **{key: value})), 10, 2)
        for text in ("", log(valid) + "\n" + log(valid), log({}), log([])):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.comparator.validate_tto_sampling(text, 10, 2)

    def test_unknown_or_untracked_reference_changes_are_rejected(self):
        root = Path(self.directory.name)
        source, build = root / "source", root / "reference-build"
        (source / ".git").mkdir(parents=True)
        (build / "bin").mkdir(parents=True)
        binary = build / "bin/querysplat-cli"
        binary.write_bytes(b"independent executable")
        (build / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=" +
                                              str(source / "cpp_ggml") + "\n")
        correction = Path(__file__).with_name(
            "reference-tto-linear-vjp.patch").read_bytes()
        for dirty, difference in (
            (" M cpp_ggml/src/querysplat_graph.cpp", b"unreviewed change"),
            (" M cpp_ggml/src/querysplat_graph.cpp\n?? extra.h", correction)):
            with self.subTest(dirty=dirty), patch.object(
                    self.comparator.subprocess,
                    "check_output",
                    side_effect=[
                        self.comparator.REFERENCE_REVISION, dirty, "",
                        difference
                    ]), patch.object(self.comparator.subprocess,
                                     "run") as execute:
                with self.assertRaisesRegex(ValueError, "unpinned source"):
                    self.comparator.run_probe(
                        SimpleNamespace(reference_root=str(source),
                                        reference_binary=str(binary),
                                        tto_steps=0,
                                        views=1))
                execute.assert_not_called()

    def test_reference_cannot_silently_fall_back_to_another_image_decoder(self):
        root = Path(self.directory.name)
        source, build = root / "source", root / "reference-build"
        (source / ".git").mkdir(parents=True)
        (build / "bin").mkdir(parents=True)
        binary = build / "bin/querysplat-cli"
        binary.write_bytes(b"independent executable")
        (build / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=" +
                                              str(source / "cpp_ggml") + "\n")
        (build / "compile_commands.json").write_text(
            self.comparator.json.dumps([{
                "file": str(source / "cpp_ggml/src/image_io.cpp"),
                "arguments": ["c++", "-c", "image_io.cpp"],
            }]))
        image = root / "misleading-extension.png"
        for magic in (b"\xff\xd8\xff" + b"jpeg fixture", b"RIFF1234WEBP"):
            with self.subTest(magic=magic):
                image.write_bytes(magic)
                with self.assertRaisesRegex(ValueError, "JPEG/WebP decoding"):
                    self.comparator.run_probe(
                        SimpleNamespace(reference_root=str(source),
                                        reference_binary=str(binary),
                                        images=[str(image)],
                                        tto_steps=0,
                                        views=1))


if __name__ == "__main__":
    unittest.main()
