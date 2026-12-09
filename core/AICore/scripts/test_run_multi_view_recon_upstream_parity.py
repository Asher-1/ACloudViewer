#!/usr/bin/env python3
"""Unit tests for the upstream MultiViewRecon parity row's reference guards."""

import importlib.util
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parent / "run_multi_view_recon_upstream_parity.py"
SPEC = importlib.util.spec_from_file_location("upstream_parity", SCRIPT)
PARITY = importlib.util.module_from_spec(SPEC)
sys.modules["upstream_parity"] = PARITY
SPEC.loader.exec_module(PARITY)

class NewerSourceTest(unittest.TestCase):
    def make_tree(self, root: Path) -> tuple[Path, Path]:
        cpp = root / "cpp_ggml"
        for rel in ("src/vggt_graph.cpp", "include/mapggml/capi.h",
                    "CMakeLists.txt", "third_party/ggml/CMakeLists.txt",
                    "third_party/ggml/src/ggml-cuda/conv2d-transpose.cu",
                    "third_party/ggml/include/ggml.h",
                    "third_party/ggml-patches/0001-k.patch"):
            path = cpp / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(rel)
            os.utime(path, (1000, 1000))
        cli = cpp / "build-cuda" / "bin" / "vggt-cli"
        cli.parent.mkdir(parents=True)
        cli.write_text("elf")
        os.utime(cli, (2000, 2000))
        return cpp, cli

    def test_binary_newer_than_every_source_is_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, cli = self.make_tree(Path(tmp))
            self.assertIsNone(PARITY.newer_source(Path(tmp), cli))

    def test_source_edited_after_build_is_stale(self):
        for rel in ("src/vggt_graph.cpp",
                    "third_party/ggml/src/ggml-cuda/conv2d-transpose.cu",
                    "third_party/ggml-patches/0001-k.patch"):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                cpp, cli = self.make_tree(Path(tmp))
                os.utime(cpp / rel, (3000, 3000))
                self.assertEqual(PARITY.newer_source(Path(tmp), cli), cpp / rel)

    def test_outputs_outside_the_compiled_sources_do_not_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            cpp, cli = self.make_tree(Path(tmp))
            bench = cpp / "benchmarks" / "RESULTS.md"
            bench.parent.mkdir()
            bench.write_text("later")
            os.utime(bench, (3000, 3000))
            self.assertIsNone(PARITY.newer_source(Path(tmp), cli))


class ReferenceEnvTest(unittest.TestCase):
    def test_every_foreign_ggml_provider_is_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            build, root = tmp / "snap", tmp / "ref"
            copy = tmp / "aicore_build" / "external" / "lib"
            toolkit = tmp / "cuda" / "lib64"
            own = root / "cpp_ggml" / "build-cuda" / "lib"
            for d in (build / "bin", copy, toolkit, own):
                d.mkdir(parents=True)
            if os.name == "nt":
                ggml_name, cudart_name = "ggml-base.dll", "cudart64_12.dll"
            elif sys.platform == "darwin":
                ggml_name, cudart_name = "libggml-base.dylib", "libcudart.12.dylib"
            else:
                ggml_name, cudart_name = "libggml-base.so.0", "libcudart.so.12"
            (copy / ggml_name).write_text("")
            (own / ggml_name).write_text("")
            (toolkit / cudart_name).write_text("")
            entries = [str(build / "bin"), str(copy), str(toolkit), str(own)]
            variable = PARITY.loader_variable()
            saved = os.environ.get(variable)
            os.environ[variable] = os.pathsep.join(entries)
            try:
                env = PARITY.reference_env(build, root)
            finally:
                if saved is None:
                    del os.environ[variable]
                else:
                    os.environ[variable] = saved
            self.assertEqual(env[variable].split(os.pathsep),
                             [str(toolkit), str(own)])


class VendoredTwinTest(unittest.TestCase):
    PATCH = (b"diff --git a/src/x.cu b/src/x.cu\n"
             b"--- a/src/x.cu\n+++ b/src/x.cu\n@@ -1 +1,2 @@\n a\n+b\n"
             b"diff --git a/src/ggml-cuda/parity/ggml-v0.24.0/k.cuh "
             b"b/src/ggml-cuda/parity/ggml-v0.24.0/k.cuh\n"
             b"new file mode 100644\n--- /dev/null\n"
             b"+++ b/src/ggml-cuda/parity/ggml-v0.24.0/k.cuh\n"
             b"@@ -0,0 +1,2 @@\n+#pragma once\n+int k;\n"
             b"\\ No newline at end of file\n")

    def test_only_new_twin_files_are_extracted_byte_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            patch = Path(tmp) / "p.patch"
            patch.write_bytes(self.PATCH)
            self.assertEqual(PARITY.vendored_twin(patch),
                             {"k.cuh": b"#pragma once\nint k;"})

    @unittest.skipUnless(PARITY.PARITY_PATCH.is_file(),
                         "generated MultiViewRecon twin has not been vendored")
    def test_repository_twin_extracts_the_three_flash_attention_sources(self):
        twin = PARITY.vendored_twin(PARITY.PARITY_PATCH)
        self.assertEqual(sorted(twin), ["fattn-common.cuh", "fattn-mma-f16.cuh",
                                        "fattn-swizzle.cuh"])
        self.assertTrue(all(data.endswith(b"\n") for data in twin.values()))


class BoundRatioTest(unittest.TestCase):
    exact = {"raw_atol": {"*": 0.0}, "raw_mean_abs_max": {}, "raw_within": {}}
    pi4 = {
        "raw_atol": {"pose.bin": 0.6, "*": float("inf")},
        "raw_mean_abs_max": {"depth.bin": 0.6},
        "raw_within": {"depth.bin": {"atol": 0.05, "rtol": 0.05,
                                      "min_fraction": 0.97}},
    }

    def stats(self, max_abs=0.0, mean_abs=0.0, within=1.0):
        return {"max_abs": max_abs, "mean_abs": mean_abs,
                "within_fraction": within}

    def test_exact_contract_passes_only_without_residual(self):
        self.assertEqual(PARITY.bound_ratio(
            {"raw": {"depth.bin": self.stats()}}, self.exact), 0.0)
        self.assertEqual(PARITY.bound_ratio(
            {"raw": {"depth.bin": self.stats(max_abs=1.0e-9)}},
            self.exact), float("inf"))

    def test_tolerance_contract_is_the_worst_normalized_margin(self):
        report = {"raw": {"depth.bin": self.stats(15.0, 0.45, 0.98165),
                          "pose.bin": self.stats(0.38)}}
        self.assertAlmostEqual(PARITY.bound_ratio(report, self.pi4), 0.75)
        report["raw"]["depth.bin"]["within_fraction"] = 0.90
        self.assertAlmostEqual(PARITY.bound_ratio(report, self.pi4), 1.0 + 0.07 / 0.97)
        report["raw"]["depth.bin"]["within_fraction"] = 0.98165
        report["raw"]["pose.bin"]["max_abs"] = 0.9
        self.assertAlmostEqual(PARITY.bound_ratio(report, self.pi4), 1.5)

    def test_one_sided_nan_fraction_is_a_bounded_margin(self):
        thresholds = dict(self.pi4,
                          raw_nan_mismatch_max={"tracks_3d.bin": 0.01})
        stats = dict(self.stats(), nan_mismatch=23544, nan_mismatch_fraction=0.0037)
        report = {"raw": {"tracks_3d.bin": stats}}
        self.assertAlmostEqual(PARITY.bound_ratio(report, thresholds), 0.37)
        stats["nan_mismatch_fraction"] = 0.02
        self.assertAlmostEqual(PARITY.bound_ratio(report, thresholds), 2.0)

    def test_comparator_tracking_profile_bounds_every_tracking_output(self):
        comparator = importlib.util.spec_from_file_location(
            "parity_comparator_tracking",
            SCRIPT.parent / "compare_multi_view_recon_parity.py")
        module = importlib.util.module_from_spec(comparator)
        comparator.loader.exec_module(module)
        profile = module.PROFILES["frames-pi4-tracking"]
        base = module.PROFILES["frames-pi4"]
        self.assertEqual(profile["raw_atol"], base["raw_atol"])
        for name in ("tracks.bin", "visibility.bin", "track_conf.bin",
                     "dynamic_mask.bin", "tracks_3d.bin"):
            self.assertIn(name, profile["raw_mean_abs_max"])
            self.assertIn(name, profile["raw_within"])
        # every geometry bound of the non-tracking profile is kept
        for name, bound in base["raw_mean_abs_max"].items():
            self.assertEqual(profile["raw_mean_abs_max"][name], bound)
        self.assertEqual(profile["raw_nan_mismatch_max"], {"tracks_3d.bin": 0.01})

    def test_comparator_one_sided_nan_is_outside_and_keeps_the_mean_finite(self):
        comparator = importlib.util.spec_from_file_location(
            "parity_comparator_nan",
            SCRIPT.parent / "compare_multi_view_recon_parity.py")
        module = importlib.util.module_from_spec(comparator)
        comparator.loader.exec_module(module)
        reference = np.ones(100, dtype="<f4")
        reference[:10] = np.nan
        candidate = reference.copy()
        stats = module.tensor_stats(candidate, reference,
                                    {"atol": 0.0, "rtol": 0.0,
                                     "min_fraction": 1.0})
        self.assertEqual((stats["count"], stats["nan_mismatch"],
                          stats["nan_mismatch_fraction"], stats["within_fraction"]),
                         (90, 0, 0.0, 1.0))
        # 4 reference-only NaN (the candidate lifts a point the reference
        # drops) and 1 candidate-only NaN: outside the tolerance, excluded
        # from the finite-sample statistics
        candidate[0:4] = 1.0
        candidate[20] = np.nan
        stats = module.tensor_stats(candidate, reference,
                                    {"atol": 0.5, "rtol": 0.0,
                                     "min_fraction": 0.9})
        self.assertEqual(stats["count"], 89)
        self.assertEqual(stats["nan_mismatch"], 5)
        self.assertAlmostEqual(stats["nan_mismatch_fraction"], 0.05)
        self.assertAlmostEqual(stats["mean_abs"], 0.0)
        # all 89 finite samples inside, of 94 compared
        self.assertAlmostEqual(stats["within_fraction"], 89 / 94)

    def test_comparator_pi4_profile_bounds_mean_and_inlier_mass(self):
        comparator = importlib.util.spec_from_file_location(
            "parity_comparator", SCRIPT.parent / "compare_multi_view_recon_parity.py")
        module = importlib.util.module_from_spec(comparator)
        comparator.loader.exec_module(module)
        reference = np.arange(100, dtype="<f4")
        exact = module.tensor_stats(reference.copy(), reference, module.PROFILES[
            "frames-pi4"]["raw_within"]["depth.bin"])
        self.assertEqual(exact["within_fraction"], 1.0)
        candidate = reference.copy()
        candidate[:5] += 50.0  # 5 chaotic pixels, 5 % of the tensor
        stats = module.tensor_stats(candidate, reference, module.PROFILES[
            "frames-pi4"]["raw_within"]["depth.bin"])
        self.assertAlmostEqual(stats["within_fraction"], 0.95)
        self.assertNotIn("within_fraction", module.tensor_stats(candidate, reference))


class ParityProfileTest(unittest.TestCase):
    """The bit-exact contract must stay the default; only the measured
    non-bit-exact (model, backend) rows may take the drift profile."""

    def route(self, architecture, model, backend):
        return PARITY.parity_profile(architecture, model, backend)

    def test_pi4_is_chaotic_on_every_backend(self):
        for backend in ("cpu", "cuda", "vulkan"):
            for model in ("pi4-f16.gguf", "pi4-q8_0.gguf"):
                self.assertEqual(self.route("pi4", model, backend),
                                 "frames-pi4")

    def test_tracking_rows_take_the_tracking_profile_only_for_pi4(self):
        for backend in ("cpu", "cuda", "vulkan"):
            for model in ("pi4-f16.gguf", "pi4-q8_0.gguf"):
                self.assertEqual(
                    PARITY.parity_profile("pi4", model, backend, True),
                    "frames-pi4-tracking")
            # no other architecture carries the tracking head: the default
            # profile stays, the runner rejects the row before comparing
            self.assertEqual(
                PARITY.parity_profile("pi3", "pi3-q8_0.gguf", backend, True),
                "frames")

    def test_every_listed_row_takes_the_drift_profile_by_stem(self):
        for stem, backend in PARITY.GGML_DRIFT_ROWS:
            for model in (f"{stem}.gguf", f"{stem}"):
                self.assertEqual(self.route("any", model, backend),
                                 "frames-ggml-drift", (model, backend))

    def test_listed_rows_only_cover_the_measured_backends(self):
        self.assertEqual({backend for _, backend in PARITY.GGML_DRIFT_ROWS},
                         {"cpu", "cuda", "vulkan"})

    def test_quant_class_does_not_decide_the_profile(self):
        # dust3r K-quant is bit-exact on CUDA/Vulkan; pi3-q5_K / q8_0 are
        # bit-exact there while pi3-f16 is not; mapanything is drift in every
        # quantization; pi3x-q8_0 is bit-exact on Vulkan only.
        for architecture, model in (("pi3", "pi3-q5_K.gguf"),
                                    ("pi3", "pi3-q8_0.gguf"),
                                    ("dust3r", "dust3r-q6_K.gguf"),
                                    ("vggt-omega",
                                     "vggt-omega-1b-512-q6_K.gguf")):
            for backend in ("cuda", "vulkan"):
                self.assertEqual(self.route(architecture, model, backend),
                                 "frames", (model, backend))
        for backend in ("cuda", "vulkan"):
            self.assertEqual(self.route("pi3", "pi3-f16.gguf", backend),
                             "frames-ggml-drift")
            for model in ("mapanything-f16.gguf", "mapanything-q8_0.gguf",
                         "mapanything-q5_K.gguf"):
                self.assertEqual(self.route("mapanything", model, backend),
                                 "frames-ggml-drift")
        self.assertEqual(self.route("pi3x", "pi3x-q8_0.gguf", "vulkan"),
                         "frames")
        self.assertEqual(self.route("pi3x", "pi3x-q8_0.gguf", "cuda"),
                         "frames-ggml-drift")

    def test_every_other_catalog_row_keeps_the_exact_contract(self):
        rows = catalog_rows() - PARITY.GGML_DRIFT_ROWS
        self.assertTrue(rows)
        for model, backend in rows:
            if model.startswith("pi4-"):
                continue
            self.assertEqual(self.route("any", f"{model}.gguf", backend),
                             "frames", (model, backend))

    def test_every_drift_row_is_a_catalog_model(self):
        # A retired model must not linger in the routing table.
        stems = {model for model, _ in catalog_rows()}
        self.assertTrue({stem for stem, _ in PARITY.GGML_DRIFT_ROWS} <= stems,
                        "retired model in GGML_DRIFT_ROWS or empty catalog")


def catalog_rows() -> set:
    """(model stem, backend) pairs the upstream-frames row runs.

    Model names are read from the owning task catalog source (the manifest
    only carries a glob); backends are the ones the matrix was measured on.
    """
    source = (SCRIPT.parents[1] / "src" / "tasks" / "multi_view_recon" /
              "multi_view_recon_model_catalog.cpp").read_text(encoding="utf-8")
    names = re.findall(r'"([\w.-]+\.gguf)"', source)
    stems = {Path(name).stem for name in names}
    return {(stem, backend) for stem in stems
            for backend in ("cpu", "cuda", "vulkan")}


if __name__ == "__main__":
    unittest.main()
