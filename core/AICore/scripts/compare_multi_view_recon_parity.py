#!/usr/bin/env python3
"""Fail-closed numerical, PLY, camera, and screenshot parity gate for qMultiViewRecon.

The candidate RAW_OUTPUT_DIR contains pose.bin, depth.bin, depth_conf.bin, and
camera_to_world.bin.  Reference files may use the same names or the historical
vggt-cli '<prefix>.<name>' layout.  This tool deliberately does not fit a new
rigid/similarity transform: both exports must already use the benchmark frame.

Two contracts exist against the pinned upstream MultiViewRecon reference
(https://github.com/Asher-1/MultiViewRecon; select with --profile):

* ``frames`` -- both sides consume the same f32 CHW tensor
  (aicore_multi_view_recon_run_frames / vggt-cli ``--bin``).  The ggml graph,
  CUDA kernel selection (parity_ node gating) and post-processing are
  bit-identical, so every raw output and every stage tensor must match
  exactly (atol 0).
* ``images`` -- both sides decode and resample the same lossless image files
  (aicore_image_view / vggt-cli ``--images``).  The reference uses stb_image +
  stb_image_resize2, AICore uses Qt decoding + its own separable Catmull-Rom;
  the resamplers agree except for ~1e-4 of the samples that differ by one
  8-bit LSB (floating-point summation order / 0.5 ties).  Thresholds are the
  measured 2-view 518x518 ceilings with headroom.  JPEG inputs are NOT covered:
  stb's built-in JPEG decoder and libjpeg disagree by up to +-3 LSB on a few
  percent of the pixels, which the model amplifies beyond these bounds.
  Two caveats measured on this tree (see the profile's comment): the bounds
  are a resampler-disagreement bound and therefore only hold for inputs near
  the preprocessing target (512x512 in, 512x512 out: max_abs 0; ETH3D
  courtyard 6205x4135 in, 624x416 out: 2.4x-3.2x over), and 518 is not
  reachable with this checkpoint at all -- its patch size is 16, so
  ``--image-size 518`` floors to 512 on both sides.  Upstream's own
  src/image_io.hpp states the same reservation: "use --bin for parity
  runs and --images only for smoke tests".
* ``frames-pi4`` -- same f32 input tensor as ``frames`` for the Pi4 checkpoint.
  Pi4 feeds the camera/depth heads through a multi-level iterative depth
  refiner that is numerically chaotic: the reference itself disagrees across
  its own backends by more than AICore disagrees with it on the same backend
  (sacre_coeur 3-view q8_0, depth mean |d|: reference cpu-vs-cuda 0.53,
  AICore-vs-reference 0.13/0.26/0.45 on cpu/vulkan/cuda), so no exact or
  pointwise bound exists.  The profile bounds the systematic error (mean
  |d|) and the inlier mass (fraction of samples inside a tolerance) with
  ceilings measured on that fixture with headroom, each tighter than the
  reference's own cross-backend spread.
* ``frames-ggml-drift`` -- the same f32 input tensor for the (model, backend)
  pairs measured non-bit-exact against the pinned reference, so no exact
  contract exists there.  Mechanisms behind the measured rows: on CPU every
  K-quant checkpoint (the decoder/head q5_K/q6_K weights keep the native
  vec_dot, whose Q8_K activation quantization differs between the pinned
  AICore ggml and the reference ggml v0.27.0) plus pi3x / vggt-1b even in
  f16/q8_0 (F32 vectorized reduction order); pi3x on CUDA (the reference
  ggml-cuda is compiled -use_fast_math, so its approximate expf feeds
  pi3x's exp(z) point map); ULP-level residues (<= 1.5e-5 points, 1.9e-6
  pose) on the mapanything family (every quantization, CUDA/Vulkan), pi3-f16
  (CUDA/Vulkan) and pi3x f16/q6_K (Vulkan).  Bit-exactness is a per-row
  fact -- dust3r/omega/vggt-1b are bit-exact everywhere, pi3-q5_K/q8_0 on
  CUDA/Vulkan -- so the rows are listed in
  run_multi_view_recon_upstream_parity.GGML_DRIFT_ROWS (the routing owner);
  every other row is bit-exact under ``frames`` and must not be routed
  here.
  The profile bounds the systematic error (mean |d|), the small tensors
  (pose / scale / text_embedding max |d|) and the inlier mass with ceilings
  measured on that fixture with headroom.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


# Per-profile defaults.  ``None`` keeps the explicit CLI value / legacy default.
PROFILES = {
    "frames": {
        "raw_atol": {
            "*": 0.0
        },
        # camera_to_world.bin is not an upstream export: the reference matrix
        # is rebuilt here from the bit-identical pose.bin in float64 while
        # AICore builds it in float32, so allow a few f32 ULPs at unit scale
        # (measured 3.7e-9 / 1.5e-6 deg).
        "c2w_matrix_atol": 1.0e-7,
        "pose_center_atol": 1.0e-7,
        "pose_angle_deg_max": 1.0e-5,
        "stage_atol": 0.0,
    },
    "images": {
        # Measured (lossless PNG, 2 views, vggt-omega-1b-512 q8_0, CUDA):
        # pose 1.953e-3 (one f32 ULP of the FoV term), depth 2.28e-2,
        # depth_conf 0.844, c2w center 2.4e-4, axes <= 0.0102 deg.
        #
        # Re-measured on this tree (2026-12-06, same checkpoint, CUDA, 32
        # threads, aicore_multi_view_recon_run_images vs vggt-cli --images
        # --image-size 512 --resize-mode balanced):
        #   * 512x512 inputs (a 1:1 resample): pose / depth / depth_conf
        #     max_abs 0 -- BIT-IDENTICAL.  Decode, normalize, graph and
        #     post-processing agree exactly on the images path; the resamplers
        #     are the only term left and a 1:1 resample has nothing to
        #     disagree about.
        #   * the ETH3D courtyard pair at native 6205x4135 (a 9.94x
        #     downscale to 624x416): pose 4.854e-3, depth 9.651e-2,
        #     depth_conf 2.613 -- 2.4x / 3.2x / 2.6x over these ceilings.
        # So the bounds below hold only for inputs near the preprocessing
        # target; they are a resampler-disagreement bound, and that
        # disagreement grows with the downscale ratio.  They are NOT
        # weakened here: a fixture whose resample ratio exceeds the
        # calibration's must fail this profile.
        "raw_atol": {
            "pose.bin": 2.0e-3,
            "depth.bin": 3.0e-2,
            "depth_conf.bin": 1.0,
            "*": 3.0e-2
        },
        "c2w_matrix_atol": 5.0e-4,
        "pose_center_atol": 5.0e-4,
        "pose_angle_deg_max": 2.0e-2,
        # Stages diverge from the first conv on the image path; report only.
        "stage_atol": float("inf"),
    },
    "frames-pi4": {
        # Measured AICore-vs-reference (sacre_coeur 3 views, pi4 f16/q8_0):
        # depth mean |d| 0.12-0.45 (reference mean depth 52), 98.2-99.95 % of
        # the pixels within 5 %, conf mean |d| <= 1.2e-3 with >= 98.99 % of
        # the pixels within 0.01, pose mean |d| <= 0.025 (translations up to
        # 48), scale |d| <= 0.08 (35).  The reference's own cross-backend
        # spread on the same tensor: depth mean |d| 0.45-0.53 / 97.3-97.5 %
        # within 5 %, conf >= 98.98 % within 0.01, scale |d| up to 0.15.
        "raw_atol": {
            "pose.bin": 0.6,
            "scale.bin": 0.2,
            "*": float("inf")
        },
        "raw_mean_abs_max": {
            "depth.bin": 0.6,
            "conf.bin": 2.0e-3,
            "points.bin": 0.6,
            "local_points.bin": 0.5,
            "pose.bin": 0.05
        },
        "raw_within": {
            "depth.bin": {
                "atol": 0.05,
                "rtol": 0.05,
                "min_fraction": 0.97
            },
            "conf.bin": {
                "atol": 0.01,
                "rtol": 0.0,
                "min_fraction": 0.985
            }
        },
        "c2w_matrix_atol": 0.1,
        "pose_center_atol": 0.1,
        "pose_angle_deg_max": 0.1,
        "stage_atol": float("inf"),
    },
    "frames-ggml-drift": {
        # Measured AICore-vs-reference (sacre_coeur 3 views, dust3r 2, every
        # GGML_DRIFT_ROWS row on its backend): pose max |d| <= 6.1e-2
        # (mapanything-q5_K cpu; translations up to 48), scale |d| <= 7e-3
        # (35), text_embedding max |d| <= 3.4e-3; depth mean |d| <= 2.8e-2
        # (median depth 0.6-31) with >= 99.97 % of the pixels within
        # 5 % + 5 %; conf mean |d| <= 4.4e-2 with >= 98.94 % within
        # 5 % + 5 %; depth_conf mean |d| <= 2.2e-2 (all within); points
        # mean |d| <= 2.0e-2; local_points mean |d| <= 6.8e-3.  Ceilings keep
        # >= 1.5x headroom on the worst row (CPU K-quant) and >= 100x on the
        # ULP-level rows.  Sparse depth/points outliers (max |d| up to 6.7
        # on chaotic pixels) are bounded through mean and inlier mass only.
        "raw_atol": {
            "pose.bin": 0.1,
            "scale.bin": 0.02,
            "text_embedding.bin": 0.01,
            "*": float("inf")
        },
        "raw_mean_abs_max": {
            "depth.bin": 0.05,
            "conf.bin": 0.07,
            "depth_conf.bin": 0.06,
            "points.bin": 0.04,
            "local_points.bin": 0.03
        },
        "raw_within": {
            "depth.bin": {
                "atol": 0.05,
                "rtol": 0.05,
                "min_fraction": 0.995
            },
            "conf.bin": {
                "atol": 0.05,
                "rtol": 0.05,
                "min_fraction": 0.98
            },
            "depth_conf.bin": {
                "atol": 0.05,
                "rtol": 0.05,
                "min_fraction": 0.95
            }
        },
        "c2w_matrix_atol": 0.1,
        "pose_center_atol": 0.1,
        "pose_angle_deg_max": 0.1,
        "stage_atol": float("inf"),
    },
    "frames-loopmap": {
        # Measured AICore-vs-loopmap-ggml (loopmap-cli --bin defaults, F32
        # accuracy profile, sacre_coeur 3 views 512x368, f16/q8_0, RTX 4090):
        # CPU rows are bit-exact (the `frames` profile atol 0). CUDA rows
        # carry the ggml v0.27.0 vs v1.2.0 operator-path difference (the
        # recurrent 8-pass loop amplifies it more on q8_0): pose max |d| <=
        # 2.5e-3, c2w matrix/center <= 2.9e-3 (angle <= 0.11 deg), depth mean
        # |d| <= 3.5e-3, points mean |d| <= 2.1e-3, intrinsics max <= 1.34 px
        # (mean <= 0.40 px), signals max <= 8.9e-3 (mean <= 4.0e-3); Vulkan
        # rows are near bit-exact (pose/intrinsics/signals equal, depth mean
        # <= 3e-7, max 5e-5). Ceilings keep ~4x or more headroom on the worst
        # CUDA row (pose max 3.98x, intrinsics max 4.49x with the 6.0 px
        # ceiling).
        "raw_atol": {
            "pose.bin": 0.01,
            "intrinsics.bin": 6.0,
            "signals.bin": 0.05,
            "*": float("inf")
        },
        "raw_mean_abs_max": {
            "pose.bin": 0.005,
            "depth.bin": 0.02,
            "points.bin": 0.015,
            "intrinsics.bin": 2.0,
            "signals.bin": 0.02
        },
        "raw_within": {
            "depth.bin": {
                "atol": 0.05,
                "rtol": 0.05,
                "min_fraction": 0.99
            },
            "points.bin": {
                "atol": 0.05,
                "rtol": 0.05,
                "min_fraction": 0.99
            }
        },
        "c2w_matrix_atol": 0.02,
        "pose_center_atol": 0.02,
        "pose_angle_deg_max": 0.5,
        "stage_atol": float("inf"),
    },
}


# Defined after the table: it extends the frames-pi4 bounds in place.
PROFILES["frames-pi4-tracking"] = {
    # frames-pi4 plus the dense motion tracking head (--tracking).  The
    # tracker consumes the chaotic refiner tokens, so its outputs inherit
    # that regime plus their own.  Measured AICore-vs-reference (kart
    # video, 8 frames stride 2, centre-cropped square 288 -> 512x512, q8_0,
    # CUDA): the query frame is the exact identity grid on both sides,
    # static pixels differ by 0.004 px and the error grows with the
    # tracked displacement (up to 1e4 px outside the frame on
    # low-visibility pixels); tracks mean |d| 1.15 px with 98.1 % within
    # 5 px + 2 %; visibility / track_conf / dynamic_mask mean |d| <=
    # 3.2e-3 with >= 99.8 % within 0.1; tracks_3d mean |d| 0.054 (median
    # |ref| 1.8), 96.5 % within 5 % + 5 %, 0.37 % of the samples lifted on
    # one side only (visibility right at the lifting threshold).  Ceilings
    # keep >= 1.5x headroom on every row.  The reference tracker builds
    # a square refinement grid and aborts on non-square frames, so this
    # row needs a square feed.
    #
    # tracks_3d is a METRIC world-space tensor, so candidate-vs-reference
    # disagreement is a RELATIVE quantity: measured 0.65 % of the reference
    # magnitude on the kart calibration row and 0.77 % on the sacre_coeur
    # pair feed, whose median |ref| is 4.57x larger.  An absolute ceiling
    # would silently change meaning with the fixture's scene scale (the
    # same 0.77 % row reads 1.38x over an absolute 0.12), so
    # raw_metric_scale names the calibration magnitude and every tracks_3d
    # bound below scales with median|reference| / 1.7886553.  The kart row
    # carries that magnitude exactly, so its bounds are byte-unchanged.
    **PROFILES["frames-pi4"],
    "raw_mean_abs_max": {**PROFILES["frames-pi4"]["raw_mean_abs_max"],
                         "tracks.bin": 2.0, "visibility.bin": 0.01,
                         "track_conf.bin": 0.01, "dynamic_mask.bin": 0.01,
                         "tracks_3d.bin": 0.12},
    "raw_within": {**PROFILES["frames-pi4"]["raw_within"],
                   "tracks.bin": {"atol": 5.0, "rtol": 0.02,
                                  "min_fraction": 0.96},
                   "visibility.bin": {"atol": 0.1, "rtol": 0.0,
                                      "min_fraction": 0.99},
                   "track_conf.bin": {"atol": 0.1, "rtol": 0.0,
                                      "min_fraction": 0.99},
                   "dynamic_mask.bin": {"atol": 0.1, "rtol": 0.0,
                                        "min_fraction": 0.99},
                   "tracks_3d.bin": {"atol": 0.05, "rtol": 0.05,
                                     "min_fraction": 0.94}},
    "raw_nan_mismatch_max": {"tracks_3d.bin": 0.01},
    # median |reference| of the calibration fixture (kart 8 frames stride 2,
    # q8_0, CUDA) -- the magnitude the bounds above were measured against.
    # Byte-exact so the calibration row scales to 1.0 and keeps its bounds.
    "raw_metric_scale": {"tracks_3d.bin": 1.7886553},
}



def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=sorted(PROFILES), default=None,
                        help="Named upstream contract; overrides the threshold "
                             "flags below unless they are given explicitly.")
    parser.add_argument("--candidate-raw", type=Path, required=True)
    parser.add_argument("--reference-raw", type=Path, required=True)
    parser.add_argument("--views", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--candidate-ply", type=Path)
    parser.add_argument("--reference-ply", type=Path)
    parser.add_argument("--candidate-result", type=Path)
    parser.add_argument("--reference-result", type=Path)
    parser.add_argument("--candidate-screenshot", type=Path)
    parser.add_argument("--reference-screenshot", type=Path)
    parser.add_argument("--candidate-stages", type=Path)
    parser.add_argument("--reference-stages", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--raw-atol", type=float, default=None,
                        help="Maximum absolute error for every raw tensor (legacy default 1e-5).")
    parser.add_argument("--pose-center-atol", type=float, default=None,
                        help="Maximum c2w camera-center absolute error; defaults to --raw-atol.")
    parser.add_argument("--pose-angle-deg-max", type=float, default=None,
                        help="Maximum right/forward/renderer-up angular error in degrees "
                             "(legacy default 1e-3).")
    parser.add_argument("--ply-rms-max", type=float, default=1.0e-4)
    parser.add_argument("--ply-p95-max", type=float, default=2.0e-4)
    parser.add_argument("--image-mae-max", type=float, default=0.0)
    parser.add_argument("--stage-atol", type=float, default=None,
                        help="Maximum absolute error per stage tensor (legacy default 1e-5).")
    parser.add_argument("--sample-count", type=int, default=100000)
    args = parser.parse_args()
    resolve_thresholds(args)
    return args


def resolve_thresholds(args) -> None:
    """Fold the profile into args; explicit CLI values always win."""
    profile = PROFILES.get(args.profile, {})
    scalar_raw = args.raw_atol
    if scalar_raw is not None:
        args.raw_atol_by_name = {"*": scalar_raw}
    elif profile:
        args.raw_atol_by_name = dict(profile["raw_atol"])
    else:
        args.raw_atol_by_name = {"*": 1.0e-5}
    fallback_raw = args.raw_atol_by_name["*"]
    if args.pose_center_atol is None:
        args.pose_center_atol = profile.get("pose_center_atol", fallback_raw)
    args.c2w_matrix_atol = (scalar_raw if scalar_raw is not None
                            else profile.get("c2w_matrix_atol", fallback_raw))
    if args.pose_angle_deg_max is None:
        args.pose_angle_deg_max = profile.get("pose_angle_deg_max", 1.0e-3)
    if args.stage_atol is None:
        args.stage_atol = profile.get("stage_atol", 1.0e-5)
    args.raw_mean_abs_max = profile.get("raw_mean_abs_max", {})
    args.raw_within = profile.get("raw_within", {})
    args.raw_nan_mismatch_max = profile.get("raw_nan_mismatch_max", {})
    args.raw_metric_scale = profile.get("raw_metric_scale", {})


def metric_scale(args, name: str, reference: np.ndarray) -> float:
    """Scale factor for metric outputs whose disagreement is relative.

    ``raw_metric_scale`` names the calibration fixture's median
    ``|reference|`` for an output; the returned factor is the row's own
    median over the reference -- the truth, never the candidate -- divided
    by it.  Bounds for that output multiply by this factor, so a ceiling
    calibrated on one scene scale keeps its meaning on another.  Outputs
    absent from the profile keep their absolute bounds (factor 1.0).
    """
    base = args.raw_metric_scale.get(name)
    if base is None or base <= 0:
        return 1.0
    finite = np.abs(reference[np.isfinite(reference)])
    if finite.size == 0:
        return 1.0
    return float(np.median(finite)) / base


def raw_atol_for(args, name: str) -> float:
    return args.raw_atol_by_name.get(name, args.raw_atol_by_name["*"])


def resolve_raw(directory: Path, name: str) -> Path:
    direct = directory / name
    if direct.is_file():
        return direct
    matches = sorted(directory.glob("*." + name))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"cannot uniquely locate {name} in {directory}")


def read_f32(path: Path, count: int) -> np.ndarray:
    values = np.fromfile(path, dtype="<f4")
    if values.size != count:
        raise ValueError(f"{path}: expected {count} f32 values, got {values.size}")
    return values


def tensor_stats(candidate: np.ndarray, reference: np.ndarray,
                 within: dict | None = None) -> dict:
    candidate = candidate.astype(np.float64)
    reference = reference.astype(np.float64)
    # NaN-padded outputs (pi4 tracks_3d outside the frame): identical NaN
    # positions are equal; a NaN on one side only is a mismatch.
    cand_nan, ref_nan = np.isnan(candidate), np.isnan(reference)
    # A NaN on one side only is a sample the two programs disagree about; it
    # counts as a mismatch (outside every tolerance) and is excluded from the
    # finite-sample statistics, so one such sample cannot poison mean_abs.
    one_sided = cand_nan ^ ref_nan
    both = cand_nan & ref_nan
    keep = ~(cand_nan | ref_nan)
    nan_mismatch = int(np.count_nonzero(one_sided))
    candidate, reference = candidate[keep], reference[keep]
    delta = np.abs(candidate - reference)
    stats = {
        "count": int(np.count_nonzero(keep)),
        "nan_mismatch": nan_mismatch,
        "nan_mismatch_fraction": float(nan_mismatch / max(1, int(one_sided.size))),
        "max_abs": float(delta.max(initial=0.0)),
        "mean_abs": float(delta.mean()) if delta.size else 0.0,
        "median_abs": float(np.median(delta)) if delta.size else 0.0,
        "p95_abs": float(np.quantile(delta, 0.95)) if delta.size else 0.0,
    }
    if within is not None:
        # share of samples inside |d| <= atol + rtol * |reference| over the
        # samples finite on both sides; a one-sided NaN is outside.
        limit = within["atol"] + within["rtol"] * np.abs(reference)
        inside = int(np.count_nonzero(delta <= limit))
        # Denominator: every sample that is not NaN on both sides.
        compared = delta.size + nan_mismatch
        stats["within_fraction"] = (float(inside / compared)
                                     if compared else 1.0)
    return stats


def pose_to_c2w(pose: np.ndarray) -> np.ndarray:
    """Convert upstream VGGT-Omega [T, quat_xyzw, fov_h, fov_w] w2c rows."""
    if pose.size % 9:
        raise ValueError("w2c pose encoding is not a multiple of 9 floats")
    rows = pose.reshape(-1, 9).astype(np.float64)
    quat = rows[:, 3:7]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    x, y, z, w = (quat[:, index] for index in range(4))
    rotation = np.empty((len(rows), 3, 3), dtype=np.float64)
    rotation[:, 0, 0] = 1 - 2 * (y * y + z * z)
    rotation[:, 0, 1] = 2 * (x * y - z * w)
    rotation[:, 0, 2] = 2 * (x * z + y * w)
    rotation[:, 1, 0] = 2 * (x * y + z * w)
    rotation[:, 1, 1] = 1 - 2 * (x * x + z * z)
    rotation[:, 1, 2] = 2 * (y * z - x * w)
    rotation[:, 2, 0] = 2 * (x * z - y * w)
    rotation[:, 2, 1] = 2 * (y * z + x * w)
    rotation[:, 2, 2] = 1 - 2 * (x * x + y * y)
    c2w = np.zeros((len(rows), 4, 4), dtype=np.float32)
    c2w[:, :3, :3] = np.transpose(rotation, (0, 2, 1))
    c2w[:, :3, 3] = -np.einsum("nij,nj->ni", c2w[:, :3, :3], rows[:, :3])
    c2w[:, 3, 3] = 1.0
    return c2w.reshape(-1)


def direction_stats(candidate: np.ndarray, reference: np.ndarray) -> dict:
    """Compare unit direction vectors without accepting a frame realignment."""
    if np.array_equal(candidate, reference):
        # arccos of the normalized dot product of identical float32 rows can
        # round to 1 - 2e-16 and report a ~1e-6 deg floor. An exact equality
        # short-circuit keeps CPU bit-exact rows at bound_ratio 0.
        stats = tensor_stats(candidate, reference)
        stats.update({
            "max_angle_deg": 0.0,
            "mean_angle_deg": 0.0,
            "p95_angle_deg": 0.0
        })
        return stats
    candidate_norm = np.linalg.norm(candidate, axis=1)
    reference_norm = np.linalg.norm(reference, axis=1)
    if np.any(candidate_norm == 0.0) or np.any(reference_norm == 0.0):
        raise ValueError("pose contains a zero-length orientation axis")
    candidate_unit = candidate / candidate_norm[:, None]
    reference_unit = reference / reference_norm[:, None]
    cosine = np.clip(np.sum(candidate_unit * reference_unit, axis=1), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cosine))
    stats = tensor_stats(candidate_unit, reference_unit)
    stats.update({
        "max_angle_deg": float(angles_deg.max(initial=0.0)),
        "mean_angle_deg": float(angles_deg.mean() if angles_deg.size else 0.0),
        "p95_angle_deg": float(np.quantile(angles_deg, 0.95) if angles_deg.size else 0.0),
    })
    return stats


def c2w_pose_stats(candidate: np.ndarray, reference: np.ndarray) -> dict:
    if candidate.size % 16 or reference.size % 16:
        raise ValueError("camera_to_world output is not a multiple of 16 floats")
    candidate_matrix = candidate.reshape(-1, 4, 4).astype(np.float64)
    reference_matrix = reference.reshape(-1, 4, 4).astype(np.float64)
    if candidate_matrix.shape != reference_matrix.shape:
        raise ValueError("camera_to_world matrix shape mismatch")
    # VtkColmap keeps OpenCV camera coordinates: +Z is forward and +Y is
    # image-down.  The renderer-facing up direction is therefore -Y.
    return {
        "matrix": tensor_stats(candidate_matrix, reference_matrix),
        "camera_center": tensor_stats(candidate_matrix[:, :3, 3],
                                      reference_matrix[:, :3, 3]),
        "right": direction_stats(candidate_matrix[:, :3, 0],
                                  reference_matrix[:, :3, 0]),
        "forward": direction_stats(candidate_matrix[:, :3, 2],
                                    reference_matrix[:, :3, 2]),
        "renderer_up": direction_stats(-candidate_matrix[:, :3, 1],
                                        -reference_matrix[:, :3, 1]),
    }


def read_binary_ply(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        header = bytearray()
        while not header.endswith(b"end_header\n"):
            line = handle.readline()
            if not line:
                raise ValueError(f"{path}: missing PLY end_header")
            header.extend(line)
        text = header.decode("ascii")
        if "format binary_little_endian 1.0" not in text:
            raise ValueError(f"{path}: only binary_little_endian PLY is supported")
        vertices = next((int(line.split()[2]) for line in text.splitlines()
                         if line.startswith("element vertex ")), None)
        if vertices is None:
            raise ValueError(f"{path}: missing vertex count")
        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        data = np.fromfile(handle, dtype=dtype, count=vertices)
    if data.size != vertices:
        raise ValueError(f"{path}: truncated vertex payload")
    return np.column_stack((data["x"], data["y"], data["z"])).astype(np.float64)


def sampled_nearest_distances(source: np.ndarray, target: np.ndarray, sample_count: int) -> np.ndarray:
    if source.size == 0 or target.size == 0:
        return np.array([np.inf])
    sample = source[np.linspace(0, len(source) - 1,
                                min(sample_count, len(source)), dtype=np.int64)]
    try:
        from scipy.spatial import cKDTree
        return cKDTree(target).query(sample, k=1, workers=-1)[0]
    except ImportError as exc:
        raise RuntimeError("scipy is required for point-cloud nearest-neighbor parity") from exc


def ply_stats(candidate: np.ndarray, reference: np.ndarray, sample_count: int) -> dict:
    forward = sampled_nearest_distances(candidate, reference, sample_count)
    reverse = sampled_nearest_distances(reference, candidate, sample_count)
    joined = np.concatenate((forward, reverse))
    return {
        "candidate_points": int(len(candidate)),
        "reference_points": int(len(reference)),
        "candidate_bbox": [candidate.min(axis=0).tolist(), candidate.max(axis=0).tolist()] if len(candidate) else [],
        "reference_bbox": [reference.min(axis=0).tolist(), reference.max(axis=0).tolist()] if len(reference) else [],
        "symmetric_nn_rms": float(np.sqrt(np.mean(joined * joined))),
        "symmetric_nn_p95": float(np.quantile(joined, 0.95)),
        "symmetric_nn_max": float(joined.max()),
    }


def stage_stats(candidate_dir: Path, reference_dir: Path, atol: float) -> dict:
    candidate = {path.name: path for path in candidate_dir.glob("*.bin")}
    reference = {path.name: path for path in reference_dir.glob("*.bin")}
    common = sorted(candidate.keys() & reference.keys())
    if not common:
        raise ValueError("stage directories have no common .bin tensors")
    output, failures = {}, []
    for name in common:
        lhs = np.fromfile(candidate[name], dtype="<f4")
        rhs = np.fromfile(reference[name], dtype="<f4")
        if lhs.size != rhs.size:
            failures.append(f"{name}: element count {lhs.size} != {rhs.size}")
            continue
        output[name] = tensor_stats(lhs, rhs)
        if output[name]["max_abs"] > atol:
            failures.append(name)
    # Lexical order is not execution order. The leading backbone observations
    # identify whether divergence begins before any transformer operation.
    stage_order = ["cpp_conv4.bin", "cpp_tokens0.bin", "cpp_blk0.bin",
                   "cpp_blk1.bin", "cpp_blk3.bin", "cpp_blk7.bin",
                   "cpp_blk11.bin", "cpp_blk15.bin", "cpp_blk19.bin",
                   "cpp_blk23.bin", "cpp_patches.bin"]
    ordered_failures = [name for name in stage_order if name in failures]
    ordered_failures.extend(name for name in failures if name not in stage_order)
    return {"common": common, "tensors": output,
            "failing_tensors": ordered_failures,
            "first_diverging_tensor": ordered_failures[0] if ordered_failures else None,
            "candidate_only": sorted(candidate.keys() - reference.keys()),
            "reference_only": sorted(reference.keys() - candidate.keys())}


def screenshot_stats(candidate_path: Path, reference_path: Path) -> dict:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for screenshot parity") from exc
    candidate = np.asarray(Image.open(candidate_path).convert("RGBA"), dtype=np.int16)
    reference = np.asarray(Image.open(reference_path).convert("RGBA"), dtype=np.int16)
    if candidate.shape != reference.shape:
        raise ValueError(f"screenshot shape mismatch: {candidate.shape} vs {reference.shape}")
    delta = np.abs(candidate - reference)
    return {"shape": list(candidate.shape), "mae": float(delta.mean()), "max_abs": int(delta.max()),
            "changed_pixels": int(np.any(delta != 0, axis=2).sum())}


def json_metadata(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    return {key: value.get(key) for key in ("architecture", "views", "height", "width", "points", "backend", "model")}


def main() -> int:
    args = parse_args()
    report = {"pass": True, "raw": {}, "failures": [],
              "profile": args.profile,
              "thresholds": {"raw_atol": args.raw_atol_by_name,
                             "c2w_matrix_atol": args.c2w_matrix_atol,
                             "pose_center_atol": args.pose_center_atol,
                             "pose_angle_deg_max": args.pose_angle_deg_max,
                             "stage_atol": args.stage_atol,
                             "raw_mean_abs_max": dict(args.raw_mean_abs_max),
                             "raw_within": dict(args.raw_within),
                             "raw_nan_mismatch_max": args.raw_nan_mismatch_max,
                             "raw_metric_scale": {}}}
    try:
        candidate_bins = {path.name: path for path in args.candidate_raw.glob("*.bin")}
        reference_bins = {}
        for name in candidate_bins:
            try:
                reference_bins[name] = resolve_raw(args.reference_raw, name)
            except FileNotFoundError:
                pass
        common_bins = sorted((candidate_bins.keys() & reference_bins.keys()) -
                             {"camera_to_world.bin"})
        if "depth.bin" not in common_bins:
            raise ValueError("both raw directories must contain depth.bin")
        if not common_bins:
            raise ValueError("raw directories have no common typed output files")
        report["raw_files"] = common_bins
        raw_values = {}
        for name in common_bins:
            candidate = np.fromfile(candidate_bins[name], dtype="<f4")
            reference = np.fromfile(reference_bins[name], dtype="<f4")
            if candidate.size != reference.size:
                report["failures"].append(
                        f"{name} element count {candidate.size} != {reference.size}")
                continue
            raw_values[name] = (candidate, reference)
            # Metric outputs carry a scene-scale-relative ceiling: the
            # effective bound is what the report (and bound_ratio) must see,
            # so the scaled value replaces the profile default in place.
            scale = metric_scale(args, name, reference)
            within = args.raw_within.get(name)
            mean_max = args.raw_mean_abs_max.get(name)
            if scale != 1.0:
                report["thresholds"]["raw_metric_scale"][name] = scale
                if mean_max is not None:
                    mean_max *= scale
                    report["thresholds"]["raw_mean_abs_max"][name] = mean_max
                if within is not None:
                    within = {**within, "atol": within["atol"] * scale}
                    report["thresholds"]["raw_within"][name] = within
            stats = tensor_stats(candidate, reference, within)
            report["raw"][name] = stats
            atol = raw_atol_for(args, name)
            if stats["max_abs"] > atol:
                report["failures"].append(
                        f"{name} max_abs {stats['max_abs']:.9g} > {atol:.9g}")
            if mean_max is not None and stats["mean_abs"] > mean_max:
                report["failures"].append(
                        f"{name} mean_abs {stats['mean_abs']:.9g} > {mean_max:.9g}")
            if within is not None and \
                    stats["within_fraction"] < within["min_fraction"]:
                report["failures"].append(
                        f"{name} within_tolerance {stats['within_fraction']:.6f} < "
                        f"{within['min_fraction']:.6f}")
            nan_max = args.raw_nan_mismatch_max.get(name)
            if nan_max is not None and \
                    stats.get("nan_mismatch_fraction", 0.0) > nan_max:
                report["failures"].append(
                        f"{name} one-sided NaN fraction "
                        f"{stats['nan_mismatch_fraction']:.6g} > {nan_max:.6g}")
        if "camera_to_world.bin" in candidate_bins and "pose.bin" in raw_values:
            candidate_c2w = np.fromfile(candidate_bins["camera_to_world.bin"], dtype="<f4")
            reference_pose = raw_values["pose.bin"][1]
            # Stride from the view count (c2w is 16/view), never from
            # divisibility: 9 views of a stride-16 pose (144) are also % 9.
            views = candidate_c2w.size // 16
            stride = reference_pose.size // views if views > 0 else 0
            try:
                reference_c2w = np.fromfile(resolve_raw(args.reference_raw,
                                                        "camera_to_world.bin"),
                                            dtype="<f4")
            except FileNotFoundError:
                reference_c2w = (pose_to_c2w(reference_pose)
                                 if stride == 9 else reference_pose)
            if candidate_c2w.size % 16 != 0 or stride not in (9, 16) or \
                    candidate_c2w.size != reference_c2w.size:
                report["failures"].append("camera_to_world.bin element count mismatch")
            else:
                pose_stats = c2w_pose_stats(candidate_c2w, reference_c2w)
                report["raw"]["camera_to_world.bin"] = pose_stats
                if pose_stats["matrix"]["max_abs"] > args.c2w_matrix_atol:
                    report["failures"].append(
                            "camera_to_world.bin matrix differs from reference pose")
                if pose_stats["camera_center"]["max_abs"] > args.pose_center_atol:
                    report["failures"].append(
                            "camera center differs from reference pose")
                for axis in ("right", "forward", "renderer_up"):
                    if pose_stats[axis]["max_angle_deg"] > args.pose_angle_deg_max:
                        report["failures"].append(
                                f"camera {axis} exceeds angular pose threshold")
        report["candidate_only_raw"] = sorted(candidate_bins.keys() - reference_bins.keys())
        report["reference_only_raw"] = sorted(
                path.name for path in args.reference_raw.glob("*.bin")
                if path not in reference_bins.values())

        if args.candidate_ply or args.reference_ply:
            if not (args.candidate_ply and args.reference_ply):
                raise ValueError("both PLY arguments are required together")
            report["ply"] = ply_stats(read_binary_ply(args.candidate_ply),
                                      read_binary_ply(args.reference_ply), args.sample_count)
            if report["ply"]["symmetric_nn_rms"] > args.ply_rms_max:
                report["failures"].append("PLY symmetric NN RMS exceeds threshold")
            if report["ply"]["symmetric_nn_p95"] > args.ply_p95_max:
                report["failures"].append("PLY symmetric NN p95 exceeds threshold")

        if args.candidate_result and args.reference_result:
            report["result_metadata"] = {"candidate": json_metadata(args.candidate_result),
                                         "reference": json_metadata(args.reference_result)}
        if args.candidate_stages or args.reference_stages:
            if not (args.candidate_stages and args.reference_stages):
                raise ValueError("both stage directory arguments are required together")
            report["stages"] = stage_stats(args.candidate_stages, args.reference_stages,
                                           args.stage_atol)
            if report["stages"]["failing_tensors"]:
                report["failures"].append("stage tensors exceed threshold")
        if args.candidate_screenshot or args.reference_screenshot:
            if not (args.candidate_screenshot and args.reference_screenshot):
                raise ValueError("both screenshot arguments are required together")
            report["screenshot"] = screenshot_stats(args.candidate_screenshot, args.reference_screenshot)
            if report["screenshot"]["mae"] > args.image_mae_max:
                report["failures"].append("screenshot MAE exceeds threshold")
    except Exception as exc:
        report["failures"].append(str(exc))
    report["pass"] = not report["failures"]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
