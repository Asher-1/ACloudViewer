#!/usr/bin/env python3
"""One validate_all row: AICore MultiViewRecon vs upstream MultiViewRecon, same bytes.

Truth is the upstream reference ``vggt-cli`` from the MultiViewRecon
repository (https://github.com/Asher-1/MultiViewRecon) executed on the exact
f32 (S,3,H,W) tensor AICore consumed.  The row is:

  1. test_multi_view_recon_upstream_frames writes frames.bin, runs
     aicore_multi_view_recon_run_frames on --backend and exports every typed
     output under the vggt-cli file names (candidate/).
  2. ``<reference>/build-<backend>/bin/vggt-cli --bin frames.bin`` (the
     current root layout; legacy checkouts use ``<reference>/cpp_ggml/build-...``)
     runs the same tensor on the same backend kind (ref/).
  3. compare_multi_view_recon_parity.py requires every common typed output
     inside its comparator profile: ``frames`` (atol 0) wherever the two
     ggml builds compute the same operator path bit-identically;
     ``frames-pi4`` for the Pi4 checkpoint (its iterative depth refiner is
     numerically chaotic, so mean/within-tolerance bounds replace the exact
     ones); ``frames-ggml-drift`` for the measured (model, backend) pairs
     whose operator path the two ggml builds implement differently -- see
     GGML_DRIFT_ROWS / parity_profile; ``frames-pi4-tracking`` when
     --tracking-query >= 0 (pi4 only: the dense motion tracking head on a
     square feed, since the reference tracker aborts on non-square frames).

``--input-mode images`` is the second gate: both programs decode and resample
the SAME lossless files, so no tensor is handed over and the only difference
left is AICore's Qt decode + separable Catmull-Rom against the reference's
stb_image + stb_image_resize2.  test_multi_view_recon_upstream_images feeds
borrowed aicore_image_view values to aicore_multi_view_recon_run_images and
the reference runs ``vggt-cli --images``; the profile is ``images``.  The
preprocessing target is part of that contract (the reference CLI defaults to
--image-size 512, AICore to the checkpoint's nominal resolution), so the
candidate reports its effective patch-floored size in geometry.json and this
script hands exactly that number to vggt-cli.  That profile's bounds are the
measured ceilings of ONE row, so like GGML_DRIFT_ROWS the calibrated rows are
listed in IMAGES_CALIBRATED_ROWS and anything else fails closed.

Fail-closed contract:

* no reference configured, or no reference build for this backend -> exit 77
  (validate_all records "skipped", which fails the gate unless the caller
  passes --allow-incomplete);
* reference source identity differs from the pinned revision / ggml revision
  / ggml working-tree diff -> exit 1 (a different program is not the truth
  this row was calibrated against);
* CUDA/Vulkan probes mirror upstream vggt-cli's default runtime profile:
  ``GGML_CUDA_DISABLE_TF32=1`` (exact F32 cuBLAS) and
  ``GGML_VK_DISABLE_COOPMAT2=1`` unless the shell already sets those variables
  (upstream's ``init_backend`` uses setenv overwrite=0);
* reference resolved a different backend than requested -> exit 1;
* candidate exports a tensor the reference does not, or the reference exports
  one outside UPSTREAM_ONLY_OUTPUTS -> exit 1 (an uncompared output is an
  unproven output).

The last stdout line is the probe's validation JSON extended with
``upstream_parity`` (max_diff, raw_files_compared, reference identity), so
validate_all's structured accuracy checks and fingerprint stability apply.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from digest_utils import sha256_file
from runtime_environment import loader_variable


def bound_ratio(report: dict, thresholds: dict) -> float:
    """Worst normalized margin against the profile bounds over every file.

    0 when no sample differs; 1 at a bound; > 1 when the comparator failed.
    A zero threshold (the exact ``frames`` contract) yields inf for any
    residual, so one scalar carries both contracts to the manifest checks.
    """
    worst = 0.0

    def raise_to(stat: float, bound: float) -> None:
        nonlocal worst
        if bound > 0:
            worst = max(worst, stat / bound)
        elif stat > 0:
            worst = float("inf")

    for name, stats in report["raw"].items():
        atol = thresholds["raw_atol"].get(name, thresholds["raw_atol"]["*"])
        if math.isfinite(atol):
            raise_to(stats["max_abs"], atol)
        mean_max = thresholds["raw_mean_abs_max"].get(name)
        if mean_max is not None:
            raise_to(stats["mean_abs"], mean_max)
        within = thresholds["raw_within"].get(name)
        if within is not None:
            # inlier-mass shortfall: 0 while met, 1 at the bound, above
            # 1 when short
            shortfall = within["min_fraction"] - stats["within_fraction"]
            if shortfall > 0:
                worst = max(worst, 1.0 + shortfall / within["min_fraction"])
        nan_max = thresholds.get("raw_nan_mismatch_max", {}).get(name)
        if nan_max is not None:
            raise_to(stats.get("nan_mismatch_fraction", 0.0), nan_max)
    return worst


SCRIPT_DIR = Path(__file__).resolve().parent
COMPARATOR = SCRIPT_DIR / "compare_multi_view_recon_parity.py"
SKIP = 77

# vggt-cli backend names (upstream src/backend.cpp init_backend).
UPSTREAM_BACKEND_NAMES = {"cpu": "CPU", "cuda": "CUDA0", "vulkan": "Vulkan0",
                          "metal": "Metal"}
# Upstream debug exports with no public AICore result accessor:
#   pose_raw.bin    -- pi3/pi3x/mapanything camera head before c2w assembly
#                      (AICore exposes the assembled pose.bin, compared);
#   points_conf.bin -- original VGGT point-head confidence (AICore exposes
#                      the depth-head confidence, compared as depth_conf.bin).
UPSTREAM_ONLY_OUTPUTS = {"pose_raw.bin", "points_conf.bin",
                         # pi4 --tracking motion-decoder tokens: an internal
                         # head input, not a public AICore result
                         "motion.bin"}
# (catalog model stem, backend) rows measured NOT bit-exact against the
# pinned reference (sacre_coeur 3 views / dust3r 2 views, 2026-11-28, every
# catalog row on cpu/cuda/vulkan, 75 rows).  Bit-exactness is a per-row fact,
# not a quant-class or architecture fact: dust3r / omega / vggt-1b are
# bit-exact on every backend and quantization, pi3-q5_K / q8_0 are bit-exact
# on CUDA and Vulkan while pi3-f16 is not, and pi3x-q8_0 is bit-exact on
# Vulkan while pi3x-f16 / q6_K are not -- so the rows are listed, not
# derived.  test_run_multi_view_recon_upstream_parity.py checks every stem
# against the catalog source so a retired model cannot linger here.
GGML_DRIFT_ROWS = frozenset({
    # CPU: every K-quant row (decoder/head native vec_dot with Q8_K
    # activation quantization), pi3x and vggt-1b f16/q8_0 (F32 vectorized
    # reduction order)
    ("dust3r-q6_K", "cpu"),
    ("mapanything-q5_K", "cpu"),
    ("pi3-q5_K", "cpu"),
    ("pi3x-f16", "cpu"),
    ("pi3x-q6_K", "cpu"),
    ("pi3x-q8_0", "cpu"),
    ("vggt-1b-f16", "cpu"),
    ("vggt-1b-q8_0", "cpu"),
    ("vggt-omega-1b-256-text-q6_K", "cpu"),
    ("vggt-omega-1b-416-reproduce-q6_K", "cpu"),
    ("vggt-omega-1b-512-q6_K", "cpu"),
    # CUDA: pi3x (the reference ggml-cuda is compiled -use_fast_math, so its
    # approximate expf feeds the exp(z) point map); mapanything (every
    # quantization) and pi3-f16 (ULP-level, <= 1.4e-5 points / 1.9e-6 pose)
    ("mapanything-f16", "cuda"),
    ("mapanything-q5_K", "cuda"),
    ("mapanything-q8_0", "cuda"),
    ("pi3-f16", "cuda"),
    ("pi3x-f16", "cuda"),
    ("pi3x-q6_K", "cuda"),
    ("pi3x-q8_0", "cuda"),
    # Vulkan: same mapanything / pi3-f16 ULP-level residues, pi3x f16/q6_K
    ("mapanything-f16", "vulkan"),
    ("mapanything-q5_K", "vulkan"),
    ("mapanything-q8_0", "vulkan"),
    ("pi3-f16", "vulkan"),
    ("pi3x-f16", "vulkan"),
    ("pi3x-q6_K", "vulkan"),
})

# (catalog model stem, backend) rows the ``images`` comparator profile is
# calibrated on: lossless PNG, 2 views, vggt-omega-1b-512 q8_0, CUDA (see
# PROFILES["images"]).  The two resamplers disagree by ~1e-4 of the samples at
# one 8-bit LSB, and the model amplifies that by an amount that depends on the
# checkpoint, so the measured ceilings of one row are not a contract for any
# other -- the rows are listed, not derived, exactly like GGML_DRIFT_ROWS.
IMAGES_CALIBRATED_ROWS = frozenset({("vggt-omega-1b-512-q8_0", "cuda")})
# vggt-cli --resize-mode (upstream src/cli.cpp); AICore also knows
# max_size_nocrop / square, which the reference cannot reproduce.
UPSTREAM_RESIZE_MODES = ("balanced", "max_size")


def parity_profile(architecture: str, model_name: str, backend: str,
                   tracking: bool = False) -> str:
    """Comparator profile for one (model, backend) row.

    ``frames`` (atol 0) is the default contract: the pinned AICore ggml and
    the reference ggml were measured bit-identical on every catalog row
    outside GGML_DRIFT_ROWS.  A row listed there has no bit-exact contract
    and is bounded by the frames-ggml-drift profile of
    compare_multi_view_recon_parity.py instead.  ``tracking`` (the --tracking
    head enabled) is only defined for pi4.
    """
    if architecture == "pi4":
        return "frames-pi4-tracking" if tracking else "frames-pi4"
    if (Path(model_name).stem, backend) in GGML_DRIFT_ROWS:
        return "frames-ggml-drift"
    return "frames"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True,
                        help="AICore build tree; its library dirs are removed "
                             "from the reference process environment.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--image2", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--reference", default="",
                        help="pinned upstream reference checkout root; "
                             "empty = not configured.")
    parser.add_argument("--expect-revision", required=True)
    parser.add_argument("--expect-ggml-revision", required=True)
    parser.add_argument("--expect-ggml-diff-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input-mode", choices=("frames", "images"),
                        default="frames",
                        help="frames: both programs consume the candidate's "
                             "f32 tensor (--bin); images: both decode and "
                             "resample the same lossless files (--images)")
    parser.add_argument("--image-size", type=int, default=0,
                        help="images rows only: preprocessing longest-side "
                             "target; 0 (default) keeps the checkpoint's "
                             "nominal resolution. The candidate reports the "
                             "effective patch-floored value and the reference "
                             "is given exactly that.")
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--tracking-query", type=int, default=-1,
                        help="pi4 dense motion tracking query frame after "
                             "sampling (>= 0 enables --tracking on both "
                             "sides; needs a pi4 model)")
    parser.add_argument("--square-feed", action="store_true",
                        help="tracking rows: centre-crop the pair feed to a "
                             "square of the shorter side (PNG, under --out) "
                             "before both programs run; the reference "
                             "tracker aborts on non-square frames")
    return parser.parse_args()


def skip(message: str) -> int:
    print(f"SKIP: {message}", file=sys.stderr)
    return SKIP


def fail(message: str) -> int:
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout


def upstream_source_root(root: Path) -> Path:
    """Source tree of the upstream checkout.

    MultiViewRecon promoted its former ``cpp_ggml/`` tree to the repository
    root; legacy pinned checkouts still carry it under ``cpp_ggml/``.
    """
    if (root / "src").is_dir():
        return root
    legacy = root / "cpp_ggml"
    return legacy if (legacy / "src").is_dir() else root


def upstream_cli(root: Path, backend: str) -> Path:
    """vggt-cli path for either the root or the legacy ``cpp_ggml/`` layout."""
    for source in (upstream_source_root(root), root / "cpp_ggml"):
        cli = source / f"build-{backend}" / "bin" / "vggt-cli"
        if cli.is_file():
            return cli
    return upstream_source_root(root) / f"build-{backend}" / "bin" / "vggt-cli"


def reference_identity(root: Path) -> dict:
    """Source identity of the reference program (not of its binaries).

    The top-level diff ignores submodules and untracked files; the ggml
    submodule is pinned by commit plus the sha256 of its full working-tree
    diff, because the calibrated reference carries an uncommitted kernel.
    """
    ggml = upstream_source_root(root) / "third_party" / "ggml"
    return {
        "revision": git(root, "rev-parse", "HEAD").decode().strip(),
        "tree_diff_sha256": hashlib.sha256(git(
            root, "diff", "HEAD", "--binary", "--ignore-submodules=all")).hexdigest(),
        "ggml_revision": git(ggml, "rev-parse", "HEAD").decode().strip(),
        "ggml_diff_sha256": hashlib.sha256(
            git(ggml, "diff", "HEAD", "--binary")).hexdigest(),
    }



def newer_source(root: Path, binary: Path) -> Path | None:
    """First reference source file modified after ``binary`` was linked.

    Covers what vggt-cli is compiled from: upstream sources/headers/CMake,
    the ggml submodule and the *.patch files CMake applies to it (the
    ggml-patches README is documentation, not a compiled input). O(files)
    stat calls (a few thousand).
    """
    built = binary.stat().st_mtime
    cpp = upstream_source_root(root)
    ggml = cpp / "third_party" / "ggml"
    files = [cpp / "CMakeLists.txt", ggml / "CMakeLists.txt"]
    for tree in (cpp / "src", cpp / "include", ggml / "src", ggml / "include"):
        files.extend(path for path in tree.rglob("*") if path.is_file())
    files.extend((cpp / "third_party" / "ggml-patches").glob("*.patch"))
    for path in files:
        if path.is_file() and path.stat().st_mtime > built:
            return path
    return None


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def convert_reference_intrinsics(out_dir: Path, geometry: dict) -> None:
    """Rewrite the reference MoGe normalized intrinsics to AICore's public
    pixel contract (fx, fy, cx, cy) with the same float32 formula.

    The candidate probe exports aicore_multi_view_recon_result_intrinsics
    directly; converting it back to a normalized 3x3 in the probe would
    introduce a 1-ULP multiply/divide round-trip error unrelated to model
    numerics. The reference's normalized matrix is converted once here.
    """
    ref = out_dir / "ref" / "up.intrinsics.bin"
    if not ref.is_file():
        return
    raw = ref.read_bytes()
    if len(raw) % (9 * 4) != 0:
        return
    values = list(struct.unpack("<%df" % (len(raw) // 4), raw))
    views = len(values) // 9
    width = float(geometry["W"])
    height = float(geometry["H"])
    pixels = []
    for v in range(views):
        m = values[v * 9:(v + 1) * 9]
        pixels.extend((
            _f32(_f32(m[0]) * width),
            _f32(_f32(m[4]) * height),
            _f32(_f32(m[2]) * width),
            _f32(_f32(m[5]) * height),
        ))
    ref.write_bytes(struct.pack("<%df" % len(pixels), *pixels))



def candidate_env(backend: str) -> dict:
    """Environment for the candidate probe.

    Upstream MultiViewRecon v0.27.0's vggt-cli resolves BackendOptions defaults
    before device init: CUDA exact-F32 cuBLAS (``GGML_CUDA_DISABLE_TF32=1``)
    and Vulkan with NV_coopmat2 off (``GGML_VK_DISABLE_COOPMAT2=1``), each
    using setenv overwrite=0 so an explicit shell value wins. The parity gate
    mirrors those defaults on the candidate probe so both sides run the same
    backend profile; ggml snapshots both knobs process-wide at device init, so
    there is no task-local switch.
    """
    env = dict(os.environ)
    if backend == "cuda" and "GGML_CUDA_DISABLE_TF32" not in env:
        env["GGML_CUDA_DISABLE_TF32"] = "1"
    if backend == "vulkan" and "GGML_VK_DISABLE_COOPMAT2" not in env:
        env["GGML_VK_DISABLE_COOPMAT2"] = "1"
    return env


def reference_env(build: Path, root: Path) -> dict:
    """Environment for vggt-cli without any foreign libggml.

    vggt-cli resolves its own ggml through RUNPATH, but LD_LIBRARY_PATH takes
    precedence; an entry that provides another libggml (the AICore build
    tree, or any copy of its libraries) loads that patched ggml into the
    reference process (measured: GGML_ASSERT abort / a different program).
    Entries inside the candidate build and entries holding a libggml* outside
    the reference checkout are dropped, so toolkit paths such as the CUDA
    runtime remain visible.
    """
    env = dict(os.environ)
    build = build.resolve()
    root = root.resolve()

    def foreign(entry: str) -> bool:
        path = Path(entry).resolve()
        if path.is_relative_to(build):
            return True
        if path.is_relative_to(root) or not path.is_dir():
            return False
        return any(any(path.glob(pattern)) for pattern in
                   ("libggml*", "ggml*.dll", "libggml*.dll"))

    key = loader_variable()
    if key in env:
        kept = [entry for entry in env[key].split(os.pathsep)
                if entry and not foreign(entry)]
        if kept:
            env[key] = os.pathsep.join(kept)
        else:
            del env[key]
    return env


def foreign_ggml(cli: Path, env: dict, root: Path) -> list[str]:
    """libggml* the dynamic loader would bind for ``cli`` outside ``root``.

    Linux only (ldd); elsewhere the environment filter above is the guard.
    """
    ldd = shutil.which("ldd")
    if ldd is None:
        return []
    out = subprocess.run([ldd, str(cli)], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True).stdout
    root = root.resolve()
    bad = []
    for line in out.splitlines():
        name, _, target = line.strip().partition(" => ")
        if not name.startswith("libggml"):
            continue
        resolved = target.split(" (")[0].strip()
        if not resolved or resolved == "not found" or \
                not Path(resolved).resolve().is_relative_to(root):
            bad.append(f"{name} => {resolved or '?'}")
    return bad


def run(command: list, env: dict | None, log: Path, timeout: int) -> tuple[int, str]:
    completed = subprocess.run(command, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               timeout=timeout, check=False)
    log.write_text(completed.stdout, encoding="utf-8")
    return completed.returncode, completed.stdout


def square_feed(image: Path, image2: Path,
                out: Path) -> tuple[Path, Path, int]:
    """Deterministic square crop of the pair feed.

    Both frames take the same square: the shorter side of the smaller frame,
    centred in each image."""
    from PIL import Image  # the comparator's decoder; no new dependency

    square_dir = out / "square"
    square_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image) as first, Image.open(image2) as second:
        side = min(first.size[0], first.size[1], second.size[0], second.size[1])
    paths = []
    for index, source in enumerate((image, image2)):
        with Image.open(source) as handle:
            handle = handle.convert("RGB")
            left = (handle.width - side) // 2
            top = (handle.height - side) // 2
            target = square_dir / f"{index}.png"
            handle.crop((left, top, left + side, top + side)).save(target)
        paths.append(target)
    return paths[0], paths[1], side


def last_json(text: str) -> dict | None:
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def main() -> int:
    args = parse_args()
    backend = args.backend.lower()
    if backend not in UPSTREAM_BACKEND_NAMES:
        return skip(f"no upstream vggt-cli backend name for '{args.backend}'")
    images = args.input_mode == "images"
    if images:
        row = (Path(args.model.name).stem, backend)
        if row not in IMAGES_CALIBRATED_ROWS:
            return fail(f"the images profile is calibrated on "
                        f"{sorted(IMAGES_CALIBRATED_ROWS)}, not {row}")
        if args.views != 2:
            return fail("--input-mode images is a 2-view pair "
                        f"(the profile's calibration), got --views {args.views}")
        if args.tracking_query >= 0:
            return fail("--input-mode images has no tracking bounds: the "
                        "images profile is not calibrated for the pi4 "
                        "tracking head")
        if args.image_size < 0:
            return fail(f"--image-size must be >= 0, got {args.image_size}")
    if not args.reference:
        return skip("pinned upstream reference not configured "
                    "(validate_all --reference "
                    "multi_view_recon_ggml=<checkout>)")
    root = Path(args.reference).expanduser().resolve()
    cli = upstream_cli(root, backend)
    if not cli.is_file():
        return skip(f"no upstream reference build for {backend}: {cli}")
    try:
        identity = reference_identity(root)
    except (OSError, subprocess.CalledProcessError) as exc:
        return fail(f"cannot read reference source identity under {root}: {exc}")
    expected = {"revision": args.expect_revision,
                "tree_diff_sha256": hashlib.sha256(b"").hexdigest(),
                "ggml_revision": args.expect_ggml_revision,
                "ggml_diff_sha256": args.expect_ggml_diff_sha256}
    drift = [f"{key} {identity[key]} != pinned {value}"
             for key, value in expected.items() if identity[key] != value]
    if drift:
        return fail("reference source differs from the pinned truth: " +
                    "; ".join(drift))
    stale = newer_source(root, cli)
    if stale is not None:
        # The identity above pins the SOURCE; a binary built before its last
        # edit is a different program than the pinned one.
        return fail(f"reference build {cli} is older than its source {stale}; "
                    f"rebuild build-{backend}")
    ref_env = reference_env(args.build, root)
    foreign = foreign_ggml(cli, ref_env, root)
    if foreign:
        return fail("reference vggt-cli would bind a libggml outside the "
                    f"reference checkout: {', '.join(foreign)}")

    # Thread count is resolved here so both programs use the same value
    # (both treat 0 as hardware concurrency, but only an explicit number is
    # auditable in the report).
    threads = args.threads if args.threads > 0 else (os.cpu_count() or 1)
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "ref").mkdir(parents=True)

    square_side = 0
    if args.square_feed:
        if args.tracking_query < 0:
            return fail("--square-feed only applies to --tracking-query rows")
        try:
            args.image, args.image2, square_side = square_feed(
                Path(args.image), Path(args.image2), out)
        except (OSError, ValueError) as exc:
            return fail(f"cannot build the square feed: {exc}")

    tracking = [str(args.tracking_query)] if args.tracking_query >= 0 else []
    probe_argv = [str(args.probe), str(args.model), args.image, args.image2,
                  backend, str(out), "2" if images else str(args.views),
                  "1", "0", str(threads), ""]
    probe_argv += ([str(args.image_size)] if images else []) + tracking
    code, text = run(probe_argv, candidate_env(backend), out / "candidate.log",
                     args.timeout)
    if code != 0:
        print(text[-4000:], file=sys.stderr)
        return code if code == SKIP else fail(f"candidate probe exit {code}")
    probe_json = last_json(text)
    geometry = json.loads((out / "geometry.json").read_text(encoding="utf-8"))
    if probe_json is None:
        return fail("candidate probe printed no validation JSON")
    if images:
        # A frames probe would still produce exports here, so name the row it
        # actually ran instead of comparing two different contracts.
        if geometry.get("input") != "images":
            return fail("--input-mode images needs the images probe "
                        "(test_multi_view_recon_upstream_images); the "
                        f"candidate reported input={geometry.get('input')!r}")
        if geometry.get("resize_mode") not in UPSTREAM_RESIZE_MODES:
            return fail("candidate resize mode "
                        f"{geometry.get('resize_mode')!r} is not a vggt-cli "
                        f"--resize-mode ({UPSTREAM_RESIZE_MODES})")

    tracking = args.tracking_query >= 0
    if tracking:
        # The reference tracker only exists for pi4 and builds a square
        # refinement grid (G = h/4 for both axes), so it aborts in
        # ggml_reshape on a non-square frame.
        if geometry["architecture"] != "pi4":
            return fail(f"--tracking-query needs a pi4 model, got "
                        f"{geometry['architecture']}")
        if geometry["H"] != geometry["W"]:
            return fail("--tracking-query needs square frames, got "
                        f"{geometry['W']}x{geometry['H']}")
    tracking_cli = (["--tracking", "--query-frame",
                     str(args.tracking_query)]
                    if args.tracking_query >= 0 else [])
    if images:
        # The preprocessing target is the contract, not a default: hand the
        # reference the candidate's own effective (patch-floored) size.  One
        # --images per file: the reference parser pushes exactly one value per
        # occurrence (src/cli.cpp), so the usage string's "a.jpg [b.jpg ...]"
        # is not a variadic flag.
        reference_argv = [str(cli), "--model", str(args.model)]
        for path in (args.image, args.image2):
            reference_argv += ["--images", str(path)]
        reference_argv += ["--image-size", str(geometry["image_size"]),
                           "--resize-mode", geometry["resize_mode"],
                           "--threads", str(threads),
                           "--out-prefix", str(out / "ref" / "up")]
    else:
        reference_argv = [str(cli), "--model", str(args.model),
                          "--bin", str(out / "frames.bin"),
                          "--H", str(geometry["H"]), "--W", str(geometry["W"]),
                          "--S", str(geometry["S"]), "--threads", str(threads),
                          "--out-prefix", str(out / "ref" / "up")] + tracking_cli
    code, text = run(reference_argv, ref_env, out / "reference.log", args.timeout)
    if code != 0:
        print(text[-4000:], file=sys.stderr)
        return fail(f"reference vggt-cli exit {code}")
    meta = json.loads((out / "ref" / "up.meta.json").read_text(encoding="utf-8"))
    if meta.get("backend") != UPSTREAM_BACKEND_NAMES[backend]:
        return fail(f"reference resolved backend {meta.get('backend')!r}, "
                    f"requested {UPSTREAM_BACKEND_NAMES[backend]!r}")
    if [meta.get(key) for key in ("S", "H", "W")] != \
            [geometry[key] for key in ("S", "H", "W")]:
        return fail(f"reference geometry {meta} != candidate {geometry}")
    convert_reference_intrinsics(out, geometry)

    candidate = {path.name for path in (out / "candidate").glob("*.bin")}
    reference = {path.name.removeprefix("up.")
                 for path in (out / "ref").glob("up.*.bin")}
    unmatched = sorted(candidate - reference)
    unexpected = sorted(reference - candidate - UPSTREAM_ONLY_OUTPUTS)
    if unmatched or unexpected:
        return fail(f"output sets differ: candidate-only {unmatched}, "
                    f"reference-only {unexpected}")

    report_path = out / "parity.json"
    profile = ("images" if images else
               parity_profile(geometry["architecture"], args.model.name,
                              backend, tracking))
    code, text = run([sys.executable, str(COMPARATOR), "--profile", profile,
                      "--candidate-raw", str(out / "candidate"),
                      "--reference-raw", str(out / "ref"),
                      "--report", str(report_path)],
                     None, out / "compare.log", args.timeout)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    max_diff = max((stats["max_abs"] for stats in report["raw"].values()
                    if "max_abs" in stats), default=float("inf"))
    probe_json["upstream_parity"] = {
        "profile": profile,
        "square_feed_side": square_side,
        "architecture": geometry["architecture"],
        "views": geometry["S"], "height": geometry["H"], "width": geometry["W"],
        "threads": threads,
        "max_diff": max_diff,
        "bound_ratio": bound_ratio(report, report["thresholds"]),
        "per_file": report["raw"],
        "raw_files_compared": len(report.get("raw_files", [])),
        "per_file_max_abs": {name: stats["max_abs"]
                             for name, stats in report["raw"].items()
                             if "max_abs" in stats},
        "failures": report["failures"],
        "reference": dict(identity, backend=meta["backend"],
                          cli_sha256=sha256_file(cli)),
    }
    print(json.dumps(probe_json, sort_keys=True))
    if code != 0 or not report["pass"]:
        return fail(f"upstream {args.input_mode} parity: " +
                    "; ".join(report["failures"][:6]))
    # A passing row is fully summarized by parity.json (every bound met; the
    # per-file mean_abs / within_fraction carry the tolerance profiles); its
    # ~20 MB of raw tensors per model are only kept for failing rows,
    # where they are the diagnosis input.
    if not images:
        (out / "frames.bin").unlink()
    shutil.rmtree(out / "candidate")
    for path in (out / "ref").glob("*.bin"):
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
