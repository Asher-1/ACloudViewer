#!/usr/bin/env python3
"""Materialize the RAM demo reference in a transient, pinned upstream cache.

The repository deliberately contains no generated RAM logits.  This wrapper
resolves the official PyTorch graph from the pinned recognize-anything-ggml
checkout for the exact published GGUF and, for CPU Q8, also records the
upstream CPU activation-quantized graph.  It then delegates the actual probe
to ``test_tagging_probe`` with the resulting cache as ``--reference-dir``.
The separate annotation-checkpoint path compares the pinned original export's
selected tags with the native result, without substituting a GGUF-derived truth.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from runtime_environment import executable_name, is_windows, loader_variable, windows_reference_path

REVISION = "136d09dff71802bc7b6abedb326785bca8b2fcb4"
SCRIPT = "cpp_ggml/scripts/parity_reference.py"
ANNOTATION_REVISION = "52017c623014d5c8f23bce90761d9f1df9a8a9e1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def family(model: Path) -> str:
    if model.name.startswith("ram_plus_"):
        return "ram_plus"
    if model.name.startswith("tag2text_"):
        return "tag2text"
    if model.name.startswith("ram_"):
        return "ram"
    raise ValueError(f"model is not in the RAM catalog: {model.name}")


def cache_for(root: Path,
              upstream: Path,
              model: Path,
              image: Path,
              resize_key: str = "") -> Path:
    revision = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise RuntimeError(
            f"AICORE_TEST_RAM_UPSTREAM must be revision {REVISION}; got {revision}"
        )
    digest = hashlib.sha256()
    digest.update(b"ram-demo-reference-v2\0")
    digest.update(revision.encode())
    digest.update(resize_key.encode())
    for path in (model, image):
        digest.update(path.name.encode())
        digest.update(sha256(path).encode())
    destination = root / digest.hexdigest()
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "provenance.txt").write_text(
        f"upstream_revision={revision}\n"
        f"model={model}\nmodel_sha256={sha256(model)}\n"
        f"image={image}\nimage_sha256={sha256(image)}\n",
        encoding="utf-8",
    )
    return destination


def annotation_preprocess(image: Path, upstream: str) -> tuple[object, str]:
    """Execute the pinned source method, without loading its ONNX model."""
    if not upstream:
        raise RuntimeError(
            "--annotation-upstream is required for OpenCV RAM preprocessing")
    root = Path(upstream).resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    expected = ANNOTATION_REVISION
    if revision != expected:
        raise RuntimeError(
            f"AnyLabeling reference requires {expected}; got {revision}")
    source = root / "anylabeling/services/auto_labeling/__base__/ram.py"
    committed = subprocess.check_output([
        "git", "-C",
        str(root), "show", f"{expected}:{source.relative_to(root)}"
    ])
    if committed != source.read_bytes():
        raise RuntimeError("modified AnyLabeling RAM reference")

    import cv2
    import numpy as np
    from PIL import Image

    tree = ast.parse(source.read_text())
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RecognizeAnything")
    method = next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "preprocess")
    namespace = {"cv2": cv2, "np": np}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(source),
                "exec"), namespace)
    pixels = np.asarray(Image.open(image).convert("RGB"))
    return namespace["preprocess"](
        None, pixels, (384, 384)), f"{revision}:{sha256(source)}:opencv"


def checkpoint_reference(args: argparse.Namespace, unknown: list[str]) -> int:
    """Compare original exported selected tags, independently of GGUF weights."""
    import numpy as np
    import onnxruntime as ort
    import yaml

    if args.resize_mode != 1 or family(Path(args.model)) == "tag2text":
        raise RuntimeError(
            "original RAM reference requires RAM/RAM++ OpenCV mode")
    checkpoint = Path(args.annotation_checkpoint).resolve()
    if not args.annotation_checkpoint_sha256 or sha256(
            checkpoint) != args.annotation_checkpoint_sha256:
        raise RuntimeError("original RAM checkpoint pin mismatch")
    blob, preprocess_identity = annotation_preprocess(Path(args.image),
                                                      args.annotation_upstream)
    root = Path(args.annotation_upstream).resolve()
    stem = "ram_plus_swin_large_14m" if family(Path(
        args.model)) == "ram_plus" else "ram_swin_large_14m"
    config = root / "anylabeling/configs/auto_labeling" / (stem + ".yaml")
    vocabulary = root / "anylabeling/services/auto_labeling/configs/ram/ram_tag_list.txt"
    for path in (config, vocabulary):
        committed = subprocess.check_output([
            "git", "-C",
            str(root), "show", f"{ANNOTATION_REVISION}:{path.relative_to(root)}"
        ])
        if committed != path.read_bytes():
            raise RuntimeError("modified original RAM config/vocabulary")
    names = vocabulary.read_text(encoding="utf-8").splitlines()
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(checkpoint),
                                   sess_options=options,
                                   providers=["CPUExecutionProvider"])
    selected, batch = session.run(None, {session.get_inputs()[0].name: blob})
    if selected.shape != (1, len(names)) or batch.tolist() != [
            1
    ] or not np.isin(selected, [0, 1]).all():
        raise RuntimeError("original RAM selected-tag output contract differs")
    reference = np.flatnonzero(selected[0] == 1).tolist()
    del session
    command = [
        str(Path(args.probe).resolve()), "--model",
        str(Path(args.model).resolve()), "--backend", args.backend, "--image",
        str(Path(args.image).resolve()), "--threads",
        str(args.threads), "--cpu-precision",
        str(args.cpu_precision), "--resize-mode", "1", *unknown
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    sys.stderr.write(result.stderr)
    if result.returncode:
        sys.stdout.write(result.stdout)
        return result.returncode
    report = json.loads(result.stdout.strip().splitlines()[-1])
    row = report["rows"][0]
    if len(report["rows"]) != 1 or len(row["all_tags"]) != len(names) or any(
            tag["index"] != i or tag["name"] != names[i]
            for i, tag in enumerate(row["all_tags"])):
        raise RuntimeError("native RAM vocabulary differs from original source")
    candidate = sorted(tag["index"] for tag in row["tags"])
    missing = sorted(set(reference) - set(candidate))
    extra = sorted(set(candidate) - set(reference))
    report.update(
        original_checkpoint_sha256=args.annotation_checkpoint_sha256,
        reference_id=
        f"xanylabeling@{ANNOTATION_REVISION}:{args.annotation_checkpoint_sha256}",
        reference_runtime=ort.__version__,
        source_config_sha256=sha256(config),
        source_checkpoint_url=yaml.safe_load(config.read_text())["model_path"],
        source_vocabulary_sha256=sha256(vocabulary),
        preprocess_identity=preprocess_identity,
        input_sha256=hashlib.sha256(blob.tobytes()).hexdigest(),
        original_tag_count=len(reference),
        native_tag_count=len(candidate),
        missing_tag_indices=missing,
        extra_tag_indices=extra,
        selected_tag_mismatch_count=len(missing) + len(extra),
        original_tag_match=int(reference == candidate),
        token_hash=hashlib.sha256(np.array(candidate,
                                           dtype="<i4").tobytes()).hexdigest(),
        scope=
        "Exact original exported selected tags and complete native vocabulary; presentation/workflow acceptance is separate"
    )
    report["pass"] = bool(report["stable"] and reference == candidate and
                          args.backend.lower() in report["device"].lower())
    sys.stdout.write(json.dumps(report) + "\n")
    return 0 if report["pass"] else 1


def materialize(args: argparse.Namespace, unknown: list[str]) -> int:
    upstream_text = os.environ.get("AICORE_TEST_RAM_UPSTREAM")
    if not upstream_text:
        raise RuntimeError(
            "Set AICORE_TEST_RAM_UPSTREAM to the pinned recognize-anything-ggml checkout"
        )
    upstream = Path(upstream_text).resolve()
    model = Path(args.model).resolve()
    image = Path(args.image).resolve()
    if not (model.is_file() and image.is_file()):
        raise RuntimeError(f"missing model or image: {model}, {image}")
    resized = None
    resize_key = ""
    if args.resize_mode == 1:
        resized, resize_key = annotation_preprocess(image,
                                                    args.annotation_upstream)
    cache = cache_for(
        Path(args.reference_cache).resolve(), upstream, model, image,
        resize_key)
    input_args = []
    if resized is not None:
        input_path = cache / "annotation-input.f32"
        resized.tofile(input_path)
        input_args = ["--input-bin", str(input_path)]
        with (cache / "provenance.txt").open("a") as stream:
            stream.write(
                f"annotation_preprocess={resize_key}\ninput_sha256={sha256(input_path)}\n"
            )
    base = model.name[:-5] + "-demo1-pytorch-gguf-logits.f32"
    pytorch = cache / base
    if not pytorch.is_file():
        output = cache / "pytorch"
        command = [
            sys.executable,
            str(upstream / SCRIPT),
            "--model",
            family(model),
            "--gguf",
            str(model),
            "--image",
            str(image),
            "--output",
            str(output),
            *input_args,
        ]
        subprocess.run(command, cwd=upstream, check=True)
        generated = output / "logits.bin"
        if not generated.is_file():
            raise RuntimeError(f"upstream did not write {generated}")
        shutil.copyfile(generated, pytorch)

    if args.backend.lower() == "cpu" and model.name.endswith("-q8_0.gguf"):
        cpu = cache / (model.name[:-5] + ".cpu.f32")
        if not cpu.is_file():
            binary = upstream / "cpp_ggml/build-cpu" / executable_name(
                "ram-ggml")
            if not binary.is_file():
                raise RuntimeError(
                    f"CPU Q8 truth requires the upstream binary: {binary}")
            effective_threads = args.threads if args.threads > 0 else 8
            # validate_all prepends the candidate build to the loader path.
            # Both builds export the same ggml SONAME, so inheriting that path
            # can make the upstream executable load AICore's CPU module and
            # crash before it writes its reference.  The upstream executable
            # has an embedded RUNPATH to its own ggml build; clear the
            # candidate-only overrides and let the dynamic loader use it.
            runtime_env = os.environ.copy()
            if is_windows():
                runtime_env["PATH"] = os.pathsep.join(
                    windows_reference_path(runtime_env.get("PATH", "")))
            else:
                runtime_env.pop(loader_variable(), None)
                runtime_env.pop("LD_PRELOAD", None)
            runtime_env.pop("GGML_BACKEND_PATH", None)
            runtime_env["OMP_NUM_THREADS"] = str(effective_threads)
            runtime_env["OMP_DYNAMIC"] = "FALSE"
            subprocess.run(
                [
                    str(binary),
                    "--model",
                    str(model),
                    "--image",
                    str(image),
                    "--backend",
                    "cpu",
                    "--threads",
                    str(effective_threads),
                    "--warmup",
                    "1",
                    "--repeat",
                    "1",
                    "--logits-out",
                    str(cpu),
                    *input_args,
                ],
                cwd=upstream,
                env=runtime_env,
                check=True,
            )
    automatic_ram_q8 = (args.backend.lower() == "cpu" and
                        family(model) == "ram" and
                        model.name.endswith("-q8_0.gguf") and
                        args.cpu_precision == 0)
    weight_only_ram_plus_cpu = (args.backend.lower() == "cpu" and
                                family(model) == "ram_plus" and
                                model.name.endswith("-q8_0.gguf") and
                                args.cpu_precision == 0)
    # CUDA Q8 AUTO runs owner-scoped MMQ arithmetic whose raw logits deviate
    # from the weight-only PyTorch reference. The explicit UPSTREAM pass
    # measures the compatibility contract, mirroring the CPU RAM Q8 flow.
    cuda_q8_compatibility = (args.backend.lower() == "cuda" and
                             model.name.endswith("-q8_0.gguf") and
                             args.cpu_precision == 0)
    reference_script = Path(__file__).with_name("cpu_precision_reference.py")
    arithmetic_key = sha256(reference_script)
    automatic = cache / (model.name[:-5] + ".cpu-auto-pytorch.f32")
    arithmetic_provenance = cache / "cpu-auto-pytorch.sha256"
    if automatic.is_file() and (not arithmetic_provenance.is_file() or
                                arithmetic_provenance.read_text().strip()
                                != arithmetic_key):
        automatic.unlink()
    if automatic_ram_q8 and not automatic.is_file():
        output = cache / "cpu-auto-pytorch"
        subprocess.run([
            sys.executable,
            str(reference_script),
            "--upstream",
            str(upstream),
            "--gguf",
            str(model),
            "--demo",
            "--threads",
            str(args.threads if args.threads > 0 else 8),
            "--model",
            "ram",
            "--image",
            str(image),
            "--output",
            str(output),
            *input_args,
        ],
                       cwd=upstream,
                       check=True)
        shutil.copyfile(output / "logits.bin", automatic)
        arithmetic_provenance.write_text(arithmetic_key + "\n")
    # The wrapper consumes the model/backend/image options while preparing the
    # cache, so forward them explicitly to the real probe.  Dropping these
    # arguments would make the probe return its "missing model" skip code.
    command = [
        str(Path(args.probe).resolve()),
        "--model",
        str(model),
        "--backend",
        args.backend,
        "--image",
        str(image),
        "--threads",
        str(args.threads),
        "--cpu-precision",
        str(args.cpu_precision),
        "--resize-mode",
        str(args.resize_mode),
        *unknown,
    ]
    command.extend(("--reference-dir", str(cache)))
    result = subprocess.run(command, text=True, capture_output=True)
    sys.stderr.write(result.stderr)
    if result.returncode == 0 and (automatic_ram_q8 or weight_only_ram_plus_cpu
                                   or cuda_q8_compatibility):
        report = json.loads(result.stdout.strip().splitlines()[-1])
        # Exact upstream arithmetic remains a separate, measured compatibility
        # contract. Its raw-logit bound is not transferred to AUTO arithmetic.
        compatibility = [
            str(Path(args.probe).resolve()), "--model",
            str(model), "--backend", args.backend, "--image",
            str(image), "--threads",
            str(args.threads), "--cpu-precision", "1", "--warmup", "0",
            "--repeat", "1", "--resize-mode",
            str(args.resize_mode), "--reference-dir",
            str(cache)
        ]
        old = subprocess.run(compatibility,
                             text=True,
                             capture_output=True,
                             check=True)
        compatibility_report = json.loads(old.stdout.strip().splitlines()[-1])
        report["compatibility_accuracy_max_diff"] = compatibility_report[
            "accuracy_max_diff"]
        report["compatibility_raw_logit_reference"] = (
            "upstream_cpu_q8" if automatic_ram_q8 or weight_only_ram_plus_cpu
            else "upstream_weight_only_pytorch")
        sys.stdout.write(json.dumps(report) + "\n")
    elif result.returncode == 0:
        report = json.loads(result.stdout.strip().splitlines()[-1])
        report["compatibility_accuracy_max_diff"] = report["accuracy_max_diff"]
        sys.stdout.write(json.dumps(report) + "\n")
    else:
        sys.stdout.write(result.stdout)
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--reference-cache",
                        default=str(
                            Path(tempfile.gettempdir()) /
                            "aicore-tagging-reference-cache"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cpu-precision", type=int, choices=(0, 1), default=0)
    parser.add_argument("--resize-mode", type=int, choices=(0, 1), default=0)
    parser.add_argument("--annotation-upstream", default="")
    parser.add_argument("--annotation-checkpoint", type=Path)
    parser.add_argument("--annotation-checkpoint-sha256", default="")
    args, unknown = parser.parse_known_args()
    if args.annotation_checkpoint:
        return checkpoint_reference(args, unknown)
    return materialize(args, unknown)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"RAM demo reference preparation failed: {error}",
              file=sys.stderr)
        raise SystemExit(1)
