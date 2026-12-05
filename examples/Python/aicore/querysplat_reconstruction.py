# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Multi-view QuerySplat, optional test-time refinement, Gaussian PLY and renders."""

import argparse
from pathlib import Path


def reconstruct(images,
                encoder,
                decoder,
                output_dir,
                lpips="",
                steps=0,
                device="auto",
                data_root="",
                threads=0,
                visualize=False,
                *,
                tto_lr=5e-3,
                tto_lpips_weight=0.05):
    import math

    if not math.isfinite(tto_lr) or tto_lr <= 0:
        raise ValueError("tto_lr must be finite and positive")
    if not math.isfinite(tto_lpips_weight) or tto_lpips_weight < 0:
        raise ValueError("tto_lpips_weight must be finite and nonnegative")
    import cloudViewer as cv
    import numpy as np
    if visualize:
        if __package__ in (None, ""):
            from visualize_results import show_result
        else:
            from .visualize_results import show_result
    if not cv.aicore.is_device_available(device):
        raise ValueError("Unavailable AICore device: " + device)
    if not images or any(not Path(p).is_file() for p in images):
        raise ValueError("Select an ordered list of existing image views")
    if steps < 0 or (steps and tto_lpips_weight > 0 and not lpips):
        raise ValueError(
            "Refinement requires nonnegative steps and LPIPS weights when "
            "tto_lpips_weight is positive")
    prepare = lambda asset: cv.aicore.prepare_model(asset, data_root)
    encoder_path, decoder_path = prepare(encoder), prepare(decoder)
    lpips_path = prepare(lpips) if lpips else ""
    views = [
        np.ascontiguousarray(np.asarray(cv.io.read_image(str(p))))
        for p in images
    ]
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    with cv.aicore.QuerySplatSession(
            encoder_path,
            decoder_path,
            device=device,
            lpips_path=lpips_path,
            threads=threads,
            tto_lr=tto_lr,
            tto_lpips_weight=tto_lpips_weight) as session:
        result = session.infer(views)
        if visualize:
            show_result(result,
                        views,
                        title="QuerySplat prediction (Gaussian centers)")
        np.savez_compressed(root / "prediction.npz",
                            gaussians=result.gaussians,
                            intrinsics=result.intrinsics,
                            cam2world=result.cam2world)
        if steps:
            refined = session.run_tto(steps)
            if visualize:
                show_result(refined,
                            views,
                            title="QuerySplat refinement (Gaussian centers)")
            np.savez_compressed(
                root / "refinement.npz",
                gaussians=refined.gaussians,
                losses=np.asarray(
                    [[step.l1, step.ssim, step.lpips] for step in refined.losses
                    ],
                    dtype=np.float64).reshape(-1, 3))
        session.export_ply(str(root / "gaussians.ply"))
        for index in range(result.views):
            render = session.render(index)
            np.save(root / f"render-{index:03d}.npy",
                    render,
                    allow_pickle=False)
            if visualize:
                show_result(dict(renders=[render],
                                 height=result.height,
                                 width=result.width),
                            title=f"QuerySplat render {index}")
    return str(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--decoder", required=True)
    parser.add_argument("--lpips", default="")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--tto-lr", type=float, default=5e-3)
    parser.add_argument("--tto-lpips-weight", type=float, default=0.05)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args(argv)
    print(
        reconstruct(args.images,
                    args.encoder,
                    args.decoder,
                    args.output_dir,
                    args.lpips,
                    args.steps,
                    args.device,
                    args.data_root,
                    args.threads,
                    args.visualize,
                    tto_lr=args.tto_lr,
                    tto_lpips_weight=args.tto_lpips_weight))


if __name__ == "__main__":
    main()
