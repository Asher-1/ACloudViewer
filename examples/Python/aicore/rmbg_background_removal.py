# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Process an image folder with one persistent RMBG session; export RGBA PNGs."""

import argparse
from pathlib import Path


def remove_background(model,
                      images,
                      output_dir,
                      device="auto",
                      data_root=None,
                      threads=0,
                      visualize=False):
    import cloudViewer as cv
    import numpy as np
    if not cv.aicore.is_device_available(device):
        raise ValueError("Unavailable AICore device: " + device)
    paths = [Path(p) for p in images]
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError("Select existing input images")
    weights = cv.aicore.prepare_model(
        model, "" if data_root is None else str(data_root))
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    outputs = []
    with cv.aicore.RmbgSession(weights, device=device,
                               threads=threads) as session:
        for index, path in enumerate(paths):
            rgb = np.asarray(cv.io.read_image(str(path)))
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] not in (
                    3, 4):
                raise ValueError("Expected an RGB/RGBA uint8 image: " +
                                 str(path))
            rgb = np.ascontiguousarray(rgb[:, :, :3])
            result = session.infer(rgb)
            rgba = np.dstack((rgb, result.alpha))
            target = root / (f"{index:06d}-" + path.stem + ".png")
            if not cv.io.write_image(str(target), cv.geometry.Image(rgba)):
                raise RuntimeError("Cannot write " + str(target))
            outputs.append(str(target))
            if visualize:
                if __package__ in (None, ""):
                    from visualize_results import show_result
                else:
                    from .visualize_results import show_result
                show_result(result, [rgb], title=path.name)
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", required=True, help="Native RMBG asset ID")
    parser.add_argument("--output-dir",
                        required=True,
                        help="New output directory")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args(argv)
    print("\n".join(
        remove_background(args.model, args.images, args.output_dir, args.device,
                          args.data_root, args.threads, args.visualize)))


if __name__ == "__main__":
    main()
