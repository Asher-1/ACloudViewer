# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose ALIKED and LightGlue; reuse both sessions for an ordered image sequence."""

import argparse
from pathlib import Path


def match_sequence(images,
                   detector_model,
                   matcher_model,
                   output_dir,
                   device="auto",
                   data_root="",
                   threads=0,
                   visualize=False):
    import cloudViewer as cv
    import numpy as np
    if not cv.aicore.is_device_available(device):
        raise ValueError("Unavailable AICore device: " + device)
    if len(images) < 2 or any(not Path(p).is_file() for p in images):
        raise ValueError("Select at least two existing images")
    detector_path = cv.aicore.prepare_model(detector_model, data_root)
    matcher_path = cv.aicore.prepare_model(matcher_model, data_root)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    outputs = []
    with cv.aicore.AlikedSession(detector_path, device=device, threads=threads) as detector, \
            cv.aicore.LightGlueSession(matcher_path, device=device, threads=threads) as matcher:
        previous = None
        previous_image = None
        for index, path in enumerate(images):
            image = np.asarray(cv.io.read_image(str(path)))
            # Normalize decoded grayscale/RGBA to ALIKED's required RGB format.
            if image.ndim == 2:
                image = image[:, :, None]
            if image.shape[-1] == 1:
                image = np.repeat(image, 3, axis=-1)
            image = np.ascontiguousarray(image[:, :, :3])
            features = detector.extract(image)
            if previous is not None:
                result = matcher.match(previous, features)
                target = root / f"{index - 1:06d}-{index:06d}.npz"
                np.savez_compressed(target,
                                    keypoints0=previous.keypoints,
                                    keypoints1=features.keypoints,
                                    matches=result.indices,
                                    scores=result.scores)
                outputs.append(str(target))
                if visualize:
                    if __package__ in (None, ""):
                        from visualize_results import show_result
                    else:
                        from .visualize_results import show_result
                    show_result(dict(keypoints0=previous.keypoints,
                                     keypoints1=features.keypoints,
                                     indices=result.indices),
                                [previous_image, image],
                                title=target.stem)
            previous = features
            previous_image = image
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--detector-model",
                        required=True,
                        help="Native ALIKED asset ID")
    parser.add_argument("--matcher-model",
                        required=True,
                        help="Compatible native LightGlue asset ID")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default="")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args(argv)
    print("\n".join(
        match_sequence(args.images, args.detector_model, args.matcher_model,
                       args.output_dir, args.device, args.data_root,
                       args.threads, args.visualize)))


if __name__ == "__main__":
    main()
