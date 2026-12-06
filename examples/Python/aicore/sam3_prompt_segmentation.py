# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""SAM point/box/text prompts and native tracker propagation over ordered frames."""

import argparse
import json
from pathlib import Path


def segment_frames(images,
                   model,
                   output_dir,
                   text="",
                   points=(),
                   boxes=(),
                   track=False,
                   device="auto",
                   data_root="",
                   threads=0,
                   visualize=False,
                   sam2_profile=0):
    import cloudViewer as cv
    import numpy as np
    if not cv.aicore.is_device_available(device):
        raise ValueError("Unavailable AICore device: " + device)
    if not images or any(not Path(p).is_file() for p in images):
        raise ValueError("Select existing input images")
    if track and text and (points or boxes):
        raise ValueError("Choose text or point/box initialization for tracking")
    if track and len(boxes) > 1:
        raise ValueError("Tracking initialization accepts one xyxy box")
    weights = cv.aicore.prepare_model(model, data_root)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    outputs = []
    with cv.aicore.SamSession(weights,
                              device=device,
                              threads=threads,
                              sam2_profile=sam2_profile) as session:
        for index, path in enumerate(images):
            instance = None
            image = np.asarray(cv.io.read_image(str(path)))
            # Normalize decoded grayscale/RGBA to SAM's required RGB format.
            if image.ndim == 2:
                image = image[:, :, None]
            if image.shape[-1] == 1:
                image = np.repeat(image, 3, axis=-1)
            image = np.ascontiguousarray(image[:, :, :3])
            if track:
                result = session.track(image, text=text, propagate=index > 0)
                if index == 0 and (points or boxes):
                    box = boxes[0] if boxes else []
                    instance = session.add_instance(points, box=box)
                    result = session.segment_tracked_frame(
                        positive_points=points, box=box)
            else:
                result = session.segment(image,
                                         text=text,
                                         positive_points=points,
                                         boxes=boxes)
            target = root / f"{index:06d}.npz"
            ids = result.instance_ids if instance is None else [instance] * len(
                result.masks)
            np.savez_compressed(target,
                                boxes=np.asarray(result.boxes),
                                scores=np.asarray(result.scores),
                                instance_ids=np.asarray(ids, dtype=np.int32),
                                **{
                                    f"mask_{i}": mask.alpha
                                    for i, mask in enumerate(result.masks)
                                })
            outputs.append(str(target))
            if visualize:
                if __package__ in (None, ""):
                    from visualize_results import show_result
                else:
                    from .visualize_results import show_result
                show_result(result, [image], title=str(path))
        if track:
            session.reset_tracker()
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", default="")
    parser.add_argument("--points", type=json.loads, default=[])
    parser.add_argument("--boxes", type=json.loads, default=[])
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default="")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--sam2-profile",
                        type=int,
                        choices=(0, 1, 2),
                        default=0)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args(argv)
    print("\n".join(
        segment_frames(args.images, args.model, args.output_dir, args.text,
                       args.points, args.boxes, args.track, args.device,
                       args.data_root, args.threads, args.visualize,
                       args.sam2_profile)))


if __name__ == "__main__":
    main()
