# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""LiDAR detection from float32 (N,D), or calibrated camera/LiDAR scene fusion."""

import csv
import json
import re
from pathlib import Path

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def export_boxes(directory, boxes, labels, model):
    """The OpenPCDet plugin exports eight box fields and an integer label."""
    with (directory / (Path(model).stem + '_detections.csv')).open(
            'w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(
            ['x', 'y', 'z', 'dx', 'dy', 'dz', 'heading', 'score', 'label'])
        for box, label in zip(boxes, labels):
            writer.writerow([f'{value:.4f}' for value in box] + [int(label)])


def main(argv=None):
    parser = parser_for("openpcdet", __doc__)
    parser.add_argument("--point-dimension",
                        type=int,
                        help="D from model contract, usually 4 or 5")
    parser.add_argument(
        "--frame",
        help="Plugin sample frame ID, e.g. kitti_000008 or nuscenes_n015")
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=float("nan"),
        help="Omitted preserves native per-model score settings")
    parser.add_argument(
        "--nms-threshold",
        type=float,
        default=float("nan"),
        help="IoU threshold; omitted preserves native per-model NMS settings")
    parser.add_argument("--max-boxes",
                        type=int,
                        default=0,
                        help="0 preserves the model's detection limit")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "openpcdet")
    if recipe is None:
        return 0
    if args.frame:
        if args.inputs is not None or args.sample:
            parser.error("--frame cannot be combined with --input or --sample")
        dataset = recipe.get("label_set")
        if dataset not in ("kitti", "nuscenes") or not args.frame.startswith(
                dataset + "_") or not re.fullmatch(r"[A-Za-z0-9_]+",
                                                   args.frame):
            parser.error("Frame must belong to the selected model's dataset")
        folder = "openpcdet_test_data_v2/frames/" + args.frame + "/"
        if dataset == "nuscenes":
            points = args.frame + "_lidar.bin"
        elif recipe["method"] != "detect_scene" and "pointrcnn" in recipe["id"]:
            points = args.frame + "_sampled16384.bin"
        else:
            points = args.frame + ".bin"
        args.sample = ["openpcdet-plugin-test-data:" + folder + points]
        if recipe["method"] == "detect_scene":
            args.sample.append("openpcdet-plugin-test-data:" + folder +
                               "scene/scene.json")
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    dimension = args.point_dimension or recipe.get("call", {}).get(
        "point_dimension", 4)
    with cv.aicore.OpenPCDetSession(model_path,
                                    device=args.device,
                                    threads=args.threads,
                                    score_threshold=args.score_threshold,
                                    nms_threshold=args.nms_threshold,
                                    max_boxes=args.max_boxes) as session:
        if recipe["method"] == "detect_scene":
            if len(paths) != 2:
                parser.error(
                    "Scene fusion requires --input points.bin --input scene.json"
                )
            points = np.fromfile(paths[0], dtype="<f4").reshape(-1, dimension)
            scene = Path(paths[1])
            metadata = json.loads(scene.read_text(encoding="utf-8"))
            cameras, height, width, channels = [
                metadata[k] for k in ("num_cameras", "image_height",
                                      "image_width", "image_channels")
            ]

            def read_scene(name, shape):
                return np.fromfile(scene.parent / name,
                                   dtype="<f4").reshape(shape)

            # Native scene fixtures use float32 NHWC, with calibrated 4x4 matrices.
            images = read_scene("images.bin",
                                (cameras, height, width, channels))
            projection = dict(
                lidar_to_image=read_scene("lidar_to_image.bin",
                                          (cameras, 4, 4)),
                image_augmentation=read_scene("image_aug.bin", (cameras, 4, 4)),
                lidar_augmentation=read_scene("lidar_aug.bin", (4, 4)))
            detected = session.detect_scene(
                points,
                images=images,
                lidar_to_image=read_scene("lidar_to_image.bin",
                                          (cameras, 4, 4)),
                camera_to_lidar=read_scene("camera_to_lidar.bin",
                                           (cameras, 4, 4)),
                camera_intrinsics=read_scene("camera_intrinsics.bin",
                                             (cameras, 4, 4)),
                image_augmentation=read_scene("image_aug.bin", (cameras, 4, 4)),
                lidar_augmentation=read_scene("lidar_aug.bin", (4, 4)))
            show_result(
                args,
                recipe,
                dict(boxes=detected.boxes,
                     points=points[:, :3],
                     intensity=points[:, 3],
                     labels=detected.labels,
                     timings=detected.timings,
                     class_names=recipe.get("class_names", {}),
                     **projection),
                paths,
                list(
                    np.ascontiguousarray(np.clip(images * 255, 0, 255),
                                         dtype=np.uint8)),
                export=lambda directory: export_boxes(
                    directory, detected.boxes, detected.labels, model_path))
        else:
            for path in paths:
                points = np.fromfile(path, dtype="<f4").reshape(-1, dimension)
                detected = session.detect(points)
                # Preserve reflectance alongside XYZ for the point-cloud preview.
                show_result(
                    args,
                    recipe,
                    dict(boxes=detected.boxes,
                         points=points[:, :3],
                         intensity=points[:, 3],
                         labels=detected.labels,
                         timings=detected.timings), [path],
                    export=lambda directory: export_boxes(
                        directory, detected.boxes, detected.labels, model_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
