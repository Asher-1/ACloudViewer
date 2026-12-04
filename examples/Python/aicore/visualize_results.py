# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""View saved AICore batch reports or display typed results with CloudViewer."""

import argparse
import json
from pathlib import Path

if __package__ in (None, ""):
    from geometry_visualization import result_geometries
    from image_visualization import field, image_panels
else:
    from .geometry_visualization import result_geometries
    from .image_visualization import field, image_panels


def show_result(result, images=(), title="AICore", max_points=200000):
    """Open existing wheel viewers, sequentially; close a window to continue."""
    import cloudViewer as cv
    import numpy as np
    for name in ("prediction", "tto"):
        child = field(result, name)
        if child is not None:
            show_result(child, images, f"{title}: {name}", max_points)
    geometries = result_geometries(result, images, max_points)
    if geometries:
        cv.visualization.draw_geometries(geometries, window_name=title)
    for name, panel in image_panels(result, images):
        cv.visualization.draw_geometries(
            [cv.geometry.Image(np.ascontiguousarray(panel))],
            window_name=f"{title}: {name}")


def show_results(rows, max_points=200000):
    """Read each successful saved result once; never download or rerun a model."""
    import numpy as np
    from PIL import Image
    for row in rows:
        if row["status"] != "ok":
            continue
        metadata = next(
            (Path(p) for p in row["outputs"] if Path(p).name == "result.json"),
            None)
        if metadata is None:
            raise ValueError("The result has no result.json output")
        archive = next(
            (Path(p) for p in row["outputs"] if Path(p).suffix == ".npz"), None)
        arrays = np.load(archive, allow_pickle=False) if archive else None
        try:

            def decode(value):
                if isinstance(value, dict) and "npz_key" in value:
                    if arrays is None:
                        raise ValueError("Missing result array archive")
                    array = arrays[value["npz_key"]]
                    if list(array.shape) != value["shape"] or str(
                            array.dtype) != value["dtype"]:
                        raise ValueError(
                            "Result array metadata does not match its archive")
                    return array
                if isinstance(value, dict):
                    return {key: decode(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [decode(item) for item in value]
                return value

            result = decode(json.loads(metadata.read_text(encoding="utf-8")))
            images = []
            for path in row.get("input_paths", ()):
                if Path(path).suffix.lower() in (".png", ".jpg", ".jpeg",
                                                 ".bmp", ".tif", ".tiff",
                                                 ".webp"):
                    with Image.open(path) as image:
                        images.append(np.asarray(image.convert("RGB")))
            if row.get("task") == "openpcdet" and row.get("input_paths"):
                import cloudViewer as cv
                recipe = next(r for r in cv.aicore.example_catalog()
                              if r["id"] == row["recipe"])
                dimension = int(
                    recipe.get("call", {}).get("point_dimension", 4))
                points = np.fromfile(row["input_paths"][0], dtype="<f4")
                result["points"] = points.reshape(-1, dimension)[:, :3]
            show_result(result, images, row.get("recipe", "AICore"), max_points)
        finally:
            if arrays is not None:
                arrays.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports",
                        nargs="+",
                        help="Existing run-*/report.json files")
    parser.add_argument("--max-points",
                        type=int,
                        default=200000,
                        help="Point display limit; saved results are unchanged")
    args = parser.parse_args(argv)
    if args.max_points <= 0:
        parser.error("--max-points must be positive")
    for path in args.reports:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        show_results(rows if isinstance(rows, list) else [rows],
                     args.max_points)


if __name__ == "__main__":
    main()
