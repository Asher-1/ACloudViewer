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


def show_result(result,
                images=(),
                title="AICore",
                max_points=200000,
                *,
                output_dir=None):
    """Open wheel viewers, or save PNG panels and bounded PLY previews."""
    import cloudViewer as cv
    import numpy as np
    directory = Path(output_dir) if output_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    for name in ("prediction", "tto"):
        child = field(result, name)
        if child is not None:
            show_result(child,
                        images,
                        f"{title}: {name}",
                        max_points,
                        output_dir=directory /
                        name if directory is not None else None)
    geometries = result_geometries(result, images, max_points)
    if directory is not None:
        for index, geometry in enumerate(geometries):
            if isinstance(geometry, cv.geometry.ccMesh):
                write = cv.io.write_triangle_mesh
            elif isinstance(geometry, cv.geometry.ccPointCloud):
                write = cv.io.write_point_cloud
            else:
                write = cv.io.write_line_set
            path = directory / f"geometry-{index}.ply"
            if not write(str(path), geometry):
                raise RuntimeError(f"Cannot save geometry preview: {path}")
    elif geometries:
        cv.visualization.draw_geometries(geometries, window_name=title)
    for name, panel in image_panels(result, images):
        image = cv.geometry.Image(np.ascontiguousarray(panel))
        if directory is None:
            cv.visualization.draw_geometries([image],
                                             window_name=f"{title}: {name}")
        else:
            path = directory / f"{name}.png"
            if not cv.io.write_image(str(path), image):
                raise RuntimeError(f"Cannot save image panel: {path}")


def show_results(rows, max_points=200000, *, output_dir=None):
    """Read each successful saved result once; never download or rerun a model."""
    import numpy as np
    from PIL import Image
    for index, row in enumerate(rows):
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
            if output_dir is None:
                show_result(result, images, row.get("recipe", "AICore"),
                            max_points)
            else:
                show_result(result,
                            images,
                            row.get("recipe", "AICore"),
                            max_points,
                            output_dir=Path(output_dir) / str(index))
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Save PNG panels and PLY previews without opening windows")
    args = parser.parse_args(argv)
    if args.max_points <= 0:
        parser.error("--max-points must be positive")
    for index, path in enumerate(args.reports):
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        show_results(rows if isinstance(rows, list) else [rows],
                     args.max_points,
                     output_dir=args.output_dir /
                     str(index) if args.output_dir is not None else None)


if __name__ == "__main__":
    main()
