# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Image panels for public AICore results; no inference or asset preparation."""


def field(result, name, default=None):
    return result.get(name, default) if isinstance(result, dict) else getattr(
        result, name, default)


def color_image(array, categorical=False):
    """Map scalar outputs to RGB; retain RGB/RGBA colors and composite alpha."""
    import numpy as np
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim == 3 and array.shape[-1] in (3, 4):
        rgb = array.astype(np.float32)
        if array.dtype != np.uint8:
            rgb *= 255
        if rgb.shape[-1] == 4:
            y, x = np.indices(rgb.shape[:2])
            checker = (0.7 + 0.2 * ((x // 16 + y // 16) % 2)) * 255
            alpha = np.clip(rgb[..., 3:] / 255, 0, 1)
            rgb = rgb[..., :3] * alpha + checker[..., None] * (1 - alpha)
        return np.ascontiguousarray(np.clip(rgb, 0, 255), dtype=np.uint8)
    if array.ndim != 2:
        raise ValueError("Expected a scalar plane or an RGB/RGBA image")
    finite = np.isfinite(array)
    if categorical:
        labels = np.where(finite, array, 0).astype(np.int64)
        rgb = np.stack(
            [(labels * factor + 31) % 256 for factor in (73, 151, 199)],
            axis=-1)
    else:
        values = np.where(finite, array, 0).astype(np.float32)
        low, high = (float(array[finite].min()),
                     float(array[finite].max())) if finite.any() else (0, 0)
        t = (values - low) / (high - low) if high > low else values * 0
        rgb = np.stack((t, 1 - abs(2 * t - 1), 1 - t), axis=-1) * 255
    rgb[~finite] = 0
    return np.ascontiguousarray(np.clip(rgb, 0, 255), dtype=np.uint8)


def overlay_image(result, image):
    """Draw boxes, rotated boxes, OCR polygons, masks, keypoints and lines."""
    import numpy as np
    from PIL import Image, ImageDraw
    canvas = Image.fromarray(color_image(image))

    def visit(node, instance_label=""):
        labels = field(node, "labels", ())
        masks = list(field(node, "masks", ()))
        masks += [
            field(node, name)
            for name in ("alpha", "matte")
            if field(node, name) is not None
        ]
        classes = field(node, "classes")
        if classes is not None:
            masks.append(classes)
        for index, mask in enumerate(masks):
            plane = np.asarray(field(mask, "alpha", mask))
            if plane.ndim != 2 or not plane.size:
                continue
            if mask is classes:
                paint = Image.fromarray(color_image(
                    plane, categorical=True)).resize(canvas.size,
                                                     Image.Resampling.NEAREST)
                canvas.paste(Image.blend(canvas, paint, 0.45))
            else:
                alpha = np.clip(
                    plane if plane.dtype == np.uint8 else plane * 255, 0,
                    255).astype(np.uint8)
                alpha = Image.fromarray(alpha).resize(canvas.size,
                                                      Image.Resampling.BILINEAR)
                tint = Image.new("RGB", canvas.size,
                                 (50, 180, 80 + (index * 53) % 150))
                canvas.paste(Image.blend(canvas, tint, 0.5), (0, 0), alpha)
        draw = ImageDraw.Draw(canvas)
        points = None
        if field(node, "x1") is not None:
            points = [field(node, name) for name in ("x1", "y1", "x2", "y2")]
        elif field(node, "cx") is not None:
            cx, cy, w, h, angle = [
                field(node, name) for name in ("cx", "cy", "w", "h", "angle")
            ]
            rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                 [np.sin(angle), np.cos(angle)]])
            points = np.array([[-w, -h], [w, -h], [w, h], [-w, h]
                              ]) / 2 @ rotation.T + [cx, cy]
        else:
            points = field(node, "quad", field(node, "box"))
            if points is None and field(node, "geometry") is not None:
                points = field(node, "points")
            if points is None and isinstance(
                    node, (list, tuple)) and len(node) == 4 and all(
                        np.isscalar(p) for p in node):
                points = node
        if points is not None:
            points = np.asarray(points, dtype=float)
            if points.size == 2:
                x, y = points.ravel()
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="yellow")
                anchor = (x, y)
            elif points.size == 4:
                x0, y0, x1, y1 = points.ravel()
                if field(node, "point", False):
                    draw.ellipse((x0 - 3, y0 - 3, x0 + 3, y0 + 3),
                                 fill="yellow")
                else:
                    draw.rectangle(
                        (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)),
                        outline="lime",
                        width=2)
                anchor = (x0, y0)
            else:
                points = points.reshape(-1, 2)
                draw.line([tuple(p) for p in points] + [tuple(points[0])],
                          fill="lime",
                          width=2)
                anchor = tuple(points[0])
            class_id = field(node, "class_id")
            label = field(node, "text", field(node, "label", instance_label))
            if not label and class_id is not None:
                label = class_id
            score = field(node, "score")
            label = str(label) + (f" {score:.3f}" if score is not None else "")
            if label.strip():
                draw.text(anchor,
                          label,
                          fill="yellow",
                          stroke_width=1,
                          stroke_fill="black")
        for name in ("keypoints", "landmarks", "dense_points_2d"):
            keypoints = field(node, name, ())
            # Face's five landmarks are packed as interleaved x,y pairs.
            if name == "landmarks":
                keypoints = np.asarray(keypoints).reshape(-1, 2)
            for point in keypoints:
                if field(point, "visibility", 1) <= 0:
                    continue
                position = field(point, "pixel")
                if position is None:
                    position = (field(point, "x"), field(point, "y")) if field(
                        point, "x") is not None else point
                if len(position) >= 2 and np.isscalar(position[0]):
                    x, y = position[:2]
                    draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="yellow")
                else:
                    visit(dict(keypoints=point))
        for line in field(node, "segments", ()):
            draw.line(tuple(np.asarray(line).ravel()[:4]), fill="cyan", width=2)
        for name in ("detections", "boxes", "faces", "regions", "items",
                     "tables", "cells"):
            children = field(node, name, ())
            if field(children, "detections") is not None:
                visit(children)
                continue
            # Result labels follow instance order, not numeric class IDs.
            for index, child in enumerate(children):
                visit(child, labels[index] if index < len(labels) else "")
        if field(node, "ocr") is not None:
            visit(field(node, "ocr"))

    visit(result)
    return np.asarray(canvas)


def image_panels(result, images=()):
    """Yield one panel at a time, including multiview maps and text-only results."""
    import numpy as np
    from PIL import Image, ImageDraw
    if images:
        yield "overlay", overlay_image(result, images[0])
        alpha = field(result, "alpha")
        if alpha is not None and np.asarray(alpha).shape == images[0].shape[:2]:
            alpha = np.asarray(alpha)
            if alpha.dtype != np.uint8:
                alpha = np.clip(alpha * 255, 0, 255).astype(np.uint8)
            yield "foreground", color_image(np.dstack((images[0], alpha)))
    for name in ("depth", "confidence", "sky", "mask", "alpha", "matte",
                 "classes", "distance", "angle", "texture", "rays", "tangent",
                 "embedding", "probabilities", "predicate_logits"):
        value = field(result, name)
        if value is None:
            continue
        array = np.asarray(value)
        if not array.size:
            continue
        if name in ("rays", "tangent") and array.ndim == 2:
            from math import isqrt
            side = isqrt(len(array))
            if side * side == len(array):
                array = array.reshape(side, side, -1)
                if name == "rays":
                    yield name, color_image((array + 1) / 2)
                else:
                    for index in range(array.shape[-1]):
                        yield f"{name}-{index}", color_image(array[..., index])
                continue
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim == 2 or (array.ndim == 3 and array.shape[-1] in (3, 4) and
                               name in ("texture", "rays", "tangent")):
            yield name, color_image(array, name == "classes")
        elif array.ndim == 3:
            for index, plane in enumerate(array):
                yield f"{name}-{index}", color_image(plane)
    if all(
            field(result, key) is not None
            for key in ("keypoints0", "keypoints1",
                        "indices")) and len(images) >= 2:
        left, right = [
            Image.fromarray(color_image(image)) for image in images[:2]
        ]
        canvas = Image.new(
            "RGB", (left.width + right.width, max(left.height, right.height)))
        canvas.paste(left, (0, 0))
        canvas.paste(right, (left.width, 0))
        draw = ImageDraw.Draw(canvas)
        a, b = [
            np.array(field(result, key), dtype=float, copy=True).reshape(-1, 4)
            for key in ("keypoints0", "keypoints1")
        ]
        sizes = field(result, "image_sizes",
                      ((left.width, left.height), (right.width, right.height)))
        a[:, :2] *= np.array([left.width, left.height]) / sizes[0]
        b[:, :2] *= np.array([right.width, right.height]) / sizes[1]
        for i, j in field(result, "indices"):
            draw.line((float(a[i, 0]), float(
                a[i, 1]), float(b[j, 0] + left.width), float(b[j, 1])),
                      fill="lime",
                      width=1)
        yield "matches", np.asarray(canvas)
    for index, render in enumerate(field(result, "renders", ())):
        render = np.asarray(render)
        if render.ndim == 1:
            prediction = field(result, "prediction", result)
            height = field(prediction, "height", 0)
            width = field(prediction, "width", 0)
            if height <= 0 or width <= 0:
                raise ValueError(
                    "Flat render planes require prediction height and width")
            render = render.reshape(3, height, width).transpose(1, 2, 0)
        yield f"render-{index}", color_image(render)
    # Text, classes, attributes, embeddings and relations remain visible even
    # when a task has no image or geometric prediction.
    def describe(value, name="result"):
        if isinstance(value, np.ndarray):
            return [f"{name}: shape={value.shape}, dtype={value.dtype}"]
        if isinstance(value, dict):
            return [
                line for key, item in value.items() if key != "timings"
                for line in describe(item, key)
            ]
        if isinstance(value, (list, tuple)):
            lines = [
                line for index, item in enumerate(value[:50])
                for line in describe(item, f"{name}[{index}]")
            ]
            if len(value) > 50:
                lines.append(
                    f"{name}: {len(value) - 50} further items retained in the saved result"
                )
            return lines
        if hasattr(
                value,
                "__dict__") or type(value).__module__.startswith("cloudViewer"):
            return describe(
                {
                    key: getattr(value, key)
                    for key in dir(value)
                    if not key.startswith("_") and
                    not callable(getattr(value, key))
                }, name)
        return [f"{name}: {value}"]

    lines = describe(result)
    probabilities = np.asarray(field(result, "probabilities", ()))
    if probabilities.size:
        labels = field(result, "labels", ())
        count = min(10, probabilities.size)
        indices = np.argpartition(-probabilities, count - 1)[:count]
        # Sort at most ten selected classes, rather than the whole label set.
        indices = indices[np.argsort(-probabilities[indices])]
        lines = [
            f"{labels[i] if i < len(labels) else i}: {probabilities[i]:.5f}"
            for i in indices
        ] + lines
    import textwrap
    lines = [
        part for line in lines
        for part in (textwrap.wrap(line, width=140) or [""])
    ]
    for start in range(0, max(1, len(lines)), 85):
        page = lines[start:start + 85]
        text = Image.new("RGB", (1000, max(60, 18 * len(page) + 20)), "#182028")
        draw = ImageDraw.Draw(text)
        for index, line in enumerate(page):
            draw.text((10, 10 + 18 * index), line, fill="white")
        yield "summary" if start == 0 else f"summary-{start // 85 + 1}", np.asarray(
            text)
