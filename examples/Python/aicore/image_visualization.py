# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Image panels for public AICore results; no inference or asset preparation."""

import hashlib
import json
import math
from pathlib import Path

import cloudViewer as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def field(result, name, default=None):
    return result.get(name, default) if isinstance(result, dict) else getattr(
        result, name, default)


def video_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def export_sam3_archive(directory, results, source, metadata, model, device,
                        source_sha256):
    """Write the qSAM3 / qAnyLabeling tracking directory, including partial runs."""
    import cv2
    indices = [int(index) for index in metadata['source_frame_indices']]
    if not indices or len(indices) != len(results) or indices != list(
            range(indices[0], indices[0] + len(indices))):
        raise ValueError(
            'SAM archives require consecutive source frames (stride 1)')
    if video_sha256(source) != source_sha256:
        raise ValueError('Source video changed during tracking')
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError('Cannot open source video')
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if min(total, width, height) <= 0 or indices[0] < 0 or indices[-1] >= total:
        raise ValueError('Invalid source video dimensions or frame range')
    fps = float(metadata['source_fps'])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Tracking FPS must be finite and positive')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frames = []
    for index, result in zip(indices, results):
        masks = list(field(result, 'masks', []))
        if not len(masks) and field(result, 'alpha') is not None:
            masks = np.asarray([field(result, 'alpha')])
            ids = [field(result, 'instance_id')]
        else:
            ids = field(result, 'instance_ids', [])
        scores = field(result, 'scores', [])
        boxes = field(result, 'boxes', [])
        if len(masks) != len(ids) or len(scores) not in (
                0, len(ids)) or len(boxes) not in (0, len(ids)):
            raise ValueError('Tracking masks, IDs and scores must match')
        instances = []
        for detection, (mask, identity) in enumerate(zip(masks, ids)):
            mask = np.asarray(field(mask, 'alpha', mask))
            score = scores[detection] if len(scores) else None
            if int(identity) != identity or identity < 0 or (
                    score is not None and not np.isfinite(score)):
                raise ValueError('Invalid tracking ID or score')
            if mask.shape != (height, width):
                raise ValueError(
                    'Tracking mask must match the source dimensions')
            name = f'frame_{index:08d}_instance_{int(identity)}_det_{detection:04d}.png'
            Image.fromarray(np.asarray(mask != 0, dtype=np.uint8) * 255).save(
                directory / name)
            instance = dict(id=int(identity), mask=name)
            if score is not None:
                instance['score'] = float(score)
            if len(boxes):
                box = np.asarray(boxes[detection])
                if box.shape != (4,) or not np.isfinite(box).all():
                    raise ValueError(
                        'Tracking box must contain four finite coordinates')
                instance['bbox'] = box.tolist()
            instances.append(instance)
        frames.append(dict(frame=index, instances=instances))
    complete = indices[-1] == total - 1
    manifest = dict(format='acloudviewer_sam3_tracking_v1',
                    source=str(Path(source).resolve()),
                    source_sha256=source_sha256,
                    model=Path(model).name,
                    device=device,
                    fps=fps,
                    width=width,
                    height=height,
                    total_frames=total,
                    start_frame=indices[0],
                    complete=complete,
                    full_video=complete and indices[0] == 0,
                    frames=frames)
    (directory / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) +
        '\n',
        encoding='utf-8')


def load_sam3_archive(path, source=None):
    """Read a native tracking archive and verify masks against its source video."""
    import cv2
    path = Path(path)
    manifest_path = path / 'manifest.json' if path.is_dir() else path
    root = manifest_path.parent.resolve()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('format') != 'acloudviewer_sam3_tracking_v1':
        raise ValueError('Unsupported SAM tracking archive')
    width, height, total, start = [
        manifest[key]
        for key in ('width', 'height', 'total_frames', 'start_frame')
    ]
    frames = manifest['frames']
    fps = manifest['fps']
    if not isinstance(fps, (float, int)) or not np.isfinite(fps) or fps <= 0:
        raise ValueError('Tracking FPS must be finite and positive')
    if any(type(value) is not int
           for value in (width, height, total,
                         start)) or (min(width, height, total) <= 0 or
                                     not 0 <= start < total or not frames or
                                     len(frames) > total - start):
        raise ValueError('Invalid tracking archive frame range')
    source = Path(source or manifest['source'])
    if manifest.get('source_sha256') and video_sha256(
            source) != manifest['source_sha256']:
        raise ValueError('Tracking archive source hash mismatch')
    capture = cv2.VideoCapture(str(source))
    results, images = [], []
    try:
        if not capture.isOpened() or int(capture.get(
                cv2.CAP_PROP_FRAME_COUNT)) != total:
            raise ValueError('Tracking archive source frame count mismatch')
        for index in range(start + len(frames)):
            ok, image = capture.read()
            if not ok or image.shape[:2] != (height, width):
                raise ValueError(
                    'Tracking archive source dimensions or decoding mismatch')
            if index < start:
                continue
            entry = frames[index - start]
            if entry['frame'] != index:
                raise ValueError('Tracking archive frames must be consecutive')
            masks, ids, scores, boxes = [], [], [], []
            for instance in entry['instances']:
                mask_path = (root / instance['mask']).resolve()
                if Path(instance['mask']).is_absolute(
                ) or not mask_path.is_relative_to(root):
                    raise ValueError('Tracking mask path escapes the archive')
                identity, score = instance['id'], instance.get('score')
                if type(identity) is not int or identity < 0 or (
                        score is not None and not np.isfinite(score)):
                    raise ValueError('Invalid tracking ID or score')
                with Image.open(mask_path) as png:
                    mask = np.asarray(png.convert('L'))
                if mask.shape != (height, width):
                    raise ValueError('Tracking mask dimensions mismatch')
                masks.append(mask)
                ids.append(identity)
                scores.append(score)
                box = instance.get('bbox', [0, 0, width, height])
                if np.asarray(box).shape != (4,) or not np.isfinite(box).all():
                    raise ValueError(
                        'Tracking box must contain four finite coordinates')
                boxes.append(box)
            results.append(
                dict(masks=np.asarray(masks, dtype=np.uint8).reshape(
                    -1, height, width),
                     instance_ids=ids,
                     scores=scores if all(
                         score is not None for score in scores) else [],
                     boxes=boxes))
            images.append(np.ascontiguousarray(image[:, :, ::-1]))
    finally:
        capture.release()
    indices = np.arange(start, start + len(frames))
    return dict(sequence_results=results,
                input_images=images,
                source_frame_indices=indices,
                source_fps=fps,
                timestamps=indices / fps)


def class_color(label):
    """Stable colors for class IDs or names across boxes, labels and legends."""
    key = int(label) if str(label).lstrip("-").isdigit() else sum(
        (i + 1) * ord(c) for i, c in enumerate(str(label)))
    return np.array([(key * factor + 31) % 256 for factor in (73, 151, 199)
                    ]) / 255.0


def label_font(text, size):
    """Use system or bundled fonts, with Pillow's font for headless wheels."""
    if any(ord(char) > 127 for char in text):
        for path in ('NotoSansCJK-Regular.ttc', 'C:/Windows/Fonts/msyh.ttc',
                     '/System/Library/Fonts/PingFang.ttc'):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    path = Path(cv.__file__).parent / 'resources' / 'Roboto-Medium.ttf'
    return ImageFont.truetype(
        str(path), size) if path.is_file() else ImageFont.load_default()


def color_image(array, categorical=False):
    """Map scalar outputs to RGB; retain RGB/RGBA colors and composite alpha."""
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


def overlay_image(result,
                  image,
                  *,
                  records=None,
                  threshold=0,
                  hidden_labels=(),
                  show_boxes=True,
                  show_labels=True,
                  show_masks=True):
    """Draw boxes, rotated boxes, OCR polygons, masks, keypoints and lines."""
    canvas = Image.fromarray(color_image(image))
    font = label_font(result_summary(result), max(18, min(canvas.size) // 30))

    def visit(node,
              instance_label="",
              instance_score=None,
              suppress_detection_boxes=False):
        label = field(node, "text", field(node, "label", instance_label))
        class_id = field(node, "class_id")
        label = str(label or
                    (class_id if class_id is not None else "Detection"))
        score = field(node, "score", instance_score)
        if (score is not None and score < threshold) or label in hidden_labels:
            return
        labels = field(node, "labels", ())
        if not len(labels):
            labels = field(field(node, 'detections', {}), 'labels', ())
        detections = field(node, "detections", ())
        if field(detections, "detections") is not None:
            detections = field(detections, "detections")
        masks = list(field(node, "masks", ()))
        masks += [
            field(node, name)
            for name in ("alpha", "matte")
            if field(node, name) is not None and not (name == "matte" and masks)
        ]
        classes = field(node, "classes")
        if classes is not None:
            masks.append(classes)
        for index, mask in enumerate(masks):
            scores = field(node, "mask_scores", field(node, "scores", ()))
            mask_score = (field(detections[index], "score")
                          if index < len(detections) else None)
            if not show_masks or (index < len(scores) and scores[index]
                                  < threshold) or (mask_score is not None and
                                                   mask_score < threshold):
                continue
            ids = field(node, "instance_ids", ())
            mask_label = str(labels[index]) if index < len(labels) else (
                f"Instance {ids[index]}" if index < len(ids) else "Detection")
            objects = [
                item for item in field(node, 'items', ())
                if field(item, 'has_object', False)
            ]
            if index < len(objects):
                mask_label = str(field(objects[index], 'label', mask_label))
            if mask_label in hidden_labels:
                continue
            plane = np.asarray(field(mask, "alpha", mask))
            if plane.ndim != 2 or not plane.size:
                continue
            if mask is classes:
                paint = Image.fromarray(color_image(
                    plane, categorical=True)).resize(canvas.size,
                                                     Image.Resampling.NEAREST)
                visible = np.ones(plane.shape, dtype=np.uint8) * 255
                for class_id in np.unique(plane):
                    name = str(labels[int(class_id)]) if 0 <= class_id < len(
                        labels) else str(class_id)
                    if name in hidden_labels:
                        visible[plane == class_id] = 0
                visible = Image.fromarray(visible).resize(
                    canvas.size, Image.Resampling.NEAREST)
                canvas.paste(Image.blend(canvas, paint, 0.45), (0, 0), visible)
            else:
                alpha = np.clip(
                    plane if plane.dtype == np.uint8 else plane * 255, 0,
                    255).astype(np.uint8)
                alpha = Image.fromarray(alpha).resize(canvas.size,
                                                      Image.Resampling.BILINEAR)
                tint = Image.new(
                    "RGB", canvas.size,
                    tuple((class_color(mask_label) * 255).astype(int)))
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
            if field(node, 'point', False):
                points = points.reshape(-1)[:2]
            if not points.size or not np.isfinite(points).all():
                return
            if records is not None:
                records.append(
                    dict(label=label,
                         score=float(score) if score is not None else None,
                         color=class_color(label),
                         points=points.copy()))
            color = tuple((class_color(label) *
                           255).astype(int)) if label != "Detection" else "lime"
            outline = color if show_boxes else None
            if field(node, 'line', False):
                endpoints = points.reshape(2, 2)
                if show_boxes:
                    draw.line([tuple(p) for p in endpoints],
                              fill=color,
                              width=2)
                anchor = tuple(endpoints[0])
            elif points.size == 2:
                x, y = points.ravel()
                if show_boxes:
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="yellow")
                anchor = (x, y)
            elif points.size == 4:
                x0, y0, x1, y1 = points.ravel()
                draw.rectangle(
                    (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)),
                    outline=outline,
                    width=2)
                anchor = (x0, y0)
            else:
                points = points.reshape(-1, 2)
                if show_boxes:
                    draw.line([tuple(p) for p in points] + [tuple(points[0])],
                              fill=color,
                              width=2)
                anchor = tuple(points[0])
            identity = field(node, 'track_id')
            label = ((label if label != "Detection" else "") +
                     (f" #{identity}" if identity is not None else "") +
                     (f" {score:.3f}" if score is not None else ""))
            if label.strip() and show_labels:
                left, top, right, bottom = draw.textbbox((0, 0),
                                                         label,
                                                         font=font)
                width, height = right - left + 10, bottom - top + 6
                x = max(0, min(anchor[0], canvas.width - width))
                y = max(0, min(anchor[1] - height - 3, canvas.height - height))
                draw.rectangle((x, y, x + width, y + height), fill=(24, 27, 32))
                draw.rectangle((x, y, x + 3, y + height), fill=color)
                draw.text((x + 7 - left, y + 3 - top),
                          label,
                          font=font,
                          fill="white")
        for name in ("keypoints", "landmarks", "dense_points_2d"):
            keypoints = field(node, name, ()) if show_boxes else ()
            # Face's five landmarks are packed as interleaved x,y pairs.
            if name == "landmarks":
                keypoints = np.asarray(keypoints).reshape(-1, 2)
            for index, point in enumerate(keypoints):
                if (name == "keypoints" and index < len(detections) and
                        isinstance(point, (list, tuple, np.ndarray)) and
                        len(point) and not np.isscalar(point[0])):
                    score = field(detections[index], "score", 1)
                    label = str(labels[index]) if index < len(labels) else ""
                    if score < threshold or label in hidden_labels:
                        continue
                if field(point, "visibility", 1) <= 0:
                    continue
                position = field(point, "pixel")
                if position is None:
                    position = (field(point, "x"), field(point, "y")) if field(
                        point, "x") is not None else point
                if len(position) >= 2 and np.isscalar(position[0]):
                    x, y = position[:2]
                    if field(point, 'prompt') is not None:
                        visit(
                            dict(box=position[:2],
                                 label=field(point, 'prompt'),
                                 score=field(point, 'score')))
                    else:
                        draw.ellipse((x - 2, y - 2, x + 2, y + 2),
                                     fill="yellow")
                else:
                    visit(dict(keypoints=point))
        for line in field(node, "segments", ()) if show_boxes else ():
            draw.line(tuple(np.asarray(line).ravel()[:4]), fill="cyan", width=2)
        for index, lane in enumerate(field(node, "lanes", ())):
            points = field(lane, "points", ())
            if len(points) >= 2:
                visit(
                    dict(box=[points[0], points[-1]],
                         line=True,
                         label=f"lane{index + 1}",
                         score=field(lane, "score")))
        for name in ("detections", "boxes", "faces", "regions", "items",
                     "tables", "cells"):
            if suppress_detection_boxes and name in ('detections', 'boxes'):
                continue
            children = field(node, name, ())
            if field(children, "detections") is not None:
                visit(children)
                continue
            # Result labels follow instance order, not numeric class IDs.
            scores = field(node, "mask_scores", field(node, "scores", ()))
            ids = field(node, "instance_ids", ())
            for index, child in enumerate(children):
                label = labels[index] if index < len(labels) else (
                    f"Instance {ids[index]}" if index < len(ids) else "")
                visit(child, label,
                      scores[index] if index < len(scores) else None)
        if field(node, "ocr") is not None:
            visit(field(node, "ocr"))
        if field(node, 'prediction') is not None:
            visit(field(node, 'prediction'),
                  suppress_detection_boxes=field(node, 'tracks') is not None)

    visit(result)
    prediction = field(result, 'prediction')
    labels = field(prediction, 'labels', ())
    tracks = field(result, 'tracks', ()) if prediction is not None else ()
    for track in np.asarray(tracks).reshape(-1, 9):
        cx, cy, width, height, angle, score, class_id, index, identity = track
        name = str(
            labels[int(index)]) if 0 <= int(index) < len(labels) else str(
                int(class_id))
        box = dict(label=name, track_id=int(identity), score=float(score))
        if angle == -10:
            box.update(x1=cx - width / 2,
                       y1=cy - height / 2,
                       x2=cx + width / 2,
                       y2=cy + height / 2)
        else:
            box.update(cx=cx, cy=cy, w=width, h=height, angle=angle)
        visit(box)
    boxes = np.asarray(field(result, "input_boxes", ()))
    predicates = field(result, "predicates", ())
    if boxes.size:
        draw = ImageDraw.Draw(canvas)
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        for index, box in enumerate(boxes):
            if show_boxes:
                draw.rectangle(tuple(box), outline="lime", width=2)
            if show_labels:
                draw.text(tuple(box[:2]),
                          f"#{index}",
                          font=font,
                          fill="yellow",
                          stroke_width=1,
                          stroke_fill="black")
        for edge in field(result, "relations", ()):
            if field(edge, "score", 0) < threshold:
                continue
            subject, target = int(field(edge,
                                        "subject")), int(field(edge, "object"))
            if not (0 <= subject < len(boxes) and 0 <= target < len(boxes)):
                continue
            a, b = centers[subject], centers[target]
            if show_boxes:
                draw.line([tuple(a), tuple(b)], fill="cyan", width=2)
            delta = b - a
            length = np.linalg.norm(delta)
            if length > 0 and show_boxes:
                direction = delta / length
                normal = np.array([-direction[1], direction[0]])
                draw.polygon([
                    tuple(b),
                    tuple(b - 10 * direction + 4 * normal),
                    tuple(b - 10 * direction - 4 * normal)
                ],
                             fill="cyan")
            predicate = int(field(edge, "predicate"))
            name = predicates[predicate] if 0 <= predicate < len(
                predicates) else str(predicate)
            if show_labels:
                draw.text(tuple((a + b) / 2),
                          f"{name} {field(edge, 'score', 0):.2f}",
                          font=font,
                          fill="yellow",
                          stroke_width=1,
                          stroke_fill="black")
    return np.asarray(canvas)


def image_panels(result, images=()):
    """Yield visual predictions one panel at a time, including multiview maps."""
    if len(images) >= 2 and field(result, 'verified') is not None:
        left, right = [Image.fromarray(color_image(im)) for im in images[:2]]
        canvas = Image.new(
            'RGB',
            (left.width + right.width, max(left.height, right.height) + 40))
        canvas.paste(left, (0, 40))
        canvas.paste(right, (left.width, 40))
        text = (
            f"{'Verified' if field(result, 'verified') else 'Not verified'} | "
            f"distance={field(result, 'distance'):.4f} | "
            f"threshold={field(result, 'threshold'):.4f} | "
            f"anti-spoof={field(result, 'anti_spoof_passed')}")
        ImageDraw.Draw(canvas).text((8, 8), text, fill='white')
        yield 'verify', np.asarray(canvas)
    matrices = field(result, 'lidar_to_image')
    if matrices is not None:
        for i, (im, matrix) in enumerate(zip(images, matrices)):
            canvas = Image.fromarray(color_image(im))
            draw = ImageDraw.Draw(canvas)
            for index, box in enumerate(field(result, 'boxes', ())):
                edges = project_box_edges(
                    box, matrix,
                    field(result, 'image_augmentation')[i],
                    field(result, 'lidar_augmentation'), canvas.size)
                labels = field(result, 'labels', ())
                cid = int(labels[index]) if index < len(labels) else -1
                names = field(result, 'class_names', {})
                label = str(names.get(str(cid), names.get(cid, cid)))
                color = tuple((class_color(label) * 255).astype(int))
                for a, b in edges:
                    draw.line((*a, *b), fill=color, width=2)
                if edges:
                    draw.text(tuple(edges[0][0]), label, fill=color)
            yield f'camera-{i}-boxes', np.asarray(canvas)
    if images:
        overlay = overlay_image(result, images[0])
        if not np.array_equal(overlay, color_image(images[0])):
            yield "overlay", overlay
        alpha = field(result, "alpha")
        if alpha is not None and np.asarray(alpha).shape == images[0].shape[:2]:
            alpha = np.asarray(alpha)
            if alpha.dtype != np.uint8:
                alpha = np.clip(alpha * 255, 0, 255).astype(np.uint8)
            yield "foreground", color_image(np.dstack((images[0], alpha)))
    prediction = field(result, 'prediction')
    if prediction is not None:
        yield from image_panels(prediction)
    masks = list(field(result, 'masks', ()))
    for index, mask in enumerate(masks):
        plane = np.asarray(field(mask, 'alpha', mask))
        if plane.ndim == 2 and plane.size:
            yield f'mask-{index}', color_image(plane)
    for name in ("depth", "confidence", "display_confidence", "display_valid",
                 "visibility", "track_confidence", "dynamic_mask", "sky",
                 "mask", "alpha", "matte", "classes", "distance", "angle",
                 "texture", "rmbg_rgba", "views_rgb", "rays", "tangent"):
        value = field(result, name)
        if value is None or (name == 'matte' and masks):
            continue
        array = np.asarray(value)
        if not array.size:
            continue
        if name in ("rays", "tangent") and array.ndim == 2:
            side = math.isqrt(len(array))
            if side * side == len(array):
                array = array.reshape(side, side, -1)
                if name == "rays":
                    yield name, color_image((array + 1) / 2)
                else:
                    for index in range(array.shape[-1]):
                        yield f"{name}-{index}", color_image(array[..., index])
                continue
        if array.ndim == 1:
            continue
        if name == "rmbg_rgba" and array.ndim == 3 and array.shape[-1] == 4:
            yield name, np.ascontiguousarray(array, dtype=np.uint8)
            continue
        if array.ndim == 2 or (array.ndim == 3 and array.shape[-1] in (3, 4) and
                               name in ("texture", "rmbg_rgba", "views_rgb",
                                        "rays", "tangent")):
            yield name, color_image(array, name == "classes")
        elif array.ndim == 3:
            for index, plane in enumerate(array):
                valid = field(result, 'display_valid')
                if valid is not None and plane.shape == valid[index].shape:
                    plane = np.where(valid[index], plane, np.nan)
                yield f"{name}-{index}", color_image(plane)
    points = np.asarray(field(result, 'world_points', ()))
    if points.size:
        valid = field(result, 'display_valid')
        reference = field(result, 'architecture') == 'dust3r'
        for index, plane in enumerate(points):
            for axis, component in enumerate('XYZ'):
                values = np.where(valid[index], plane[..., axis], np.nan)
                kind = 'Reference' if reference else 'World'
                yield f'{kind} {component}-{index}', color_image(values)
        local = np.asarray(field(result, 'local_points', ()))
        if local.size and not reference:
            kind = 'Ray' if field(result,
                                  'architecture') == 'mapanything' else 'Local'
            for index, plane in enumerate(local):
                for axis, component in enumerate('XYZ'):
                    values = np.where(valid[index], plane[..., axis], np.nan)
                    yield f'{kind} {component}-{index}', color_image(values)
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


def result_summary(result):
    """Describe predictions as terminal text without expanding large arrays."""

    def describe(value, name="result"):
        if isinstance(value, np.ndarray):
            return [f"{name}: shape={value.shape}, dtype={value.dtype}"]
        if isinstance(value, dict):
            return [
                line for key, item in value.items()
                for line in describe(item, key)
            ]
        if isinstance(value, (list, tuple)):
            if all(np.isscalar(item) for item in value):
                preview = ", ".join(str(item) for item in value[:10])
                if len(value) > 10:
                    preview += f", ... ({len(value)} items)"
                return [f"{name}: [{preview}]"]
            lines = [
                line for index, item in enumerate(value[:50])
                for line in describe(item, f"{name}[{index}]")
            ]
            if len(value) > 50:
                lines.append(f"{name}: {len(value) - 50} further items omitted")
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
    if probabilities.ndim == 1 and probabilities.size:
        labels = field(result, "labels", ())
        count = min(10, probabilities.size)
        indices = np.argpartition(-probabilities, count - 1)[:count]
        # Sort at most ten selected classes, rather than the whole label set.
        indices = indices[np.argsort(-probabilities[indices])]
        lines = [
            f"{labels[i] if i < len(labels) else i}: {probabilities[i]:.5f}"
            for i in indices
        ] + lines
    return "\n".join(lines)


def scalar_legend(values, name):
    """Draw a labeled color bar using the same mapping as scalar point colors."""
    finite = np.asarray(values)[np.isfinite(values)]
    low, high = float(finite.min()), float(finite.max())
    panel = Image.new("RGB", (288, 66), (44, 44, 44))
    gradient = color_image(np.linspace(low, high, 248)[None, :])
    panel.paste(Image.fromarray(gradient).resize((248, 12)), (20, 23))
    draw = ImageDraw.Draw(panel)
    draw.text((20, 3), name.capitalize(), fill="white")
    for t in (0, 0.25, 0.5, 0.75, 1):
        x = 20 + round(t * 247)
        draw.line((x, 35, x, 39), fill="white")
        label = f"{low + t * (high - low):.3g}"
        width = draw.textbbox((0, 0), label)[2]
        draw.text((x - width / 2, 42), label, fill="white")
    if not np.isfinite(values).all():
        draw.rectangle((20, 57, 27, 64), fill="black")
        draw.text((34, 54), "Non-finite", fill="white")
    return np.asarray(panel)


def project_box_edges(box, lidar_to_image, image_augmentation,
                      lidar_augmentation, image_size):
    """Project LiDAR box edges, clipping at camera Z=1e-3 and image bounds."""
    box = np.asarray(box, dtype=float)
    if box.shape not in ((7,), (8,)) or not np.isfinite(box).all():
        return []
    if (box[3:6] <= 0).any():
        return []
    corners = np.array([[(1 if i & (1 << k) else -1)
                         for k in range(3)]
                        for i in range(8)]) * box[3:6] / 2
    c, s = np.cos(box[6]), np.sin(box[6])
    corners = corners @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + box[:3]
    la = np.asarray(lidar_augmentation, dtype=float).reshape(4, 4)
    try:
        corners = np.linalg.solve(la[:3, :3], (corners - la[:3, 3]).T).T
    except np.linalg.LinAlgError:
        return []
    matrix = np.asarray(lidar_to_image, dtype=float).reshape(4, 4)
    q = corners @ matrix[:3, :3].T + matrix[:3, 3]
    ia = np.asarray(image_augmentation, dtype=float)
    if ia.size == 8:
        ia = ia.reshape(2, 4)
    elif ia.size == 9:
        ia = ia.reshape(3, 3)
    elif ia.size == 12:
        ia = ia.reshape(3, 4)
    elif ia.size == 16:
        ia = ia.reshape(4, 4)
    else:
        return []
    width, height = image_size
    result = []
    for i in range(8):
        for bit in (1, 2, 4):
            j = i ^ bit
            if i >= j:
                continue
            a, b = q[i].copy(), q[j].copy()
            near = 1e-3
            if not np.isfinite([a, b]).all() or max(a[2], b[2]) <= near:
                continue
            if min(a[2], b[2]) < near:
                hit = a + (b - a) * ((near - a[2]) / (b[2] - a[2]))
                if a[2] < near:
                    a = hit
                else:
                    b = hit
            pixels = np.array([a[:2] / a[2], b[:2] / b[2]])
            if ia.shape == (2, 4):
                pixels = pixels @ ia[:, :2].T + ia[:, 2] + ia[:, 3]
            elif ia.shape == (3, 3):
                pixels = pixels @ ia[:2, :2].T + ia[:2, 2]
            elif ia.shape == (3, 4):
                pixels = pixels @ ia[:2, :2].T + ia[:2, 2] + ia[:2, 3]
            else:
                pixels = pixels @ ia[:2, :2].T + ia[:2, 2] + ia[:2, 3]
            # Liang-Barsky clipping avoids unbounded PIL coordinates near Z=0.
            start, delta = pixels[0], pixels[1] - pixels[0]
            low, high = 0., 1.
            for p, v in zip((-delta[0], delta[0], -delta[1], delta[1]),
                            (start[0], width - 1 - start[0], start[1],
                             height - 1 - start[1])):
                if p == 0:
                    if v < 0:
                        high = -1
                        break
                elif p < 0:
                    low = max(low, v / p)
                else:
                    high = min(high, v / p)
            if low <= high:
                result.append((start + low * delta, start + high * delta))
    return result
