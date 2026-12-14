# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Thin example orchestration over the native AICore recipe and asset owners.

Importing this module performs no preparation. This module contains no model
inventory, URLs, digests, transport, cache policy, or inference implementation.
"""

from contextlib import ExitStack
from fnmatch import fnmatchcase
from pathlib import Path
import json
import tempfile
import time


class ExampleRunError(RuntimeError):
    """A failed batch item; ``results`` includes every item completed so far."""

    def __init__(self, message, results):
        super().__init__(message)
        self.results = results


def _model_ids(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _model_ids(item)


def _selection(ai, tasks, models):
    catalog = ai.model_catalog()
    known_tasks = sorted({item["task"] for item in catalog})
    selected_tasks = (known_tasks if tasks == "all" else
                      [tasks] if isinstance(tasks, str) else list(tasks))
    if not selected_tasks or set(selected_tasks) - set(known_tasks):
        raise ValueError("Select registered AICore tasks: " +
                         ", ".join(known_tasks))
    selected_tasks = set(selected_tasks)
    recipes = [
        item for item in ai.example_catalog() if item["task"] in selected_tasks
    ]
    missing = []
    if models == "default":
        recipes = [
            item for item in recipes
            if item.get("batch_default", item["default"])
        ]
        if tasks != "all":
            absent = selected_tasks - {item["task"] for item in recipes}
            if absent:
                raise ValueError("No default example for selected tasks: " +
                                 ", ".join(sorted(absent)) +
                                 "; select an explicit recipe or model ID")
    elif models != "all":
        patterns = [models] if isinstance(models, str) else list(models)
        if not patterns or any(not isinstance(p, str) for p in patterns):
            raise ValueError("models must select native model or recipe IDs")

        def matches(recipe, pattern):
            return any(
                fnmatchcase(name, pattern)
                for name in [recipe["id"], *_model_ids(recipe["models"])]
                for name in (name, Path(name).name))

        unmatched = [
            p for p in patterns if not any(matches(r, p) for r in recipes)
        ]
        if unmatched:
            raise ValueError("No registered example consumes: " +
                             ", ".join(unmatched))
        recipes = [r for r in recipes if any(matches(r, p) for p in patterns)]
    if models == "all":
        for task in sorted(selected_tasks):
            consumed = {
                asset for r in recipes if r["task"] == task
                for asset in _model_ids(r["models"])
            }
            missing.extend(
                (task, item["id"])
                for item in catalog
                if item["task"] == task and item["id"] not in consumed)
    return recipes, sorted(set(missing))


def _read_image(path, *, background=None):
    import numpy as np
    from cloudViewer import io

    if Path(path).suffix.lower() in (".webp", ".bmp"):
        from PIL import Image

        try:
            with Image.open(path) as source:
                image = np.asarray(source.convert("RGBA"))
        except OSError as error:
            raise ValueError("Example image could not be decoded: " +
                             str(path)) from error
    else:
        image = np.asarray(io.read_image(str(path)))
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Example image must decode as nonempty uint8: " +
                         str(path))
    if image.ndim == 2:
        image = image[:, :, None]
    if image.ndim == 3 and image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Example image must decode as RGB or RGBA")
    if background is not None and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255
        return np.ascontiguousarray(np.rint(image[:, :, :3] * alpha +
                                            background * (1 - alpha)),
                                    dtype=np.uint8)
    return np.ascontiguousarray(image[:, :, :3])


def _resize_pi4_frame(frame, max_size, target=None):
    """Use the plugin's shared-size, multiple-of-16 Lanczos input sampling."""
    import cv2

    if max_size < 16:
        raise ValueError('Pi4 input size must be at least 16')
    if target is None:
        height, width = frame.shape[:2]
        scale = max_size / max(width, height)
        target = tuple(
            max(16,
                round(side * scale / 16) * 16) for side in (width, height))
    return cv2.resize(frame, target, interpolation=cv2.INTER_LANCZOS4)


def _read_video(path,
                *,
                stride=1,
                max_frames=150,
                max_size=512,
                sample_fps=None,
                limit_before_stride=False):
    """Decode RGB frames; max_frames=0 selects all sampled frames."""
    import cv2
    import numpy as np

    if (stride < 1 or max_frames < 0 or
        (max_size is not None and max_size < 16) or
        (sample_fps is not None and sample_fps <= 0)):
        raise ValueError(
            'Video stride must be positive, frame limit nonnegative; size >= 16'
        )
    capture = cv2.VideoCapture(str(path))
    images, indices, sampled_indices, target = [], [], [], None
    try:
        if not capture.isOpened():
            raise ValueError('Cannot open video: ' + str(path))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            if sample_fps is None:
                raise ValueError('Video has no valid source frame rate')
            fps = 30.0  # Same fallback as the LingBot plugin.
        interval = max(1, int(fps / sample_fps + .5)) if sample_fps else 1
        index = 0
        while not max_frames or len(images) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            sampled_index = index // interval
            if limit_before_stride and max_frames and sampled_index >= max_frames:
                break
            if index % interval == 0 and sampled_index % stride == 0:
                resized = (_resize_pi4_frame(frame, max_size, target)
                           if max_size is not None else frame)
                target = resized.shape[1::-1]
                images.append(np.ascontiguousarray(resized[:, :, ::-1]))
                indices.append(index)
                sampled_indices.append(sampled_index)
            index += 1
    finally:
        capture.release()
    if not images:
        raise ValueError('Video contains no decodable sampled frames')
    return images, dict(source_frame_indices=np.asarray(indices),
                        sampled_frame_indices=np.asarray(sampled_indices),
                        source_fps=fps,
                        timestamps=np.asarray(indices, dtype=float) / fps)


def _video_preset(ai, recipe, path, data_root):
    """Read sampling from the same verified official catalog as the plugin."""
    options = recipe.get('input_options', {})
    if not options.get('catalog'):
        return {}
    identity = recipe['inputs'][0]['asset']
    relative = Path(options['catalog'])
    paths = ai.prepare_sample(identity, data_root)
    catalog = next(
        Path(p)
        for p in paths
        if Path(p).parts[-len(relative.parts):] == relative.parts)
    return next((row for row in json.loads(catalog.read_text())
                 if row['file'] == Path(path).name), {})


def _prepare_recipe(ai, recipe, data_root, model_cache, sample_cache):

    def resolve(value):
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        if value not in model_cache:
            try:
                model_cache[value] = ai.prepare_model(value, data_root)
            except Exception as error:
                model_cache[value] = error
        if isinstance(model_cache[value], Exception):
            raise model_cache[value]
        return model_cache[value]

    models = resolve(recipe["models"])
    inputs = []
    for item in recipe["inputs"]:
        identity = item["asset"]
        if identity not in sample_cache:
            try:
                sample_cache[identity] = ai.prepare_sample(identity, data_root)
            except Exception as error:
                sample_cache[identity] = error
        if isinstance(sample_cache[identity], Exception):
            raise sample_cache[identity]
        paths = sample_cache[identity]
        relative = Path(item["path"])
        candidates = [
            p for p in paths
            if tuple(Path(p).parts[-len(relative.parts):]) == relative.parts
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                "Recipe input is not a unique verified member: " + item["path"])
        inputs.append(candidates[0])
    return models, inputs


def _execute(ai, recipe, model_paths, input_paths, device, timings):
    import numpy as np

    started = time.perf_counter()
    with ExitStack() as stack:
        options = dict(recipe.get("options", {}))

        def session(name, **paths):
            if "threads" in options:
                paths.setdefault("threads", options["threads"])
            return stack.enter_context(
                getattr(ai, name)(device=device, **paths))

        paths = dict(model_paths)
        kind = recipe["session"]
        extra = {}
        if kind == "LightGlueSession" and "detector" in paths:
            extra["detector"] = session("AlikedSession",
                                        model_path=paths.pop("detector"))
        elif kind == "LomaMatcherSession":
            extra["detector"] = session("LomaDetectorSession",
                                        model_path=paths.pop("detector"))
            extra["descriptor"] = session("LomaDescriptorSession",
                                          model_path=paths.pop("descriptor"))
        elif kind == "TableSession":
            extra["ocr"] = session("OcrSession",
                                   detector_path=paths.pop("detector"),
                                   recognizer_path=paths.pop("recognizer"))
        elif kind == "FaceSession" and "landmark_model" in paths:
            extra["landmark_model"] = session(
                "FaceSession", model_path=paths.pop("landmark_model"))
        elif kind == "Sam3DSession":
            directories = {
                str(Path(p).parent) for p in paths.pop("bundle").values()
            }
            if len(directories) != 1:
                raise RuntimeError(
                    "SAM3D bundle must share its native model directory")
            paths["models_dir"] = directories.pop()
        elif kind == "DfineSession" and "bundle" in paths:
            bundle = paths.pop("bundle")
            if len({str(Path(p).parent) for p in bundle.values()}) != 1:
                raise RuntimeError(
                    "D-FINE pose models must share their native directory")
            paths["model_path"] = bundle["detector"]
        active = session(kind, **paths, **options)
        timings["load_ms"] = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        call = dict(recipe.get("call", {}))
        method = getattr(active, recipe["method"])
        if kind == "DfineSession":
            if "labels" in call:
                active.set_classes(call.pop("labels"))
            if "class_ids" in call and recipe["method"] != "detect_oriented":
                active.set_class_filter(call.pop("class_ids"))
            if "iou_threshold" in call and recipe["method"] != "detect_oriented":
                active.set_iou_threshold(call.pop("iou_threshold"))
        if kind == "DfineSession" and recipe["method"] == "encode_text":
            result = method(**call)
        elif kind == "AnyCalibSession":
            with np.load(input_paths[0], allow_pickle=False) as reference:
                result = method(
                    np.ascontiguousarray(reference["image"][0],
                                         dtype=np.float32), **call)
        elif kind == "OpenPCDetSession":
            dimension = int(call.pop("point_dimension", 4))
            points = np.fromfile(input_paths[0], dtype="<f4")
            if dimension <= 0 or points.size % dimension:
                raise ValueError(
                    "Point input does not match its declared dimension")
            if recipe["method"] == "detect_scene":
                scene_path = Path(input_paths[1])
                metadata = json.loads(scene_path.read_text(encoding="utf-8"))
                cameras, height, width, channels = (int(
                    metadata[key]) for key in ("num_cameras", "image_height",
                                               "image_width", "image_channels"))
                if min(cameras, height, width, channels) <= 0:
                    raise ValueError("Scene image dimensions must be positive")

                def read_scene(name, shape):
                    return np.fromfile(scene_path.parent / name,
                                       dtype="<f4").reshape(shape)

                call.update(
                    images=read_scene("images.bin",
                                      (cameras, height, width, channels)),
                    lidar_to_image=read_scene("lidar_to_image.bin",
                                              (cameras, 4, 4)),
                    camera_to_lidar=read_scene("camera_to_lidar.bin",
                                               (cameras, 4, 4)),
                    camera_intrinsics=read_scene("camera_intrinsics.bin",
                                                 (cameras, 4, 4)),
                    image_augmentation=read_scene("image_aug.bin",
                                                  (cameras, 4, 4)),
                    lidar_augmentation=read_scene("lidar_aug.bin", (4, 4)))
            result = method(points.reshape(-1, dimension), **call)
        else:
            video_metadata = {}
            if kind in ('MultiViewReconSession', 'LingbotSession', 'SamSession',
                        'YoloSession', 'TaggingSession',
                        'RelationSession') and len(input_paths) == 1 and Path(
                            input_paths[0]).suffix.lower() in ('.mp4', '.avi',
                                                               '.mov', '.mkv',
                                                               '.webm'):
                # Preparation already verified every member of this bundle.
                source = Path(input_paths[0])
                sampling = recipe.get('input_options', {})
                catalog = source.parent / Path(
                    sampling.get('catalog', 'catalog.json')).name
                preset = next((row for row in json.loads(catalog.read_text())
                               if row['file'] == source.name),
                              {}) if catalog.is_file() else {}
                images, video_metadata = _read_video(
                    source,
                    stride=preset.get('stride', 1),
                    max_frames=sampling.get('max_frames', 150),
                    max_size=(options.get('image_size') or
                              sampling.get('max_size', 512))
                    if recipe.get('mode') == 'pi4' else None)
            else:
                images = ([] if recipe.get("feature_extractor") == "sift" else [
                    _read_image(
                        path,
                        background=255 if kind in ("GaussianSession",
                                                   "InstantMeshSession",
                                                   "TrellisSession") else None)
                    for path in input_paths
                ])
            if kind == "Sam3DSession":
                from cloudViewer import io
                images = [
                    np.ascontiguousarray(np.asarray(io.read_image(path)))
                    for path in input_paths
                ]
            if "relative_box" in call:
                x0, y0, x1, y1 = call.pop("relative_box")
                h, w = images[0].shape[:2]
                call["boxes"] = [[x0 * w, y0 * h, x1 * w, y1 * h]]
            if "relative_boxes" in call:
                h, w = images[0].shape[:2]
                call["boxes"] = [[
                    x0 * w, y0 * h, x1 * w, y1 * h
                ] for x0, y0, x1, y1 in call.pop("relative_boxes")]
            if kind in ("LightGlueSession", "LomaMatcherSession"):
                if recipe.get("feature_extractor") == "sift":
                    from cloudViewer import reconstruction
                    feature = reconstruction.feature
                    options = reconstruction.FeatureExtractionOptions(
                        reconstruction.FeatureExtractorType.SIFT)
                    options.use_gpu = False
                    options.max_image_size = 1024
                    options.sift.max_num_features = 2048
                    extractor = reconstruction.FeatureExtractor.create(options)
                    features = []
                    for path in input_paths:
                        bitmap = reconstruction.sensor.Bitmap()
                        if not bitmap.read(str(path), as_rgb=False):
                            raise ValueError(
                                "SIFT input could not be decoded: " + str(path))
                        bitmap.thumbnail(1024, 1024)
                        keypoints, descriptors = extractor.extract(bitmap)
                        keypoints = np.asarray(
                            feature.keypoints_to_matrix(keypoints),
                            dtype=np.float32)
                        keypoints[:, :
                                  2] -= 0.5  # COLMAP pixel centers -> LightGlue.
                        descriptors = np.asarray(descriptors.to_float().data,
                                                 dtype=np.float32)
                        norms = np.linalg.norm(descriptors,
                                               axis=1,
                                               keepdims=True)
                        descriptors = np.divide(descriptors,
                                                norms,
                                                out=np.zeros_like(descriptors),
                                                where=norms > 0)
                        features.append(
                            ai.FeatureResult(keypoints, descriptors,
                                             bitmap.width, bitmap.height))
                else:
                    features = [
                        extra["detector"].extract(image)
                        if kind == "LightGlueSession" else
                        extra["detector"].detect(image) for image in images
                    ]
                if kind == "LomaMatcherSession":
                    features = [
                        extra["descriptor"].describe(image, feature)
                        for image, feature in zip(images, features)
                    ]
                matched = method(*features, **call)
                # Coordinates make the saved matching result independently
                # viewable; descriptors and sessions are not retained.
                result = dict(indices=matched.indices,
                              scores=matched.scores,
                              timings=matched.timings,
                              keypoints0=features[0].keypoints,
                              keypoints1=features[1].keypoints,
                              image_sizes=[[f.width, f.height] for f in features
                                          ])
            elif kind == "LlmSession":
                result = method(images=images, **call)
            elif kind in ("GaussianSession", "MultiViewReconSession",
                          "QuerySplatSession", "LingbotSession",
                          "WeVisOneSession"):
                tto_steps = int(call.pop(
                    "tto_steps", 0)) if kind == "QuerySplatSession" else 0
                result = method(images, **call)
                if video_metadata:
                    result = dict(
                        frames=result) if kind == 'LingbotSession' else {
                            name: item
                            for name in dir(result)
                            if not name.startswith('_') and not callable(
                                item := getattr(result, name))
                        }
                    result.update(video_metadata)
                    result['input_images'] = np.stack(images)
                if kind == "QuerySplatSession":
                    tto = active.run_tto(tto_steps) if tto_steps else None
                    result = {
                        "prediction":
                            result,
                        "tto":
                            tto,
                        "renders": [
                            active.render(i) for i in range(result.views)
                        ]
                    }
            elif kind == "TableSession":
                result = method(images[0], ocr=extra["ocr"], **call)
            elif kind == "FaceSession" and "landmark_model" in extra:
                result = method(images[0],
                                landmark_model=extra["landmark_model"],
                                **call)
            else:
                if video_metadata:
                    result = dict(sequence_results=[
                        method(image, **call) for image in images
                    ],
                                  input_images=images,
                                  **video_metadata)
                else:
                    result = method(images[0], **call)
        timings["inference_ms"] = (time.perf_counter() - started) * 1000
        return result


def _save_result(result, directory):
    import numpy as np

    arrays = {}
    binaries = {}

    def encode(value):
        if isinstance(value, bytes):
            if not value:
                return None
            name = "asset_" + str(
                len(binaries)) + (".glb" if value[:4] == b"glTF" else ".bin")
            binaries[name] = value
            return {"file": name, "size": len(value)}
        if isinstance(value, np.ndarray):
            key = "array_" + str(len(arrays))
            arrays[key] = value
            return {
                "npz_key": key,
                "shape": list(value.shape),
                "dtype": str(value.dtype)
            }
        if isinstance(value, np.generic):
            return value.item()
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {str(key): encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        properties = {}
        for name in dir(value):
            if name.startswith("_"):
                continue
            # Native array properties return owned copies; read each once.
            item = getattr(value, name)
            if not callable(item):
                properties[name] = item
        if not properties:
            raise TypeError("Cannot export AICore result: " +
                            type(value).__name__)
        return encode(properties)

    payload = encode(result)
    directory.mkdir(parents=True, exist_ok=False)
    metadata = directory / "result.json"
    metadata.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    outputs = [str(metadata)]
    for name, value in binaries.items():
        target = directory / name
        target.write_bytes(value)
        outputs.append(str(target))
    if arrays:
        archive = directory / "arrays.npz"
        np.savez_compressed(archive, **arrays)
        outputs.append(str(archive))
    return outputs


def _install(ai):

    def batch(tasks,
              models,
              device,
              data_root,
              output_dir,
              on_error,
              run_inference,
              custom=None,
              session_options=None,
              call_options=None,
              on_result=None):
        if on_error not in ("raise", "continue"):
            raise ValueError("on_error must be 'raise' or 'continue'")
        recipes, missing = _selection(ai, tasks, models)
        if custom is not None:
            recipes = [r for r in recipes if r["id"] == custom["id"]]
            if len(recipes) != 1:
                raise ValueError("Select one exact native recipe ID")
            # This API requests one recipe, not coverage of the other tasks.
            missing = []
            paths = custom["input_paths"]
            if paths is not None:
                kind = recipes[0]["session"]
                variable_inputs = kind in ("GaussianSession",
                                           "MultiViewReconSession",
                                           "QuerySplatSession",
                                           "LingbotSession", "WeVisOneSession",
                                           "LlmSession")
                if not variable_inputs:
                    expected = len(recipes[0]["inputs"])
                    if len(paths) != expected:
                        raise ValueError(
                            f"This recipe requires {expected} local input "
                            f"file(s); received {len(paths)}")
                if (not paths and variable_inputs and
                        kind != "LlmSession") or any(
                            not Path(p).is_file() for p in paths):
                    raise ValueError(
                        "input_paths must contain existing local files")
        if run_inference and not ai.is_device_available(device):
            raise ValueError("AICore device is unavailable: " + str(device))
        run_root = None
        if output_dir is not None:
            root = Path(output_dir)
            root.mkdir(parents=True, exist_ok=True)
            # Preserve previous outputs when reusing an export directory.
            run_root = Path(tempfile.mkdtemp(prefix="run-", dir=root)).resolve()
        results, model_cache, sample_cache = [], {}, {}

        def record(row):
            results.append(row)
            if run_root is not None:
                report = run_root / "report.json"
                report.write_text(
                    json.dumps(results, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
            if row["status"] == "error" and on_error == "raise":
                raise ExampleRunError(row["error"], list(results))

        for task, model in missing:
            record({
                "task": task,
                "model": model,
                "recipe": None,
                "status": "error",
                "outputs": [],
                "timings": {},
                "error": "No registered inference recipe covers this selection"
            })
        for index, recipe in enumerate(recipes):
            if custom is not None or session_options or call_options:
                recipe = dict(recipe)
                for name, overrides in (("options", session_options),
                                        ("call", call_options)):
                    recipe[name] = {**recipe.get(name, {}), **(overrides or {})}
                if custom is not None and custom["input_paths"] is not None:
                    recipe["inputs"] = []
            started = time.perf_counter()
            row = {
                "task": recipe["task"],
                "model": recipe["primary_model"],
                "recipe": recipe["id"],
                "status": "error",
                "outputs": [],
                "timings": {}
            }
            try:
                paths, inputs = _prepare_recipe(
                    ai, recipe, "" if data_root is None else str(data_root),
                    model_cache, sample_cache)
                if custom is not None and custom["input_paths"] is not None:
                    inputs = [
                        str(Path(p).resolve()) for p in custom["input_paths"]
                    ]
                row["timings"]["prepare_ms"] = (time.perf_counter() -
                                                started) * 1000
                row["model_paths"] = paths
                row["input_paths"] = inputs
                if run_inference:
                    result = _execute(ai, recipe, paths, inputs, device,
                                      row["timings"])
                    if run_root is not None:
                        row["outputs"] = _save_result(result,
                                                      run_root / str(index))
                    if on_result is not None:
                        on_result(recipe, result, inputs)
                row["status"] = "ok"
            except Exception as error:
                row["error"] = str(error)
            row["timings"]["total_ms"] = (time.perf_counter() - started) * 1000
            record(row)
        return results

    def prepare_examples(tasks="all",
                         models="default",
                         data_root=None,
                         output_dir=None,
                         on_error="raise"):
        """Cache the selected recipes' models and test inputs without inference.

        Selection, dependency deduplication and errors match run_examples().
        Each successful row contains verified model_paths and input_paths;
        no session, image decoder or backend is initialized by this function.
        When output_dir is supplied, the batch also writes report.json.

        Args:
            tasks (str or sequence[str]): Native task name, names, or "all".
            models (str or sequence[str]): "default", "all", or glob patterns
                matching recipe IDs, model IDs or model filenames. Shared
                dependencies are prepared once; tasks and models are not
                expanded into a Cartesian product.
            data_root (str or pathlib.Path, optional): Native verified cache
                root. None uses the package's existing data-root policy.
            output_dir (str or pathlib.Path, optional): Parent for a fresh
                run directory; None keeps receipts in memory.
            on_error (str): "raise" stops at the first failed item;
                "continue" retains failed items and prepares the rest.

        Returns:
            list[dict]: One receipt per recipe, with task, model, recipe,
            status ("ok" or "error"), model_paths, input_paths, outputs and
            timings in milliseconds. Failed items include an error string
            and may omit fields whose stage did not complete.

        Raises:
            ValueError: Invalid task/model selection or error policy.
                An explicitly selected task without a default recipe requires
                an explicit model or recipe selection.
            ExampleRunError: Preparation failed with on_error="raise";
                its results attribute retains receipts completed so far.
        """
        return batch(tasks, models, None, data_root, output_dir, on_error,
                     False)

    def run_examples(tasks="all",
                     models="default",
                     device="auto",
                     data_root=None,
                     output_dir=None,
                     on_error="raise",
                     *,
                     session_options=None,
                     call_options=None,
                     on_result=None):
        """Prepare and run native recipes, returning one status per batch item.

        ``models`` selects ``default``, ``all``, or model/recipe ID patterns.
        Dependencies are prepared once per call. ``all`` reports uncovered
        native catalog entries as errors. ``on_error='continue'`` records errors
        and proceeds; the default raises ExampleRunError with partial results.
        Explicit exports contain JSON metadata and lossless NumPy arrays.
        Successful examples demonstrate execution; release accuracy is assessed
        by validate_all.py.
        Use prepare_examples() to cache the same selection before an offline run.

        Args:
            tasks (str or sequence[str]): Native task name, names, or "all".
            models (str or sequence[str]): "default", "all", or model/recipe
                glob patterns. "all" means the registered recipe matrix,
                including composed models, rather than arbitrary model pairs.
            device (str): "auto" chooses an available native backend. An
                unavailable explicitly selected backend is an error.
            data_root (str or pathlib.Path, optional): Verified native cache.
            output_dir (str or pathlib.Path, optional): Parent for a fresh
                run directory; None does not export results or reports.
            on_error (str): "raise" stops and raises ExampleRunError;
                "continue" returns both successful and failed receipts.
            session_options (dict, optional): Public constructor overrides
                applied to every selected recipe. For example, {"threads": 4}
                also sets auxiliary session threads. Select compatible tasks
                when passing task-specific options; catalog defaults remain
                unchanged.
            call_options (dict, optional): Public method keyword overrides
                applied to every selected recipe. Unsupported keywords fail
                that item under the selected on_error policy.
            on_result (callable, optional): Called with (recipe, result,
                input_paths) before releasing each result, for example to
                visualize it without exporting intermediate files.

        Returns:
            list[dict]: Per-recipe receipts as in prepare_examples(), with
            JSON/NPZ paths when export is requested, and prepare_ms, load_ms,
            inference_ms and total_ms timings for completed stages. Recipes
            execute sequentially; sessions close after each recipe.

        Raises:
            ValueError: Invalid selection, device or error policy.
            ExampleRunError: An item failed with on_error="raise". Inspect
                exception.results for partial progress, or the saved report
                when export is requested.

        Example:
            >>> rows = cloudViewer.aicore.run_examples(
            ...     tasks="rmbg", models="default", device="cpu",
            ...     output_dir="results", session_options={"threads": 4})
        """
        return batch(tasks,
                     models,
                     device,
                     data_root,
                     output_dir,
                     on_error,
                     True,
                     session_options=dict(session_options or {}),
                     call_options=dict(call_options or {}),
                     on_result=on_result)

    def run_recipe(recipe_id,
                   input_paths=None,
                   device="auto",
                   data_root=None,
                   output_dir=None,
                   session_options=None,
                   call_options=None,
                   on_result=None):
        """Run one exact native recipe on registered samples or local inputs.

        Local input_paths replace the complete ordered sample group. The native
        service still prepares model dependencies; no sample is downloaded for
        local inputs. session_options and call_options override the recipe's
        public constructor/method keywords, without changing catalog defaults.
        Outputs and timing follow run_examples(). This is functional execution,
        not a substitute for the fixed numerical acceptance matrix.

        Args:
            recipe_id (str): One exact ID from example_catalog().
            input_paths (str, pathlib.Path or sequence, optional): Existing
                local files replacing the complete ordered fixture group.
                None selects registered, verified test inputs. File formats
                follow the recipe method (images, point binaries, scene
                metadata or an NPZ fixture); inputs are not interchangeable.
                Fixed-input recipes require the registered number of files.
                Image-group sessions accept a variable number of images;
                text-only recipes may pass an empty list.
            device (str): Explicit native backend or "auto".
            data_root (str or pathlib.Path, optional): Verified native cache.
            output_dir (str or pathlib.Path, optional): Parent for a fresh
                run directory; None does not export results or reports.
            session_options (dict, optional): Public constructor overrides,
                for example {"threads": 4}. An explicit thread count also
                applies to the recipe's auxiliary sessions. Model paths and
                device are resolved separately; inspect the session's help
                for keywords.
            call_options (dict, optional): Public method keyword overrides,
                for example confidence thresholds or segmentation prompts.
            on_result (callable, optional): Called with (recipe, result,
                input_paths), as in run_examples().

        Returns:
            dict: The single recipe's receipt. With an explicit output_dir,
            outputs reference lossless arrays saved separately from JSON.
            Load exported NPZ with allow_pickle=False.

        Raises:
            ValueError: Invalid selection or missing local files.
            ExampleRunError: Asset preparation, construction, inference or
                export failed. results retains the failed item's receipt.
        """
        if isinstance(input_paths, (str, Path)):
            input_paths = [input_paths]
        elif input_paths is not None:
            input_paths = list(input_paths)
        custom = dict(id=recipe_id, input_paths=input_paths)
        return batch("all", recipe_id, device, data_root, output_dir, "raise",
                     True, custom, dict(session_options or {}),
                     dict(call_options or {}), on_result)[0]

    ai.prepare_examples = prepare_examples
    ai.run_examples = run_examples
    ai.run_recipe = run_recipe
    ai.ExampleRunError = ExampleRunError

    def tasks():
        """Return sorted native task names without downloading or loading models.

        Returns:
            list[str]: Tasks owned by the installed AICore model catalog.
        """
        return sorted({item["task"] for item in ai.model_catalog()})

    ai.tasks = tasks
