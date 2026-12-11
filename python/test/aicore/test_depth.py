# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""depth public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)


@pytest.mark.aicore_model
def test_multiview_matches_native_paths(ai, data_root, model_execution, request,
                                        tmp_path):
    import ctypes as ct
    from pathlib import Path
    import numpy as np
    import cloudViewer as cv
    from cloudViewer._aicore_examples import _prepare_recipe
    recipe = next(r for r in ai.example_catalog()
                  if r["task"] == "depth" and r["default"])
    models, paths = _prepare_recipe(ai, recipe, data_root, {}, {})
    image = np.asarray(cv.io.read_image(paths[0]))[:, :, :3]
    # A padded row stride must reach the C ABI without a temporary image file.
    padded = np.zeros((image.shape[0], image.shape[1] + 7, 3), np.uint8)
    padded[:, :image.shape[1]] = image
    images = [padded[:, :image.shape[1]], np.ascontiguousarray(image[:, ::-1])]
    device = request.config.getoption("--aicore-device")
    threads = request.config.getoption("--aicore-threads")
    with ai.DepthSession(**models,
                         device=device,
                         threads=threads,
                         force_joint_multiview=True,
                         keep_graph_buffers=True) as session:
        with pytest.raises(ValueError, match="view count"):
            session.infer_multi([])
        result = session.infer_multi(images)
        depth, pose, w2c, c2w, intrinsics = (result.depth, result.pose,
                                             result.w2c, result.cam2world,
                                             result.intrinsics)
        assert depth.shape == (2, result.height, result.width)
        assert tuple(map(
            tuple, result.valid_sizes)) == ((result.width, result.height),) * 2
        assert np.isfinite(depth).all() and (depth > 0).all()
        np.testing.assert_array_equal(pose.reshape(2, 3, 4), w2c[:, :3])
        np.testing.assert_allclose(w2c @ c2w,
                                   np.broadcast_to(np.eye(4), (2, 4, 4)),
                                   atol=2e-5)
        for array in (depth, pose, w2c, c2w, intrinsics):
            assert array.flags.owndata and np.isfinite(array).all()
        detached = result.depth
        detached.fill(-1)
        np.testing.assert_array_equal(result.depth, depth)
        from cloudViewer.examples.aicore.geometry_visualization import multi_view_data, export_multi_view
        preview = multi_view_data(result, images)
        assert preview["world_points"].shape == depth.shape + (3,)
        assert preview["display_valid"].all()
        (tmp_path / "reconstruction").mkdir()
        export_multi_view(preview, tmp_path / "reconstruction")
    with pytest.raises(RuntimeError, match="closed"):
        session.infer_multi(images)
    # Compare with the independent existing path boundary in the exact installed runtime.
    class NativeResult(ct.Structure):
        _fields_ = [("width", ct.c_int), ("height", ct.c_int),
                    ("views", ct.c_int), ("depth", ct.POINTER(ct.c_float)),
                    ("ext", ct.POINTER(ct.c_float)),
                    ("intr", ct.POINTER(ct.c_float))]

    native = ct.CDLL(
        str(next((Path(cv.__file__).parent / "lib").glob("libAICore.*"))))
    native.aicore_depth_options_new.restype = ct.c_void_p
    opts = native.aicore_depth_options_new()
    assert opts
    for name, value, kind in (("device", device.encode(),
                               ct.c_char_p), ("threads", threads, ct.c_int),
                              ("force_joint_multiview", 1,
                               ct.c_int), ("keep_graph_buffers", 1, ct.c_int)):
        setter = getattr(native, "aicore_depth_options_set_" + name)
        setter.argtypes = [ct.c_void_p, kind]
        setter(opts, value)
    native.aicore_depth_load_opts.argtypes = [ct.c_char_p, ct.c_void_p]
    native.aicore_depth_load_opts.restype = ct.c_void_p
    native.aicore_depth_options_free.argtypes = [ct.c_void_p]
    context = native.aicore_depth_load_opts(models["model_path"].encode(), opts)
    native.aicore_depth_options_free(opts)
    assert context
    native.aicore_depth_depth_pose_multi.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_char_p), ct.c_int,
        ct.POINTER(NativeResult)
    ]
    native.aicore_depth_multiview_result_free.argtypes = [
        ct.POINTER(NativeResult)
    ]
    native.aicore_depth_free.argtypes = [ct.c_void_p]
    raw = NativeResult()
    try:
        pngs = []
        for i, pixels in enumerate(images):
            path = tmp_path / f"view-{i}.png"
            assert cv.io.write_image(
                str(path), cv.geometry.Image(np.ascontiguousarray(pixels)))
            pngs.append(str(path).encode())
        assert native.aicore_depth_depth_pose_multi(context,
                                                    (ct.c_char_p * 2)(*pngs), 2,
                                                    ct.byref(raw)) == 0
        assert (raw.views, raw.height, raw.width) == depth.shape
        np.testing.assert_allclose(depth.ravel(),
                                   np.ctypeslib.as_array(raw.depth,
                                                         shape=(depth.size,)),
                                   rtol=1e-5,
                                   atol=1e-5)
        np.testing.assert_allclose(pose.ravel(),
                                   np.ctypeslib.as_array(raw.ext,
                                                         shape=(pose.size,)),
                                   rtol=1e-5,
                                   atol=1e-5)
        k = np.ctypeslib.as_array(raw.intr, shape=(18,)).reshape(2, 9)
        np.testing.assert_allclose(intrinsics,
                                   k[:, [0, 4, 2, 5]],
                                   rtol=1e-5,
                                   atol=1e-5)
    finally:
        native.aicore_depth_multiview_result_free(ct.byref(raw))
        native.aicore_depth_free(context)
