// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/openpcdet/open_pc_det.h"

#include "cloudViewer/aicore/openpcdet/OpenPCDet.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_openpcdet_OpenPCDet(pybind11::module& ai) {
    py::class_<aicore::PointDetectionResult>(ai, "PointDetectionResult")
            .def_readonly("boxes", &aicore::PointDetectionResult::boxes)
            .def_property_readonly("labels",
                                   [](const aicore::PointDetectionResult& r) {
                                       return ScalarList<int32_t>(r.labels);
                                   })
            .def_readonly("timings", &aicore::PointDetectionResult::timings);

    auto openpcdetsession = py::class_<aicore::OpenPCDetSession>(
            ai, "OpenPCDetSession",
            "Reusable LiDAR or camera/LiDAR detection session.");

    openpcdetsession.def(
            py::init<const std::string&, const std::string&, int, float, float,
                     int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0, py::kw_only(),
            "score_threshold"_a = std::numeric_limits<float>::quiet_NaN(),
            "nms_threshold"_a = std::numeric_limits<float>::quiet_NaN(),
            "max_boxes"_a = 0,
            "Load a local OpenPCDet GGUF without downloading. "
            "device='auto' permits fallback; explicit unavailable devices "
            "raise. threads=0 uses the native default. The loaded model "
            "selects the LiDAR or camera/LiDAR input contract. score_threshold "
            "controls native filtering; omitted score/NMS thresholds (NaN) "
            "preserve native per-model visualization defaults. max_boxes=0 "
            "preserves the model limit. These apply before result "
            "visualization.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(openpcdetsession);

    openpcdetsession.def(
            "detect",
            [](aicore::OpenPCDetSession& session,
               py::array_t<float, py::array::c_style> points) {
                if (points.ndim() != 2 || points.shape(0) > INT32_MAX ||
                    points.shape(1) > INT32_MAX)
                    throw py::value_error("expected float32 points (N,D)");
                py::gil_scoped_release release;
                return session.Detect(points.data(), points.shape(0),
                                      points.shape(1));
            },
            "points"_a.noconvert(),
            "Detect 3D boxes from a C-contiguous float32 (N,D) point array. "
            "D and feature order must match the selected model. Return an "
            "owned PointDetectionResult in the model's LiDAR coordinates; "
            "camera-fusion models require detect_scene instead.");

    openpcdetsession.def(
            "detect_scene",
            [](aicore::OpenPCDetSession& session,
               py::array_t<float, py::array::c_style> points,
               py::array_t<float, py::array::c_style> images,
               py::array_t<float, py::array::c_style> lidar_to_image,
               py::array_t<float, py::array::c_style> camera_to_lidar,
               py::array_t<float, py::array::c_style> camera_intrinsics,
               py::array_t<float, py::array::c_style> image_augmentation,
               py::array_t<float, py::array::c_style> lidar_augmentation) {
                if (points.ndim() != 2 || points.shape(0) > INT32_MAX ||
                    points.shape(1) > INT32_MAX || images.ndim() != 4)
                    throw py::value_error(
                            "expected float32 points (N,D) and images "
                            "(C,H,W,channels)");
                for (int i = 0; i < 4; ++i)
                    if (images.shape(i) <= 0 || images.shape(i) > INT32_MAX)
                        throw py::value_error(
                                "invalid camera image dimensions");
                for (const auto& matrix :
                     {lidar_to_image, camera_to_lidar, camera_intrinsics,
                      image_augmentation})
                    if (matrix.ndim() != 3 ||
                        matrix.shape(0) != images.shape(0) ||
                        matrix.shape(1) != 4 || matrix.shape(2) != 4)
                        throw py::value_error(
                                "camera matrices must have shape (C,4,4)");
                if (lidar_augmentation.ndim() != 2 ||
                    lidar_augmentation.shape(0) != 4 ||
                    lidar_augmentation.shape(1) != 4)
                    throw py::value_error(
                            "lidar_augmentation must have shape (4,4)");
                aicore_openpcdet_scene scene{};
                scene.abi_version = AICORE_OPENPCDET_SCENE_ABI_VERSION;
                scene.points = points.data();
                scene.n_points = static_cast<int32_t>(points.shape(0));
                scene.point_dim = static_cast<int32_t>(points.shape(1));
                scene.images = images.data();
                scene.num_cameras = static_cast<int32_t>(images.shape(0));
                scene.image_height = static_cast<int32_t>(images.shape(1));
                scene.image_width = static_cast<int32_t>(images.shape(2));
                scene.image_channels = static_cast<int32_t>(images.shape(3));
                scene.lidar_to_image = lidar_to_image.data();
                scene.camera_to_lidar = camera_to_lidar.data();
                scene.camera_intrinsics = camera_intrinsics.data();
                scene.image_augmentation = image_augmentation.data();
                scene.lidar_augmentation = lidar_augmentation.data();
                py::gil_scoped_release release;
                return session.DetectScene(scene);
            },
            "points"_a.noconvert(), "images"_a.noconvert(),
            "lidar_to_image"_a.noconvert(), "camera_to_lidar"_a.noconvert(),
            "camera_intrinsics"_a.noconvert(),
            "image_augmentation"_a.noconvert(),
            "lidar_augmentation"_a.noconvert(),
            "Run a camera/LiDAR model with preprocessed C-contiguous float32 "
            "arrays: points (N,D), images (C,H,W,channels), four camera matrix "
            "arrays (C,4,4), and lidar_augmentation (4,4). Inputs must use the "
            "selected model's feature, image normalization and calibration "
            "conventions; this method does not prepare a dataset scene. "
            "Return an owned PointDetectionResult.");
}

}  // namespace cloudViewer
