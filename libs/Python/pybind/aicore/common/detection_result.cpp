// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/common/detection_result.h"

#include "cloudViewer/aicore/common/DetectionResult.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_common_DetectionResult(pybind11::module& ai) {
    py::class_<aicore_yolo_detection>(ai, "Detection")
            .def_readonly("x1", &aicore_yolo_detection::x1)
            .def_readonly("y1", &aicore_yolo_detection::y1)
            .def_readonly("x2", &aicore_yolo_detection::x2)
            .def_readonly("y2", &aicore_yolo_detection::y2)
            .def_readonly("score", &aicore_yolo_detection::score)
            .def_readonly("class_id", &aicore_yolo_detection::class_id);

    py::class_<aicore::YoloResult>(ai, "YoloResult")
            .def_readonly("detections", &aicore::YoloResult::detections)
            .def_readonly("labels", &aicore::YoloResult::labels)
            .def_readonly("timings", &aicore::YoloResult::timings);

    py::class_<aicore::SegmentationResult, aicore::YoloResult>(
            ai, "SegmentationResult")
            .def_readonly("masks", &aicore::SegmentationResult::masks);

    py::class_<aicore_yolo_keypoint>(ai, "Keypoint")
            .def_readonly("x", &aicore_yolo_keypoint::x)
            .def_readonly("y", &aicore_yolo_keypoint::y)
            .def_readonly("visibility", &aicore_yolo_keypoint::visibility);

    py::class_<aicore::PoseResult, aicore::YoloResult>(ai, "PoseResult")
            .def_readonly("keypoints", &aicore::PoseResult::keypoints);

    py::class_<aicore_yolo_obb_box>(ai, "OrientedBox")
            .def_readonly("cx", &aicore_yolo_obb_box::cx)
            .def_readonly("cy", &aicore_yolo_obb_box::cy)
            .def_readonly("w", &aicore_yolo_obb_box::w)
            .def_readonly("h", &aicore_yolo_obb_box::h)
            .def_readonly("angle", &aicore_yolo_obb_box::angle)
            .def_readonly("score", &aicore_yolo_obb_box::score)
            .def_readonly("class_id", &aicore_yolo_obb_box::class_id);

    py::class_<aicore::OrientedDetectionResult>(ai, "OrientedDetectionResult")
            .def_readonly("boxes", &aicore::OrientedDetectionResult::boxes)
            .def_readonly("labels", &aicore::OrientedDetectionResult::labels)
            .def_readonly("timings", &aicore::OrientedDetectionResult::timings);

    py::class_<aicore::SemanticResult>(ai, "SemanticResult")
            .def_property_readonly("classes",
                                   [](const aicore::SemanticResult& r) {
                                       return planeArray(r.classes, r.height,
                                                         r.width);
                                   })
            .def_readonly("labels", &aicore::SemanticResult::labels)
            .def_readonly("timings", &aicore::SemanticResult::timings);

    py::class_<aicore::ClassificationResult>(ai, "ClassificationResult")
            .def_property_readonly(
                    "probabilities",
                    [](const aicore::ClassificationResult& r) {
                        return ScalarList<float>(r.probabilities);
                    })
            .def_readonly("labels", &aicore::ClassificationResult::labels)
            .def_readonly("timings", &aicore::ClassificationResult::timings);
}

}  // namespace cloudViewer
