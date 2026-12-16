// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/dfine/dfine.h"

#include "cloudViewer/aicore/dfine/Dfine.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_dfine_Dfine(pybind11::module& ai) {
    py::class_<aicore::DfinePoseResult, aicore::PoseResult>(ai,
                                                            "DfinePoseResult")
            .def_readonly("keypoint_labels",
                          &aicore::DfinePoseResult::keypoint_labels);
    py::class_<aicore::DfineLane>(ai, "DfineLane")
            .def_readonly("score", &aicore::DfineLane::score)
            .def_readonly("points", &aicore::DfineLane::points)
            .def_readonly("spline_points", &aicore::DfineLane::spline_points);
    py::class_<aicore::DfineLaneResult>(ai, "DfineLaneResult")
            .def_readonly("lanes", &aicore::DfineLaneResult::lanes)
            .def_readonly("timings", &aicore::DfineLaneResult::timings);
    py::class_<aicore::DfineClassificationResult, aicore::ClassificationResult>(
            ai, "DfineClassificationResult")
            .def_property_readonly(
                    "logits", [](const aicore::DfineClassificationResult& r) {
                        return ScalarList<float>(r.logits);
                    });
    auto dfine = py::class_<aicore::DfineSession>(
            ai, "DfineSession",
            "Reusable D-FINE-family detection, pose, lane, classification or "
            "Chinese-CLIP session.");

    dfine.def(py::init<const std::string&, const std::string&, int, bool,
                       const std::string&>(),
              "model_path"_a, "device"_a = "auto", "threads"_a = 0,
              "pose_pipeline"_a = false, "text_model_path"_a = "",
              "Load local GGUF weights. pose_pipeline loads the detector's "
              "catalogued sibling pose model. text_model_path pairs a CLIP "
              "text tower with the image tower at model_path. These pipeline "
              "options are exclusive and never download assets.",
              py::call_guard<py::gil_scoped_release>());

    dfine.def(
            "detect",
            [](aicore::DfineSession& session, py::array image, float threshold,
               uint32_t top_k) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Detect(input.view(), threshold, top_k);
            },
            "image"_a, "threshold"_a = 0, "top_k"_a = 0,
            "Infer from a uint8 gray/RGB/RGBA image and return an owned "
            "SegmentationResult with original-image pixel boxes and any "
            "available binary masks. threshold<=0 uses the model default; "
            "top_k=0 retains all accepted detections. Uses the session class "
            "filter and segmentation IoU setting.");

    dfine.def(
            "detect_oriented",
            [](aicore::DfineSession& session, py::array image, float threshold,
               uint32_t top_k, const std::vector<uint32_t>& class_ids,
               float iou_threshold) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.DetectOriented(input.view(), threshold, top_k,
                                              class_ids, iou_threshold);
            },
            "image"_a, "threshold"_a = 0, "top_k"_a = 0,
            "class_ids"_a = std::vector<uint32_t>{}, "iou_threshold"_a = 0,
            "Return original-image rotated boxes; angles are in radians. "
            "An empty class_ids list selects all classes. This call replaces "
            "the session class filter and IoU setting with its own arguments; "
            "iou_threshold<=0 restores the model default.");
    dfine.def("set_class_filter", &aicore::DfineSession::SetClassFilter,
              "class_ids"_a,
              "Set the class IDs accepted by subsequent detect calls. An "
              "empty sequence accepts all classes.",
              py::call_guard<py::gil_scoped_release>());
    dfine.def("set_iou_threshold", &aicore::DfineSession::SetIoUThreshold,
              "iou_threshold"_a,
              "Set segmentation NMS IoU in (0,1]; a nonpositive value "
              "restores the GGUF default.",
              py::call_guard<py::gil_scoped_release>());

    dfine.def(
            "detect_pose",
            [](aicore::DfineSession& session, py::array image, float threshold,
               uint32_t top_k) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.DetectPose(input.view(), threshold, top_k);
            },
            "image"_a, "threshold"_a = 0, "top_k"_a = 0,
            "Run a detector/pose pipeline and return owned original-image "
            "boxes, keypoints and keypoint labels. Keypoint visibility holds "
            "the native confidence score. Uses the session class/IoU filters.");
    dfine.def(
            "pose",
            [](aicore::DfineSession& session, py::array image,
               const std::array<float, 4>& person_box) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Pose(input.view(), person_box);
            },
            "image"_a, "person_box"_a,
            "Run a standalone pose stage on an original-image xyxy box; "
            "return owned keypoints in original-image coordinates.");
    dfine.def(
            "detect_lanes",
            [](aicore::DfineSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.DetectLanes(input.view());
            },
            "image"_a,
            "Return owned lane scores and integer-restored (x,y) points in "
            "original-image pixels. spline_points are pre-rounding samples "
            "in the canonical 1280x720 frame.");
    dfine.def(
            "classify",
            [](aicore::DfineSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Classify(input.view());
            },
            "image"_a,
            "Return owned probabilities, labels and logits in class-ID order. "
            "CLIP uses the cached label order and has no exposed logits.");
    dfine.def("set_classes", &aicore::DfineSession::SetClasses, "labels"_a,
              "Encode and replace Chinese-CLIP labels in order. An empty "
              "sequence clears the cache; classification then fails until "
              "nonempty labels are supplied.",
              py::call_guard<py::gil_scoped_release>());
    dfine.def(
            "encode_image",
            [](aicore::DfineSession& session, py::array image,
               bool normalized) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.EncodeImage(input.view(), normalized);
            },
            "image"_a, "normalized"_a = true,
            "Return an owned (1,512) CLIP embedding. All-zero images fail "
            "under the frozen source normalization contract.");
    dfine.def("encode_text", &aicore::DfineSession::EncodeText, "text"_a,
              "normalized"_a = true,
              "Return an owned (1,512) CLIP embedding for UTF-8 text. Empty "
              "text is valid; embedded NUL is rejected. Text timings remain "
              "unset because the native API exposes image timings only.",
              py::call_guard<py::gil_scoped_release>());
    dfine.def_property_readonly("tokens", [](const aicore::DfineSession& s) {
        return ScalarList<int32_t>(s.Tokens());
    });
    dfine.def_property_readonly("device", &aicore::DfineSession::Device);
    dfine.def("stage_backend", &aicore::DfineSession::StageBackend, "stage"_a,
              "Return the physical backend for stage 0 or 1; an unavailable "
              "second stage returns an empty string.");

    bindSessionLifetime(dfine);
}

}  // namespace cloudViewer
