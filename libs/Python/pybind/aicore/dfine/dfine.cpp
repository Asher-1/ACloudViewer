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
    auto dfine = py::class_<aicore::DfineSession>(
            ai, "DfineSession",
            "Reusable D-FINE detector or segmentation session.");

    dfine.def(py::init<const std::string&, const std::string&, int>(),
              "model_path"_a, "device"_a = "auto", "threads"_a = 0,
              "Load existing local GGUF weights without downloading assets.",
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

    bindSessionLifetime(dfine);
}

}  // namespace cloudViewer
