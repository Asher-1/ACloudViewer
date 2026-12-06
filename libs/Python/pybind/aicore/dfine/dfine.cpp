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
    auto dfine = py::class_<aicore::DfineSession>(ai, "DfineSession");

    dfine.def(py::init<const std::string&, const std::string&, int>(),
              "model_path"_a, "device"_a = "auto", "threads"_a = 0,
              py::call_guard<py::gil_scoped_release>());

    dfine.def(
            "detect",
            [](aicore::DfineSession& session, py::array image, float threshold,
               uint32_t top_k) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Detect(input.view(), threshold, top_k);
            },
            "image"_a, "threshold"_a = 0, "top_k"_a = 0);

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
            "An empty class_ids list selects all classes.");
    dfine.def("set_class_filter", &aicore::DfineSession::SetClassFilter,
              "class_ids"_a, py::call_guard<py::gil_scoped_release>());
    dfine.def("set_iou_threshold", &aicore::DfineSession::SetIoUThreshold,
              "iou_threshold"_a, py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(dfine);
}

}  // namespace cloudViewer
