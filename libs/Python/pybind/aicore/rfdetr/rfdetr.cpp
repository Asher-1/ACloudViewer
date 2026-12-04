// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/rfdetr/rfdetr.h"

#include "cloudViewer/aicore/rfdetr/Rfdetr.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_rfdetr_Rfdetr(pybind11::module& ai) {
    auto rfdetr = py::class_<aicore::RfdetrSession>(ai, "RfdetrSession");

    rfdetr.def(py::init<const std::string&, const std::string&, int>(),
               "model_path"_a, "device"_a = "auto", "threads"_a = 0,
               py::call_guard<py::gil_scoped_release>());

    rfdetr.def(
            "detect",
            [](aicore::RfdetrSession& session, py::array image, float threshold,
               uint32_t top_k) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Detect(input.view(), threshold, top_k);
            },
            "image"_a, "threshold"_a = 0, "top_k"_a = 0);

    bindSessionLifetime(rfdetr);
}

}  // namespace cloudViewer
