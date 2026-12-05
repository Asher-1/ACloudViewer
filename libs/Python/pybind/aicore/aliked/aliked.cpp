// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/aliked/aliked.h"

#include "cloudViewer/aicore/aliked/Aliked.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_aliked_Aliked(pybind11::module& ai) {
    auto aliked = py::class_<aicore::AlikedSession>(ai, "AlikedSession");

    aliked.def(py::init<const std::string&, const std::string&, int>(),
               "model_path"_a, "device"_a = "auto", "threads"_a = 0,
               py::call_guard<py::gil_scoped_release>());

    aliked.def(
            "extract",
            [](aicore::AlikedSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Extract(input.view());
            },
            "image"_a);

    bindSessionLifetime(aliked);
}

}  // namespace cloudViewer
