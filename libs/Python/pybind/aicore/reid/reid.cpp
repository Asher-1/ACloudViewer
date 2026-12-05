// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/reid/reid.h"

#include "cloudViewer/aicore/reid/Reid.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_reid_Reid(pybind11::module& ai) {
    auto reid = py::class_<aicore::ReidSession>(ai, "ReidSession");

    reid.def(py::init<const std::string&, const std::string&, int>(),
             "model_path"_a, "device"_a = "auto", "threads"_a = 0,
             py::call_guard<py::gil_scoped_release>());

    reid.def(
            "embed",
            [](aicore::ReidSession& session, py::array image,
               const std::vector<std::array<float, 4>>& boxes) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Embed(input.view(), boxes);
            },
            "image"_a, "boxes"_a);

    bindSessionLifetime(reid);
}

}  // namespace cloudViewer
