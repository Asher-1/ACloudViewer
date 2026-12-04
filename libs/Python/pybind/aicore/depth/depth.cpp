// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/depth/depth.h"

#include "cloudViewer/aicore/depth/Depth.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_depth_Depth(pybind11::module& ai) {
    auto depth = py::class_<aicore::DepthSession>(ai, "DepthSession");

    depth.def(py::init<const std::string&, const std::string&, int,
                       const std::string&>(),
              "model_path"_a, "device"_a = "auto", "threads"_a = 0,
              "metric_model_path"_a = "",
              py::call_guard<py::gil_scoped_release>())
            .def(
                    "infer",
                    [](aicore::DepthSession& session, py::array image) {
                        BorrowedImage input(std::move(image));
                        py::gil_scoped_release release;
                        return session.Infer(input.view());
                    },
                    "image"_a);

    bindSessionLifetime(depth);
}

}  // namespace cloudViewer
