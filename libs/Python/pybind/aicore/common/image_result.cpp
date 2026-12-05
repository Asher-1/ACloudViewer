// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/common/image_result.h"

#include "cloudViewer/aicore/common/ImageResult.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_common_ImageResult(pybind11::module& ai) {
    py::class_<aicore::DepthResult>(ai, "DepthResult")
            .def_readonly("width", &aicore::DepthResult::width)
            .def_readonly("height", &aicore::DepthResult::height)
            .def_readonly("metric", &aicore::DepthResult::metric)
            .def_readonly("extrinsics", &aicore::DepthResult::extrinsics)
            .def_readonly("intrinsics", &aicore::DepthResult::intrinsics)
            .def_readonly("timings", &aicore::DepthResult::timings)
            .def_property_readonly("depth",
                                   [](const aicore::DepthResult& r) {
                                       return planeArray(r.depth, r.height,
                                                         r.width);
                                   })
            .def_property_readonly("confidence",
                                   [](const aicore::DepthResult& r) {
                                       return planeArray(r.confidence, r.height,
                                                         r.width);
                                   })
            .def_property_readonly("sky", [](const aicore::DepthResult& r) {
                return planeArray(r.sky, r.height, r.width);
            });

    py::class_<aicore::MatteResult>(ai, "MatteResult")
            .def_readonly("timings", &aicore::MatteResult::timings)
            .def_property_readonly("alpha", [](const aicore::MatteResult& r) {
                return planeArray(r.alpha, r.height, r.width);
            });
}

}  // namespace cloudViewer
