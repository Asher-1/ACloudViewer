// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/deeplsd/deep_lsd.h"

#include "cloudViewer/aicore/deeplsd/DeepLsd.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_deeplsd_DeepLsd(pybind11::module& ai) {
    py::class_<aicore::LineResult>(ai, "LineResult")
            .def_readonly("segments", &aicore::LineResult::segments)
            .def_readonly("timings", &aicore::LineResult::timings)
            .def_property_readonly("distance",
                                   [](const aicore::LineResult& r) {
                                       return planeArray(r.distance, r.height,
                                                         r.width);
                                   })
            .def_property_readonly("angle", [](const aicore::LineResult& r) {
                return planeArray(r.angle, r.height, r.width);
            });

    auto deeplsd = py::class_<aicore::DeepLsdSession>(
            ai, "DeepLsdSession", "Reusable DeepLSD line extraction session.");

    deeplsd.def(py::init<const std::string&, const std::string&, int>(),
                "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                "Load existing local GGUF weights without downloading assets.",
                py::call_guard<py::gil_scoped_release>());

    deeplsd.def(
            "extract",
            [](aicore::DeepLsdSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Extract(input.view());
            },
            "image"_a,
            "Extract line segments from a uint8 gray/RGB/RGBA image. Returns "
            "an owned LineResult containing segments, distance and angle "
            "fields, and stage timings.");

    bindSessionLifetime(deeplsd);
}

}  // namespace cloudViewer
