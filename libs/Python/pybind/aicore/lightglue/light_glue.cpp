// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/lightglue/light_glue.h"

#include "cloudViewer/aicore/lightglue/LightGlue.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_lightglue_LightGlue(pybind11::module& ai) {
    auto lightglue =
            py::class_<aicore::LightGlueSession>(ai, "LightGlueSession");

    lightglue.def(py::init<const std::string&, const std::string&, int>(),
                  "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                  py::call_guard<py::gil_scoped_release>());

    lightglue.def("match", &aicore::LightGlueSession::Match, "first"_a,
                  "second"_a, py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(lightglue);
}

}  // namespace cloudViewer
