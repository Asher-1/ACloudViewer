// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/anycalib/any_calib.h"

#include "cloudViewer/aicore/anycalib/AnyCalib.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_anycalib_AnyCalib(pybind11::module& ai) {
    py::class_<aicore::CalibrationResult>(ai, "CalibrationResult")
            .def_property_readonly("rays",
                                   [](const aicore::CalibrationResult& r) {
                                       return planeArray(r.rays, 322 * 322, 3);
                                   })
            .def_property_readonly("tangent",
                                   [](const aicore::CalibrationResult& r) {
                                       return planeArray(r.tangent, 322 * 322,
                                                         2);
                                   })
            .def_readonly("timings", &aicore::CalibrationResult::timings);

    auto anycalibsession =
            py::class_<aicore::AnyCalibSession>(ai, "AnyCalibSession");

    anycalibsession.def(py::init<const std::string&, const std::string&, int>(),
                        "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                        py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(anycalibsession);

    anycalibsession.def(
            "run",
            [](aicore::AnyCalibSession& session,
               py::array_t<float, py::array::c_style> input) {
                if (input.ndim() != 3 || input.shape(0) != 3 ||
                    input.shape(1) != 322 || input.shape(2) != 322)
                    throw py::value_error(
                            "expected float32 RGB CHW (3,322,322)");
                py::gil_scoped_release release;
                return session.Run(input.data(), input.size());
            },
            "input"_a.noconvert());
}

}  // namespace cloudViewer
