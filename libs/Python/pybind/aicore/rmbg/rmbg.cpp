// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/rmbg/rmbg.h"

#include "cloudViewer/aicore/rmbg/Rmbg.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_rmbg_Rmbg(pybind11::module& ai) {
    auto rmbg = py::class_<aicore::RmbgSession>(ai, "RmbgSession");

    rmbg.def(py::init<const std::string&, const std::string&, int>(),
             "model_path"_a, "device"_a = "auto", "threads"_a = 0,
             py::call_guard<py::gil_scoped_release>())
            .def(
                    "infer",
                    [](aicore::RmbgSession& session, py::array image) {
                        BorrowedImage input(std::move(image));
                        py::gil_scoped_release release;
                        return session.Infer(input.view());
                    },
                    "image"_a);

    bindSessionLifetime(rmbg);
}

}  // namespace cloudViewer
