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
    auto rmbg = py::class_<aicore::RmbgSession>(
            ai, "RmbgSession",
            "Reusable foreground matting session. Infer many images with one "
            "loaded model; use a context manager or close() for cleanup.");

    rmbg.def(py::init<const std::string&, const std::string&, int>(),
             "model_path"_a, "device"_a = "auto", "threads"_a = 0,
             "Load an existing local GGUF without downloading. "
             "device='auto' permits native fallback; an explicitly unavailable "
             "backend raises. threads=0 selects the native default.",
             py::call_guard<py::gil_scoped_release>())
            .def(
                    "infer",
                    [](aicore::RmbgSession& session, py::array image) {
                        BorrowedImage input(std::move(image));
                        py::gil_scoped_release release;
                        return session.Infer(input.view());
                    },
                    "image"_a,
                    "Predict foreground alpha for a uint8 grayscale, RGB or "
                    "RGBA NumPy image. Returns an owned MatteResult whose "
                    "alpha is a uint8 (H,W) array in [0,255] at the original "
                    "image size. Combine with the original RGB to export "
                    "RGBA; this method does not write files.");

    bindSessionLifetime(rmbg);
}

}  // namespace cloudViewer
