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
    auto reid = py::class_<aicore::ReidSession>(
            ai, "ReidSession",
            "Reusable region re-identification embedding session.");

    reid.def(py::init<const std::string&, const std::string&, int>(),
             "model_path"_a, "device"_a = "auto", "threads"_a = 0,
             "Load a local re-identification GGUF without downloading. "
             "device='auto' permits fallback; explicit unavailable devices "
             "raise. threads=0 uses the native default. Reuse this session "
             "to embed regions from multiple images.",
             py::call_guard<py::gil_scoped_release>());

    reid.def_property_readonly(
            "device", &aicore::ReidSession::Device,
            "Actual inference backend selected by the runtime. Raises after "
            "the session is closed.",
            py::call_guard<py::gil_scoped_release>());

    reid.def(
            "embed",
            [](aicore::ReidSession& session, py::array image,
               const std::vector<std::array<float, 4>>& boxes) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Embed(input.view(), boxes);
            },
            "image"_a, "boxes"_a,
            "Embed supplied image regions. image is uint8 gray/RGB/RGBA; "
            "boxes are (x1,y1,x2,y2) pixel rectangles. Return an owned "
            "EmbeddingResult with copied float32 rows for the supplied "
            "regions. An empty box list returns shape (0,0), without running "
            "inference; the session remains reusable.");

    bindSessionLifetime(reid);
}

}  // namespace cloudViewer
