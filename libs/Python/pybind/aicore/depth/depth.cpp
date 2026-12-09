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
    auto depth = py::class_<aicore::DepthSession>(
            ai, "DepthSession",
            "Reusable depth estimation session. Load local GGUF weights once "
            "and call infer() for each image; no constructor downloads.");

    depth.def(py::init<const std::string&, const std::string&, int,
                       const std::string&>(),
              "model_path"_a, "device"_a = "auto", "threads"_a = 0,
              "metric_model_path"_a = "",
              "Load the local depth model. An optional metric_model_path "
              "selects the native nested metric-depth composition. "
              "device='auto' permits native fallback; explicit unavailable "
              "devices raise. threads=0 uses the native default.",
              py::call_guard<py::gil_scoped_release>())
            .def(
                    "infer",
                    [](aicore::DepthSession& session, py::array image) {
                        BorrowedImage input(std::move(image));
                        py::gil_scoped_release release;
                        return session.Infer(input.view());
                    },
                    "image"_a,
                    "Estimate one uint8 image: (H,W) or (H,W,1) grayscale, "
                    "(H,W,3) RGB or (H,W,4) RGBA. Returns an owned DepthResult "
                    "with (height,width) depth and available confidence/sky "
                    "planes, camera parameters and native stage timings. "
                    "Check result.metric before interpreting depth in metric "
                    "units. Optional absent planes are empty arrays.");

    bindSessionLifetime(depth);
}

}  // namespace cloudViewer
