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
    auto lightglue = py::class_<aicore::LightGlueSession>(
            ai, "LightGlueSession",
            "Reusable LightGlue matcher for compatible local "
            "features. Reuse one loaded matcher across image pairs.");

    lightglue.def(py::init<const std::string&, const std::string&, int, double,
                           int>(),
                  "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                  py::kw_only(), "min_score"_a = 0.5, "matcher_type"_a = 0,
                  "Load an existing local matcher GGUF without downloading. "
                  "The checkpoint determines the compatible feature family. "
                  "threads=0 uses the native default. min_score filters native "
                  "matches; "
                  "matcher_type is 0 auto, 1 SIFT or 2 ALIKED.",
                  py::call_guard<py::gil_scoped_release>());

    lightglue.def("match", &aicore::LightGlueSession::Match, "first"_a,
                  "second"_a,
                  "Match two FeatureResults carrying image dimensions, "
                  "keypoints and compatible descriptors. Returns an owned "
                  "MatchResult whose index pairs refer to the original "
                  "keypoint rows; scores and native timings are retained.",
                  py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(lightglue);
}

}  // namespace cloudViewer
