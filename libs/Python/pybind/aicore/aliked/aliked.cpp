// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/aliked/aliked.h"

#include "cloudViewer/aicore/aliked/Aliked.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_aliked_Aliked(pybind11::module& ai) {
    auto aliked = py::class_<aicore::AlikedSession>(
            ai, "AlikedSession",
            "Reusable ALIKED local feature extractor. Results own their "
            "keypoints and descriptors independently of the session.");

    aliked.def(py::init<const std::string&, const std::string&, int, int, int,
                        float>(),
               "model_path"_a, "device"_a = "auto", "threads"_a = 0,
               "maximum_keypoints"_a = 1024, "resize_long_edge"_a = 1024,
               "detection_threshold"_a = 0.2f,
               "Load an existing local GGUF without downloading. "
               "device='auto' permits fallback; explicit unavailable devices "
               "raise. threads=0 uses the native default. maximum_keypoints "
               "must be positive. resize_long_edge=0 preserves input size; "
               "positive values resize the long edge, including upsampling. "
               "detection_threshold must be finite in [0,1]. Keypoints use "
               "the original image coordinates.",
               py::call_guard<py::gil_scoped_release>());

    aliked.def(
            "extract",
            [](aicore::AlikedSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Extract(input.view());
            },
            "image"_a,
            "Extract features from one uint8 RGB NumPy image (H,W,3). "
            "Convert grayscale/RGBA inputs to RGB before calling. "
            "Returns a FeatureResult with image dimensions, keypoint "
            "rows x,y,scale,orientation, an owned (N,D) descriptor array and "
            "stage "
            "timings. Use a compatible LightGlue model to match features.");

    bindSessionLifetime(aliked);
}

}  // namespace cloudViewer
