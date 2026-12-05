// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/loma/loma.h"

#include "cloudViewer/aicore/common/FeatureResult.h"
#include "cloudViewer/aicore/loma/Loma.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_loma_Loma(pybind11::module& ai) {
    auto lomadetectorsession = py::class_<aicore::LomaDetectorSession>(
            ai, "LomaDetectorSession",
            "Reusable DaD keypoint detector. Detection and description "
            "are separate, composable stages of the LoMa pipeline.");

    lomadetectorsession.def(
            py::init<const std::string&, const std::string&, int, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "maximum_keypoints"_a = 2048,
            "Load a local detector GGUF without downloads. maximum_keypoints "
            "bounds the native top-k detector. device='auto' permits fallback; "
            "explicit unavailable devices raise. threads=0 uses the native "
            "default.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(lomadetectorsession);

    auto lomadescriptorsession = py::class_<aicore::LomaDescriptorSession>(
            ai, "LomaDescriptorSession",
            "Reusable DeDoDe descriptor extractor for detected image points. "
            "Use a descriptor family compatible with the LoMa matcher.");

    lomadescriptorsession.def(
            py::init<const std::string&, const std::string&, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "Load an existing local descriptor GGUF. The model determines "
            "descriptor dimension and preprocessing; no download occurs. "
            "threads=0 uses the native default.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(lomadescriptorsession);

    auto lomamatchersession = py::class_<aicore::LomaMatcherSession>(
            ai, "LomaMatcherSession",
            "Reusable LoMa descriptor matcher. The B128 matcher "
            "requires 128D DeDoDe-B features; B/R/L/G use 256D "
            "features. Keep descriptors at their native scale.");

    lomamatchersession.def(
            py::init<const std::string&, const std::string&, int, double>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "minimum_score"_a = 0.1,
            "Load a local matcher GGUF without downloads. minimum_score "
            "filters accepted assignments. threads=0 uses the native default; "
            "an explicitly unavailable device raises.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(lomamatchersession);

    lomadetectorsession.def(
            "detect",
            [](aicore::LomaDetectorSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Detect(input.view());
            },
            "image"_a,
            "Detect points in one uint8 RGB NumPy image (H,W,3). Convert "
            "grayscale/RGBA inputs to RGB before calling. "
            "Returns an owned FeatureResult: keypoints (N,4) contain "
            "x,y,score,angle; width/height identify the coordinate canvas. "
            "Pass this result and the same image to describe().");

    lomadescriptorsession.def(
            "describe",
            [](aicore::LomaDescriptorSession& session, py::array image,
               const aicore::FeatureResult& features) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Describe(input.view(), features);
            },
            "image"_a, "features"_a,
            "Describe FeatureResult.keypoints in the supplied uint8 image. "
            "Preserves the input keypoint order and coordinate canvas, and "
            "returns owned (N,descriptor_dim) descriptors. Keep the detector's "
            "width/height with its coordinates; do not L2-normalize DeDoDe "
            "descriptors before passing them to the LoMa matcher.");

    lomamatchersession.def(
            "match", &aicore::LomaMatcherSession::Match, "first"_a, "second"_a,
            "Match two described FeatureResults with compatible "
            "descriptor dimensions and valid image sizes. "
            "Returns owned MatchResult.indices (M,2), indexing "
            "the original keypoint rows, and per-match scores. "
            "No image files or export side effects are involved.",
            py::call_guard<py::gil_scoped_release>());
}

}  // namespace cloudViewer
