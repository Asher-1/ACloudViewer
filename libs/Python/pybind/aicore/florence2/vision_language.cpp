// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/florence2/vision_language.h"

#include "cloudViewer/aicore/florence2/VisionLanguage.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_florence2_VisionLanguage(pybind11::module& ai) {
    py::class_<aicore::VisionRegion>(ai, "VisionRegion")
            .def_readonly("geometry", &aicore::VisionRegion::geometry)
            .def_readonly("group_index", &aicore::VisionRegion::group_index)
            .def_readonly("label", &aicore::VisionRegion::label)
            .def_readonly("points", &aicore::VisionRegion::points);

    py::class_<aicore::VisionLanguageResult>(ai, "VisionLanguageResult")
            .def_readonly("text", &aicore::VisionLanguageResult::text)
            .def_readonly("raw_text", &aicore::VisionLanguageResult::raw_text)
            .def_readonly("regions", &aicore::VisionLanguageResult::regions)
            .def_property_readonly("token_ids",
                                   [](const aicore::VisionLanguageResult& r) {
                                       return ScalarList<int32_t>(r.token_ids);
                                   })
            .def_readonly("timings", &aicore::VisionLanguageResult::timings);

    auto visionlanguagesession = py::class_<aicore::VisionLanguageSession>(
            ai, "VisionLanguageSession",
            "Reusable Florence2 image/text task session.");

    visionlanguagesession.def(
            py::init<const std::string&, const std::string&, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "Load a local Florence2 GGUF without downloading. "
            "device='auto' permits fallback; explicit unavailable devices "
            "raise. threads=0 uses the native default. Select the image/text "
            "task and generation options on each infer() call.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(visionlanguagesession);

    visionlanguagesession.def(
            "infer",
            [](aicore::VisionLanguageSession& session, py::array image,
               const std::string& task, const std::string& text,
               int maximum_tokens, int beams, const ScalarList<float>& region) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Infer(input.view(), task, text, maximum_tokens,
                                     beams, region);
            },
            "image"_a, "task"_a = "<CAPTION>", "text"_a = "",
            "maximum_tokens"_a = 1024, "beams"_a = 3,
            "region"_a = ScalarList<float>{},
            "Run a Florence2 task token on a uint8 gray/RGB/RGBA image. "
            "text supplies any task-specific phrase; a nonempty region must "
            "contain four coordinates. Return a VisionLanguageResult with "
            "decoded text, raw text/tokens and any parsed regions. Select "
            "task tokens supported by the loaded model.");
}

}  // namespace cloudViewer
