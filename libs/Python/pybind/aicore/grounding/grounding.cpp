// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/grounding/grounding.h"

#include "cloudViewer/aicore/grounding/Grounding.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_grounding_Grounding(pybind11::module& ai) {
    py::class_<aicore::GroundingResult>(ai, "GroundingResult")
            .def_readonly("detections", &aicore::GroundingResult::detections)
            .def_readonly("query_count", &aicore::GroundingResult::query_count)
            .def_property_readonly("token_ids",
                                   [](const aicore::GroundingResult& r) {
                                       return ScalarList<int32_t>(r.token_ids);
                                   })
            .def_readonly("timings", &aicore::GroundingResult::timings);

    py::reinterpret_borrow<py::class_<aicore::GroundingResult>>(
            ai.attr("GroundingResult"))
            .def_property_readonly("raw_boxes",
                                   [](const aicore::GroundingResult& r) {
                                       return planeArray(r.raw_boxes,
                                                         r.query_count, 4);
                                   })
            .def_property_readonly(
                    "token_logits", [](const aicore::GroundingResult& r) {
                        return planeArray(r.token_logits, r.query_count,
                                          r.token_ids.size());
                    });

    auto groundingsession = py::class_<aicore::GroundingSession>(
            ai, "GroundingSession",
            "Reusable text-conditioned object grounding session.");

    groundingsession.def(
            py::init<const std::string&, const std::string&, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "Load a local text-conditioned grounding GGUF without "
            "downloading. device='auto' permits fallback; explicit unavailable "
            "devices raise. threads=0 uses the native default.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(groundingsession);

    groundingsession.def(
            "infer",
            [](aicore::GroundingSession& session, py::array image,
               const std::string& text, const std::string& keywords,
               float box_threshold, float text_threshold,
               const std::vector<std::array<float, 4>>& exemplars) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Infer(input.view(), text, keywords,
                                     box_threshold, text_threshold, exemplars);
            },
            "image"_a, "text"_a, "keywords"_a = "", "box_threshold"_a = 0.3f,
            "text_threshold"_a = 0.25f,
            "exemplars"_a = std::vector<std::array<float, 4>>{},
            "Ground text in a uint8 gray/RGB/RGBA image using box/text "
            "score thresholds and optional exemplar rectangles. Return an "
            "owned GroundingResult containing labeled detections, raw model "
            "boxes, token IDs/logits and timings.");
}

}  // namespace cloudViewer
