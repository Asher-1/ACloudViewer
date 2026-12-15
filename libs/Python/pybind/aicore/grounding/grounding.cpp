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
                        return planeArray(
                                r.token_logits, r.query_count,
                                r.token_ids.empty() && !r.token_logits.empty()
                                        ? 1
                                        : r.token_ids.size());
                    });

    py::class_<aicore::GroundingSegmentResult>(ai, "GroundingSegmentResult")
            .def_readonly("detections",
                          &aicore::GroundingSegmentResult::detections)
            .def_property_readonly("mask_scores",
                                   [](const aicore::GroundingSegmentResult& r) {
                                       auto a = planeArray(r.mask_scores,
                                                           r.mask_scores.size(),
                                                           1);
                                       a.resize({static_cast<py::ssize_t>(
                                               r.mask_scores.size())});
                                       return a;
                                   })
            .def_readonly("masks", &aicore::GroundingSegmentResult::masks)
            .def_readonly("timings", &aicore::GroundingSegmentResult::timings);
    auto groundingsession = py::class_<aicore::GroundingSession>(
            ai, "GroundingSession",
            "Reusable text-conditioned grounding or learned-prompt UPN "
            "session.");

    groundingsession.def(
            py::init<const std::string&, const std::string&, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "Load a local grounding or UPN GGUF without "
            "downloading. device='auto' permits fallback; explicit unavailable "
            "devices raise. threads=0 uses the native default.",
            py::call_guard<py::gil_scoped_release>());

    groundingsession.def_property_readonly(
            "device", [](const aicore::GroundingSession& s) {
                py::gil_scoped_release release;
                return s.GetDevice();
            });
    groundingsession.def_property_readonly(
            "family", [](const aicore::GroundingSession& s) {
                py::gil_scoped_release release;
                return s.GetFamily();
            });
    groundingsession.def(
            "segment",
            [](aicore::GroundingSession& s, aicore::SamSession& segmenter,
               py::array image, const std::string& text,
               const std::string& keywords, float box_threshold,
               float text_threshold,
               const std::vector<std::array<float, 4>>& exemplars,
               const std::vector<std::array<float, 2>>& positive,
               const std::vector<std::array<float, 2>>& negative,
               const ScalarList<float>& box, bool multimask, bool crop,
               double padding) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return s.Segment(segmenter, input.view(), text, keywords,
                                 box_threshold, text_threshold, exemplars,
                                 positive, negative, box, multimask, crop,
                                 padding);
            },
            "segmenter"_a, "image"_a, "text"_a = "", "keywords"_a = "",
            "box_threshold"_a = 0.3f, "text_threshold"_a = 0.25f,
            "exemplars"_a = std::vector<std::array<float, 4>>{},
            "positive_points"_a = std::vector<std::array<float, 2>>{},
            "negative_points"_a = std::vector<std::array<float, 2>>{},
            "box"_a = ScalarList<float>{}, "multimask"_a = false,
            "crop_to_box"_a = false, "crop_padding_ratio"_a = 0.2,
            "Ground text/exemplars and segment with a borrowed open "
            "SamSession. "
            "Return owned detections, mask scores and source-resolution masks; "
            "box and point coordinates are in source-image pixels.");
    bindSessionLifetime(groundingsession);

    groundingsession.def(
            "propose",
            [](aicore::GroundingSession& session, py::array image,
               const std::string& mode, float score_threshold,
               float iou_threshold) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Propose(input.view(), mode, score_threshold,
                                       iou_threshold);
            },
            "image"_a, "mode"_a = "coarse", "score_threshold"_a = 0.45f,
            "iou_threshold"_a = 0.25f,
            "Propose UPN object boxes using coarse or fine learned prompts. "
            "Thresholds are inclusive score filtering and IoU NMS; zero IoU "
            "disables NMS. Return owned integer pixel boxes, rounded scores, "
            "normalized raw boxes and (query_count, 1) learned-prompt logits "
            "with empty token_ids. No text or visual exemplars are required.");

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
