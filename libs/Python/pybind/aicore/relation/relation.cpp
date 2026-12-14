// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/relation/relation.h"

#include "cloudViewer/aicore/relation/Relation.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_relation_Relation(pybind11::module& ai) {
    py::class_<aicore_relation_edge>(ai, "RelationEdge")
            .def_readonly("subject", &aicore_relation_edge::subject)
            .def_readonly("object", &aicore_relation_edge::object)
            .def_readonly("predicate", &aicore_relation_edge::predicate)
            .def_readonly("score", &aicore_relation_edge::score);

    ai.def(
            "select_relation_objects",
            [](const std::vector<std::array<float, 4>>& boxes,
               const ScalarList<float>& scores, int width, int height,
               int max_boxes, float max_fraction, float dedupe_iou) {
                if (boxes.size() != scores.size())
                    throw std::invalid_argument(
                            "boxes and scores must have equal length");
                std::vector<uint32_t> indices(boxes.size());
                size_t count = 0;
                if (aicore_relation_select_objects(
                            boxes.empty() ? nullptr : boxes[0].data(),
                            scores.data(), boxes.size(), max_boxes, width,
                            height, max_fraction, dedupe_iou, indices.data(),
                            indices.size(), &count))
                    throw std::invalid_argument("Invalid detector objects");
                indices.resize(count);
                return ScalarList<uint32_t>(indices);
            },
            "boxes"_a, "scores"_a, "width"_a, "height"_a, "max_boxes"_a = 24,
            "max_fraction"_a = .85f, "dedupe_iou"_a = .7f,
            "Shared class-agnostic detector selection for relation front ends.",
            py::call_guard<py::gil_scoped_release>());

    py::class_<aicore::RelationResult>(ai, "RelationResult")
            .def(
                    "select_edges",
                    [](const aicore::RelationResult& result,
                       const ScalarList<float>& scores, float threshold,
                       float spatial_threshold, bool weight, int topk,
                       int limit, int spatial_limit) {
                        auto options = aicore_relation_default_decode_options();
                        options.relation_threshold = threshold;
                        options.spatial_threshold = spatial_threshold;
                        options.box_score_weight = weight;
                        options.birth_topk = topk;
                        options.max_relations = limit;
                        options.max_spatial = spatial_limit;
                        std::vector<std::pair<aicore_relation_edge, bool>>
                                picked;
                        for (const auto& p :
                             result.SelectEdges(options, scores))
                            picked.emplace_back(p.edge, bool(p.spatial));
                        return picked;
                    },
                    "scores"_a = ScalarList<float>{}, "threshold"_a = .45f,
                    "spatial_threshold"_a = .42f, "box_score_weight"_a = true,
                    "birth_topk"_a = 24, "max_relations"_a = 8,
                    "max_spatial"_a = 3,
                    py::call_guard<py::gil_scoped_release>())
            .def_readonly("relations", &aicore::RelationResult::relations)
            .def_readonly("spatial", &aicore::RelationResult::spatial)
            .def_readonly("semantic", &aicore::RelationResult::semantic)
            .def_readonly("predicates", &aicore::RelationResult::predicates)
            .def_property_readonly("subjects",
                                   [](const aicore::RelationResult& r) {
                                       return ScalarList<int32_t>(r.subjects);
                                   })
            .def_property_readonly("objects",
                                   [](const aicore::RelationResult& r) {
                                       return ScalarList<int32_t>(r.objects);
                                   })
            .def_property_readonly("valid",
                                   [](const aicore::RelationResult& r) {
                                       return ScalarList<int32_t>(r.valid);
                                   })
            .def_property_readonly(
                    "predicate_spatial",
                    [](const aicore::RelationResult& r) {
                        return ScalarList<uint8_t>(r.predicate_spatial);
                    })
            .def_readonly("timings", &aicore::RelationResult::timings)
            .def_property_readonly("predicate_logits",
                                   [](const aicore::RelationResult& r) {
                                       return planeArray(r.predicate_logits,
                                                         r.subjects.size(),
                                                         r.predicates.size());
                                   })
            .def_property_readonly(
                    "pair_logits", [](const aicore::RelationResult& r) {
                        return planeArray(r.pair_logits, r.pair_logits.size(),
                                          1);
                    });

    auto relation = py::class_<aicore::RelationSession>(
            ai, "RelationSession",
            "Reusable object-relation and text embedding session.");

    relation.def(
            py::init<const std::string&, const std::string&, int,
                     const std::string&, const std::string&, const std::string&,
                     const std::string&, const std::vector<std::string>&, bool,
                     uint32_t, bool>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "vocabulary_path"_a = "", "names_path"_a = "",
            "text_student_path"_a = "", "tokenizer_path"_a = "",
            "predicates"_a = std::vector<std::string>{}, "text_only"_a = false,
            "top_k"_a = 100, "decompose"_a = true,
            "Load local relation/text assets without downloading. "
            "device='auto' permits fallback; explicit unavailable devices "
            "raise. threads=0 uses the native default. vocabulary_path and "
            "names_path supply an optional precomputed predicate vocabulary. "
            "text_student_path and tokenizer_path enable direct encoding of "
            "predicates. For text_only=True, model_path names the text "
            "student. top_k limits returned relations; decompose enables "
            "the native decomposed relation path.",
            py::call_guard<py::gil_scoped_release>());

    relation.def_property_readonly("device",
                                   &aicore::RelationSession::GetDevice);
    bindSessionLifetime(relation);

    relation.def("encode_text", &aicore::RelationSession::EncodeText, "texts"_a,
                 "Encode a sequence of strings with the loaded text student "
                 "and tokenizer. Return an owned EmbeddingResult; the "
                 "constructor must provide the required local text assets.",
                 py::call_guard<py::gil_scoped_release>());

    relation.def(
            "infer",
            [](aicore::RelationSession& session, py::array image,
               const std::vector<std::array<float, 4>>& boxes,
               const ScalarList<float>& scores, py::object masks) {
                BorrowedImage input(std::move(image));
                std::vector<uint8_t> storage;
                if (!masks.is_none()) {
                    auto array = masks.cast<py::array>();
                    if (!array.dtype().is(py::dtype::of<uint8_t>()) ||
                        array.ndim() != 3 ||
                        array.shape(0) !=
                                static_cast<py::ssize_t>(boxes.size()) ||
                        array.shape(1) != input.view().height ||
                        array.shape(2) != input.view().width)
                        throw py::value_error("masks must be uint8 (N,H,W)");
                    auto contiguous =
                            py::array_t<uint8_t, py::array::c_style>::ensure(
                                    array);
                    storage.assign(contiguous.data(),
                                   contiguous.data() + contiguous.size());
                }
                py::gil_scoped_release release;
                return session.Infer(input.view(), boxes, scores, storage);
            },
            "image"_a, "boxes"_a, "scores"_a = ScalarList<float>{},
            "masks"_a = py::none(),
            "Infer relations between supplied object boxes in a uint8 image. "
            "Optional scores correspond to boxes; masks must be uint8 "
            "(N,H,W) at input resolution. Return a RelationResult with typed "
            "edges, predicate vocabulary and raw predicate/pair logits. "
            "This method does not detect the objects itself.");
}

}  // namespace cloudViewer
