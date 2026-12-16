// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"
#include "aicore/relation_capi.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/EmbeddingResult.h"

namespace cloudViewer {
namespace aicore {

struct RelationResult {
    std::vector<aicore_relation_edge> relations, spatial, semantic;
    std::vector<float> predicate_logits, pair_logits;
    std::vector<int32_t> subjects, objects, valid;
    std::vector<uint8_t> predicate_spatial;
    std::vector<std::string> predicates;
    aicore_pipeline_timings timings{};
    float calibration_a = 1, calibration_b = 0;
    std::vector<aicore_relation_picked_edge> SelectEdges(
            const aicore_relation_decode_options& options,
            const std::vector<float>& confidences = {}) const;
};

class CLOUDVIEWER_API RelationSession {
public:
    RelationSession(const std::string& model_path,
                    const std::string& device = "auto",
                    int threads = 0,
                    const std::string& vocabulary_path = "",
                    const std::string& names_path = "",
                    const std::string& text_student_path = "",
                    const std::string& tokenizer_path = "",
                    const std::vector<std::string>& predicates = {},
                    bool text_only = false,
                    uint32_t top_k = 100,
                    bool decompose = true);
    ~RelationSession();
    RelationResult Infer(const aicore_image_view& image,
                         const std::vector<std::array<float, 4>>& boxes,
                         const std::vector<float>& scores = {},
                         const std::vector<uint8_t>& masks = {});
    EmbeddingResult EncodeText(const std::vector<std::string>& texts);
    std::string GetDevice() const;
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
