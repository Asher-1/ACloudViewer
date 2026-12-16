// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct TextBox {
    std::array<std::array<float, 2>, 4> quad{};
    std::string text, language;
    float score = 0;
    int orientation_degrees = 0;
    float orientation_score = 0;
};

struct TextRegion {
    std::array<std::array<float, 2>, 4> quad{};
    int class_id = 0, reading_order = -1;
    float score = 0;
};

struct OcrResult {
    std::vector<TextBox> boxes;
    std::vector<TextRegion> regions;
    std::vector<std::string> labels;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API OcrSession {
public:
    OcrSession(const std::string& detector_path,
               const std::string& recognizer_path,
               const std::string& device = "auto",
               int threads = 0,
               const std::string& layout_path = "",
               const std::string& classifier_path = "",
               int maximum_side = 0,
               int limit_type = 0,
               int recognition_batch = 0,
               float det_box_thresh = 0,
               float det_unclip_ratio = 0,
               float det_box_score_thresh = 0,
               float cls_thresh = 0,
               int cls_max_batch = 0,
               int det_max_candidates = 0);
    ~OcrSession();
    OcrResult Infer(const aicore_image_view& image);
    std::string GetDevice() const;
    OcrResult Recognize(
            const aicore_image_view& image,
            const std::vector<std::array<std::array<float, 2>, 4>>& quads);
    OcrResult RecognizeRegions(
            const aicore_image_view& image,
            const std::vector<std::vector<std::array<float, 2>>>& regions);
    void Close();

private:
    friend class TableSession;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
