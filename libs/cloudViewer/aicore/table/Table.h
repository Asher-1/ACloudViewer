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
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/ocr/Ocr.h"

namespace cloudViewer {
namespace aicore {

struct TableCell {
    std::array<std::array<float, 2>, 4> quad{};
    std::array<float, 4> box{};
    int row = 0, column = 0, row_span = 0, column_span = 0, ocr_box_count = 0;
    std::string text;
};

struct Table {
    std::array<float, 4> box{};
    int rows = 0, columns = 0, layout_region = -1;
    float score = 0;
    std::vector<TableCell> cells;
    std::vector<std::string> tokens;
    std::string html, csv;
};

struct TableResult {
    std::vector<Table> tables;
    OcrResult ocr;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API TableSession {
public:
    TableSession(const std::string& model_path,
                 const std::string& device = "auto",
                 int threads = 0);
    ~TableSession();
    TableResult Infer(const aicore_image_view& image,
                      OcrSession* ocr = nullptr,
                      bool use_layout_regions = false,
                      float minimum_region_score = 0,
                      uint32_t fallback_region_mask = 0,
                      int cell_join_mode = 0);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
