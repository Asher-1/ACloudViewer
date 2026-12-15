// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once
#include <string>

namespace cloudViewer {
namespace benchmarks {
namespace aicore {

struct Config {
    std::string device = "cpu";
    int threads = 4;
    std::string data_root, yolo_model, rmbg_model, aliked_model, image;
    std::string depth_model, rfdetr_model, dfine_model, facedetect_model;
    std::string sam3_model, table_model, ocr_det_model, ocr_rec_model;
    std::string lightglue_model, tagging_model;
    bool enable_models = false;
};
void RegisterInferenceCapiBenchmarks(const Config& config);

}  // namespace aicore
}  // namespace benchmarks
}  // namespace cloudViewer
