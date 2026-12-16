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

struct Face {
    std::array<float, 4> box{};
    float score = 0, spoof_score = -1;
    int age = 0, gender = 0;
    std::array<float, 10> landmarks{};
    std::vector<std::array<float, 3>> dense_points_2d, dense_points_3d;
    std::vector<float> embedding;
};

struct FaceResult {
    std::vector<Face> faces;
    aicore_pipeline_timings timings{};
};

struct FaceVerifyResult {
    float distance = 0, threshold = 0;
    bool verified = false;
    int anti_spoof_passed = -1;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API FaceSession {
public:
    FaceSession(const std::string& model_path,
                const std::string& device = "auto",
                int threads = 0);
    ~FaceSession();
    FaceResult Detect(const aicore_image_view& image);
    FaceResult Analyze(const aicore_image_view& image, float minimum_score = 0);
    FaceResult Landmarks(const aicore_image_view& image,
                         FaceSession& landmark_model,
                         float minimum_score = 0);
    std::string GetDevice() const;
    FaceVerifyResult Verify(const aicore_image_view& image_a,
                            const aicore_image_view& image_b,
                            float threshold = 0,
                            bool anti_spoof = false,
                            float min_detection_score = 0);
    void SetDetectionThresholds(float confidence, float iou);
    std::vector<float> Embed(const aicore_image_view& image,
                             float min_detection_score = 0);
    std::vector<float> EmbedLandmarks(const aicore_image_view& image,
                                      const std::array<float, 10>& landmarks);
    static std::vector<float> CosineDistanceMatrix(
            const std::vector<float>& queries,
            int query_count,
            const std::vector<float>& gallery,
            int gallery_count,
            int dim);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
