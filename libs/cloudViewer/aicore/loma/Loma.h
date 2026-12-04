// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <memory>
#include <string>

#include "aicore/image_view.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/FeatureResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API LomaDetectorSession {
public:
    LomaDetectorSession(const std::string& model_path,
                        const std::string& device = "auto",
                        int threads = 0,
                        int maximum_keypoints = 2048);
    ~LomaDetectorSession();
    FeatureResult Detect(const aicore_image_view& image);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class CLOUDVIEWER_API LomaDescriptorSession {
public:
    LomaDescriptorSession(const std::string& model_path,
                          const std::string& device = "auto",
                          int threads = 0);
    ~LomaDescriptorSession();
    FeatureResult Describe(const aicore_image_view& image,
                           const FeatureResult& features);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class CLOUDVIEWER_API LomaMatcherSession {
public:
    LomaMatcherSession(const std::string& model_path,
                       const std::string& device = "auto",
                       int threads = 0,
                       double minimum_score = 0.1);
    ~LomaMatcherSession();
    MatchResult Match(const FeatureResult& first, const FeatureResult& second);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
