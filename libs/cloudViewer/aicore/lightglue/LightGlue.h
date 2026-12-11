// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <memory>
#include <string>

#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/FeatureResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API LightGlueSession {
public:
    LightGlueSession(const std::string& model_path,
                     const std::string& device = "auto",
                     int threads = 0,
                     double min_score = 0.5,
                     int matcher_type = 0);
    ~LightGlueSession();
    MatchResult Match(const FeatureResult& first, const FeatureResult& second);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
