// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <string>
#include <vector>

#include "cloudViewer/aicore/assets/Assets.h"

namespace cloudViewer {
namespace data {

struct AICoreSample {
    std::string id;
    std::vector<std::string> tasks;
    std::vector<std::string> relative_paths;
};

/// Thin dataset-facing access to the AICore-owned model catalog and cache.
CLOUDVIEWER_API std::vector<aicore::Asset> GetAICoreModels(
        const std::string& task = "");
CLOUDVIEWER_API std::vector<std::string> PrepareAICoreModels(
        const std::string& task, const std::string& data_root = "");
CLOUDVIEWER_API std::vector<AICoreSample> GetAICoreSamples(
        const std::string& task = "");
CLOUDVIEWER_API std::vector<std::string> PrepareAICoreSample(
        const std::string& asset_id, const std::string& data_root = "");

}  // namespace data
}  // namespace cloudViewer
