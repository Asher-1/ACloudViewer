// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct Asset {
    std::string task;
    std::string id;
    std::string relative_path;
    std::string download_url;
    std::string sha256;
    uint64_t size_bytes = 0;
};

/// Copy the process-stable model catalog owned by libAICore.
CLOUDVIEWER_API std::vector<Asset> GetModelCatalog(
        const std::string& task = "");

/// Prepare one pinned model in the existing CloudViewer data cache.
/// This function performs I/O only when explicitly called.
CLOUDVIEWER_API std::string PrepareModel(const std::string& asset_id,
                                         const std::string& data_root = "");

/// Prepare every registered model owned by one task.
CLOUDVIEWER_API std::vector<std::string> PrepareTaskModels(
        const std::string& task, const std::string& data_root = "");

/// Expanded recipes from the native task/asset owner; performs no I/O.
CLOUDVIEWER_API std::string GetExampleCatalogJson();

}  // namespace aicore
}  // namespace cloudViewer
