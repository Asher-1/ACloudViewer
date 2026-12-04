// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/data/AICoreAssetData.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>

#include "FileSystem.h"
#include "aicore/assets_capi.h"

namespace cloudViewer {
namespace data {

std::vector<aicore::Asset> GetAICoreModels(const std::string& task) {
    return aicore::GetModelCatalog(task);
}

std::vector<std::string> PrepareAICoreModels(const std::string& task,
                                             const std::string& data_root) {
    return aicore::PrepareTaskModels(task, data_root);
}

std::vector<AICoreSample> GetAICoreSamples(const std::string& task) {
    std::vector<AICoreSample> result;
    const int count = aicore_sample_catalog_count();
    if (count < 0)
        throw std::runtime_error("AICore sample catalog is unavailable");
    for (int i = 0; i < count; ++i) {
        const auto* entry = aicore_sample_catalog_at(i);
        if (!entry)
            throw std::runtime_error("invalid native sample catalog entry");
        AICoreSample sample;
        sample.id = entry->asset_id;
        for (size_t j = 0; j < entry->task_count; ++j)
            sample.tasks.emplace_back(entry->tasks[j]);
        if (!task.empty() && std::find(sample.tasks.begin(), sample.tasks.end(),
                                       task) == sample.tasks.end())
            continue;
        if (entry->member_count) {
            for (size_t j = 0; j < entry->member_count; ++j)
                sample.relative_paths.emplace_back(
                        entry->members[j].relative_path);
        } else {
            sample.relative_paths.emplace_back(entry->relative_path);
        }
        result.push_back(std::move(sample));
    }
    return result;
}

std::vector<std::string> PrepareAICoreSample(const std::string& asset_id,
                                             const std::string& data_root) {
    const auto samples = GetAICoreSamples();
    const auto sample =
            std::find_if(samples.begin(), samples.end(),
                         [&](const auto& item) { return item.id == asset_id; });
    if (sample == samples.end())
        throw std::invalid_argument("unknown AICore sample: " + asset_id);
    const auto root = std::filesystem::u8path(
            data_root.empty() ? utility::filesystem::LocateDataRoot()
                              : data_root);
    const std::string root_utf8 = root.generic_u8string();
    char error[512] = {};
    const auto status =
            aicore_sample_prepare(asset_id.c_str(), root_utf8.c_str(), nullptr,
                                  nullptr, nullptr, error, sizeof(error));
    if (status != AICORE_ASSET_OK) throw std::runtime_error(error);
    std::vector<std::string> paths;
    for (const auto& path : sample->relative_paths)
        paths.push_back((root / "extract" / std::filesystem::u8path(path))
                                .generic_u8string());
    return paths;
}

}  // namespace data
}  // namespace cloudViewer
