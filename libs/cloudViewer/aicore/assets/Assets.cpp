// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/assets/Assets.h"

#include <filesystem>
#include <stdexcept>

#include "FileSystem.h"
#include "aicore/assets_capi.h"

namespace cloudViewer {
namespace aicore {

std::string normalizedDataRoot(const std::string& data_root) {
    return data_root.empty() ? utility::filesystem::LocateDataRoot()
                             : data_root;
}

std::string cachePath(const Asset& asset, const std::string& data_root) {
    const std::filesystem::path relative =
            std::filesystem::u8path(asset.relative_path);
    if (relative.is_absolute()) {
        throw std::invalid_argument("AICore asset path must be relative");
    }
    for (const auto& component : relative) {
        if (component == ".." || component == ".") {
            throw std::invalid_argument("AICore asset path is not normalized");
        }
    }
    return (std::filesystem::u8path(normalizedDataRoot(data_root)) / "extract" /
            relative)
            .lexically_normal()
            .generic_u8string();
}

std::vector<Asset> GetModelCatalog(const std::string& task) {
    std::vector<Asset> result;
    const int count = aicore_asset_catalog_count();
    if (count < 0)
        throw std::runtime_error("AICore model catalog is unavailable");
    result.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        const aicore_asset_catalog_entry* entry = aicore_asset_catalog_at(i);
        if (!entry ||
            entry->abi_version != AICORE_ASSET_CATALOG_ENTRY_ABI_VERSION) {
            throw std::runtime_error(
                    "AICore returned an invalid model catalog entry");
        }
        if (!task.empty() && task != entry->task) continue;
        result.push_back({entry->task ? entry->task : "",
                          entry->asset_id ? entry->asset_id : "",
                          entry->relative_path ? entry->relative_path : "",
                          entry->download_url ? entry->download_url : "",
                          entry->sha256 ? entry->sha256 : "",
                          entry->size_bytes});
    }
    return result;
}

std::string PrepareModel(const std::string& asset_id,
                         const std::string& data_root) {
    if (asset_id.empty())
        throw std::invalid_argument("asset_id cannot be empty");
    const std::vector<Asset> catalog = GetModelCatalog();
    for (const Asset& asset : catalog) {
        if (asset.id != asset_id) continue;
        if (asset.sha256.size() != 64) {
            throw std::runtime_error(
                    "AICore model has no qualified download identity: " +
                    asset.id);
        }
        const std::string path = cachePath(asset, data_root);
        if (aicore_asset_is_verified(path.c_str(), asset.sha256.c_str(),
                                     asset.size_bytes, 1, 0)) {
            return path;
        }
        if (asset.download_url.empty()) {
            throw std::runtime_error(
                    "AICore model has no published download: " + asset.id);
        }
        const char* urls[] = {asset.download_url.c_str()};
        aicore_asset_request request = AICORE_ASSET_REQUEST_INIT;
        request.urls = urls;
        request.url_count = 1;
        request.destination_path = path.c_str();
        request.sha256 = asset.sha256.c_str();
        request.expected_size_bytes = asset.size_bytes;
        char error[512] = {};
        const aicore_asset_status status = aicore_asset_prepare_file(
                &request, nullptr, nullptr, nullptr, error, sizeof(error));
        if (status != AICORE_ASSET_OK) {
            throw std::runtime_error(
                    error[0] ? error : "AICore model preparation failed");
        }
        return path;
    }
    throw std::invalid_argument("unknown AICore model asset_id: " + asset_id);
}

std::vector<std::string> PrepareTaskModels(const std::string& task,
                                           const std::string& data_root) {
    if (task.empty()) throw std::invalid_argument("task cannot be empty");
    const std::vector<Asset> assets = GetModelCatalog(task);
    if (assets.empty())
        throw std::invalid_argument("unknown AICore task: " + task);
    std::vector<std::string> result;
    result.reserve(assets.size());
    for (const Asset& asset : assets) {
        result.push_back(PrepareModel(asset.id, data_root));
    }
    return result;
}

// namespace

std::string GetExampleCatalogJson() {
    const char* json = aicore_example_catalog_json();
    if (!json)
        throw std::runtime_error("invalid native AICore example catalog");
    return json;
}

}  // namespace aicore
}  // namespace cloudViewer
