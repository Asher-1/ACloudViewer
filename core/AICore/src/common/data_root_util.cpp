// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "common/data_root_util.hpp"

#include <FileSystem.h>

#include <filesystem>

namespace aicore {

std::string locate_data_root() {
    return cloudViewer::utility::filesystem::LocateDataRoot();
}

std::string home_dir() {
    return cloudViewer::utility::filesystem::GetHomeDirectory();
}

std::string extract_model_dir(const char* sub_dir) {
    return (std::filesystem::u8path(locate_data_root()) / "extract" /
            std::filesystem::u8path(sub_dir))
            .lexically_normal()
            .generic_u8string();
}

std::string extract_model_dir_with_legacy(const char* sub_dir,
                                          const char* legacy_sub_dir) {
    const std::string dir = extract_model_dir(sub_dir);
    if (legacy_sub_dir == nullptr || legacy_sub_dir[0] == '\0') return dir;
    std::error_code ec;
    if (std::filesystem::exists(std::filesystem::u8path(dir), ec)) return dir;
    const std::string legacy = extract_model_dir(legacy_sub_dir);
    if (std::filesystem::exists(std::filesystem::u8path(legacy), ec)) {
        return legacy;
    }
    return dir;
}

}  // namespace aicore
