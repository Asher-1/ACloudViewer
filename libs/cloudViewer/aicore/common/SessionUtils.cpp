// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {
namespace detail {

void requireLocalModel(const std::string& path) {
    if (path.empty() ||
        !std::filesystem::is_regular_file(std::filesystem::u8path(path)))
        throw std::invalid_argument("local model file is unavailable: " + path);
}

void requireDevice(const std::string& device) {
    if (device.empty() || !aicore_device_available(device.c_str()))
        throw std::invalid_argument("AICore device is unavailable: " + device);
}

std::string nativeError(const char* message) {
    return message && *message ? message : "AICore operation failed";
}

std::vector<float> copyTensor(const float* data, size_t count) {
    return data && count ? std::vector<float>(data, data + count)
                         : std::vector<float>{};
}

size_t multiViewElements(int views, int height, int width) {
    if (views <= 0 || height <= 0 || width <= 0 ||
        static_cast<size_t>(height) > SIZE_MAX / static_cast<size_t>(width) /
                                              static_cast<size_t>(views) /
                                              (3 * sizeof(float)))
        throw std::runtime_error("invalid multi-view geometry");
    return static_cast<size_t>(views) * height * width;
}

std::vector<int32_t> copyIndices(const int32_t* data, int count) {
    if (count < 0 ||
        static_cast<size_t>(count) > SIZE_MAX / 3 / sizeof(int32_t))
        throw std::runtime_error("invalid index count");
    return data && count ? std::vector<int32_t>(
                                   data, data + static_cast<size_t>(count) * 3)
                         : std::vector<int32_t>{};
}

void requireRgb(const aicore_image_view& image) {
    if (image.format != AICORE_IMAGE_RGB8 || !image.data || image.width <= 0 ||
        image.height <= 0 ||
        image.row_stride_bytes < static_cast<size_t>(image.width) * 3)
        throw std::invalid_argument(
                "this task requires a valid RGB image view");
}

const char* modelPath(const std::map<std::string, std::string>& paths,
                      const char* role,
                      bool required) {
    auto it = paths.find(role);
    if (it == paths.end() || it->second.empty()) {
        if (required)
            throw std::invalid_argument(std::string("missing model role: ") +
                                        role);
        return nullptr;
    }
    requireLocalModel(it->second);
    return it->second.c_str();
}

}  // namespace detail

}  // namespace aicore
}  // namespace cloudViewer
