// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "aicore/backend_capi.h"
#include "aicore/image_view.h"

namespace cloudViewer {
namespace aicore {
namespace detail {

template <typename T, void (*Release)(T*)>
using NativeOwner = std::unique_ptr<T, decltype(Release)>;

void requireLocalModel(const std::string& path);

void requireDevice(const std::string& device);

std::string nativeError(const char* message);

template <typename T>
std::vector<T> copyPlane(const T* data, int width, int height) {
    if (!data) return {};
    if (width <= 0 || height <= 0 ||
        static_cast<size_t>(width) > SIZE_MAX / static_cast<size_t>(height))
        throw std::runtime_error("invalid AICore output dimensions");
    return {data, data + static_cast<size_t>(width) * height};
}

std::vector<float> copyTensor(const float* data, size_t count);

size_t multiViewElements(int views, int height, int width);

std::vector<int32_t> copyIndices(const int32_t* data, int count);

void requireRgb(const aicore_image_view& image);

const char* modelPath(const std::map<std::string, std::string>& paths,
                      const char* role,
                      bool required);

}  // namespace detail

}  // namespace aicore
}  // namespace cloudViewer
