// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/common/Runtime.h"

#include <stdexcept>

#include "aicore/backend_capi.h"
#include "aicore/runtime_capi.h"

namespace cloudViewer {
namespace aicore {

void Shutdown() { aicore_runtime_shutdown(); }

std::vector<DeviceInfo> GetDevices() {
    const int count = aicore_device_count();
    if (count <= 0) throw std::runtime_error(aicore_backend_last_error());
    std::vector<DeviceInfo> result;
    result.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        const auto* entry = aicore_device_at(i);
        if (!entry) throw std::runtime_error(aicore_backend_last_error());
        result.push_back({entry->id, entry->label, entry->is_default != 0});
    }
    return result;
}

bool IsDeviceAvailable(const std::string& device) {
    const bool available = aicore_device_available(device.c_str()) != 0;
    const char* error = aicore_backend_last_error();
    if (error && *error) throw std::runtime_error(error);
    return available;
}

std::string GetAutoDeviceOrder() {
    const char* order = aicore_auto_device_order();
    const char* error = aicore_backend_last_error();
    if (error && *error) throw std::runtime_error(error);
    return order;
}

}  // namespace aicore
}  // namespace cloudViewer
