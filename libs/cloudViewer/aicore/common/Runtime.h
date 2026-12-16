// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <string>
#include <vector>

#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct DeviceInfo {
    std::string id;
    std::string label;
    bool is_default = false;
};

/// Explicit runtime discovery; does not load models or prepare assets.
CLOUDVIEWER_API std::vector<DeviceInfo> GetDevices();

CLOUDVIEWER_API bool IsDeviceAvailable(const std::string& device);

CLOUDVIEWER_API std::string GetAutoDeviceOrder();

CLOUDVIEWER_API void Shutdown();

}  // namespace aicore
}  // namespace cloudViewer
