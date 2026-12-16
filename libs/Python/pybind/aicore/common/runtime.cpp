// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/common/runtime.h"

#include "cloudViewer/aicore/common/Runtime.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_common_Runtime(pybind11::module& ai) {
    ai.def("shutdown", &aicore::Shutdown,
           "Release unused runtime resources without destroying live sessions.",
           py::call_guard<py::gil_scoped_release>());
    ai.def(
            "devices",
            [] {
                std::vector<aicore::DeviceInfo> devices;
                {
                    py::gil_scoped_release release;
                    devices = aicore::GetDevices();
                }
                py::list result;
                for (const auto& device : devices) {
                    py::dict item;
                    item["id"] = device.id;
                    item["label"] = device.label;
                    item["is_default"] = device.is_default;
                    result.append(std::move(item));
                }
                return result;
            },
            "Discover available runtime devices without loading a model.");

    ai.def("is_device_available", &aicore::IsDeviceAvailable, "device"_a,
           "Query whether a native backend/device identifier is available. "
           "This does not load weights or establish model-specific support.",
           py::call_guard<py::gil_scoped_release>());

    ai.def("auto_device_order", &aicore::GetAutoDeviceOrder,
           "Return the native automatic device preference order. Actual "
           "selection also depends on availability and task capabilities.",
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace cloudViewer
