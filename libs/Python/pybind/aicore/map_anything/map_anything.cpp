// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/map_anything/map_anything.h"

#include "cloudViewer/aicore/map_anything/MapAnything.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_map_anything_MapAnything(pybind11::module& ai) {
    auto mapanythingsession = py::class_<aicore::MapAnythingSession>(
            ai, "MapAnythingSession",
            "Reusable multiview reconstruction session.");

    mapanythingsession.def(py::init<const std::string&, const std::string&, int,
                                    int, const std::string&>(),
                           "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                           "image_size"_a = 0, "resize_mode"_a = "balanced",
                           "Load a local MapAnything GGUF without downloading. "
                           "device='auto' permits fallback; explicit "
                           "unavailable devices raise. threads=0 uses the "
                           "native default. image_size=0 selects the model "
                           "default; other sizes are clamped to patch "
                           "multiples. resize_mode is 'balanced' for aspect "
                           "cropping, 'max_size' for longest-side resizing, "
                           "or 'square' for centered black padding.",
                           py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(mapanythingsession);

    mapanythingsession.def(
            "infer",
            [](aicore::MapAnythingSession& session,
               const std::vector<py::array>& images) {
                std::vector<BorrowedImage> owners;
                std::vector<aicore_image_view> views;
                for (auto image : images) {
                    owners.emplace_back(std::move(image));
                    views.push_back(owners.back().view());
                }
                py::gil_scoped_release release;
                return session.Infer(views);
            },
            "images"_a,
            "Reconstruct an ordered nonempty sequence of uint8 "
            "gray/RGB/RGBA images with native resizing. Return an owned "
            "MultiViewResult with the depth, confidence, camera geometry "
            "and other fields supported by the loaded architecture.");
}

}  // namespace cloudViewer
