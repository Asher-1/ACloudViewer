// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/gkd/gkd.h"

#include "cloudViewer/aicore/gkd/Gkd.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_gkd_Gkd(pybind11::module& ai) {
    py::class_<aicore::PromptKeypoint>(ai, "PromptKeypoint")
            .def_readonly("normalized", &aicore::PromptKeypoint::normalized)
            .def_readonly("pixel", &aicore::PromptKeypoint::pixel)
            .def_readonly("score", &aicore::PromptKeypoint::score)
            .def_readonly("prompt", &aicore::PromptKeypoint::prompt);

    py::class_<aicore::KeypointRegion>(ai, "KeypointRegion")
            .def_readonly("box", &aicore::KeypointRegion::box)
            .def_readonly("keypoints", &aicore::KeypointRegion::keypoints);

    py::class_<aicore::GkdResult>(ai, "GkdResult")
            .def_readonly("regions", &aicore::GkdResult::regions)
            .def_readonly("timings", &aicore::GkdResult::timings);

    auto gkdsession = py::class_<aicore::GkdSession>(
            ai, "GkdSession", "Reusable text/visual-prompt keypoint session.");

    gkdsession.def(py::init<const std::string&, const std::string&, int>(),
                   "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                   "Load a local GKD GGUF without downloading. "
                   "device='auto' permits fallback; explicit unavailable "
                   "devices raise. threads=0 uses the native default. "
                   "Supply text or visual prompts to detect().",
                   py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(gkdsession);

    gkdsession.def(
            "detect",
            [](aicore::GkdSession& session, py::array image,
               const std::vector<std::string>& prompts,
               const std::vector<std::array<float, 4>>& boxes,
               py::object support_image,
               const std::vector<std::array<float, 2>>& support_points,
               const ScalarList<uint8_t>& support_visibility) {
                BorrowedImage input(std::move(image));
                std::unique_ptr<BorrowedImage> support;
                if (!support_image.is_none())
                    support.reset(
                            new BorrowedImage(support_image.cast<py::array>()));
                py::gil_scoped_release release;
                return session.Detect(input.view(), prompts, boxes,
                                      support ? &support->view() : nullptr,
                                      support_points, support_visibility);
            },
            "image"_a, "prompts"_a = std::vector<std::string>{},
            "boxes"_a = std::vector<std::array<float, 4>>{},
            "support_image"_a = py::none(),
            "support_points"_a = std::vector<std::array<float, 2>>{},
            "support_visibility"_a = ScalarList<uint8_t>{},
            "Detect prompted keypoints in a uint8 gray/RGB/RGBA image. "
            "Optional boxes select regions; a support image and points "
            "supply visual prompts. A nonempty support_visibility sequence "
            "must match support_points. Return a GkdResult with per-region "
            "keypoints, both normalized and pixel coordinates, and scores.");
}

}  // namespace cloudViewer
