// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/lingbot/lingbot.h"

#include "cloudViewer/aicore/lingbot/Lingbot.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_lingbot_Lingbot(pybind11::module& ai) {
    auto lingbot = py::class_<aicore::LingbotSession>(ai, "LingbotSession");

    lingbot.def(py::init<const std::string&, const std::string&, int, int, int,
                         int, int, const std::string&>(),
                "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                "image_size"_a = 518, "scale_frames"_a = 8,
                "window_frames"_a = 64, "keyframe_interval"_a = 1,
                "skyseg_path"_a = "", py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(lingbot);

    lingbot.def("reset", &aicore::LingbotSession::Reset,
                py::call_guard<py::gil_scoped_release>());

    lingbot.def(
            "infer",
            [](aicore::LingbotSession& session,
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
            "images"_a);
}

}  // namespace cloudViewer
