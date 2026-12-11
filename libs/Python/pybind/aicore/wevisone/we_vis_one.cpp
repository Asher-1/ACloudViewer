// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/wevisone/we_vis_one.h"

#include "cloudViewer/aicore/wevisone/WeVisOne.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_wevisone_WeVisOne(pybind11::module& ai) {
    auto wevis = py::class_<aicore::WeVisOneSession>(
            ai, "WeVisOneSession",
            "Reusable WeVisOne visual perception pipeline.");

    wevis.def(
            py::init<const std::string&, const std::string&, const std::string&,
                     const std::string&, int, int, bool, const std::string&>(),
            "vlm_path"_a, "projector_path"_a, "decoder_path"_a = "",
            "device"_a = "auto", "threads"_a = 0, "maximum_tokens"_a = 4096,
            "decode_masks"_a = true, "mkl_log_lib"_a = "",
            "Load local VLM and projector GGUF files without downloading. "
            "decoder_path is required when decode_masks=True; set "
            "decode_masks=False to omit the pixel decoder. device='auto' "
            "permits fallback; explicit unavailable devices raise. threads=0 "
            "uses the native default. maximum_tokens bounds generated output. "
            "mkl_log_lib optionally selects libtorch_cpu.so for bit-exact "
            "float-log parity when automatic discovery is insufficient.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(wevis);

    wevis.def(
            "infer",
            [](aicore::WeVisOneSession& session,
               const std::vector<py::array>& images, const std::string& task,
               const std::string& query,
               const std::vector<std::array<float, 4>>& boxes) {
                std::vector<BorrowedImage> owners;
                std::vector<aicore_image_view> views;
                for (auto image : images) {
                    owners.emplace_back(std::move(image));
                    views.push_back(owners.back().view());
                }
                py::gil_scoped_release release;
                return session.Infer(views, task, query, boxes);
            },
            "images"_a, "task"_a, "query"_a = "",
            "boxes"_a = std::vector<std::array<float, 4>>{},
            "Run a supported task on an ordered sequence of uint8 images "
            "and an optional query/visual-prompt boxes. Return an owned "
            "ReferringResult with task-specific text, boxes, points, counts "
            "and masks or alpha when decoder weights and decode_masks allow.");
}

}  // namespace cloudViewer
