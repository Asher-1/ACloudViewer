// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/multi_view_recon/multi_view_recon.h"

#include "cloudViewer/aicore/multi_view_recon/MultiViewRecon.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_multi_view_recon_MultiViewRecon(pybind11::module& ai) {
    auto mvrsession = py::class_<aicore::MultiViewReconSession>(
            ai, "MultiViewReconSession",
            "Reusable multiview reconstruction session.");

    mvrsession.def(py::init<const std::string&, const std::string&, int, int,
                            const std::string&, bool, int, int, int>(),
                   "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                   "image_size"_a = 0, "resize_mode"_a = "balanced",
                   "tracking"_a = false, "query_frame"_a = 0,
                   "out_height"_a = 0, "out_width"_a = 0,
                   "Load a local multi-view-reconstruction GGUF without "
                   "downloading. device='auto' permits fallback; explicit "
                   "unavailable devices raise. threads=0 uses the "
                   "native default. image_size=0 selects the model "
                   "default; other sizes are clamped to patch "
                   "multiples. resize_mode is 'balanced' for aspect "
                   "cropping, 'max_size' for longest-side resizing, "
                   "or 'square' for centered black padding. tracking=True "
                   "enables Pi4 motion heads; query_frame is the sampled "
                   "frame whose dense pixels are tracked across all views. "
                   "out_height/out_width resample MoGe-2/MoGe-3 heads to "
                   "that grid (0 keeps the patch-aligned input grid; the "
                   "official model uses the original image size).",
                   py::call_guard<py::gil_scoped_release>());

    mvrsession.def_property_readonly(
            "device", [](const aicore::MultiViewReconSession& s) {
                py::gil_scoped_release release;
                return s.GetDevice();
            });
    bindSessionLifetime(mvrsession);

    mvrsession.def(
            "infer",
            [](aicore::MultiViewReconSession& session,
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
