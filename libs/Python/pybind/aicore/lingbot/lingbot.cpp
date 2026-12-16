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
    auto lingbot = py::class_<aicore::LingbotSession>(
            ai, "LingbotSession",
            "Stateful LingBot streaming reconstruction session.");

    lingbot.def(py::init<const std::string&, const std::string&, int, int, int,
                         int, int, const std::string&, int>(),
                "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                "image_size"_a = 518, "scale_frames"_a = 8,
                "window_frames"_a = 64, "keyframe_interval"_a = 1,
                "skyseg_path"_a = "", "stream_capacity"_a = 0,
                "Load local weights and optional sky segmentation weights. "
                "scale_frames/window_frames configure the persistent KV "
                "cache; stream_capacity is the total-frame cache hint (0 "
                "lets the engine infer it on the first stream call); reset() "
                "starts an independent sequence.",
                py::call_guard<py::gil_scoped_release>());

    lingbot.def_property_readonly("device",
                                  [](const aicore::LingbotSession& s) {
                                      py::gil_scoped_release release;
                                      return s.GetDevice();
                                  });
    lingbot.def_static(
            "device_total_memory", &aicore::LingbotSession::DeviceTotalMemory,
            "device"_a,
            "Return total device memory in bytes, or zero if unknown.",
            py::call_guard<py::gil_scoped_release>());
    bindSessionLifetime(lingbot);

    lingbot.def("reset", &aicore::LingbotSession::Reset,
                "Clear the persistent stream cache while retaining weights. "
                "The next infer call starts a new sequence and scale pass.",
                py::call_guard<py::gil_scoped_release>());

    lingbot.def(
            "processed_size",
            [](aicore::LingbotSession& session, py::array image) {
                BorrowedImage owner(std::move(image));
                auto view = owner.view();
                py::gil_scoped_release release;
                return session.ProcessedSize(view);
            },
            "image"_a, "Return the native preprocessed (width, height).");

    lingbot.def(
            "infer",
            [](aicore::LingbotSession& session,
               const std::vector<py::array>& images, py::object sky_masks,
               py::object callback) {
                std::vector<BorrowedImage> owners;
                std::vector<aicore_image_view> views;
                for (auto image : images) {
                    owners.emplace_back(std::move(image));
                    views.push_back(owners.back().view());
                }
                std::vector<uint8_t> masks;
                int width = 0, height = 0;
                if (!sky_masks.is_none()) {
                    auto array =
                            py::array::ensure(sky_masks, py::array::c_style);
                    if (!array || !array.dtype().is(py::dtype::of<uint8_t>()) ||
                        array.ndim() != 3 ||
                        static_cast<size_t>(array.shape(0)) != images.size() ||
                        array.shape(1) <= 0 || array.shape(2) <= 0 ||
                        array.shape(1) > INT32_MAX ||
                        array.shape(2) > INT32_MAX)
                        throw py::value_error(
                                "sky_masks must be uint8 "
                                "(frames,height,width) keep masks");
                    const auto* data =
                            static_cast<const uint8_t*>(array.data());
                    masks.assign(data, data + array.size());
                    height = static_cast<int>(array.shape(1));
                    width = static_cast<int>(array.shape(2));
                }
                std::function<void(const aicore::MultiViewResult&)> frame;
                if (!callback.is_none()) {
                    if (!PyCallable_Check(callback.ptr()))
                        throw py::type_error("frame_callback must be callable");
                    frame = [&callback](const aicore::MultiViewResult& value) {
                        py::gil_scoped_acquire acquire;
                        callback(
                                py::cast(value, py::return_value_policy::copy));
                    };
                }
                py::gil_scoped_release release;
                return session.Infer(views, masks, width, height, frame);
            },
            "images"_a, "sky_masks"_a = py::none(),
            "frame_callback"_a = py::none(),
            "Continue the current stream with an ordered nonempty sequence "
            "of uint8 gray/RGB/RGBA frames. Frames must share dimensions "
            "after native preprocessing. "
            "sky_masks optionally supplies uint8 keep masks of shape "
            "(N,H_mask,W_mask) at any positive resolution (nonzero=keep, "
            "0=sky). AICore resizes and normalizes them, consuming them once. "
            "Return one owned MultiViewResult per frame, with depth, "
            "confidence, intrinsics and world-to-camera "
            "matrices. frame_callback receives each owned frame result with "
            "the "
            "GIL held; exceptions stop inference and propagate to the caller. "
            "Call reset() before an unrelated sequence.");
}

}  // namespace cloudViewer
