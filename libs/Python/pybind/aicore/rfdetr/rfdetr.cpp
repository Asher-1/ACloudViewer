// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/rfdetr/rfdetr.h"

#include "cloudViewer/aicore/rfdetr/Rfdetr.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_rfdetr_Rfdetr(pybind11::module& ai) {
    auto rfdetr = py::class_<aicore::RfdetrSession>(
            ai, "RfdetrSession",
            "Reusable RF-DETR detection/segmentation session.");

    rfdetr.def(py::init<const std::string&, const std::string&, int,
                        const std::vector<uint32_t>&>(),
               "model_path"_a, "device"_a = "auto", "threads"_a = 0,
               "class_ids"_a = std::vector<uint32_t>{},
               "Load a local RF-DETR GGUF without downloading. "
               "device='auto' permits fallback; explicit unavailable devices "
               "raise. threads=0 uses the native default. class_ids is an "
               "optional class-ID whitelist; empty keeps all classes. Mask "
               "output is "
               "available only for segmentation models.",
               py::call_guard<py::gil_scoped_release>());

    rfdetr.def(
            "detect",
            [](aicore::RfdetrSession& session, py::array image, float threshold,
               uint32_t top_k) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Detect(input.view(), threshold, top_k);
            },
            "image"_a, "threshold"_a = 0.5f, "top_k"_a = 300,
            "Infer from a uint8 gray/RGB/RGBA image. Return an owned "
            "SegmentationResult with original-image pixel boxes and masks "
            "when the model supports them. The defaults match the native "
            "inference options: threshold=0.5 and top_k=300. Set top_k=0 "
            "explicitly to retain all accepted detections.");

    bindSessionLifetime(rfdetr);
}

}  // namespace cloudViewer
