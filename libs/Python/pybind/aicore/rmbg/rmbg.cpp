// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/rmbg/rmbg.h"

#include "cloudViewer/aicore/rmbg/Rmbg.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_rmbg_Rmbg(pybind11::module& ai) {
    auto rmbg = py::class_<aicore::RmbgSession>(
            ai, "RmbgSession",
            "Reusable foreground matting session. Infer many images with one "
            "loaded model; use a context manager or close() for cleanup.");

    rmbg.def(py::init<const std::string&, const std::string&, int,
                      const std::string&, bool, bool, int, bool, bool,
                      const std::string&, const std::string&>(),
             "model_path"_a, "device"_a = "auto", "threads"_a = 0,
             "math_profile"_a = "optimized",
             "normalized_linear_matting"_a = false, "cuda_f16_gemm"_a = false,
             "cuda_f16_min_stage"_a = 2, "cuda_nn_gemm"_a = false,
             "vulkan_qkv_layout"_a = true, "vulkan_deform_project"_a = "off",
             "vulkan_flash_attn"_a = "scalar",
             "Load an existing local GGUF without downloading. "
             "device='auto' permits native fallback; an explicitly unavailable "
             "backend raises. threads=0 selects the native default. "
             "math_profile selects default/optimized/strict/fast/unsafe-fast. "
             "The CUDA and Vulkan switches tune only their matching backend; "
             "normalized_linear_matting selects normalized linear alpha "
             "resize.",
             py::call_guard<py::gil_scoped_release>())
            .def(
                    "infer",
                    [](aicore::RmbgSession& session, py::array image) {
                        BorrowedImage input(std::move(image));
                        py::gil_scoped_release release;
                        return session.Infer(input.view());
                    },
                    "image"_a,
                    "Predict foreground alpha for a uint8 grayscale, RGB or "
                    "RGBA NumPy image. Returns an owned MatteResult whose "
                    "alpha is a uint8 (H,W) array in [0,255] at the original "
                    "image size. Combine with the original RGB to export "
                    "RGBA; this method does not write files.");

    bindSessionLifetime(rmbg);
}

}  // namespace cloudViewer
