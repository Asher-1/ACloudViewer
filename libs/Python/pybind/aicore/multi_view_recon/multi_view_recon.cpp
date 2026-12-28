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

    mvrsession.def(
            py::init(
                    [](const std::string& model_path, const std::string& device,
                       int threads, int image_size,
                       const std::string& resize_mode, bool tracking,
                       int query_frame, int out_height, int out_width,
                       int loop_max_steps, double loop_cutoff,
                       int loop_patience, bool loop_f32_accuracy,
                       const ScalarList<int>& loop_decode_steps,
                       std::optional<bool> loop_memory_efficient,
                       int loop_chunk_tokens,
                       int loop_host_offload_above_patches,
                       int loop_retained_outputs,
                       const std::string& loop_accelerate,
                       const std::string& loop_memory_preset,
                       int loop_quantize_weights, double loop_accelerate_budget,
                       std::optional<int> loop_accelerate_dense_token_threshold,
                       std::optional<int> loop_accelerate_min_sampled_keys,
                       std::optional<bool> loop_accelerate_warm_start_kmeans,
                       std::optional<int> loop_accelerate_seed,
                       const std::string& loop_accelerate_backend,
                       int loop_num_gpus, bool loop_decode_all) {
                        std::vector<int> decode_steps(loop_decode_steps.begin(),
                                                      loop_decode_steps.end());
                        return std::make_unique<aicore::MultiViewReconSession>(
                                model_path, device, threads, image_size,
                                resize_mode, tracking, query_frame, out_height,
                                out_width, loop_max_steps, loop_cutoff,
                                loop_patience, loop_f32_accuracy, decode_steps,
                                loop_memory_efficient, loop_chunk_tokens,
                                loop_host_offload_above_patches,
                                loop_retained_outputs, loop_accelerate,
                                loop_memory_preset, loop_quantize_weights,
                                loop_accelerate_budget,
                                loop_accelerate_dense_token_threshold,
                                loop_accelerate_min_sampled_keys,
                                loop_accelerate_warm_start_kmeans,
                                loop_accelerate_seed, loop_accelerate_backend,
                                loop_num_gpus, loop_decode_all);
                    }),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "image_size"_a = 0, "resize_mode"_a = "balanced",
            "tracking"_a = false, "query_frame"_a = 0, "out_height"_a = 0,
            "out_width"_a = 0, "loop_max_steps"_a = 32, "loop_cutoff"_a = 0.2,
            "loop_patience"_a = 1, "loop_f32_accuracy"_a = true,
            "loop_decode_steps"_a = ScalarList<int>{},
            "loop_memory_efficient"_a = py::none(), "loop_chunk_tokens"_a = 0,
            "loop_host_offload_above_patches"_a = -2,
            "loop_retained_outputs"_a = -1, "loop_accelerate"_a = "auto",
            "loop_memory_preset"_a = "auto", "loop_quantize_weights"_a = -1,
            "loop_accelerate_budget"_a = -1.0,
            "loop_accelerate_dense_token_threshold"_a = py::none(),
            "loop_accelerate_min_sampled_keys"_a = py::none(),
            "loop_accelerate_warm_start_kmeans"_a = py::none(),
            "loop_accelerate_seed"_a = py::none(),
            "loop_accelerate_backend"_a = "auto", "loop_num_gpus"_a = 1,
            "loop_decode_all"_a = false,
            "Load a local multi-view-reconstruction GGUF without "
            "downloading. device='auto' permits fallback; explicit "
            "unavailable devices raise. threads=0 uses the "
            "native default. image_size=0 selects the model "
            "default; other sizes are clamped to patch "
            "multiples. resize_mode is 'balanced' for aspect "
            "cropping, 'max_size' for longest-side resizing, "
            "'square' for centered black padding, 'strict' / "
            "'stretch' for LoopMap's upstream load_images grid "
            "(strict rejects >1% aspect mismatches), and "
            "'crop_resize' for the official MapAnything ETH3D "
            "benchmark preprocessing (Lanczos cover-resize + crop). "
            "tracking=True "
            "enables Pi4 motion heads; query_frame is the sampled "
            "frame whose dense pixels are tracked across all views. "
            "out_height/out_width resample MoGe-2/MoGe-3 heads to "
            "that grid (0 keeps the patch-aligned input grid; the "
            "official model uses the original image size). "
            "loop_max_steps/loop_cutoff/loop_patience configure "
            "LoopMap's adaptive refinement loop (K_stop, latent-token "
            "RMSE cutoff, consecutive hits), loop_decode_steps lists "
            "extra decoded passes besides K_stop, loop_decode_all=true "
            "decodes and retains every executed pass (takes precedence over "
            "loop_decode_steps; the adaptive rule still ends the loop at "
            "K_stop), and loop_f32_accuracy "
            "selects the upstream F32-accuracy profile. "
            "loop_memory_efficient/loop_chunk_tokens/"
            "loop_host_offload_above_patches/loop_retained_outputs are legacy "
            "overrides (None/0/-2/-1 leave the unified presets in charge). "
            "loop_accelerate (auto|balanced|sparse|low_vram|off), "
            "loop_accelerate_backend (auto|triton|pytorch), "
            "loop_memory_preset (auto|on|offload|low_vram|off), "
            "loop_quantize_weights (-1 auto, 0 off, 1 on), "
            "loop_accelerate_budget and the accelerate_dense_token_threshold/"
            "min_sampled_keys/warm_start_kmeans/seed overrides select the "
            "upstream unified schedule; loop_retained_outputs -1 auto or "
            "0=dense, 1=camera, 2=none. loop_num_gpus selects LoopMap "
            "sequence-parallel execution (> 1 splits views across that many "
            "visible GPUs of the selected family, or reuses an explicit "
            "indexed device/cpu for protocol validation; requires a "
            "memory-efficient schedule). Other architectures ignore them.",
            py::call_guard<py::gil_scoped_release>());

    mvrsession.def_property_readonly(
            "device", [](const aicore::MultiViewReconSession& s) {
                py::gil_scoped_release release;
                return s.GetDevice();
            });
    bindSessionLifetime(mvrsession);

    mvrsession.def(
            "select_loop_pass",
            [](aicore::MultiViewReconSession& session, int index) {
                py::gil_scoped_release release;
                return session.SelectLoopPass(index);
            },
            "index"_a,
            "LoopMap only: re-read the stored result for decoded pass "
            "index (0-based, ascending step; see loop_pass_steps).");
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
