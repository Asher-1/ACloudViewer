// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/querysplat/query_splat.h"

#include "cloudViewer/aicore/querysplat/QuerySplat.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_querysplat_QuerySplat(pybind11::module& ai) {
    auto querysplatsession = py::class_<aicore::QuerySplatSession>(
            ai, "QuerySplatSession",
            "Stateful multiview Gaussian reconstruction, rendering and "
            "test-time optimization. Use a context manager to release native "
            "weights after processing one or more image groups.");

    py::class_<aicore::QuerySplatTtoStep>(ai, "QuerySplatTtoStep")
            .def_readonly("l1", &aicore::QuerySplatTtoStep::l1)
            .def_readonly("ssim", &aicore::QuerySplatTtoStep::ssim)
            .def_readonly("lpips", &aicore::QuerySplatTtoStep::lpips);

    py::class_<aicore::QuerySplatTtoResult>(ai, "QuerySplatTtoResult")
            .def_readonly("losses", &aicore::QuerySplatTtoResult::losses)
            .def_readonly("gaussian_count",
                          &aicore::QuerySplatTtoResult::gaussian_count)
            .def_readonly("gaussian_stride",
                          &aicore::QuerySplatTtoResult::gaussian_stride)
            .def_property_readonly(
                    "gaussians", [](const aicore::QuerySplatTtoResult& r) {
                        return planeArray(r.gaussians,
                                          static_cast<size_t>(r.gaussian_count),
                                          r.gaussian_stride);
                    });

    querysplatsession.def(
            py::init([](const std::string& encoder_path,
                        const std::string& decoder_path,
                        const std::string& device, int threads,
                        bool f32_accuracy, const std::string& lpips_path,
                        double tto_lr, double tto_lpips_weight,
                        const std::array<int, 2>& image_size,
                        const std::array<float, 3>& background,
                        float opacity_threshold, int tto_steps,
                        py::iterable snapshot_steps,
                        const std::string& snapshot_dir) {
                std::vector<int32_t> steps;
                for (const auto& value : snapshot_steps)
                    steps.push_back(py::cast<int32_t>(value));
                py::gil_scoped_release release;
                return std::unique_ptr<aicore::QuerySplatSession>(
                        new aicore::QuerySplatSession(
                                encoder_path, decoder_path, device, threads,
                                f32_accuracy, lpips_path, tto_lr,
                                tto_lpips_weight, image_size, background,
                                opacity_threshold, tto_steps, steps,
                                snapshot_dir));
            }),
            "encoder_path"_a, "decoder_path"_a, "device"_a = "auto",
            "threads"_a = 0, "f32_accuracy"_a = true, "lpips_path"_a = "",
            py::kw_only(), "tto_lr"_a = 5e-3, "tto_lpips_weight"_a = 0.05,
            "image_size"_a = std::array<int, 2>{0, 0},
            "background"_a = std::array<float, 3>{0.5f, 0.5f, 0.5f},
            "opacity_threshold"_a = 0.05f, "tto_steps"_a = 0,
            "tto_snapshot_steps"_a = py::tuple(), "tto_snapshot_dir"_a = "",
            "Load existing local encoder/decoder GGUF files without downloads. "
            "device='auto' permits native fallback; an explicitly unavailable "
            "backend raises an error. threads=0 uses the native default. "
            "f32_accuracy enables session-local strict F32 operations, "
            "including CPU TTO reduction order and GPU attention precision. "
            "tto_lr is the positive AdamW learning rate; tto_lpips_weight is "
            "nonnegative. Provide local LPIPS weights for run_tto() with a "
            "positive LPIPS weight, or set tto_lpips_weight=0 to skip LPIPS. "
            "image_size is (height,width), with (0,0) using decoder metadata. "
            "background is RGB in [0,1] for rendering/TTO; opacity_threshold "
            "controls native PLY export filtering. tto_steps configures the "
            "default run_tto() count (0 disables configured TTO). "
            "tto_snapshot_steps optionally saves PLY checkpoints (0 is the "
            "feed-forward seed) under an existing tto_snapshot_dir.");

    bindSessionLifetime(querysplatsession);
    querysplatsession.def("export_cameras_json",
                          &aicore::QuerySplatSession::ExportCamerasJson,
                          "Return the native predicted-camera JSON, including "
                          "pose encodings.",
                          py::call_guard<py::gil_scoped_release>());
    querysplatsession.def(
            "export_cameras_npz", &aicore::QuerySplatSession::ExportCamerasNpz,
            "path"_a, "Export native c2w/w2c/intrinsics/pose_enc tensors.",
            py::call_guard<py::gil_scoped_release>());

    querysplatsession.def(
            "infer",
            [](aicore::QuerySplatSession& session,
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
            "Reconstruct an ordered, nonempty sequence of uint8 NumPy images "
            "(H,W), (H,W,1), (H,W,3) RGB or (H,W,4) RGBA. Returns an owned "
            "MultiViewResult with Gaussians, depth, confidence and cameras. "
            "A successful call replaces the session's reconstruction and "
            "seeds subsequent render(), run_tto() and export_ply() calls.");

    querysplatsession.def(
            "run_tto", &aicore::QuerySplatSession::RunTTO, "steps"_a = 0,
            "Refine the most recent reconstruction. A positive steps argument "
            "overrides the configured count; zero uses constructor tto_steps. "
            "Requires successful infer() and "
            "LPIPS weights supplied at construction when their weight is "
            "positive. Returns "
            "owned final Gaussians and pre-update per-step "
            "l1/ssim/lpips losses. Updates the session state used "
            "by render() and export_ply(); earlier results remain "
            "unchanged. Raises on cancellation or native failure.",
            py::call_guard<py::gil_scoped_release>());

    querysplatsession.def(
            "render",
            [](aicore::QuerySplatSession& session, int view) {
                std::vector<float> pixels;
                {
                    py::gil_scoped_release release;
                    pixels = session.Render(view);
                }
                py::array_t<float> result(pixels.size());
                std::memcpy(result.mutable_data(), pixels.data(),
                            pixels.size() * sizeof(float));
                return result;
            },
            "view"_a,
            "Render a zero-based input camera from the current reconstruction. "
            "Requires successful infer(); after run_tto(), uses refined "
            "Gaussians. Returns a flat owned float32 RGB plane array; reshape "
            "it to (3,result.height,result.width) to access CHW pixels.");

    querysplatsession.def("export_ply", &aicore::QuerySplatSession::ExportPly,
                          "path"_a,
                          "Export the current reconstruction as Gaussian PLY. "
                          "Requires successful infer(); after run_tto(), "
                          "exports refined Gaussians. Raises on write failure.",
                          py::call_guard<py::gil_scoped_release>());
}

}  // namespace cloudViewer
