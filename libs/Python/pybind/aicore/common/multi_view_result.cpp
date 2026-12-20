// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/common/multi_view_result.h"

#include "cloudViewer/aicore/common/MultiViewResult.h"
#include "cloudViewer/aicore/multi_view_recon/MultiViewRecon.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_common_MultiViewResult(pybind11::module& ai) {
    auto result = py::class_<aicore::MultiViewResult>(ai, "MultiViewResult");
    result.def_readonly("views", &aicore::MultiViewResult::views)
            .def_readonly("width", &aicore::MultiViewResult::width)
            .def_readonly("height", &aicore::MultiViewResult::height)
            .def_readonly("pose_stride", &aicore::MultiViewResult::pose_stride)
            .def_readonly("gaussian_stride",
                          &aicore::MultiViewResult::gaussian_stride)
            .def_readonly("sh_degree", &aicore::MultiViewResult::sh_degree)
            .def_readonly("architecture",
                          &aicore::MultiViewResult::architecture)
            .def_readonly("resize_mode", &aicore::MultiViewResult::resize_mode)
            .def_readonly("image_size", &aicore::MultiViewResult::image_size)
            .def_readonly("patch_size", &aicore::MultiViewResult::patch_size)
            .def_readonly("query_frame", &aicore::MultiViewResult::query_frame)
            .def_readonly("valid_sizes", &aicore::MultiViewResult::valid_sizes)
            .def_property_readonly("scale",
                                   [](const aicore::MultiViewResult& r) {
                                       return ScalarList<float>(r.scale);
                                   })
            .def_property_readonly("embedding",
                                   [](const aicore::MultiViewResult& r) {
                                       return ScalarList<float>(r.embedding);
                                   })
            .def_readonly("loop_stop_step",
                          &aicore::MultiViewResult::loop_stop_step)
            .def_readonly("loop_stopped",
                          &aicore::MultiViewResult::loop_stopped)
            .def_readonly("loop_executed_steps",
                          &aicore::MultiViewResult::loop_executed_steps)
            .def_property_readonly("loop_signals",
                                   [](const aicore::MultiViewResult& r) {
                                       return ScalarList<float>(r.loop_signals);
                                   })
            .def_property_readonly(
                    "loop_pass_steps",
                    [](const aicore::MultiViewResult& r) {
                        return ScalarList<int>(r.loop_pass_steps);
                    })
            .def_property_readonly(
                    "loop_timing_steps",
                    [](const aicore::MultiViewResult& r) {
                        return ScalarList<int>(r.loop_timing_steps);
                    })
            .def_property_readonly(
                    "loop_pass_ms",
                    [](const aicore::MultiViewResult& r) {
                        return ScalarList<double>(r.loop_pass_ms);
                    })
            .def_readonly("loop_build_graphs_ms",
                          &aicore::MultiViewResult::loop_build_graphs_ms)
            .def_readonly("loop_encode_ms",
                          &aicore::MultiViewResult::loop_encode_ms)
            .def_readonly("loop_refine_total_ms",
                          &aicore::MultiViewResult::loop_refine_total_ms)
            .def_readonly("loop_decode_total_ms",
                          &aicore::MultiViewResult::loop_decode_total_ms)
            .def_readonly("loop_inference_total_ms",
                          &aicore::MultiViewResult::loop_inference_total_ms)
            .def_readonly("loop_accelerate_preset",
                          &aicore::MultiViewResult::loop_accelerate_preset)
            .def_readonly("loop_accelerate_backend",
                          &aicore::MultiViewResult::loop_accelerate_backend)
            .def_readonly("loop_memory_preset",
                          &aicore::MultiViewResult::loop_memory_preset)
            .def_readonly("loop_accelerated",
                          &aicore::MultiViewResult::loop_accelerated)
            .def_readonly("loop_quantize_weights",
                          &aicore::MultiViewResult::loop_quantize_weights)
            .def_readonly("loop_retained_outputs",
                          &aicore::MultiViewResult::loop_retained_outputs)
            .def_readonly("loop_num_gpus",
                          &aicore::MultiViewResult::loop_num_gpus)
            .def_readonly("loop_weights_buffer_bytes",
                          &aicore::MultiViewResult::loop_weights_buffer_bytes)
            .def_readonly("loop_w8a16_resident_bytes",
                          &aicore::MultiViewResult::loop_w8a16_resident_bytes)
            .def_readonly("loop_w8a16_f16_bytes",
                          &aicore::MultiViewResult::loop_w8a16_f16_bytes)
            .def_readonly("loop_device_free_bytes",
                          &aicore::MultiViewResult::loop_device_free_bytes)
            .def_readonly("loop_device_total_bytes",
                          &aicore::MultiViewResult::loop_device_total_bytes)
            .def_readonly("timings", &aicore::MultiViewResult::timings)
            .def_property_readonly(
                    "depth",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.depth,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                r.width);
                        if (!r.depth.empty())
                            a.resize({r.views, r.height, r.width});
                        return a;
                    })
            .def_property_readonly(
                    "confidence",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.confidence,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                r.width);
                        if (!r.confidence.empty())
                            a.resize({r.views, r.height, r.width});
                        return a;
                    })
            .def_property_readonly(
                    "mask",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.mask,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                r.width);
                        if (!r.mask.empty())
                            a.resize({r.views, r.height, r.width});
                        return a;
                    })
            .def_property_readonly(
                    "points",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.points,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                static_cast<py::ssize_t>(r.width) * 3);
                        if (!r.points.empty())
                            a.resize({r.views, r.height, r.width, 3});
                        return a;
                    })
            .def_property_readonly(
                    "local_points",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.local_points,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                static_cast<py::ssize_t>(r.width) * 3);
                        if (!r.local_points.empty())
                            a.resize({r.views, r.height, r.width, 3});
                        return a;
                    })
            .def_property_readonly(
                    "normal",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.normal,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                static_cast<py::ssize_t>(r.width) * 3);
                        if (!r.normal.empty())
                            a.resize({r.views, r.height, r.width, 3});
                        return a;
                    })
            .def_property_readonly("pose",
                                   [](const aicore::MultiViewResult& r) {
                                       auto a = planeArray(r.pose, r.views,
                                                           r.pose_stride);
                                       return a;
                                   })
            .def_property_readonly("w2c",
                                   [](const aicore::MultiViewResult& r) {
                                       auto a = planeArray(r.w2c, r.views, 16);
                                       if (!r.w2c.empty())
                                           a.resize({r.views, 4, 4});
                                       return a;
                                   })
            .def_property_readonly("cam2world",
                                   [](const aicore::MultiViewResult& r) {
                                       auto a = planeArray(r.cam2world, r.views,
                                                           16);
                                       if (!r.cam2world.empty())
                                           a.resize({r.views, 4, 4});
                                       return a;
                                   })
            .def_property_readonly("intrinsics",
                                   [](const aicore::MultiViewResult& r) {
                                       auto a = planeArray(r.intrinsics,
                                                           r.views, 4);
                                       return a;
                                   })
            .def_property_readonly(
                    "gaussians", [](const aicore::MultiViewResult& r) {
                        return planeArray(
                                r.gaussians,
                                r.gaussian_stride
                                        ? r.gaussians.size() / r.gaussian_stride
                                        : 0,
                                r.gaussian_stride);
                    });
    result.def(
            "evaluate",
            [](const aicore::MultiViewResult& r,
               const std::string& gt_scene_dir,
               const std::vector<std::string>& view_paths) {
                aicore::MultiViewEvaluation report;
                {
                    py::gil_scoped_release release;
                    report = aicore::EvaluateMultiViewResultAgainstGt(
                            r, gt_scene_dir, view_paths);
                }
                const char* groups[] = {"depth",  "pose",    "intrinsics",
                                        "cloud",  "ray",     "mask",
                                        "normal", "tracking"};
                py::dict root;
                root["architecture"] = report.architecture;
                root["protocol"] = report.protocol;
                root["matched_views"] = report.matched_views;
                root["gt_frames"] = report.gt_frames;
                root["gt_scale_factor"] = report.gt_scale_factor;
                root["pred_scale_factor"] = report.pred_scale_factor;
                for (const char* group : groups) {
                    root[group] = py::dict();
                }
                for (const auto& metric : report.metrics) {
                    for (const char* group : groups) {
                        if (metric.group != group) continue;
                        py::dict bucket = root[group];
                        if (metric.valid && std::isfinite(metric.value)) {
                            bucket[metric.name.c_str()] = metric.value;
                        } else {
                            bucket[metric.name.c_str()] = py::none();
                        }
                        break;
                    }
                }
                return root;
            },
            "gt_scene_dir"_a, "view_paths"_a = std::vector<std::string>{},
            "Evaluate the reconstruction against a WAI ground-truth scene "
            "(scene_meta.json + depth/*.exr). Returns a dict with protocol "
            "metadata and depth/pose/intrinsics/cloud/ray/mask/normal/"
            "tracking metric groups; unavailable metrics are None. view_paths "
            "optionally maps each result view to its GT frame by file stem "
            "(empty uses scene_meta frame order).");
    using Result = aicore::MultiViewResult;
    struct MotionField {
        const char* name;
        std::vector<float> Result::*member;
        int components;
    };
    for (const auto& field :
         {MotionField{"tracks", &Result::tracks, 2},
          MotionField{"visibility", &Result::visibility, 1},
          MotionField{"track_confidence", &Result::track_confidence, 1},
          MotionField{"dynamic_mask", &Result::dynamic_mask, 1},
          MotionField{"display_confidence", &Result::display_confidence, 1},
          MotionField{"tracks_3d", &Result::tracks_3d, 3}}) {
        result.def_property_readonly(field.name, [field](const Result& r) {
            const auto& values = r.*(field.member);
            auto a = planeArray(
                    values, static_cast<py::ssize_t>(r.views) * r.height,
                    static_cast<py::ssize_t>(r.width) * field.components);
            if (!values.empty()) {
                if (field.components == 1)
                    a.resize({r.views, r.height, r.width});
                else
                    a.resize({r.views, r.height, r.width, field.components});
            }
            return a;
        });
    }
}

}  // namespace cloudViewer
