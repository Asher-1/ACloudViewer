// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/depth/depth.h"

#include "cloudViewer/aicore/depth/Depth.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_depth_Depth(pybind11::module& ai) {
    py::class_<aicore::DepthGaussianResult> gaussian(ai, "DepthGaussianResult");
    gaussian.def_readonly("height", &aicore::DepthGaussianResult::height)
            .def_readonly("width", &aicore::DepthGaussianResult::width)
            .def_readonly("count", &aicore::DepthGaussianResult::count)
            .def_readonly("timings", &aicore::DepthGaussianResult::timings);
    gaussian.def_property_readonly("means",
                                   [](const aicore::DepthGaussianResult& r) {
                                       auto a = planeArray(r.means, r.count, 3);
                                       a.resize({r.count, 3});
                                       return a;
                                   });
    gaussian.def_property_readonly(
            "scales", [](const aicore::DepthGaussianResult& r) {
                auto a = planeArray(r.scales, r.count, 3);
                a.resize({r.count, 3});
                return a;
            });
    gaussian.def_property_readonly(
            "harmonics", [](const aicore::DepthGaussianResult& r) {
                auto a = planeArray(r.harmonics, r.count, 27);
                a.resize({r.count, 3, 9});
                return a;
            });
    gaussian.def_property_readonly(
            "opacities", [](const aicore::DepthGaussianResult& r) {
                auto a = planeArray(r.opacities, r.count, 1);
                a.resize({r.count});
                return a;
            });
    auto depth = py::class_<aicore::DepthSession>(
            ai, "DepthSession",
            "Reusable depth estimation session. Load local GGUF weights once "
            "and call infer() for each image; no constructor downloads.");

    depth.def(py::init<const std::string&, const std::string&, int,
                       const std::string&, bool, bool, bool>(),
              "model_path"_a, "device"_a = "auto", "threads"_a = 0,
              "metric_model_path"_a = "", py::kw_only(),
              "force_joint_multiview"_a = false, "fused_graph"_a = true,
              "keep_graph_buffers"_a = false,
              "Load the local depth model. An optional metric_model_path "
              "selects the native nested metric-depth composition. "
              "device='auto' permits native fallback; explicit unavailable "
              "devices raise. threads=0 uses the native default. "
              "force_joint_multiview enables native cross-view attention; "
              "fused_graph and keep_graph_buffers select native graph "
              "policies.",
              py::call_guard<py::gil_scoped_release>())
            .def(
                    "infer",
                    [](aicore::DepthSession& session, py::array image) {
                        BorrowedImage input(std::move(image));
                        py::gil_scoped_release release;
                        return session.Infer(input.view());
                    },
                    "image"_a,
                    "Estimate one uint8 image: (H,W) or (H,W,1) grayscale, "
                    "(H,W,3) RGB or (H,W,4) RGBA. Returns an owned DepthResult "
                    "with (height,width) depth and available confidence/sky "
                    "planes, camera parameters and native stage timings. "
                    "Check result.metric before interpreting depth in metric "
                    "units. Optional absent planes are empty arrays.");

    depth.def(
            "infer_multi",
            [](aicore::DepthSession& session,
               const std::vector<py::array>& images) {
                std::vector<BorrowedImage> owners;
                std::vector<aicore_image_view> views;
                for (auto image : images) {
                    owners.emplace_back(std::move(image));
                    views.push_back(owners.back().view());
                }
                py::gil_scoped_release release;
                return session.InferMulti(views);
            },
            "images"_a,
            "Estimate a nonempty ordered image sequence using the native "
            "multi-view "
            "depth/pose pipeline. Requires a pose-capable model and equal "
            "processed "
            "view sizes. Returns owned MultiViewResult depth (N,H,W), original "
            "row-major world-to-camera pose (N,12), w2c/cam2world (N,4,4) and "
            "intrinsics (N,4) in fx,fy,cx,cy order. No temporary image files.");

    depth.def(
            "reconstruct",
            [](aicore::DepthSession& s, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return s.Reconstruct(input.view());
            },
            "image"_a, "Reconstruct an owned Gaussian scene from one image.");
    depth.def(
            "export_glb",
            [](aicore::DepthSession& s, py::array image,
               const std::string& path) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                s.ExportGlb(input.view(), path);
            },
            "image"_a, "output_path"_a,
            "Export the reconstructed image as GLB.");
    depth.def(
            "export_colmap",
            [](aicore::DepthSession& s, py::array image,
               const std::string& directory, const std::string& name,
               bool binary) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                s.ExportColmap(input.view(), directory, name, binary);
            },
            "image"_a, "output_dir"_a, "image_name"_a = "image.png",
            "binary"_a = true,
            "Export the image reconstruction in COLMAP format.");
    depth.def("export_colmap_multi", &aicore::DepthSession::ExportColmapMulti,
              "result"_a, "image_paths"_a, "output_dir"_a, "binary"_a = true,
              "Write a DepthSession.infer_multi result as a COLMAP sparse "
              "model without repeating inference. Ordered original image "
              "paths provide colors and image names; preserve the session's "
              "resize target until export completes.",
              py::call_guard<py::gil_scoped_release>());
    depth.def("set_img_resize_target",
              &aicore::DepthSession::SetImgResizeTarget, "target"_a,
              "Set the target image resize dimension.",
              py::call_guard<py::gil_scoped_release>());
    depth.def("cap_img_resize_target",
              &aicore::DepthSession::CapImgResizeTarget, "requested"_a,
              "Cap the image resize dimension at the requested value.",
              py::call_guard<py::gil_scoped_release>());
    depth.def("release_gpu_working_memory",
              &aicore::DepthSession::ReleaseGpuWorkingMemory,
              "Release reusable GPU working memory.",
              py::call_guard<py::gil_scoped_release>());
    bindSessionLifetime(depth);
}

}  // namespace cloudViewer
