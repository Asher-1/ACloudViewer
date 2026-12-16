// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/gaussian/gaussian.h"

#include "cloudViewer/aicore/gaussian/Gaussian.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_gaussian_Gaussian(pybind11::module& ai) {
    py::class_<aicore::GaussianResult>(ai, "GaussianResult")
            .def("export_splat", &aicore::GaussianResult::ExportSplat, "path"_a,
                 "opacity_threshold"_a = 0.01f, "max_splats"_a = 0,
                 "Export the result as a filtered Gaussian splat file.",
                 py::call_guard<py::gil_scoped_release>())
            .def("pair_parallax", &aicore::GaussianResult::PairParallax,
                 "opacity_threshold"_a = 0.01f,
                 "Estimate camera-pair parallax from this result.",
                 py::call_guard<py::gil_scoped_release>())
            .def_readonly("views", &aicore::GaussianResult::views)
            .def_readonly("width", &aicore::GaussianResult::width)
            .def_readonly("height", &aicore::GaussianResult::height)
            .def_readonly("channels", &aicore::GaussianResult::channels)
            .def_property_readonly(
                    "values",
                    [](const aicore::GaussianResult& r) {
                        auto flat =
                                planeArray(r.values,
                                           static_cast<py::ssize_t>(r.views) *
                                                   r.height * r.width,
                                           r.channels);
                        flat.resize({r.views, r.height, r.width, r.channels});
                        return flat;
                    })
            .def_readonly("timings", &aicore::GaussianResult::timings)
            .def(
                    "estimate_poses",
                    [](const aicore::GaussianResult& r, float threshold) {
                        std::pair<std::vector<float>, float> poses;
                        {
                            py::gil_scoped_release release;
                            poses = r.EstimatePoses(threshold);
                        }
                        auto cameras = planeArray(poses.first, r.views, 16);
                        cameras.resize({r.views, 4, 4});
                        return py::make_tuple(cameras, poses.second);
                    },
                    "opacity_threshold"_a = 0.01f,
                    "Recover camera-to-world matrices (views,4,4) and shared "
                    "focal length in pixels from the predicted point maps.")
            .def("export_ply", &aicore::GaussianResult::ExportPly, "path"_a,
                 "opacity_threshold"_a = 0.01f,
                 "Write Gaussian parameters to a PLY file, filtering by "
                 "opacity_threshold. Existing result arrays remain valid.",
                 py::call_guard<py::gil_scoped_release>());

    py::class_<aicore::GaussianParallax>(ai, "GaussianParallax")
            .def_readonly("tri_angle_deg",
                          &aicore::GaussianParallax::tri_angle_deg)
            .def_readonly("lateral_angle_deg",
                          &aicore::GaussianParallax::lateral_angle_deg)
            .def_readonly("baseline_over_depth",
                          &aicore::GaussianParallax::baseline_over_depth)
            .def_readonly("baseline", &aicore::GaussianParallax::baseline)
            .def_readonly("median_depth",
                          &aicore::GaussianParallax::median_depth)
            .def_readonly("focal", &aicore::GaussianParallax::focal)
            .def_readonly("n_points", &aicore::GaussianParallax::n_points);
    auto cloud = py::class_<aicore::GaussianCloud>(
            ai, "GaussianCloud",
            "Owned activated Gaussian points. Rotations are wxyz; frames are "
            "source-frame indices.");
    cloud.def_property_readonly(
            "positions", [](const aicore::GaussianCloud& cloud) {
                auto values = [&] {
                    py::gil_scoped_release release;
                    return cloud.GetPositions();
                }();
                auto result = planeArray(values, values.size() / 3, 3);
                result.resize({static_cast<py::ssize_t>(values.size() / 3),
                               py::ssize_t(3)});
                return result;
            });
    cloud.def_property_readonly(
            "colors", [](const aicore::GaussianCloud& cloud) {
                auto values = [&] {
                    py::gil_scoped_release release;
                    return cloud.GetColors();
                }();
                auto result = planeArray(values, values.size() / 3, 3);
                result.resize({static_cast<py::ssize_t>(values.size() / 3),
                               py::ssize_t(3)});
                return result;
            });
    cloud.def_property_readonly(
            "opacities", [](const aicore::GaussianCloud& cloud) {
                auto values = [&] {
                    py::gil_scoped_release release;
                    return cloud.GetOpacities();
                }();
                auto result = planeArray(values, values.size() / 1, 1);
                result.resize({static_cast<py::ssize_t>(values.size())});
                return result;
            });
    cloud.def_property_readonly(
            "scales", [](const aicore::GaussianCloud& cloud) {
                auto values = [&] {
                    py::gil_scoped_release release;
                    return cloud.GetScales();
                }();
                auto result = planeArray(values, values.size() / 3, 3);
                result.resize({static_cast<py::ssize_t>(values.size() / 3),
                               py::ssize_t(3)});
                return result;
            });
    cloud.def_property_readonly(
            "rotations", [](const aicore::GaussianCloud& cloud) {
                auto values = [&] {
                    py::gil_scoped_release release;
                    return cloud.GetRotations();
                }();
                auto result = planeArray(values, values.size() / 4, 4);
                result.resize({static_cast<py::ssize_t>(values.size() / 4),
                               py::ssize_t(4)});
                return result;
            });
    cloud.def_property_readonly(
            "frames", [](const aicore::GaussianCloud& cloud) {
                auto values = [&] {
                    py::gil_scoped_release release;
                    return cloud.GetFrames();
                }();
                auto result = planeArray(values, values.size() / 1, 1);
                result.resize({static_cast<py::ssize_t>(values.size())});
                return result;
            });
    cloud.def("export_splat", &aicore::GaussianCloud::ExportSplat, "path"_a,
              "max_splats"_a = 0, "scale_multiplier"_a = 1.0f,
              "Export this cloud as a Gaussian splat file.",
              py::call_guard<py::gil_scoped_release>())
            .def("refine", &aicore::GaussianCloud::Refine, "voxel_frac"_a,
                 "iters"_a, "alpha"_a,
                 "Refine this cloud in place and return the native quality "
                 "metric.",
                 py::call_guard<py::gil_scoped_release>())
            .def("fuse", &aicore::GaussianCloud::Fuse, "voxel_frac"_a,
                 "fuse_k"_a, "fuse_mode"_a, "Return a new fused cloud.",
                 py::call_guard<py::gil_scoped_release>());
    auto acc = py::class_<aicore::GaussianAccumulator>(
            ai, "GaussianAccumulator",
            "Accumulate exactly two-view results with matching geometry.");
    acc.def(py::init<int, int, int, int, float>(), "height"_a, "width"_a,
            "channels"_a, "sh_degree"_a, "opacity_threshold"_a = 0.01f,
            "Create an accumulator for compatible two-view Gaussian results.",
            py::call_guard<py::gil_scoped_release>())
            .def("add_pair", &aicore::GaussianAccumulator::AddPair, "result"_a,
                 "Add one two-view result to the accumulated cloud.",
                 py::call_guard<py::gil_scoped_release>())
            .def_property_readonly("frame_count",
                                   [](const aicore::GaussianAccumulator& a) {
                                       py::gil_scoped_release release;
                                       return a.GetFrameCount();
                                   })
            .def("cloud", &aicore::GaussianAccumulator::Cloud,
                 "Return an owned GaussianCloud snapshot.",
                 py::call_guard<py::gil_scoped_release>())
            .def("refine", &aicore::GaussianAccumulator::Refine, "voxel_frac"_a,
                 "iters"_a, "alpha"_a, "Refine the accumulated cloud.",
                 py::call_guard<py::gil_scoped_release>())
            .def("fuse", &aicore::GaussianAccumulator::Fuse, "voxel_frac"_a,
                 "fuse_k"_a, "fuse_mode"_a, "Fuse the accumulated cloud.",
                 py::call_guard<py::gil_scoped_release>());
    bindSessionLifetime(acc);

    auto gaussiansession = py::class_<aicore::GaussianSession>(
            ai, "GaussianSession",
            "Reusable FreeSplatter Gaussian prediction session.");

    gaussiansession.def(
            py::init<const std::string&, const std::string&, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "Load existing local GGUF weights without downloading assets.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(gaussiansession);

    gaussiansession.def(
            "infer",
            [](aicore::GaussianSession& session,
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
            "Infer from an ordered nonempty sequence of uint8 gray/RGB/RGBA "
            "images compatible with the selected model. Return an owned "
            "GaussianResult; values is a NumPy array shaped "
            "(views,height,width,channels). Use result.export_ply() to save "
            "the Gaussian parameters.");
}

}  // namespace cloudViewer
