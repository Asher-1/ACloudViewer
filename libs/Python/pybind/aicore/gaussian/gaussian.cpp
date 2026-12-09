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
