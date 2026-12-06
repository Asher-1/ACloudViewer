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
    auto querysplatsession =
            py::class_<aicore::QuerySplatSession>(ai, "QuerySplatSession");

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
            py::init<const std::string&, const std::string&, const std::string&,
                     int, bool, const std::string&>(),
            "encoder_path"_a, "decoder_path"_a, "device"_a = "auto",
            "threads"_a = 0, "f32_accuracy"_a = true, "lpips_path"_a = "",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(querysplatsession);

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
            "images"_a);

    querysplatsession.def("run_tto", &aicore::QuerySplatSession::RunTTO,
                          "steps"_a, py::call_guard<py::gil_scoped_release>());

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
            "Return flattened RGB planes at the last inference resolution.");

    querysplatsession.def("export_ply", &aicore::QuerySplatSession::ExportPly,
                          "path"_a, py::call_guard<py::gil_scoped_release>());
}

}  // namespace cloudViewer
