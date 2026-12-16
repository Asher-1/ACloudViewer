// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/common/mesh_result.h"

#include "cloudViewer/aicore/common/MeshResult.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_common_MeshResult(pybind11::module& ai) {
    py::class_<aicore::MeshResult> mesh_result(ai, "MeshResult");

    mesh_result.def_readonly("rmbg_width", &aicore::MeshResult::rmbg_width);
    mesh_result.def_readonly("rmbg_height", &aicore::MeshResult::rmbg_height);
    mesh_result.def_property_readonly(
            "rmbg_rgba", [](const aicore::MeshResult& r) {
                auto a = planeArray(r.rmbg_rgba, r.rmbg_height,
                                    static_cast<py::ssize_t>(r.rmbg_width) * 4);
                a.resize({r.rmbg_height, r.rmbg_width, 4});
                return a;
            });
    mesh_result.def_readonly("views_width", &aicore::MeshResult::views_width);
    mesh_result.def_readonly("views_height", &aicore::MeshResult::views_height);
    mesh_result.def_property_readonly(
            "views_rgb", [](const aicore::MeshResult& r) {
                auto a =
                        planeArray(r.views_rgb, r.views_height,
                                   static_cast<py::ssize_t>(r.views_width) * 3);
                a.resize({r.views_height, r.views_width, 3});
                return a;
            });
    mesh_result
            .def_property_readonly(
                    "pbr_glb",
                    [](const aicore::MeshResult& r) {
                        return py::bytes(
                                reinterpret_cast<const char*>(r.pbr_glb.data()),
                                r.pbr_glb.size());
                    },
                    "Owned native PBR GLB bytes, empty when PBR was not "
                    "generated.")
            .def_readonly("timings", &aicore::MeshResult::timings)
            .def_readonly("grid_resolution",
                          &aicore::MeshResult::grid_resolution)
            .def_property_readonly("pose",
                                   [](const aicore::MeshResult& r) {
                                       return ScalarList<float>(r.pose);
                                   })
            .def_property_readonly("texture", [](const aicore::MeshResult& r) {
                auto a = planeArray(r.texture, r.texture_height,
                                    static_cast<py::ssize_t>(r.texture_width) *
                                            r.texture_channels);
                if (!r.texture.empty())
                    a.resize({r.texture_height, r.texture_width,
                              r.texture_channels});
                return a;
            });

    mesh_result.def_property_readonly(
            "vertices", [](const aicore::MeshResult& r) {
                return planeArray(r.vertices, r.vertices.size() / 3, 3);
            });

    mesh_result.def_property_readonly(
            "normals", [](const aicore::MeshResult& r) {
                return planeArray(r.normals, r.normals.size() / 3, 3);
            });

    mesh_result.def_property_readonly(
            "colors", [](const aicore::MeshResult& r) {
                return planeArray(r.colors, r.colors.size() / 3, 3);
            });

    mesh_result.def_property_readonly("uv", [](const aicore::MeshResult& r) {
        return planeArray(r.uv, r.uv.size() / 2, 2);
    });

    mesh_result.def_property_readonly(
            "triangles", [](const aicore::MeshResult& r) {
                return planeArray(r.triangles, r.triangles.size() / 3, 3);
            });

    mesh_result.def_property_readonly("pbr", [](const aicore::MeshResult& r) {
        return planeArray(r.pbr, r.pbr.size() / 6, 6);
    });

    mesh_result.def_property_readonly(
            "grid_features", [](const aicore::MeshResult& r) {
                return planeArray(r.grid_features, r.grid_features.size() / 7,
                                  7);
            });

    mesh_result.def_property_readonly(
            "grid_coordinates", [](const aicore::MeshResult& r) {
                return planeArray(r.grid_coordinates,
                                  r.grid_coordinates.size() / 3, 3);
            });

    mesh_result.def_property_readonly(
            "centers", [](const aicore::MeshResult& r) {
                return planeArray(r.centers, r.centers.size() / 3, 3);
            });

    mesh_result.def_property_readonly("rgb", [](const aicore::MeshResult& r) {
        return planeArray(r.rgb, r.rgb.size() / 3, 3);
    });

    mesh_result.def_property_readonly("sh0", [](const aicore::MeshResult& r) {
        return planeArray(r.sh0, r.sh0.size() / 3, 3);
    });

    mesh_result.def_property_readonly(
            "log_scale", [](const aicore::MeshResult& r) {
                return planeArray(r.log_scale, r.log_scale.size() / 3, 3);
            });

    mesh_result.def_property_readonly(
            "opacity_logit", [](const aicore::MeshResult& r) {
                return planeArray(r.opacity_logit, r.opacity_logit.size() / 1,
                                  1);
            });

    mesh_result.def_property_readonly(
            "rotation", [](const aicore::MeshResult& r) {
                return planeArray(r.rotation, r.rotation.size() / 4, 4);
            });
}

}  // namespace cloudViewer
