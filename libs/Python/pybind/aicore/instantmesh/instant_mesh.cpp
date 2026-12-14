// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/instantmesh/instant_mesh.h"

#include "cloudViewer/aicore/instantmesh/InstantMesh.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_instantmesh_InstantMesh(pybind11::module& ai) {
    auto instantmesh = py::class_<aicore::InstantMeshSession>(
            ai, "InstantMeshSession",
            "Reusable InstantMesh image-to-mesh pipeline.");

    instantmesh.def(py::init<const std::map<std::string, std::string>&,
                             const std::string&, int, const std::string&>(),
                    "paths"_a, "device"_a = "auto", "threads"_a = 0,
                    "rmbg_path"_a = "",
                    "Load a mapping of local model roles to paths. Required "
                    "roles are dino, transformer and synthesizer; cond, unet "
                    "and vae provide optional view generation. rmbg_path "
                    "enables the existing background-removal stage.",
                    py::call_guard<py::gil_scoped_release>());

    instantmesh.def_static(
            "preprocess_image",
            [](py::array image, int out_size) {
                BorrowedImage input(std::move(image));
                std::vector<uint8_t> rgb;
                {
                    py::gil_scoped_release release;
                    rgb = aicore::InstantMeshSession::PreprocessImage(
                            input.view(), out_size);
                }
                auto result = planeArray(rgb, out_size, out_size * 3);
                result.resize({out_size, out_size, 3});
                return result;
            },
            "image"_a, "out_size"_a,
            "Composite alpha over white and center-crop into an owned uint8 "
            "RGB array.");
    instantmesh.def_static(
            "bake_glb",
            [](py::object vertices, py::object triangles, py::object uvs,
               py::object texture) {
                auto mesh = meshInput(vertices, triangles, py::none());
                if (!uvs.is_none())
                    mesh.uv = matrixVector<float>(uvs, 2, "uvs");
                if (!texture.is_none()) {
                    auto pixels =
                            py::array_t<uint8_t, py::array::c_style>::ensure(
                                    texture);
                    if (!pixels || pixels.ndim() != 3 || pixels.shape(2) != 4 ||
                        pixels.shape(0) > INT32_MAX ||
                        pixels.shape(1) > INT32_MAX)
                        throw py::value_error(
                                "texture must have shape (H,W,4) and dtype "
                                "uint8");
                    mesh.texture_height = pixels.shape(0);
                    mesh.texture_width = pixels.shape(1);
                    mesh.texture.assign(pixels.data(),
                                        pixels.data() + pixels.size());
                }
                std::vector<uint8_t> bytes;
                {
                    py::gil_scoped_release release;
                    bytes = aicore::InstantMeshSession::BakeGlb(mesh);
                }
                return meshBytes(bytes);
            },
            "vertices"_a, "triangles"_a, "uvs"_a = py::none(),
            "texture"_a = py::none(),
            "Bake geometry and optional UV/RGBA texture into GLB bytes.");
    bindSessionLifetime(instantmesh);

    instantmesh.def(
            "generate",
            [](aicore::InstantMeshSession& session, py::array image, int steps,
               uint64_t seed, float guidance, int grid_resolution,
               int texture_resolution, bool bake_texture, float grid_scale) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Generate(input.view(), steps, seed, guidance,
                                        grid_resolution, texture_resolution,
                                        bake_texture, grid_scale);
            },
            "image"_a, "steps"_a = 0, "seed"_a = 42, "guidance"_a = 0,
            "grid_resolution"_a = 0, "texture_resolution"_a = 0,
            "bake_texture"_a = false, py::kw_only(), "grid_scale"_a = 0,
            "Generate an owned MeshResult from a uint8 gray/RGB/RGBA image. "
            "Zero steps/guidance/resolution values select native defaults. "
            "seed controls sampling; bake_texture requests texture baking "
            "when supported by the loaded pipeline. grid_scale controls the "
            "extraction domain; zero selects the native default (2.1).");
}

}  // namespace cloudViewer
