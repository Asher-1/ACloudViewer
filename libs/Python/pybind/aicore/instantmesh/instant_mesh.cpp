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
