// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/trellis/trellis.h"

#include "cloudViewer/aicore/trellis/Trellis.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_trellis_Trellis(pybind11::module& ai) {
    auto trellis = py::class_<aicore::TrellisSession>(
            ai, "TrellisSession",
            "Reusable TRELLIS coarse/fine/textured mesh pipeline.");

    trellis.def(
            py::init<const std::map<std::string, std::string>&,
                     const std::string&, int, const std::string&,
                     const std::string&, bool, bool>(),
            "paths"_a, "device"_a = "auto", "threads"_a = 0, "rmbg_path"_a = "",
            py::kw_only(), "shape_dec_placement"_a = "auto",
            "sdpa_exact"_a = false, "sdpa_flash"_a = false,
            "Load local role-to-path weights. dino, ss_flow and ss_dec "
            "are required; fine/cascade/texture stages require their "
            "corresponding weights. rmbg_path optionally loads shared "
            "background-removal weights. shape_dec_placement selects "
            "auto/cpu/gpu placement. sdpa_exact and sdpa_flash are mutually "
            "exclusive native attention overrides; flash may change "
            "numerical precision. No assets are downloaded.",
            py::call_guard<py::gil_scoped_release>());

    trellis.def_property_readonly("device",
                                  [](const aicore::TrellisSession& s) {
                                      py::gil_scoped_release release;
                                      return s.GetDevice();
                                  });
    trellis.def_property_readonly("capabilities",
                                  [](const aicore::TrellisSession& s) {
                                      py::gil_scoped_release release;
                                      return s.GetCapabilities();
                                  });
    trellis.def_property_readonly("backend_note",
                                  [](const aicore::TrellisSession& s) {
                                      py::gil_scoped_release release;
                                      return s.GetBackendNote();
                                  });
    trellis.def_property_readonly("backend",
                                  [](const aicore::TrellisSession& s) {
                                      py::gil_scoped_release release;
                                      return s.GetDevice();
                                  });
    trellis.def(
            "texture_mesh",
            [](aicore::TrellisSession& session, const aicore::MeshResult& mesh,
               py::bytes image_bytes, int pipeline, int background,
               uint64_t seed, int texture_steps) {
                std::string encoded = image_bytes;
                py::gil_scoped_release release;
                return session.TextureMesh(mesh, encoded, pipeline, background,
                                           seed, texture_steps);
            },
            "mesh"_a, "image_bytes"_a, "pipeline"_a = 0, "background"_a = 0,
            "seed"_a = 42, "texture_steps"_a = 12,
            "Texture a mesh using encoded PNG/JPEG bytes. Auto selects 512 or "
            "the mesh's 1024 grid.");
    trellis.def_static("print_remesh_available",
                       &aicore::TrellisSession::PrintRemeshAvailable,
                       "Return whether print remeshing support is available.",
                       py::call_guard<py::gil_scoped_release>());
    trellis.def_static(
            "prepare_mesh",
            [](py::object vertices, py::object triangles, py::object pbr,
               int filter) {
                auto mesh = meshInput(vertices, triangles, pbr);
                py::gil_scoped_release release;
                return aicore::TrellisSession::PrepareMesh(mesh, filter);
            },
            "vertices"_a, "triangles"_a, "pbr"_a = py::none(),
            "component_filter"_a = 0,
            "Prepare mesh arrays and filter connected components.");
    trellis.def_static(
            "prepare_print_mesh",
            [](py::object vertices, py::object triangles, py::object pbr,
               int filter, float alpha, float offset) {
                auto mesh = meshInput(vertices, triangles, pbr);
                py::gil_scoped_release release;
                return aicore::TrellisSession::PreparePrintMesh(mesh, filter,
                                                                alpha, offset);
            },
            "vertices"_a, "triangles"_a, "pbr"_a = py::none(),
            "component_filter"_a = 0, "alpha_ratio"_a = 0.01f,
            "offset_ratio"_a = 0.01f / 30.0f,
            "Prepare a mesh for printing with optional remeshing.");
    trellis.def_static(
            "bake_glb",
            [](py::object vertices, py::object triangles, py::object pbr,
               int texture_size, int filter) {
                auto mesh = meshInput(vertices, triangles, pbr);
                std::vector<uint8_t> result;
                {
                    py::gil_scoped_release release;
                    result = aicore::TrellisSession::BakeGlb(mesh, texture_size,
                                                             filter);
                }
                return meshBytes(result);
            },
            "vertices"_a, "triangles"_a, "pbr"_a = py::none(),
            "texture_size"_a = 2048, "component_filter"_a = 0,
            "Bake mesh geometry and PBR data into GLB bytes.");
    trellis.def_static(
            "bake_projected_glb",
            [](py::object tv, py::object tt, py::object sv, py::object st,
               py::object pbr, int size, int filter) {
                auto target = meshInput(tv, tt, py::none());
                auto source = meshInput(sv, st, pbr);
                std::vector<uint8_t> bytes;
                {
                    py::gil_scoped_release release;
                    bytes = aicore::TrellisSession::BakeProjectedGlb(
                            target, source, size, filter);
                }
                return meshBytes(bytes);
            },
            "target_vertices"_a, "target_triangles"_a, "source_vertices"_a,
            "source_triangles"_a, "source_pbr"_a = py::none(),
            "texture_size"_a = 2048, "source_component_filter"_a = 0,
            "Bake a projected target mesh using source mesh appearance.");

    bindSessionLifetime(trellis);

    trellis.def(
            "generate",
            [](aicore::TrellisSession& session, py::array image, int pipeline,
               int background, uint64_t seed, int steps, float guidance,
               int texture_steps) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Generate(input.view(), pipeline, background,
                                        seed, steps, guidance, texture_steps);
            },
            "image"_a, "pipeline"_a = 0, "background"_a = 0, "seed"_a = 42,
            "steps"_a = 12, "guidance"_a = 7.5, "texture_steps"_a = 12,
            "Generate an owned MeshResult from a uint8 RGB image (H,W,3). "
            "Convert grayscale/RGBA inputs to RGB before calling. "
            "pipeline selects 0 auto, 1 coarse, 2 fine 512 or 3 cascade 1024 "
            "according to loaded capabilities. background selects 0 auto, "
            "1 keep the opaque RGB input, 2 remove near-black or 3 remove "
            "near-white. Source alpha is not accepted by this image API. "
            "seed and step counts control the native sampling stages.");
}

}  // namespace cloudViewer
