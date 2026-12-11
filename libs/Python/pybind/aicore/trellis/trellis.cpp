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
