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
    auto trellis = py::class_<aicore::TrellisSession>(ai, "TrellisSession");

    trellis.def(py::init<const std::map<std::string, std::string>&,
                         const std::string&, int, const std::string&>(),
                "paths"_a, "device"_a = "auto", "threads"_a = 0,
                "rmbg_path"_a = "", py::call_guard<py::gil_scoped_release>());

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
            "steps"_a = 12, "guidance"_a = 7.5, "texture_steps"_a = 12);
}

}  // namespace cloudViewer
