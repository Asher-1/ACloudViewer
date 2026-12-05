// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/sam3d/sam3_d.h"

#include "cloudViewer/aicore/sam3d/Sam3D.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_sam3d_Sam3D(pybind11::module& ai) {
    auto sam3d = py::class_<aicore::Sam3DSession>(ai, "Sam3DSession");

    sam3d.def(py::init<const std::string&, const std::string&, int,
                       const std::string&, const std::string&, int, int, int>(),
              "models_dir"_a, "device"_a = "auto", "threads"_a = 0,
              "precision"_a = "f16", "moge_path"_a = "", "seed"_a = 42,
              "ss_steps"_a = 25, "slat_steps"_a = 25,
              py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(sam3d);

    sam3d.def(
            "generate",
            [](aicore::Sam3DSession& session, py::array image, py::object mask,
               bool decode_mesh, const std::string& output_ply) {
                BorrowedImage input(std::move(image));
                std::unique_ptr<BorrowedImage> mask_view;
                if (!mask.is_none())
                    mask_view.reset(new BorrowedImage(mask.cast<py::array>()));
                py::gil_scoped_release release;
                return session.Generate(
                        input.view(), mask_view ? &mask_view->view() : nullptr,
                        decode_mesh, output_ply);
            },
            "image"_a, "mask"_a = py::none(), "decode_mesh"_a = true,
            "output_ply"_a = "");
}

}  // namespace cloudViewer
