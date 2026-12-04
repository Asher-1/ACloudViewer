// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/tagging/tagging.h"

#include "cloudViewer/aicore/tagging/Tagging.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_tagging_Tagging(pybind11::module& ai) {
    py::class_<aicore::Tag>(ai, "Tag")
            .def_readonly("index", &aicore::Tag::index)
            .def_readonly("name", &aicore::Tag::name)
            .def_readonly("logit", &aicore::Tag::logit)
            .def_readonly("probability", &aicore::Tag::probability)
            .def_readonly("threshold", &aicore::Tag::threshold)
            .def_readonly("selected", &aicore::Tag::selected);

    py::class_<aicore::TaggingResult>(ai, "TaggingResult")
            .def_readonly("tags", &aicore::TaggingResult::tags)
            .def_readonly("caption", &aicore::TaggingResult::caption)
            .def_readonly("timings", &aicore::TaggingResult::timings);

    auto tagging = py::class_<aicore::TaggingSession>(ai, "TaggingSession");

    tagging.def(py::init<const std::string&, const std::string&, int, bool>(),
                "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                "generate_caption"_a = false,
                py::call_guard<py::gil_scoped_release>());

    tagging.def(
            "infer",
            [](aicore::TaggingSession& session, py::array image,
               float threshold, const std::string& specified_tags,
               float epsilon, bool opencv_resize) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Infer(input.view(), threshold, specified_tags,
                                     epsilon, opencv_resize);
            },
            "image"_a, "threshold"_a = -1, "specified_tags"_a = "",
            "threshold_epsilon"_a = 0, "opencv_resize"_a = false);

    bindSessionLifetime(tagging);
}

}  // namespace cloudViewer
