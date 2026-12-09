// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/attribute/attribute.h"

#include "cloudViewer/aicore/attribute/Attribute.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_attribute_Attribute(pybind11::module& ai) {
    py::class_<aicore::Attribute>(ai, "Attribute")
            .def_readonly("name", &aicore::Attribute::name)
            .def_readonly("value", &aicore::Attribute::value)
            .def_readonly("score", &aicore::Attribute::score)
            .def_readonly("probability_index",
                          &aicore::Attribute::probability_index);

    py::class_<aicore::AttributeResult>(ai, "AttributeResult")
            .def_readonly("label", &aicore::AttributeResult::label)
            .def_readonly("width", &aicore::AttributeResult::width)
            .def_readonly("height", &aicore::AttributeResult::height)
            .def_readonly("attributes", &aicore::AttributeResult::attributes)
            .def_property_readonly(
                    "probabilities",
                    [](const aicore::AttributeResult& r) {
                        return ScalarList<float>(r.probabilities);
                    })
            .def_readonly("timings", &aicore::AttributeResult::timings);

    auto attributesession = py::class_<aicore::AttributeSession>(
            ai, "AttributeSession",
            "Reusable PULC person or vehicle attribute classifier. "
            "The selected model determines the attribute vocabulary.");

    attributesession.def(
            py::init<const std::string&, const std::string&, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "Load an existing local PULC GGUF without downloading. "
            "device='auto' permits native fallback; explicit unavailable "
            "devices raise. threads=0 uses the native default.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(attributesession);

    attributesession.def(
            "infer",
            [](aicore::AttributeSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Infer(input.view());
            },
            "image"_a,
            "Classify one uint8 grayscale, RGB or RGBA NumPy image or crop. "
            "Returns an owned AttributeResult with source dimensions, decoded "
            "name/value/score attributes, raw probabilities and native "
            "timings. This classifies the supplied crop; it does not detect "
            "person or vehicle boxes first.");
}

}  // namespace cloudViewer
