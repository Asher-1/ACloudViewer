// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/common/referring_result.h"

#include "cloudViewer/aicore/common/ReferringResult.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_common_ReferringResult(pybind11::module& ai) {
    py::class_<aicore::ReferringItem>(ai, "ReferringItem")
            .def_readonly("box", &aicore::ReferringItem::box)
            .def_readonly("label", &aicore::ReferringItem::label)
            .def_readonly("point", &aicore::ReferringItem::point)
            .def_readonly("has_object", &aicore::ReferringItem::has_object);

    py::class_<aicore::ReferringResult>(ai, "ReferringResult")
            .def_readonly("answer", &aicore::ReferringResult::answer)
            .def_readonly("items", &aicore::ReferringResult::items)
            .def_readonly("prompt_tokens",
                          &aicore::ReferringResult::prompt_tokens)
            .def_readonly("completion_tokens",
                          &aicore::ReferringResult::completion_tokens)
            .def_readonly("proposal_count",
                          &aicore::ReferringResult::proposal_count)
            .def_readonly("matte_count", &aicore::ReferringResult::matte_count)
            .def_readonly("timings", &aicore::ReferringResult::timings)
            .def_property_readonly(
                    "masks",
                    [](const aicore::ReferringResult& r) {
                        py::list masks;
                        for (const auto& plane : r.masks)
                            masks.append(planeArray(plane, r.height, r.width));
                        return masks;
                    })
            .def_property_readonly(
                    "matte", [](const aicore::ReferringResult& r) {
                        return planeArray(r.matte, r.height, r.width);
                    });
}

}  // namespace cloudViewer
