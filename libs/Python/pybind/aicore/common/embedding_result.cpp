// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/common/embedding_result.h"

#include "cloudViewer/aicore/common/EmbeddingResult.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_common_EmbeddingResult(pybind11::module& ai) {
    py::class_<aicore::EmbeddingResult>(ai, "EmbeddingResult")
            .def_readonly("timings", &aicore::EmbeddingResult::timings)
            .def_property_readonly(
                    "embeddings", [](const aicore::EmbeddingResult& r) {
                        return planeArray(r.embeddings, r.count, r.dimension);
                    });
}

}  // namespace cloudViewer
