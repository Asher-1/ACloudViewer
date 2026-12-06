// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/common/timing.h"

#include "aicore/pipeline_timing.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_common_Timing(pybind11::module& ai) {
    py::class_<aicore_pipeline_timings>(ai, "PipelineTimings")
            .def_readonly("valid_fields",
                          &aicore_pipeline_timings::valid_fields)
            .def_readonly("preprocess_ms",
                          &aicore_pipeline_timings::preprocess_ms)
            .def_readonly("inference_ms",
                          &aicore_pipeline_timings::inference_ms)
            .def_readonly("postprocess_ms",
                          &aicore_pipeline_timings::postprocess_ms)
            .def_readonly("serialization_ms",
                          &aicore_pipeline_timings::serialization_ms)
            .def_readonly("e2e_ms", &aicore_pipeline_timings::e2e_ms);
}

}  // namespace cloudViewer
