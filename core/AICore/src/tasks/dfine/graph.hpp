// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// D-FINE device-segment lowering: walks one audited segment of the embedded
// ONNX topology and builds the ggml compute graph. Layout contract (shared
// with common/paddle_graph): an ONNX (N,C,H,W) array maps to ggml
// ne={W,H,C,N}; the raw byte streams are identical, so weights load without
// permutation. Rank-5 activations always carry a leading batch 1, which is
// folded into the 4-D ggml representation (the audited graph never moves or
// concatenates that dimension on the device path).

#pragma once

#include <map>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"

#include "tasks/dfine/dfine.hpp"

namespace dfine {

/* Model weights realized once on the session's weight buffer type. The
 * tensors are external leaves: every segment graph references them and the
 * scheduler never reallocates or re-uploads them. Keyed by GGUF name. */
struct WeightStore {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::map<std::string, ggml_tensor*> tensors;
    ~WeightStore();
    WeightStore() = default;
    WeightStore(const WeightStore&) = delete;
    WeightStore& operator=(const WeightStore&) = delete;
};

bool realize_weights(const Model& m, ggml_backend_buffer_type_t buft,
                     WeightStore* out, std::string* error);

/* One built segment graph. `inputs` / `outputs` are parallel to
 * Segment::inputs / Segment::outputs. `uploads` are constant leaves the
 * session must ggml_backend_tensor_set after graph allocation (folded host
 * constants consumed by device ops plus generated constants such as the
 * ReduceMax identity matrix). */
struct SegmentGraph {
    struct Upload {
        ggml_tensor* t = nullptr;
        std::vector<float> data;
    };
    ggml_context* ctx = nullptr;
    ggml_cgraph* gf = nullptr;
    std::map<std::string, ggml_tensor*> values;
    std::vector<ggml_tensor*> inputs;
    std::vector<ggml_tensor*> outputs;
    std::vector<Upload> uploads;
    ~SegmentGraph();
    SegmentGraph() = default;
    SegmentGraph(const SegmentGraph&) = delete;
    SegmentGraph& operator=(const SegmentGraph&) = delete;
};

/* Lower one device segment. Host plumbing nodes inside the range are
 * skipped: their values resolve either to folded constants (uploaded
 * leaves) or to segment inputs (runtime host uploads). Returns false with
 * *error on the first node that cannot be lowered. */
bool build_segment_graph(const Model& m, const Segment& seg,
                         const WeightStore& weights, SegmentGraph* out,
                         std::string* error);

}  // namespace dfine