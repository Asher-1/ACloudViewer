// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// D-FINE session: owns the loaded model, the backend bundle, the realized
// weights and the three built segment graphs, and executes one detection as
//
//   preprocess (dfine.py letterbox) -> seg0 -> host query selection
//   -> seg1 -> host lqe TopK -> seg2 -> host score TopK / label split
//   -> threshold + pad/ratio inverse mapping
//
// Host plumbing between the segments runs through a small ONNX-semantics
// evaluator over a host value store (TopK / GatherElements / Tile /
// Unsqueeze / Cast / Div / Mul / Sub). TopK uses std::partial_sort with
// descending values and ascending-index tie breaks, exactly the ONNX
// contract, so detection parity is guaranteed by construction.

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"
#include "tasks/dfine/backend.hpp"
#include "tasks/dfine/dfine.hpp"
#include "tasks/dfine/graph.hpp"

namespace dfine {

/* One host-side value: flat data in ONNX logical (row-major) order plus the
 * logical shape. Integer plumbing (indices, sizes) keeps exact int64 data;
 * float activations keep f. The ggml byte layout equals the ONNX byte
 * layout, so uploads/readbacks are plain memcpy. */
struct HostVal {
    std::vector<int64_t> shape;
    std::vector<float> f;
    std::vector<int64_t> i;
    bool is_int = false;

    int64_t numel() const;
    float at(int64_t k) const { return is_int ? (float)i[k] : f[k]; }
};

/* One detection in original-image pixels (xyxy), owned by the session until
 * the next detect call. */
struct Detection {
    uint32_t class_id = 0;
    float score = 0.f;
    float x1 = 0.f, y1 = 0.f, x2 = 0.f, y2 = 0.f;
    std::array<float, 5> oriented_box{};  // cx, cy, width, height, radians
    std::vector<uint8_t> mask;
};

struct Session {
    Model model;
    BackendCtx be;
    WeightStore weights;
    SegmentGraph graphs[3];
    bool ready = false;
    std::string error;

    /* Options resolved at load. */
    std::vector<uint32_t> class_filter;  // empty = all classes

    /* Most recent detect results + stage timings. */
    std::vector<Detection> detections;
    std::vector<float> classification_logits, classification_probabilities;
    std::vector<float> embedding, normalized_embedding;
    std::array<int32_t, 52> clip_tokens{};
    int mask_width = 0, mask_height = 0;
    float iou_threshold = 0.f;  // <= 0 uses the model's configured threshold
    aicore_pipeline_timings timings{};

    ~Session();
    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    /* Load the GGUF, resolve the backend, realize the weights and build the
     * three segment graphs. On failure leaves ready=false with error set. */
    bool load(const std::string& gguf_path,
              const std::string& device,
              int n_threads);

    /* Run one detection on a borrowed decoded image. threshold <= 0 selects
     * the model's configured confidence; top_k = 0 keeps every detection
     * above the threshold. Returns OK or an error Status (error set). */
    Status classify(const aicore_image_view& image);
    Status embed_image(const aicore_image_view& image);
    Status embed_text(const char* text);
    Status embed(HostVal input);

    Status detect(const aicore_image_view& image,
                  float threshold,
                  uint32_t top_k);
};

}  // namespace dfine
