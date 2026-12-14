// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// D-FINE engine internal contract. The runtime lowers the audited ONNX
// topology embedded in the GGUF (`dfine.graph.nodes`) to ggml instead of a
// hand-written layer sequence, so the executed graph is exactly the source
// graph the converter pinned. Tensor layout: an ONNX (N,C,H,W) array maps to
// ggml ne={W,H,C,N}; the converter writes weights verbatim, so conv kernels
// land in the im2col layout and MatMul weights in the mul_mat layout without
// permutation.
//
// Execution is three device segments separated by host-executed,
// data-dependent selectors (TopK / GatherElements). Cross-segment activations
// pass through host vectors (read back / upload), mirroring the rfdetr
// two-graph pattern. Host selectors use std::partial_sort with ONNX TopK
// semantics (descending, ties broken by ascending index) so detection parity
// is guaranteed by construction rather than by ggml selector behaviour.

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"
#include "ggml.h"
#include "gguf.h"
#include "json/json.h"

namespace dfine {

/* Error codes. 0 = success. */
enum Status {
    OK = 0,
    ERR_INVALID_ARG = -1,
    ERR_FILE_NOT_FOUND = -2,
    ERR_IO = -3,
    ERR_OUT_OF_MEMORY = -4,
    ERR_MODEL_FORMAT = -6,
    ERR_MODEL_LOAD = -7,
    ERR_INFERENCE = -8,
};

const char* status_str(Status s);

/* One parsed ONNX node from `dfine.graph.nodes`. */
struct Node {
    std::string op;
    std::string name;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    Json::Value attrs;  // parsed attribute object (scalars / arrays)
};

/* Static shape + residency of a graph value. `host` marks shape/constant
 * plumbing (folded at load); device values are activations lowered to ggml. */
struct TensorInfo {
    std::vector<int64_t> shape;  // ONNX logical dims, batch fixed to 1
    bool host = false;
    int dtype = 1;  // ONNX elem type: 1=float, 6=int32, 7=int64, 9=bool
};

/* A folded host constant. Shape plumbing is stored as integers; constant
 * leaves consumed by device ops also carry float data. */
struct HostConst {
    std::vector<int64_t> shape;
    std::vector<int64_t> i;
    std::vector<float> f;
    bool is_int = false;
};

/* One device segment: a half-open node-index range [begin, end). The graph
 * builder walks the range, skips host plumbing (folded constants) and lowers
 * the device nodes. `inputs` / `outputs` name the cross-segment activations. */
struct Segment {
    int begin = 0;
    int end = 0;
    std::vector<std::string> inputs;   // device values uploaded before compute
    std::vector<std::string> outputs;  // device values read back after compute
};

/* The loaded model: weights, parsed topology, static shapes, folded constants
 * and the three-segment execution plan. Owned by a session context. */
struct Model {
    gguf_context* gguf = nullptr;
    ggml_context* meta = nullptr;  // weight descriptors + host data
    std::map<std::string, ggml_tensor*>
            weights;  // GGUF name (dfine.*) -> tensor
    std::vector<Node> nodes;
    std::vector<std::string> graph_outputs;
    std::map<std::string, TensorInfo> info;   // value name -> shape/residency
    std::map<std::string, HostConst> consts;  // folded host constants
    std::vector<Segment> segments;            // three device segments
    std::vector<int> boundaries;              // TopK/GatherElements node idx

    // Graph-declared hyperparameters (converter contract).
    std::string variant;
    int image_size = 640;
    int input_height = 640, input_width = 640;
    bool pose = false;
    bool lane = false;
    bool classification = false;
    bool clip_image = false, clip_text = false;
    std::map<std::string, int32_t> clip_vocabulary;
    bool embedded_nms = false;
    std::array<double, 3> pose_mean{}, pose_std{};
    float simcc_split_ratio = 2.f, pose_padding = 1.25f;
    int num_classes = 80;
    float conf_threshold = 0.40f;
    bool segmentation = false;
    bool oriented_boxes = false;
    bool top_left_raw_pixels = false;
    bool yolox = false;
    bool yolo_nas = false;
    bool stretch_original_size = false;
    bool normalized_cxcywh = false;
    bool cubic_resize = false;
    bool sigmoid_if_unbounded = false;
    float clip_min = 0.f;
    bool inclusive_threshold = false;
    std::string image_input = "images";
    float iou_threshold = 0.70f;
    float mask_threshold = 0.50f;
    std::vector<std::string> class_names;

    ~Model();
    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    /* Load + parse + infer shapes + classify + fold constants + plan segments.
     * Returns false with *error set on any failure. */
    bool load(const std::string& path, std::string* error);

    const TensorInfo* find(const std::string& name) const;
    int64_t numel(const std::string& name) const;
};

/* Attribute helpers (Json::Value). */
int64_t attr_int(const Node& n, const char* key, int64_t def);
float attr_float(const Node& n, const char* key, float def);
std::string attr_str(const Node& n, const char* key, const std::string& def);
std::vector<int64_t> attr_ints(const Node& n, const char* key);

/* ONNX name -> GGUF tensor name (converter rule: prefix + sanitise). */
std::string gguf_name(const std::string& onnx_name);

/* Forward static-shape inference over every node (batch fixed to 1). The GGUF
 * carries no value_info, so each output shape is derived from input shapes +
 * attributes. Residency (host shape/constant plumbing vs device activation) is
 * classified inline with the same rules, and load-time host constants are
 * folded as their inputs become known. TopK/GatherElements stay runtime host
 * boundaries; their data-dependent host descendants are left for the session.
 * Returns false with *error on the first node it cannot infer. */
bool infer_shapes(Model& m, std::string* error);
/* Runtime shape specialization at data-dependent ONNX selector boundaries. */
bool infer_node_shapes(const Model& m,
                       const Node& node,
                       std::vector<std::vector<int64_t>>* outputs);
bool evaluate_host_constant(const Model& m, const Node& node, HostConst* out);

/* Derive the three device segments and boundary node indices from the
 * classified topology. */
bool plan_segments(Model& m, std::string* error);

struct Session;
struct LaneResult {
    struct Lane {
        float score = 0;
        int canonical_first_x = 0;
        std::vector<std::array<float, 2>> points, spline;
    };
    std::vector<Lane> lanes;
    std::vector<float> raw;
};
Status infer_lanes(Session& session,
                   const aicore_image_view& image,
                   LaneResult& result);
struct PoseResult {
    std::vector<std::array<float, 3>> keypoints;
    std::vector<float> simcc_x, simcc_y;
    std::vector<float> raw_dets, raw_keypoints;
    aicore_pipeline_timings timings{};
};
/* Standalone pose inference on an original-image person box. */
Status infer_pose(Session& session,
                  const aicore_image_view& image,
                  const std::array<float, 4>& box,
                  PoseResult& result);

}  // namespace dfine
