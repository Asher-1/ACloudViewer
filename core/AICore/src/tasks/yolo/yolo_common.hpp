#pragma once

// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: AGPL-3.0
// ----------------------------------------------------------------------------
//
// YOLO task shared data structures (in-tree port of ultralytics-ggml
// cpp_ggml: https://github.com/Asher-1/ultralytics-ggml).
//
// The upstream source is AGPL-3.0; this port keeps the license until a
// written relicensing decision is recorded (see
// ultralytics-ggml-integration-plan.md §5).

#include <chrono>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "aicore/yolo_capi.h"
#include "common/aicore_log.hpp"
#include "ggml.h"

namespace yolo {

// Logging -------------------------------------------------------------------
// Routes through aicore_log.hpp, which forwards to CVLog when the AICore
// target is built with AICore_HAS_CVLOG (ACloudViewer Console) and falls
// back to stderr otherwise. Runtime level filtering lives in the shared
// aicore_log_at() gate (AICORE_LOG_LEVEL_*); there is no task-private level
// enum or thread-local state.

void logf(int level, const char* fmt, ...);
void set_log_level(int level);
int get_log_level();

#define YOLO_LOG_DEBUG(...) ::yolo::logf(AICORE_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define YOLO_LOG_INFO(...) ::yolo::logf(AICORE_LOG_LEVEL_INFO, __VA_ARGS__)
#define YOLO_LOG_WARN(...) ::yolo::logf(AICORE_LOG_LEVEL_WARN, __VA_ARGS__)
#define YOLO_LOG_ERROR(...) ::yolo::logf(AICORE_LOG_LEVEL_ERROR, __VA_ARGS__)

// SessionOptions: explicit typed configuration (no env vars) -----------------

struct SessionOptions {
    int threads = 0;  // <=0: hardware default
    int input_w = 0;  // 0: square imgsz stored in the GGUF metadata
    int input_h = 0;
    bool letterbox_auto = true;  // false: fixed configured export canvas
    int log_level = 1;           // 0=DEBUG,1=INFO,2=WARN,3=ERROR
    bool keep_all_ops = false;   // debug: keep every op output alive
    bool profile_ops = false;    // debug: per-op wall-time table
    bool profile_gaps = false;   // debug: per-stage timing on stderr
    // Object-feature export (official model="auto" ReID path): keep the
    // detect head's input feature levels [P3, P4, P5] as F32 graph outputs
    // for the session_read_obj_feats readback. Toggling rebuilds the graph
    // plan on the next canvas ensure.
    bool export_obj_feats = false;
    // Embedding export (classify graphs): keep the pooled feature feeding
    // the final linear (the ReID embedding of the official embed extraction)
    // as an F32 graph output for session_read_embed. Only meaningful for
    // classify-task sessions; the node is tiny, so reid contexts simply
    // enable it at load.
    bool export_embed = false;
    // YOLO-World/YOLOE open-vocabulary class count. 0 = use the GGUF yolo.nc
    // default (plus the vocabulary embedded in the GGUF when it ships one).
    // The class count fixes the text-input shape and every nc-dependent
    // tensor in the graph, so changing it requires a new session.
    int world_nc = 0;
    // Visual-prompt mode (YOLOE savpe): class count > 0 switches the session to
    // image-derived class embeddings (one per mask) and fixes nc = count,
    // exactly like world_nc does for the text path. Box coordinates ride on
    // the session options (original-image pixels, [x1, y1, x2, y2] per box)
    // and are rasterized to P3 binary masks per image via
    // session_prepare_visual_masks.
    int visual_count = 0;
    std::vector<float> visual_boxes;      // [4 * box count], original pixels
    std::vector<int32_t> visual_classes;  // empty = one class per box
    aicore_yolo_attention_accumulation attention_accumulation =
            AICORE_YOLO_ATTENTION_UPSTREAM;
};

// Detection result -----------------------------------------------------------

struct Detection {
    float x1, y1, x2, y2;  // pixels in the original input image
    float score;           // max class probability after sigmoid
    int class_id;
    int anchor = -1;  // index into the raw [no, na] output; -1 = not tracked
};

// Letterbox geometry shared by detect (box unscaling) and depth (canvas
// restore): one description must serve both tasks for a given input.
struct LetterboxInfo {
    float scale;  // resized / original
    int pad_w;    // left padding in pixels (right may differ by 1px)
    int pad_h;
    int new_w;  // resized dims before padding
    int new_h;
    int imgsz_w;  // padded canvas dims
    int imgsz_h;
};

// Model metadata from GGUF ----------------------------------------------------

enum class ClassificationPreprocess { ResizeCrop, CropResize, ResizeImageNet };

struct ModelMeta {
    std::string name;
    std::string task;  // "detect" | "segment" | "depth" | "pose" | "obb" |
                       // "semantic" | "classify"
    std::string dtype;
    // Open-vocabulary models: name of the matching text tower declared by
    // the GGUF ("mobileclip:blt" for original YOLOE, "mobileclip2_b" for
    // YOLOE26, empty for YOLO-World / closed set). has_text_input mirrors
    // the yolo.world KV flag.
    std::string text_model;
    bool has_text_input = false;
    int nc = 80;
    int nm = 0;         // mask prototypes (0 for detect/depth)
    int nk = 0;         // pose: keypoint values (kpt_shape[0]*kpt_shape[1])
    int kpt_ndim = 0;   // pose: dims per keypoint (2 = xy, 3 = xy+visible)
    int kpt_scale = 1;  // pose raw coordinates: 1 for Pose26, 2 for Pose
    std::vector<std::string> keypoint_names;
    std::string pose_annotation_style;
    int ne = 0;                 // obb: one angle or 180 CSL bins
    bool angle_logits = false;  // OBB sigmoid/pi encoding; OBB26 uses radians
    ClassificationPreprocess classify_preprocess =
            ClassificationPreprocess::ResizeCrop;
    int nl = 3;
    int imgsz = 640;
    int input_width = 640;
    int input_height = 640;
    int reg_max = 16;
    int anchors_per_cell = 1;
    std::vector<int64_t> anchor_wh;
    bool end2end = false;
    int max_det = 300;
    std::vector<float> strides;
    std::vector<std::string> class_names;
};

// GGUF op-graph vocabulary ----------------------------------------------------

// One node of the op-graph vocabulary written by the upstream converter
// (scripts/convert_yolo_to_gguf.py).
struct OpDef {
    std::string
            type;  // conv|dwconv|maxpool|concat|upsample|interpolate|conv_transpose|add|slice|psa_attention|detect|depth
    std::vector<int> inputs;  // op indices; -1 = graph input image
    std::map<std::string, int64_t> iparams;               // ints
    std::map<std::string, double> fparams;                // floats
    std::map<std::string, std::vector<int64_t>> aparams;  // int arrays (s/p/d)
    std::map<std::string, std::string> sparams;           // strings (act)
    std::vector<std::string> tensor_names;                // w, b, qkv_w, ...

    int64_t ip(const std::string& k, int64_t def = 0) const {
        auto it = iparams.find(k);
        return it == iparams.end() ? def : it->second;
    }
    int64_t ai(const std::string& k, int idx, int64_t def = 0) const {
        auto it = aparams.find(k);
        if (it == aparams.end() || idx >= (int)it->second.size()) return def;
        return it->second[idx];
    }
};

// Host-side weight: ggml_type + raw block data + logical shape (torch order).
// The host copy is kept for the context lifetime so the graph can be rebuilt
// when the letterbox canvas (graph input shape) changes without re-reading
// the GGUF file. Once the device weight buffer exists, rebuilds reuse that
// buffer and never touch the host copy, so callers may drop the host copy
// via session_release_host_weights / aicore_yolo_release_host_weights to
// halve the memory footprint; session_ensure_host_weights reloads it from
// the GGUF on demand.
struct HostTensor {
    std::vector<uint8_t> data;
    ggml_type type = GGML_TYPE_F32;  // current (possibly backend-preprocessed)
    ggml_type file_type = GGML_TYPE_F32;  // original type stored in the GGUF
    int64_t ne[4] = {1, 1, 1, 1};         // ggml order: ne[0] fastest
    std::string name;
    size_t file_offset = 0;  // absolute GGUF file offset (for on-demand reload)
};

struct ModelDef {
    ModelMeta meta;
    std::vector<OpDef> ops;
    std::map<std::string, HostTensor> tensors;
    std::string gguf_path;  // source file (for on-demand host weight reload)

    // Flattened per-level head info, taken from the single detect op.
    bool has_detect = false;
    int detect_op_index = -1;

    // Open-vocabulary models: 1 when the op graph contains a text-conditioned
    // head op (max_sigmoid_attn / image_pooling_attn / world_detect /
    // world_segment); vocab_txt holds the checkpoint's embedded class
    // embeddings ([nc, 512] row-major, empty when the GGUF ships none).
    bool has_text_input = false;
    std::vector<float> vocab_txt;

    // YOLOE visual-prompt support (KV yolo.savpe = 1): the GGUF carries the
    // head's SAVPE conv weights (savpe.cv*_w/b tensors). When present, the
    // caller may drive the head with box-derived class embeddings instead of
    // the MobileCLIP text path. savpe_fpn_ops lists the op indices producing
    // the FPN features [P3, P4, P5] the savpe encoder consumes (resolved at
    // load time by walking the world head's box/embed branch chains back to
    // their shared producer); empty when the GGUF has no savpe.
    bool has_savpe = false;
    std::vector<int> savpe_fpn_ops;

    // Tiny F32 scalar constants the graph builder bakes as build-time graph
    // constants (max_sigmoid_attn head bias, world_detect per-level
    // logit_scale/bias), extracted at load time by name so canvas rebuilds
    // never read HostTensor.data — session_release_host_weights may have
    // dropped those copies when a rebuild happens.
    std::map<std::string, std::vector<float>> scalar_params;
};

// Timing helper ---------------------------------------------------------------

struct Clock {
    std::chrono::steady_clock::time_point t0;
    Clock() : t0(std::chrono::steady_clock::now()) {}
    double ms_since() const {
        return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                .count();
    }
    static std::chrono::steady_clock::time_point now() {
        return std::chrono::steady_clock::now();
    }
};

inline double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t)
            .count();
}

}  // namespace yolo
