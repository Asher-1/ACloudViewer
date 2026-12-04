#pragma once

// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: AGPL-3.0
// ----------------------------------------------------------------------------
//
// Detection decoding for the raw detect head output and segment mask
// composition. In-tree port of ultralytics-ggml
// cpp_ggml/src/postprocess.{hpp,cpp}, including the pose / OBB / semantic /
// classify decoders of the expanded task families.

#include <cstdint>
#include <vector>

#include "tasks/yolo/yolo_common.hpp"

namespace yolo {

struct PostprocConfig {
    float conf_thres = 0.25f;  // predict conf from cfg/default.yaml
    float iou_thres = 0.7f;    // predict iou from cfg/default.yaml
    int max_det = 300;
    int max_nms = 30000;
    std::vector<int> class_filter;
};

/* Decode the raw detect output into boxes in letterbox-canvas coordinates.
 *
 * raw is [no, na] with element (c, a) at raw[c * na + a]; no = 4*reg_max + nc
 * (+ nm mask-coefficient rows for segment models). anchors is [na*2] holding
 * (x+0.5, y+0.5) per anchor (unscaled), strides is [na]. Mirrors ultralytics
 * Detect._inference + non_max_suppression:
 *  - v8 heads: per-anchor max sigmoid class + conf filter, DFL softmax over
 *    reg_max, dist2bbox(xywh) * stride, xywh->xyxy, greedy class-aware NMS,
 *    top max_det (score descending, ties by anchor index).
 *  - end2end heads (yolo26): dist2bbox(xyxy) * stride, per-anchor max
 *    sigmoid class + conf filter, top max_det by score. No NMS.
 * Each Detection carries its anchor index so segment masks can pick up the
 * matching mask coefficients.
 */
std::vector<Detection> postprocess(const std::vector<float>& raw,
                                   int no,
                                   int na,
                                   const ModelMeta& meta,
                                   const float* anchors,
                                   const float* strides,
                                   const PostprocConfig& cfg);

/* One binary instance mask per detection, cropped to its letterbox-canvas box.
 *
 * Mirrors ultralytics process_mask: mask = sigmoid(mc[nm] @ proto) crop-masked
 * to the box on the H/4 proto grid, then nearest-upsampled to the canvas. With
 * a 640/160 canvas the nearest 4x upsample is exactly one proto cell per 4x4
 * canvas block, so the composition collapses to a per-canvas-pixel lookup
 * (px, py) = (x * pw / cw, y * ph / ch) — no intermediate mask tensor.
 * detections must still be in canvas coordinates (call before unscale_boxes).
 *
 * NEAREST keeps the nearest-block output above bit-identical.
 * BILINEAR_LOGITS (Ultralytics-style smooth masks) interpolates the mixed
 * logit map v = mc . proto bilinearly (proto cell centres at
 * (p + 0.5) * canvas / proto canvas px, clamp-to-edge) to every canvas pixel
 * centre inside the same box window and thresholds at v > 0. The window
 * (x, y, w, h, bits) contract is identical; cost is O(box area).
 * BILINEAR_PROBABILITIES crops sigmoid probabilities on the proto grid
 * before interpolation and thresholds at > 0.5, matching X-AnyLabeling.
 * Its window includes one proto-cell margin for interpolation at crop edges.
 */
struct SegMask {
    std::vector<uint8_t> bits;       // [w * h], 1 = inside the instance
    int x = 0, y = 0, w = 0, h = 0;  // canvas-space window
};

std::vector<SegMask> compose_masks(
        const std::vector<Detection>& dets,
        const std::vector<float>& raw,
        int na,
        const ModelMeta& meta,
        const std::vector<float>& proto,
        int proto_w,
        int proto_h,
        int canvas_w,
        int canvas_h,
        aicore_yolo_mask_policy policy = AICORE_YOLO_MASK_NEAREST);

/* Pose: one detection plus its decoded keypoints.
 *
 * kpts is [nk] in letterbox-canvas coordinates, (x, y) interleaved per
 * keypoint with an optional visibility (sigmoid of the raw third dim) when
 * kpt_ndim == 3. Decoding mirrors Pose26.kpts_decode (export path):
 * (raw + grid) * stride. Legacy Pose declares scale 2 and uses
 * (2*raw + grid - .5) * stride.
 */
struct PoseDetection {
    Detection det;
    std::vector<float> kpts;
};

std::vector<PoseDetection> postprocess_pose(const std::vector<float>& raw,
                                            int no,
                                            int na,
                                            const ModelMeta& meta,
                                            const float* anchors,
                                            const float* strides,
                                            const PostprocConfig& cfg);

/* OBB: oriented box in letterbox-canvas coordinates.
 *
 * cx/cy is the rotated center, w/h the unrotated extent, angle the raw OBB26
 * prediction in radians (OBB26), or (sigmoid(raw)-.25)*pi for legacy OBB.
 * Decoding mirrors dist2rbox (tal.py): [cx, cy, w, h] from DFL lt/rb
 * distances + angle. Legacy OBB uses probabilistic rotated suppression.
 */
struct OBBDetection {
    float cx, cy, w, h;
    float angle;  // radians
    float score;
    int class_id;
    int anchor = -1;  // index into the raw [no, na] output (feature gather)
};

std::vector<OBBDetection> postprocess_obb(const std::vector<float>& raw,
                                          int no,
                                          int na,
                                          const ModelMeta& meta,
                                          const float* anchors,
                                          const float* strides,
                                          const PostprocConfig& cfg);

/* Restore semantic logits to the source image before argmax, matching the
 * Ultralytics predictor contract:
 *   grid logits -> bilinear canvas -> remove letterbox -> bilinear source
 *   -> argmax.
 *
 * Only one canvas-sized class plane and one source-sized score plane are
 * materialized, rather than an nc * source_w * source_h tensor.
 */
std::vector<uint8_t> semantic_restore_logits(const std::vector<float>& logits,
                                             int nc,
                                             int grid_w,
                                             int grid_h,
                                             int canvas_w,
                                             int canvas_h,
                                             int source_w,
                                             int source_h);

/* Classify: softmax probabilities [nc] from the head logits. */
std::vector<float> classify_softmax(const std::vector<float>& logits);

/* Official model="auto" ReID feature pooling (models/yolo/detect/predict.py
 * get_obj_feats): every spatial position of each head input level is
 * reduced from its C-channel vector to the global minimum channel count s
 * by averaging equal channel groups (reshape(HW, s, C/s).mean(-1)); the
 * levels concatenate in anchor-grid order (stride 8 -> 16 -> 32, row
 * major). data is CHW row-major (c outer, h, w inner), the graph readback
 * layout. Returns [anchor_total, s] row-major (anchor fastest) and the
 * uniform vector length in *out_dim; empty when any level is invalid or a
 * channel count is not a multiple of s. */
struct ObjFeatLevel {
    const float* data;  // [c, h, w] row-major (CHW)
    int c = 0;
    int w = 0;
    int h = 0;
};

std::vector<float> pool_obj_feats(const ObjFeatLevel* levels,
                                  int n_levels,
                                  int* out_dim);

}  // namespace yolo
