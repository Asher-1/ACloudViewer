#pragma once

// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: AGPL-3.0
// ----------------------------------------------------------------------------
//
// Letterbox preprocessing and depth-map restoration. In-tree port of
// ultralytics-ggml cpp_ggml/src/image_io.{hpp,cpp}, reduced to the pure
// algorithms the C API needs: image load/save, the bitmap glyph renderer
// and the colorized depth PNG writer live on the plugin side (Qt QImage /
// QPainter), matching the qRFDetr split.

#include <vector>

#include "tasks/yolo/yolo_common.hpp"
#include "tasks/yolo/yolo_postprocess.hpp"

namespace yolo {

/* Non-owning view over an interleaved RGB/RGBA/GRAY8 image. A zero stride
 * means tightly packed. The alpha channel is ignored and gray is replicated
 * to RGB by preprocessing, without an intermediate packed image. */
struct Image {
    int w = 0, h = 0;
    const uint8_t* rgb = nullptr;
    size_t row_stride_bytes = 0;
    int channels = 3;
    bool bgr = false;
};

// Single-channel float bilinear resize with half-pixel coordinates and border
// replication (Torch interpolate, align_corners=false, antialias=false).
std::vector<float> resize_bilinear_float(
        const float* src, int sw, int sh, int dw, int dh);

// LetterBox(stride=32): resize keeping aspect, then pad to a stride-multiple
// rectangle (auto_pad=true) or the full target_w x target_h export canvas.
// Bilinear resampling matches cv2.INTER_LINEAR bit-for-bit. `out` receives
// the CHW float canvas [3, canvas_h, canvas_w] in [0, 1]; the canvas dims
// are reported through info.imgsz_w / info.imgsz_h (they vary with the image
// aspect ratio — the session rebuilds its graph when they change).
void letterbox_image(const Image& img,
                     int target_w,
                     int target_h,
                     LetterboxInfo& info,
                     std::vector<float>& out,
                     bool auto_pad = true);

// Classification preprocessing is declared by the checkpoint: torchvision
// shortest-edge resize and center crop, original square crop and OpenCV resize,
// or full OpenCV resize with ImageNet normalization. Output is CHW F32.
void classify_preprocess(
        const Image& img,
        int size,
        std::vector<float>& out,
        ClassificationPreprocess mode = ClassificationPreprocess::ResizeCrop);

// Map boxes from the letterboxed canvas back to original image pixels. When
// source image dims are given, the result is clipped into [0, w]x[0, h]
// (upstream clip_boxes): near-edge anchors can decode slightly outside the
// canvas, and without the clamp those negative/overshoot coordinates leak
// into DB metadata and the annotation painter.
void unscale_boxes(std::vector<Detection>& dets,
                   const LetterboxInfo& info,
                   int image_w = 0,
                   int image_h = 0);

// Map pose keypoints from the letterboxed canvas back to original pixels
// (same scale/pad transform as unscale_boxes; visibility dims untouched).
void unscale_pose(std::vector<PoseDetection>& poses,
                  const LetterboxInfo& info,
                  int kpt_ndim,
                  int image_w,
                  int image_h,
                  bool face_landmarks = false);

// Map OBB centers/extents back to original image pixels (angle unchanged).
void unscale_obb(std::vector<OBBDetection>& obbs, const LetterboxInfo& info);

// Remap instance masks from the letterbox-canvas space back to the source
// image space. compose_masks() emits one canvas-space window per instance
// (SegMask.x/y/w/h); consumers that overlay masks on the original image
// need source-space pixels. Each mask becomes a full-size image_w x image_h
// bitmap (x = y = 0). Legacy policies sample nearest-neighbor; ULTRALYTICS
// removes floating symmetric padding and linearly resizes binary floats
// before their conversion to bool, matching supervision's extraction.
void unscale_masks(std::vector<SegMask>& masks,
                   const LetterboxInfo& info,
                   int image_w,
                   int image_h,
                   aicore_yolo_mask_policy policy = AICORE_YOLO_MASK_NEAREST);

// Restore a model-resolution depth map to the original image size, matching
// DepthPredictor's bilinear resize, letterbox crop, and final resize.
std::vector<float> restore_depth(const std::vector<float>& depth,
                                 int depth_w,
                                 int depth_h,
                                 const LetterboxInfo& info,
                                 int image_w,
                                 int image_h);

}  // namespace yolo
