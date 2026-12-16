// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Whitebox test for yolo::unscale_masks(): remapping instance masks from
// the letterbox-canvas space back to the source image space. No GGUF assets
// needed — pure geometry. Catches regressions in the canvas -> source
// mapping (padding offset / scale) that would silently misplace the segment
// tint on the original image.

#include <gtest/gtest.h>

#include <vector>

#include "tasks/yolo/yolo_image.hpp"
#include "tasks/yolo/yolo_postprocess.hpp"

namespace {

TEST(YoloDetection, ClassFilterPreservesSourceTopKAndNmsOrder) {
    yolo::ModelMeta meta;
    meta.task = "detect";
    meta.nc = 2;
    meta.reg_max = 1;
    // Two independent anchors, first owned by class 0, second by class 1.
    const std::vector<float> raw{1, 1, 1, 1, 1, 1, 1, 1, 4, -4, -4, 3};
    const float anchors[]{2, 2, 8, 8}, strides[]{1, 1};
    yolo::PostprocConfig cfg;
    cfg.max_det = 1;
    cfg.class_filter = {1};
    auto selected = yolo::postprocess(raw, 6, 2, meta, anchors, strides, cfg);
    ASSERT_EQ(selected.size(), 1u);
    EXPECT_EQ(selected[0].class_id, 1);
    meta.end2end = true;
    EXPECT_TRUE(
            yolo::postprocess(raw, 6, 2, meta, anchors, strides, cfg).empty());
    cfg.class_filter.clear();
    selected = yolo::postprocess(raw, 6, 2, meta, anchors, strides, cfg);
    ASSERT_EQ(selected.size(), 1u);
    EXPECT_EQ(selected[0].class_id, 0);
}

TEST(YoloClassification, ResizesWholeImageBeforeImageNetNormalization) {
    for (const bool portrait : {false, true}) {
        const int width = portrait ? 3 : 5, height = portrait ? 5 : 3;
        for (const int channels : {1, 3, 4}) {
            for (const bool bgr : {false, true}) {
                const size_t stride = width * channels + 7;
                std::vector<uint8_t> pixels(stride * height, 255);
                for (int y = 0; y < height; ++y) {
                    for (int x = 0; x < width; ++x) {
                        for (int c = 0; c < std::min(channels, 3); ++c) {
                            const int rgb = bgr && channels != 1 ? 2 - c : c;
                            pixels[y * stride + x * channels + c] =
                                    y * 40 + x * 20 + rgb * 3;
                        }
                    }
                }
                const yolo::Image image{width,  height,   pixels.data(),
                                        stride, channels, bgr};
                std::vector<float> result;
                yolo::classify_preprocess(
                        image, 2, result,
                        yolo::ClassificationPreprocess::ResizeImageNet);
                ASSERT_EQ(result.size(), 12u);
                // Independent cv2.INTER_LINEAR fixture: full 5x3 or 3x5 input.
                const int resized[]{portrait ? 35 : 25, portrait ? 65 : 75,
                                    portrait ? 135 : 85, portrait ? 165 : 135};
                constexpr double mean[]{0.485, 0.456, 0.406};
                constexpr double std[]{0.229, 0.224, 0.225};
                for (int c = 0; c < 3; ++c) {
                    for (int i = 0; i < 4; ++i) {
                        const int pixel =
                                resized[i] + (channels == 1 ? 0 : c * 3);
                        EXPECT_FLOAT_EQ(result[c * 4 + i],
                                        (pixel / 255.0 - mean[c]) / std[c]);
                    }
                }
            }
        }
    }
}

TEST(YoloClassification, CropsOriginalPixelsBeforeLinearResize) {
    for (const bool portrait : {false, true}) {
        const int width = portrait ? 3 : 5, height = portrait ? 5 : 3;
        for (const int channels : {1, 3, 4}) {
            for (const bool bgr : {false, true}) {
                const size_t stride = width * channels + 7;
                std::vector<uint8_t> pixels(stride * height, 255);
                for (int y = 0; y < height; ++y) {
                    for (int x = 0; x < width; ++x) {
                        for (int c = 0; c < std::min(channels, 3); ++c) {
                            const int rgb = bgr && channels != 1 ? 2 - c : c;
                            pixels[y * stride + x * channels + c] =
                                    y * 40 + x * 20 + rgb * 3;
                        }
                    }
                }
                const yolo::Image image{width,  height,   pixels.data(),
                                        stride, channels, bgr};
                std::vector<float> result;
                yolo::classify_preprocess(
                        image, 2, result,
                        yolo::ClassificationPreprocess::CropResize);
                ASSERT_EQ(result.size(), 12u);
                // cv2.INTER_LINEAR on the original central 3x3 crop.
                for (int c = 0; c < 3; ++c) {
                    for (int y = 0; y < 2; ++y) {
                        for (int x = 0; x < 2; ++x) {
                            const int expected = (portrait ? 55 : 35) + y * 60 +
                                                 x * 30 +
                                                 (channels == 1 ? 0 : c * 3);
                            EXPECT_FLOAT_EQ(result[c * 4 + y * 2 + x],
                                            expected / 255.0f);
                        }
                    }
                }
            }
        }
    }
}

TEST(YoloObbGeometry, DecodesDflDistancesAndDeclaredAngleEncoding) {
    yolo::ModelMeta meta;
    meta.task = "obb";
    meta.nc = 1;
    meta.reg_max = 2;
    meta.ne = 1;
    meta.angle_logits = true;
    const std::vector<float> raw{0, 0, 0, 0, 0, 0, 0, 0, 10, 0};
    const float anchors[]{2.5f, 3.5f}, strides[]{8};
    const auto boxes = yolo::postprocess_obb(raw, 10, 1, meta, anchors, strides,
                                             yolo::PostprocConfig{});
    ASSERT_EQ(boxes.size(), 1u);
    EXPECT_FLOAT_EQ(boxes[0].cx, 20);
    EXPECT_FLOAT_EQ(boxes[0].cy, 28);
    EXPECT_FLOAT_EQ(boxes[0].w, 8);
    EXPECT_FLOAT_EQ(boxes[0].h, 8);
    EXPECT_NEAR(boxes[0].angle, 0.7853981634f, 1e-6f);
}

TEST(YoloObbGeometry, RotatedSuppressionIncludesSuppressedHigherScoreBoxes) {
    yolo::ModelMeta meta;
    meta.task = "obb";
    meta.nc = 1;
    meta.reg_max = meta.ne = 1;
    // Equal 2x2 boxes at x=0,1,2. A overlaps B, B overlaps C, A does not
    // overlap C above the threshold. Upstream's upper triangle keeps only A.
    const std::vector<float> raw{1, 1, 1, 1, 1, 1, 1, 1, 1,
                                 1, 1, 1, 3, 2, 1, 0, 0, 0};
    const float anchors[]{0, 0, 1, 0, 2, 0}, strides[]{1, 1, 1};
    yolo::PostprocConfig config;
    config.iou_thres = 0.3f;
    for (const bool end2end : {false, true}) {
        meta.end2end = end2end;
        const auto boxes = yolo::postprocess_obb(raw, 6, 3, meta, anchors,
                                                 strides, config);
        ASSERT_EQ(boxes.size(), end2end ? 3u : 1u);
        EXPECT_EQ(boxes[0].anchor, 0);
        EXPECT_FLOAT_EQ(boxes[0].w, 2);
        EXPECT_FLOAT_EQ(boxes[0].angle, 0);
    }
}

TEST(YoloObbGeometry, CslUsesOriginalGreedyNmsAndPolygonOrder) {
    yolo::ModelMeta meta;
    meta.task = "obb";
    meta.nc = 2;
    meta.ne = 180;
    meta.reg_max = 1;
    meta.anchors_per_cell = meta.nl = 3;
    meta.strides = {8, 16, 32};
    meta.anchor_wh = {10, 6,  10, 6,  10, 6,  10, 6,  10,
                      6,  10, 6,  10, 6,  10, 6,  10, 6};
    constexpr int na = 9, no = 187;
    std::vector<float> raw(no * na, -30);
    float anchors[na * 2]{}, strides[na]{8, 8, 8, 16, 16, 16, 32, 32, 32};
    for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < 4; ++c) raw[c * na + i] = 0;
        raw[4 * na + i] = 30;
        raw[(5 + (i == 1)) * na + i] = 3.0f - i;
        const int bin = i == 0 ? 0 : i == 1 ? 90 : 179;
        raw[(7 + bin) * na + i] = 30;
        anchors[2 * i] = (100.0f + 5 * i) / 8;
        anchors[2 * i + 1] = 100.0f / 8;
    }
    yolo::PostprocConfig cfg;
    cfg.max_det = 9;
    cfg.iou_thres = .3f;
    const auto boxes =
            yolo::postprocess_obb(raw, no, na, meta, anchors, strides, cfg);
    // Pinned YOLOv5OBB + OpenCV: B is suppressed even across classes;
    // suppressed B cannot suppress C. predict_shapes reverses retained rows.
    ASSERT_EQ(boxes.size(), 2u);
    EXPECT_EQ(boxes[0].anchor, 2);
    EXPECT_EQ(boxes[1].anchor, 0);
    EXPECT_FLOAT_EQ(boxes[0].cx, 110);
    EXPECT_FLOAT_EQ(boxes[1].cx, 100);
    EXPECT_FLOAT_EQ(boxes[0].w, 6);
    EXPECT_FLOAT_EQ(boxes[0].h, 10);
    EXPECT_NEAR(boxes[0].angle, 0.01745329252f, 1e-6f);
    EXPECT_NEAR(boxes[1].angle, 3.14159265359f, 1e-6f);

    // Source NMS treats full containment as overlap one, rather than .04.
    meta.anchor_wh = {10, 10, 2, 2,  10, 6,  10, 6,  10,
                      6,  10, 6, 10, 6,  10, 6,  10, 6};
    anchors[2] = anchors[0];
    raw[4 * na + 2] = -30;
    const auto contained =
            yolo::postprocess_obb(raw, no, na, meta, anchors, strides, cfg);
    ASSERT_EQ(contained.size(), 1u);
    EXPECT_EQ(contained[0].anchor, 0);

    // F32 sigmoid saturation makes classes and angle bins tie. The source
    // argmax chooses the first probability even when its logit is smaller.
    raw[5 * na] = raw[7 * na] = 20;
    raw[6 * na] = raw[8 * na] = 30;
    raw[4 * na + 1] = -30;
    const auto tied =
            yolo::postprocess_obb(raw, no, na, meta, anchors, strides, cfg);
    ASSERT_EQ(tied.size(), 1u);
    EXPECT_EQ(tied[0].class_id, 0);
    EXPECT_NEAR(tied[0].angle, 3.14159265359f, 1e-6f);
}

TEST(YoloPoseGeometry, DecodesDeclaredCoordinateScaleIndependentlyOfNms) {
    yolo::ModelMeta meta;
    meta.nc = 1;
    meta.reg_max = 1;
    meta.nk = meta.kpt_ndim = 3;
    EXPECT_EQ(meta.kpt_scale, 1);
    const std::vector<float> raw{1, 2, 3, 4, 10, 1.25f, 2.5f, 0};
    const float anchors[]{2.5f, 3.5f}, strides[]{8};
    yolo::PostprocConfig config;
    for (const bool end2end : {false, true}) {
        meta.end2end = end2end;
        for (const int scale : {1, 2}) {
            meta.kpt_scale = scale;
            const auto poses = yolo::postprocess_pose(raw, 8, 1, meta, anchors,
                                                      strides, config);
            ASSERT_EQ(poses.size(), 1u);
            ASSERT_EQ(poses[0].kpts.size(), 3u);
            EXPECT_FLOAT_EQ(poses[0].kpts[0], scale == 1 ? 30.0f : 36.0f);
            EXPECT_FLOAT_EQ(poses[0].kpts[1], scale == 1 ? 48.0f : 64.0f);
            EXPECT_FLOAT_EQ(poses[0].kpts[2], 0.5f);
        }
    }
}

TEST(YoloPoseGeometry, PreservesVisibilityAndClipsToSourceImage) {
    yolo::PoseDetection pose;
    pose.det = {-10.0f, 10.0f, 250.0f, 170.0f, 0.9f, 0};
    pose.kpts = {30.0f, 50.0f, 0.75f, -10.0f, 170.0f, 0.25f};
    std::vector<yolo::PoseDetection> poses{pose};
    yolo::LetterboxInfo info{2.0f, 10, 20, 200, 100, 220, 140};
    yolo::unscale_pose(poses, info, 3, 100, 50);

    EXPECT_EQ(poses[0].kpts,
              (std::vector<float>{10.0f, 15.0f, 0.75f, 0.0f, 50.0f, 0.25f}));
    EXPECT_FLOAT_EQ(poses[0].det.x1, 0.0f);
    EXPECT_FLOAT_EQ(poses[0].det.y1, 0.0f);
    EXPECT_FLOAT_EQ(poses[0].det.x2, 100.0f);
    EXPECT_FLOAT_EQ(poses[0].det.y2, 50.0f);
}

TEST(YoloPoseGeometry, UsesTwoDimensionalKeypointsWithoutVisibility) {
    yolo::PoseDetection pose;
    pose.kpts = {30.0f, 50.0f, 190.0f, 90.0f};
    std::vector<yolo::PoseDetection> poses{pose};
    yolo::LetterboxInfo info{2.0f, 10, 20, 200, 100, 220, 140};
    yolo::unscale_pose(poses, info, 2, 100, 50);

    EXPECT_EQ(poses[0].kpts, (std::vector<float>{10.0f, 15.0f, 90.0f, 35.0f}));
}

TEST(YoloPoseGeometry, FaceUsesContinuousPaddingEvenRoundingAndSourceOrder) {
    // Upstream 192x320 canvas over a 200x101 image: continuous y pad is
    // 15.2, while the resized raster has 15 integer top-padding pixels.
    yolo::PoseDetection first, second;
    first.det = {4.0f, 19.2f, 400.0f, 190.0f, 0.9f, 0};
    first.kpts = {4.0f, 19.2f, -1.0f, 400.0f};
    second.det = {12.0f, 27.2f, 20.0f, 35.2f, 0.8f, 0};
    second.kpts = {12.0f, 27.2f};
    std::vector<yolo::PoseDetection> poses{first, second};
    const yolo::LetterboxInfo info{1.6f, 0, 15, 320, 162, 320, 192};
    yolo::unscale_pose(poses, info, 2, 200, 101, true);
    EXPECT_FLOAT_EQ(poses[0].det.score, 0.8f);
    EXPECT_FLOAT_EQ(poses[0].det.x1, 8.0f);
    EXPECT_FLOAT_EQ(poses[0].det.x2, 12.0f);
    // The float32 representation of 19.2 yields 2.5000005 after unscaling,
    // so the pinned NumPy function rounds its y coordinate upward.
    EXPECT_EQ(poses[1].kpts, (std::vector<float>{2, 3, 0, 101}));
    EXPECT_FLOAT_EQ(poses[1].det.x2, 200.0f);
    EXPECT_FLOAT_EQ(poses[1].det.y2, 101.0f);
}

// Source pixel (x, y) -> canvas window coordinate, mirroring the sampling
// convention of unscale_masks (nearest, floor((p + 0.5) * scale - 0.5) + pad
// minus the window origin).
int canvasCoord(int p, float scale, int pad, int winOrigin) {
    return static_cast<int>((p + 0.5f) * scale - 0.5f) + pad - winOrigin;
}

TEST(YoloMaskGeometry, MapsExactDoubleScaleWithoutPadding) {
    // Exact 2x upscale, no padding: canvas 640x640 over a 320x320 source.
    // Canvas window (100..140, 50..90) must land on source (50..70, 25..45).
    yolo::SegMask mask;
    mask.x = 100;
    mask.y = 50;
    mask.w = 40;
    mask.h = 40;
    mask.bits.assign(static_cast<size_t>(mask.w) * mask.h, 1);
    std::vector<yolo::SegMask> masks{mask};
    yolo::LetterboxInfo info{2.0f, 0, 0, 320, 320, 640, 640};
    yolo::unscale_masks(masks, info, 320, 320);

    ASSERT_EQ(masks.size(), 1);
    ASSERT_TRUE(masks[0].w == 320 && masks[0].h == 320);
    ASSERT_TRUE(masks[0].x == 0 && masks[0].y == 0);
    ASSERT_EQ(masks[0].bits.size(), 320 * 320);
    ASSERT_EQ(masks[0].bits[25 * 320 + 50], 1);  // window top-left
    ASSERT_EQ(masks[0].bits[44 * 320 + 69], 1);  // window bottom-right
    ASSERT_EQ(masks[0].bits[24 * 320 + 50], 0);  // one row above the window
    ASSERT_EQ(masks[0].bits[45 * 320 + 50], 0);  // one row below
    ASSERT_EQ(masks[0].bits[25 * 320 + 49], 0);  // one column left
    ASSERT_EQ(masks[0].bits[25 * 320 + 70], 0);  // one column right
    ASSERT_EQ(masks[0].bits[0], 0);
    ASSERT_EQ(masks[0].bits[319 * 320 + 319], 0);
}

TEST(YoloMaskGeometry, RemovesVerticalLetterboxPadding) {
    // Letterbox with vertical padding: source 640x427, scale 1.2, canvas
    // 768x768 with pad_h = 128 (pad_w = 0). A canvas window fully inside the
    // padded area must land at the same offset in the source image.
    yolo::SegMask mask;
    mask.x = 0;
    mask.y = 128 + 50;  // 50 canvas rows below the padded top edge
    mask.w = 200;
    mask.h = 200;
    mask.bits.assign(static_cast<size_t>(mask.w) * mask.h, 1);
    std::vector<yolo::SegMask> masks{mask};
    yolo::LetterboxInfo info{1.2f, 0, 128, 768, 512, 768, 768};
    yolo::unscale_masks(masks, info, 640, 427);

    ASSERT_EQ(masks.size(), 1u);
    ASSERT_TRUE(masks[0].w == 640 && masks[0].h == 427);
    ASSERT_TRUE(masks[0].x == 0 && masks[0].y == 0);
    ASSERT_EQ(masks[0].bits.size(), 640u * 427);
    // Window interior must be set, boundaries follow the nearest-neighbor
    // convention of unscale_masks itself. The window sits 50 canvas rows
    // below the padded top edge, i.e. source rows [42, 209) (50 / 1.2).
    const int yTop = [&]() {
        for (int y = 0; y < 427; ++y) {
            if (canvasCoord(y, 1.2f, 128, mask.y) >= 0) return y;
        }
        return 427;
    }();
    const int yBottom = [&]() {
        for (int y = 426; y >= 0; --y) {
            if (canvasCoord(y, 1.2f, 128, mask.y) < mask.h) return y;
        }
        return -1;
    }();
    const int xRight = [&]() {
        for (int x = 639; x >= 0; --x) {
            if (canvasCoord(x, 1.2f, 0, mask.x) < mask.w) return x;
        }
        return -1;
    }();
    ASSERT_EQ(yTop, 42);
    ASSERT_EQ(yBottom, 208);
    ASSERT_EQ(xRight, 166);
    const int yMid = (yTop + yBottom) / 2;
    const int xMid = 80;
    ASSERT_EQ(masks[0].bits[yMid * 640 + xMid], 1);     // interior
    ASSERT_EQ(masks[0].bits[yTop * 640 + xMid], 1);     // top edge inside
    ASSERT_EQ(masks[0].bits[yBottom * 640 + xMid], 1);  // bottom edge inside
    if (yTop > 0) ASSERT_EQ(masks[0].bits[(yTop - 1) * 640 + xMid], 0);
    if (yBottom < 426) ASSERT_EQ(masks[0].bits[(yBottom + 1) * 640 + xMid], 0);
    ASSERT_EQ(masks[0].bits[yMid * 640 + 0], 1);  // x starts at the left
    ASSERT_EQ(masks[0].bits[yMid * 640 + xRight], 1);
    if (xRight < 639) ASSERT_EQ(masks[0].bits[yMid * 640 + xRight + 1], 0);
    ASSERT_EQ(masks[0].bits[0], 0);                // padded top rows -> nothing
    ASSERT_EQ(masks[0].bits[426 * 640 + 639], 0);  // outside the window
}

TEST(YoloMaskGeometry, LeavesDegenerateMasksUntouched) {
    // Degenerate inputs must not crash and leave the mask untouched.
    yolo::SegMask empty;  // w = h = 0
    std::vector<yolo::SegMask> masks{empty};
    yolo::LetterboxInfo info{1.0f, 0, 0, 8, 8, 8, 8};
    yolo::unscale_masks(masks, info, 8, 8);
    ASSERT_EQ(masks.size(), 1u);
    ASSERT_TRUE(masks[0].w == 0 && masks[0].h == 0);
    yolo::unscale_masks(masks, info, 0, 8);  // invalid source dims
    ASSERT_EQ(masks.size(), 1u);
    ASSERT_TRUE(masks[0].w == 0 && masks[0].h == 0);
}

TEST(YoloMaskGeometry, MatchesOpenCvFixedPointInterpolation) {
    // Catches float interpolation with +0.5 rounding replacing the OpenCV 8U
    // fixed-point path.
    // Independent cv2.INTER_LINEAR reference: 3x2 RGB -> 5x3; the middle row
    // contains half-integers.
    const uint8_t source[] = {10, 20, 30, 40, 50, 60, 70, 80, 90,
                              11, 21, 31, 41, 51, 61, 71, 81, 91};
    const uint8_t expected[] = {10, 20, 30, 22, 32, 42, 40, 50, 60, 58, 68, 78,
                                70, 80, 90, 11, 21, 31, 22, 32, 42, 41, 51, 61,
                                59, 69, 79, 71, 81, 91, 11, 21, 31, 23, 33, 43,
                                41, 51, 61, 59, 69, 79, 71, 81, 91};
    yolo::LetterboxInfo info;
    std::vector<float> canvas;
    yolo::letterbox_image(yolo::Image{3, 2, source}, 5, 5, info, canvas);
    ASSERT_TRUE(info.new_w == 5 && info.new_h == 3);
    ASSERT_TRUE(info.pad_w == 0 && info.pad_h == 1);
    ASSERT_TRUE(info.imgsz_w == 5 && info.imgsz_h == 5);
    ASSERT_EQ(canvas.size(), 75);
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < 5; ++y) {
            for (int x = 0; x < 5; ++x) {
                const uint8_t value =
                        y == 0 || y == 4 ? 114
                                         : expected[((y - 1) * 5 + x) * 3 + c];
                ASSERT_EQ(canvas[c * 25 + y * 5 + x], value / 255.0f);
            }
        }
    }
}

TEST(YoloMaskGeometry, PreservesRectangularTargetAndAutoPadding) {
    const std::vector<uint8_t> source(64 * 32 * 3, 255);
    for (bool automatic : {false, true}) {
        yolo::LetterboxInfo info;
        std::vector<float> canvas;
        yolo::letterbox_image(yolo::Image{64, 32, source.data()}, 320, 192,
                              info, canvas, automatic);
        const int height = automatic ? 160 : 192;
        EXPECT_EQ(info.new_w, 320);
        EXPECT_EQ(info.new_h, 160);
        EXPECT_EQ(info.imgsz_w, 320);
        EXPECT_EQ(info.imgsz_h, height);
        EXPECT_EQ(info.pad_w, 0);
        EXPECT_EQ(info.pad_h, automatic ? 0 : 16);
        EXPECT_EQ(info.scale, 5.0f);
        ASSERT_EQ(canvas.size(), size_t(3 * 320 * height));
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < 320; ++x)
                    EXPECT_EQ(canvas[(c * height + y) * 320 + x],
                              y < info.pad_h || y >= info.pad_h + 160
                                      ? 114.0f / 255.0f
                                      : 1.0f);
    }
}

TEST(YoloMaskGeometry, HonorsStrideAndImageChannelFormats) {
    constexpr int w = 3;
    constexpr int h = 2;
    const uint8_t packed[w * h * 3] = {10, 20, 30, 40, 50, 60, 70, 80, 90,
                                       11, 21, 31, 41, 51, 61, 71, 81, 91};
    const uint8_t padded[h * 12] = {10, 20, 30, 40, 50, 60, 70, 80,
                                    90, 1,  2,  3,  11, 21, 31, 41,
                                    51, 61, 71, 81, 91, 4,  5,  6};
    const uint8_t rgba[w * h * 4] = {10, 20, 30, 255, 40, 50, 60, 0,
                                     70, 80, 90, 127, 11, 21, 31, 1,
                                     41, 51, 61, 2,   71, 81, 91, 3};
    const uint8_t bgr[w * h * 3] = {30, 20, 10, 60, 50, 40, 90, 80, 70,
                                    31, 21, 11, 61, 51, 41, 91, 81, 71};
    const uint8_t bgra[w * h * 4] = {30, 20, 10, 255, 60, 50, 40, 0,
                                     90, 80, 70, 127, 31, 21, 11, 1,
                                     61, 51, 41, 2,   91, 81, 71, 3};

    yolo::LetterboxInfo packedInfo, paddedInfo, rgbaInfo, bgrInfo, bgraInfo;
    std::vector<float> packedOut, paddedOut, rgbaOut, bgrOut, bgraOut;
    yolo::letterbox_image(yolo::Image{w, h, packed, w * 3, 3}, 32, 32,
                          packedInfo, packedOut);
    yolo::letterbox_image(yolo::Image{w, h, padded, 12, 3}, 32, 32, paddedInfo,
                          paddedOut);
    yolo::letterbox_image(yolo::Image{w, h, rgba, w * 4, 4}, 32, 32, rgbaInfo,
                          rgbaOut);
    yolo::letterbox_image(yolo::Image{w, h, bgr, w * 3, 3, true}, 32, 32,
                          bgrInfo, bgrOut);
    yolo::letterbox_image(yolo::Image{w, h, bgra, w * 4, 4, true}, 32, 32,
                          bgraInfo, bgraOut);
    ASSERT_EQ(packedOut, paddedOut);
    ASSERT_EQ(packedOut, rgbaOut);
    ASSERT_EQ(packedOut, bgrOut);
    ASSERT_EQ(packedOut, bgraOut);

    std::vector<float> packedCls, paddedCls, rgbaCls, bgrCls, bgraCls;
    yolo::classify_preprocess(yolo::Image{w, h, packed, w * 3, 3}, 2,
                              packedCls);
    yolo::classify_preprocess(yolo::Image{w, h, padded, 12, 3}, 2, paddedCls);
    yolo::classify_preprocess(yolo::Image{w, h, rgba, w * 4, 4}, 2, rgbaCls);
    yolo::classify_preprocess(yolo::Image{w, h, bgr, w * 3, 3, true}, 2,
                              bgrCls);
    yolo::classify_preprocess(yolo::Image{w, h, bgra, w * 4, 4, true}, 2,
                              bgraCls);
    ASSERT_EQ(packedCls, paddedCls);
    ASSERT_EQ(packedCls, rgbaCls);
    ASSERT_EQ(packedCls, bgrCls);
    ASSERT_EQ(packedCls, bgraCls);

    const uint8_t gray[w * h] = {10, 40, 70, 11, 41, 71};
    const uint8_t grayRgb[w * h * 3] = {10, 10, 10, 40, 40, 40, 70, 70, 70,
                                        11, 11, 11, 41, 41, 41, 71, 71, 71};
    std::vector<float> grayOut, grayRgbOut;
    yolo::letterbox_image(yolo::Image{w, h, gray, w, 1}, 32, 32, packedInfo,
                          grayOut);
    yolo::letterbox_image(yolo::Image{w, h, grayRgb, w * 3, 3}, 32, 32,
                          paddedInfo, grayRgbOut);
    ASSERT_EQ(grayOut, grayRgbOut);
}

TEST(YoloMaskGeometry, UltralyticsMatchesOpenCvFloatMaskExtraction) {
    // Independent OpenCV float32 INTER_LINEAR goldens after the pinned
    // supervision crop. Includes odd padding and non-integer resize ratios.
    struct Fixture {
        int width, height, canvasWidth, canvasHeight;
        std::vector<const char*> pixels;
    };
    const Fixture fixtures[] = {
            {7,
             5,
             13,
             13,
             {"1010010", "0000000", "1010010", "1010010", "0000000"}},
            {5,
             7,
             13,
             13,
             {"00000", "10101", "10101", "00000", "10101", "00000", "10101"}},
            {11,
             7,
             17,
             13,
             {"11010010100", "11010010100", "11010010100", "11010010100",
              "00000000000", "11010010100", "00000000000"}},
            {6, 5, 13, 13, {"101010", "000000", "101010", "101010", "000000"}},
    };
    for (const auto& fixture : fixtures) {
        yolo::SegMask mask;
        mask.w = fixture.canvasWidth;
        mask.h = fixture.canvasHeight;
        mask.bits.assign(size_t(mask.w) * mask.h, 0);
        for (int y = 2; y < mask.h - 1; y += 3)
            for (int x = 1; x < mask.w - 1; x += 4)
                mask.bits[size_t(y) * mask.w + x] = 1;
        std::vector<yolo::SegMask> masks{mask};
        yolo::LetterboxInfo info{};
        info.imgsz_w = mask.w;
        info.imgsz_h = mask.h;
        yolo::unscale_masks(masks, info, fixture.width, fixture.height,
                            AICORE_YOLO_MASK_ULTRALYTICS);
        ASSERT_EQ(masks[0].bits.size(), size_t(fixture.width) * fixture.height);
        EXPECT_EQ(masks[0].x, 0);
        EXPECT_EQ(masks[0].y, 0);
        for (int y = 0; y < fixture.height; ++y)
            for (int x = 0; x < fixture.width; ++x)
                EXPECT_EQ(masks[0].bits[size_t(y) * fixture.width + x],
                          fixture.pixels[y][x] - '0')
                        << "source=" << fixture.width << "x" << fixture.height
                        << " x=" << x << " y=" << y;
    }
}

TEST(YoloMaskGeometry, UltralyticsPreservesInvalidMasks) {
    std::vector<yolo::SegMask> masks(2);
    masks[1].w = masks[1].h = 2;
    masks[1].bits = {1};
    yolo::LetterboxInfo info{1, 0, 0, 8, 8, 8, 8};
    yolo::unscale_masks(masks, info, 8, 8, AICORE_YOLO_MASK_ULTRALYTICS);
    EXPECT_TRUE(masks[0].bits.empty());
    EXPECT_EQ(masks[1].bits, (std::vector<uint8_t>{1}));
    EXPECT_EQ(masks[1].w, 2);
    EXPECT_EQ(masks[1].h, 2);
}

}  // namespace
