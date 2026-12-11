// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include "aicore/tracking_capi.h"

namespace {
using Context =
        std::unique_ptr<aicore_tracking_ctx, decltype(&aicore_tracking_free)>;
Context context(const char* type) {
    aicore_tracking_config config{};
    if (aicore_tracking_config_init(type, &config))
        return {nullptr, aicore_tracking_free};
    return {aicore_tracking_create(&config), aicore_tracking_free};
}
struct Result : aicore_tracking_result {
    Result() : aicore_tracking_result{} {}
    ~Result() { aicore_tracking_result_free(this); }
};
aicore_tracking_input input(const aicore_tracking_detection* d, size_t count) {
    return {sizeof(aicore_tracking_input),
            AICORE_TRACKING_ABI_VERSION,
            d,
            count,
            nullptr,
            0,
            nullptr,
            nullptr,
            0,
            0,
            123,
            456};
}
aicore_tracking_detection detection(float x = 40, int idx = 0) {
    return {x, 40, 20, 20, -10, .95f, 3, idx};
}
struct ReferenceFrame {
    std::vector<aicore_tracking_detection> detections;
    std::vector<aicore_tracking_box> expected;
};
#include "tracking_state_reference.inc"

TEST(TrackingCapi, FrozenOriginalObbStateSequence) {
    aicore_tracking_config config{};
    ASSERT_EQ(aicore_tracking_config_init("botsort", &config), 0);
    // Frozen yolov8n_obb_botsort.yaml; the YOLO11 recipe uses the same values.
    config.track_high_thresh = .5f;
    config.track_low_thresh = .1f;
    config.new_track_thresh = .6f;
    config.track_buffer = 30;
    config.match_thresh = .8f;
    config.fuse_score = 1;
    config.proximity_thresh = .5f;
    config.appearance_thresh = .25f;
    config.with_reid = 0;
    Context ctx{aicore_tracking_create(&config), aicore_tracking_free};
    ASSERT_TRUE(ctx);
    double geometry = 0, angle = 0, score = 0;
    size_t rows = 0, identities = 0;
    uint64_t hash = 14695981039346656037ull;
    for (const auto& frame : state_reference) {
        if (frame.detections.empty()) continue;
        auto in = input(frame.detections.data(), frame.detections.size());
        Result out;
        ASSERT_EQ(aicore_tracking_update(ctx.get(), &in, &out), 0);
        ASSERT_EQ(out.count, frame.expected.size());
        for (size_t i = 0; i < out.count; ++i) {
            const auto &a = out.boxes[i], &b = frame.expected[i];
            const auto &d = a.detection, &e = b.detection;
            geometry = std::max(
                    geometry,
                    double(std::max({std::abs(d.cx - e.cx),
                                     std::abs(d.cy - e.cy), std::abs(d.w - e.w),
                                     std::abs(d.h - e.h)})));
            angle = std::max(angle, double(std::abs(d.angle - e.angle)));
            score = std::max(score, double(std::abs(d.score - e.score)));
            identities += a.track_id != b.track_id ||
                          d.class_id != e.class_id || d.idx != e.idx;
            for (const float value : {d.cx, d.cy, d.w, d.h, d.angle, d.score})
                for (const char c : std::to_string(value))
                    hash = (hash ^ static_cast<uint8_t>(c)) * 1099511628211ull;
            ++rows;
        }
    }
    EXPECT_LE(geometry, .005);
    EXPECT_LE(angle, 1e-5);
    EXPECT_LE(score, .0005);
    EXPECT_EQ(identities, 0u);
    ASSERT_GT(rows, 0u);
    std::cout << std::setprecision(17)
              << "{\"max_geometry_error_px\":" << geometry
              << ",\"max_angle_error_rad\":" << angle
              << ",\"max_score_error\":" << score
              << ",\"identity_mismatches\":" << identities
              << ",\"reference_frames\":" << state_reference.size()
              << ",\"compared_rows\":" << rows << ",\"output_hash\":\"" << hash
              << "\"}" << std::endl;
}
TEST(TrackingCapi, IndependentContextsOwnIdsAndResults) {
    EXPECT_EQ(aicore_tracking_abi_version(), AICORE_TRACKING_ABI_VERSION);
    EXPECT_FALSE(aicore_tracking_is_ready(nullptr));
    for (const auto* type : {"bytetrack", "botsort", "ocsort", "deepocsort",
                             "fasttrack", "tracktrack"}) {
        auto a = context(type), b = context(type);
        ASSERT_TRUE(a);
        ASSERT_TRUE(b);
        EXPECT_TRUE(aicore_tracking_is_ready(a.get()));
        auto d = detection();
        auto in = input(&d, 1);
        Result first, second;
        ASSERT_EQ(aicore_tracking_update(a.get(), &in, &first), 0) << type;
        ASSERT_EQ(aicore_tracking_update(b.get(), &in, &second), 0) << type;
        ASSERT_EQ(first.count, 1u);
        ASSERT_EQ(second.count, 1u);
        EXPECT_EQ(first.boxes[0].track_id, 1);
        EXPECT_EQ(second.boxes[0].track_id, 1);
        EXPECT_EQ(first.source_id, 123u);
        EXPECT_EQ(first.generation, 456u);
        EXPECT_EQ(first.timings.valid_fields,
                  AICORE_TIMING_PREPROCESS | AICORE_TIMING_POSTPROCESS |
                          AICORE_TIMING_E2E);
        EXPECT_EQ(aicore_tracking_reset(b.get()), 0);
        std::array<aicore_tracking_detection, 2> rows{detection(),
                                                      detection(100, 1)};
        in = input(rows.data(), rows.size());
        for (int i = 0; i < 4; ++i) {
            Result out;
            ASSERT_EQ(aicore_tracking_update(a.get(), &in, &out), 0);
            if (i == 3) {
                ASSERT_EQ(out.count, 2u);
                EXPECT_EQ(out.boxes[1].track_id, 2);
            }
        }
        a.reset();
        b.reset();
        EXPECT_FLOAT_EQ(first.boxes[0].detection.cx, 40);
        EXPECT_EQ(first.boxes[0].track_id, 1);
    }
}
TEST(TrackingCapi, InvalidInputDoesNotAdvanceAndCancelRequiresReset) {
    auto ctx = context("bytetrack");
    ASSERT_TRUE(ctx);
    auto d = detection();
    auto in = input(&d, 1);
    Result first;
    in.abi_version = 0;
    EXPECT_EQ(aicore_tracking_update(ctx.get(), &in, &first), -1);
    in.abi_version = AICORE_TRACKING_ABI_VERSION;
    d.cx = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(aicore_tracking_update(ctx.get(), &in, &first), -1);
    d = detection();
    d.h = 0;
    EXPECT_EQ(aicore_tracking_update(ctx.get(), &in, &first), -1);
    d = detection();
    ASSERT_EQ(aicore_tracking_update(ctx.get(), &in, &first), 0);
    ASSERT_EQ(first.count, 1u);
    EXPECT_EQ(first.boxes[0].track_id, 1);
    aicore_tracking_cancel(ctx.get());
    Result out;
    EXPECT_EQ(aicore_tracking_update(ctx.get(), &in, &out), -2);
    EXPECT_EQ(out.count, 0u);
    EXPECT_EQ(aicore_tracking_update(ctx.get(), &in, &out), -2);
    EXPECT_EQ(aicore_tracking_reset(ctx.get()), 0);
    EXPECT_EQ(aicore_tracking_update(ctx.get(), &in, &out), 0);
    ASSERT_EQ(out.count, 1u);
    EXPECT_EQ(out.boxes[0].track_id, 1);
    in = input(nullptr, 0);
    Result empty;
    EXPECT_EQ(aicore_tracking_update(ctx.get(), &in, &empty), 0);
    EXPECT_EQ(empty.count, 0u);
}
TEST(TrackingCapi, ConfigAndStridedImageValidation) {
    aicore_tracking_config config{};
    EXPECT_NE(aicore_tracking_config_init("unknown", &config), 0);
    ASSERT_EQ(aicore_tracking_config_init("botsort", &config), 0);
    config.struct_size = 0;
    EXPECT_EQ(aicore_tracking_create(&config), nullptr);
    ASSERT_EQ(aicore_tracking_config_init("botsort", &config), 0);
    config.reduce_step = 0;
    EXPECT_EQ(aicore_tracking_create(&config), nullptr);
    auto ctx = context("botsort");
    ASSERT_TRUE(ctx);
    std::array<uint8_t, 96 * 64 * 4> storage{};
    aicore_image_view image{storage.data(), 63, 96, 64 * 4, AICORE_IMAGE_BGRA8};
    auto d = detection();
    auto in = input(&d, 1);
    in.image = &image;
    Result out;
    ASSERT_EQ(aicore_tracking_update(ctx.get(), &in, &out), 0);
    image.row_stride_bytes = 1;
    Result invalid;
    EXPECT_EQ(aicore_tracking_update(ctx.get(), &in, &invalid), -1);
    image.row_stride_bytes = SIZE_MAX;
    EXPECT_EQ(aicore_tracking_update(ctx.get(), &in, &invalid), -1);
}
}  // namespace
