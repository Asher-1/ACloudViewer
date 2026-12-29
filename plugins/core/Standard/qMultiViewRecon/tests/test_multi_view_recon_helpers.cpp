// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Focused helper tests for qMultiViewRecon: the pure pose/depth->cloud math
// (no model load) and the catalog->variant mapping (gtest, same pattern as
// test_qyolo_helpers).

// MSVC hides M_PI behind _USE_MATH_DEFINES; the FoV test uses it.
#define _USE_MATH_DEFINES

#include <FileSystem.h>
#include <gtest/gtest.h>

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QSet>
#include <QTemporaryDir>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "MultiViewReconEvaluation.h"
#include "MultiViewReconGeometry.h"
#include "MultiViewReconLoopExport.h"
#include "MultiViewReconLoopFilter.h"
#include "MultiViewReconLoopSlam.h"
#include "MultiViewReconModelCatalog.h"
#include "MultiViewReconPi4Sampling.h"
#include "MultiViewReconReconstruction.h"
#include "MultiViewReconScene.h"
#include "MultiViewReconSceneExport.h"
#include "MultiViewReconWorker.h"
#include "aicore/runtime_capi.h"

#ifdef HAS_OPENCV_FACE_CAPTURE
#include <opencv2/videoio.hpp>
#endif
#include <zlib.h>

#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QTemporaryDir>

#include "MultiViewReconSceneMeta.h"

using namespace MultiViewReconGeometry;
using namespace MultiViewReconSceneExport;

TEST(QMultiViewReconGeometry, QuatIdentity) {
    const float q[4] = {0, 0, 0, 1};
    float R[9];
    quat_xyzw_to_mat3(q, R);
    const float I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int i = 0; i < 9; ++i) {
        ASSERT_NEAR(R[i], I[i], 1e-6f);
    }
}

TEST(QMultiViewReconGeometry, Quat90DegZ) {
    // +90 deg around Z (xyzw) -> X axis maps onto Y.
    const float s = std::sqrt(2.0f) / 2.0f;
    const float q[4] = {0, 0, s, s};
    float R[9];
    quat_xyzw_to_mat3(q, R);
    const float x[3] = {1, 0, 0};
    float y[3];
    for (int r = 0; r < 3; ++r) {
        y[r] = R[r * 3 + 0] * x[0] + R[r * 3 + 1] * x[1] + R[r * 3 + 2] * x[2];
    }
    ASSERT_NEAR(y[0], 0.0f, 1e-6f);
    ASSERT_NEAR(y[1], 1.0f, 1e-6f);
    ASSERT_NEAR(y[2], 0.0f, 1e-6f);
}

TEST(QMultiViewReconGeometry, FovIntrinsics) {
    // 90 deg horizontal FoV over a 100 px wide grid -> fx = (W/2)/tan(45deg)
    // = 50; cx/cy land in the grid center.
    float k[4];
    fov_to_intrinsics(1.0f, float(M_PI) / 2.0f, 100, 80, k);
    ASSERT_NEAR(k[0], 50.0f, 1e-4f);
    ASSERT_NEAR(k[2], 50.0f, 1e-5f);
    ASSERT_NEAR(k[3], 40.0f, 1e-5f);
}

TEST(QMultiViewReconGeometry, UnprojectIdentityCamera) {
    // Camera at the world origin: the image-center depth d unprojects to
    // (0, 0, d) in the world (identity w2c: world = R^T*(cam - T)).
    const float pose9[9] = {0, 0, 0, 0, 0, 0, 1, 1.0f, 1.0f};
    float R[9], t[3], k[4];
    pose_enc_to_w2c(pose9, R, t);
    fov_to_intrinsics(pose9[7], pose9[8], 100, 100, k);
    float world[3];
    unproject_depth_pixel(R, t, k, 50, 50, 2.0f, world);
    ASSERT_NEAR(world[0], 0.0f, 1e-5f);
    ASSERT_NEAR(world[1], 0.0f, 1e-5f);
    ASSERT_NEAR(world[2], 2.0f, 1e-5f);
}

TEST(QMultiViewReconGeometry, UnprojectInvertsW2c) {
    // 90-degree yaw (quat xyzw = (0, sin45, 0, cos45)) + translation.
    // The upstream pose_enc.py defines [R|T] as camera-from-world, so a
    // camera point is mapped by world = R^T * (cam - T).
    const float s45 = 0.70710678f;
    const float pose9[9] = {1, 2, 3, 0, s45, 0, s45, 1.0f, 1.0f};
    float R[9], t[3], k[4];
    pose_enc_to_w2c(pose9, R, t);
    fov_to_intrinsics(pose9[7], pose9[8], 100, 100, k);
    float world[3];
    unproject_depth_pixel(R, t, k, 50, 50, 2.0f, world);
    ASSERT_NEAR(world[0], 1.0f, 1e-4f);
    ASSERT_NEAR(world[1], -2.0f, 1e-4f);
    ASSERT_NEAR(world[2], -1.0f, 1e-4f);
}

TEST(QMultiViewReconGeometry, SigmoidExtremes) {
    ASSERT_FLOAT_EQ(sigmoid(0.0f), 0.5f);
    ASSERT_GT(sigmoid(100.0f), 0.99f);
    ASSERT_LT(sigmoid(-100.0f), 0.01f);
}

TEST(QMultiViewReconGeometry, ConfPriorityVoxelKeepsHighestConfidence) {
    // Points 0 and 1 share one 1 m voxel; the higher-confidence point 1
    // must survive regardless of its rank in the descending-confidence pass.
    float pts[] = {0.1f, 0.1f, 0.1f, 0.2f, 0.2f, 0.2f, 1.1f, 0.1f, 0.1f};
    unsigned char cols[] = {10, 0, 0, 20, 0, 0, 30, 0, 0};
    float conf[] = {1.0f, 3.0f, 2.0f};
    const size_t count = conf_priority_voxel(pts, cols, conf, 3, 1.0f);
    ASSERT_EQ(count, 2U);
    EXPECT_FLOAT_EQ(pts[0], 0.2f);
    EXPECT_EQ(cols[0], 20);
    EXPECT_FLOAT_EQ(pts[3], 1.1f);
    EXPECT_EQ(cols[3], 30);
}

TEST(QMultiViewReconGeometry, ConfPriorityVoxelReportsOriginalSurvivors) {
    float pts[] = {0.1f, 0.1f, 0.1f, 0.2f, 0.2f, 0.2f, 1.1f, 0.1f, 0.1f};
    unsigned char cols[] = {10, 0, 0, 20, 0, 0, 30, 0, 0};
    float conf[] = {1.0f, 3.0f, 2.0f};
    std::vector<size_t> survivors;
    const size_t count =
            conf_priority_voxel(pts, cols, conf, 3, 1.0f, &survivors);
    ASSERT_EQ(count, 2U);
    ASSERT_EQ(survivors.size(), 2U);
    EXPECT_EQ(survivors[0], 1U);
    EXPECT_EQ(survivors[1], 2U);
}

TEST(QMultiViewReconGeometry, C2wTransform) {
    // Pure translation: world = cam + t.
    const float pose16[16] = {1, 0, 0, 5, 0, 1, 0, -2, 0, 0, 1, 3, 0, 0, 0, 1};
    const float cam[3] = {1, 1, 1};
    float world[3];
    transform_by_c2w(pose16, cam, world);
    ASSERT_FLOAT_EQ(world[0], 6.0f);
    ASSERT_FLOAT_EQ(world[1], -1.0f);
    ASSERT_FLOAT_EQ(world[2], 4.0f);
}

TEST(QMultiViewReconCatalog, VariantMapping) {
    const auto models = MultiViewReconHelpers::catalogModels();
    if (models.isEmpty()) {
        GTEST_SKIP() << "AICore catalog unavailable in this build";
    }
    // Quantization layout mirrors the published HF repo (31 files): omega
    // family f16/q8_0/q6_K; pi4 f16/q8_0; mapanything f16/q8_0/q5_K; pi3x
    // and dust3r f16/q8_0/q6_K; pi3 f16/q8_0/q5_K; vggt-1b f16/q8_0; moge2
    // and moge3 f16/q8_0; loopmap f16/q8_0. No f32 row is published any more.
    EXPECT_EQ(models.size(), 31);
    const QStringList variants = MultiViewReconHelpers::catalogVariants();
    EXPECT_EQ(variants.size(), 12);
    // The catalog contract: first variant = the vggt-omega 512 accuracy
    // pick; its rows carry the "(recommended)" quant marker.
    EXPECT_EQ(variants.first(), QStringLiteral("vggt-omega-1b-512"));
    EXPECT_EQ(variants.at(3), QStringLiteral("pi4"));
    const auto omega = MultiViewReconHelpers::modelsForVariant(
            QStringLiteral("vggt-omega-1b-512"));
    EXPECT_EQ(omega.size(), 3);
    bool hasRecommended = false;
    for (const auto& m : omega) {
        if (m.quantNote.contains(QStringLiteral("(recommended)"))) {
            hasRecommended = true;
        }
    }
    EXPECT_TRUE(hasRecommended);
}

// Regression guard for the combo bug: displayName alone is constant across
// the quantization rows of one variant, so the display label MUST differ
// per row (it embeds the quant note) and the default row must be the
// recommended q8_0 pick.
TEST(QMultiViewReconCatalog, DisplayLabelsDistinguishQuantizations) {
    const auto models = MultiViewReconHelpers::catalogModels();
    if (models.isEmpty()) {
        GTEST_SKIP() << "AICore catalog unavailable in this build";
    }
    for (const auto& variant : MultiViewReconHelpers::catalogVariants()) {
        const auto rows = MultiViewReconHelpers::modelsForVariant(variant);
        ASSERT_GE(rows.size(), 2);
        QSet<QString> labels;
        QSet<QString> quants;
        for (const auto& m : rows) {
            const QString label = MultiViewReconHelpers::modelDisplayLabel(m);
            EXPECT_FALSE(label.isEmpty());
            // The label must carry row-level info beyond the variant-level
            // displayName (the exact bug: 4 identical combo items).
            EXPECT_TRUE(label.contains(m.quantNote))
                    << "label missing quant note: " << label.toStdString();
            labels.insert(label);
            for (const QString& q :
                 {QStringLiteral("f16"), QStringLiteral("f32"),
                  QStringLiteral("q8_0"), QStringLiteral("q6_K"),
                  QStringLiteral("q5_K")}) {
                if (m.filename.contains(q)) quants.insert(q);
            }
        }
        EXPECT_EQ(labels.size(), rows.size())
                << "indistinguishable combo labels for variant "
                << variant.toStdString();
        // Pin the exact per-variant set of the published HF repo — any
        // catalog drift (a retired file, an unpublished quantization) trips
        // this before a user hits a dead download URL.
        static const QHash<QString, QSet<QString>> expected = {
                {QStringLiteral("vggt-omega-1b-512"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0"),
                  QStringLiteral("q6_K")}},
                {QStringLiteral("vggt-omega-1b-416-reproduce"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0"),
                  QStringLiteral("q6_K")}},
                {QStringLiteral("vggt-omega-1b-256-text"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0"),
                  QStringLiteral("q6_K")}},
                {QStringLiteral("pi4"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0")}},
                {QStringLiteral("mapanything"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0"),
                  QStringLiteral("q5_K")}},
                {QStringLiteral("pi3x"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0"),
                  QStringLiteral("q6_K")}},
                {QStringLiteral("pi3"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0"),
                  QStringLiteral("q5_K")}},
                {QStringLiteral("vggt-1b"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0")}},
                {QStringLiteral("dust3r"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0"),
                  QStringLiteral("q6_K")}},
                {QStringLiteral("moge2"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0")}},
                {QStringLiteral("moge3"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0")}},
                {QStringLiteral("loopmap"),
                 {QStringLiteral("f16"), QStringLiteral("q8_0")}},
        };
        ASSERT_TRUE(expected.contains(variant))
                << "unknown variant in test table: " << variant.toStdString();
        EXPECT_EQ(quants, expected.value(variant))
                << "quantization layout drift for variant "
                << variant.toStdString();
    }
    // The catalog default row is a published filename with a recommended
    // (q8_0) quant note.
    const int def = MultiViewReconHelpers::defaultModelIndex();
    ASSERT_GE(def, 0);
    ASSERT_LT(def, models.size());
    EXPECT_TRUE(
            models[def].quantNote.contains(QStringLiteral("(recommended)")));
    EXPECT_TRUE(models[def].filename.contains(QStringLiteral("q8_0")));
}

// Official end-to-end pipeline parity contract (per-architecture demo
// defaults, verified against the upstream sources): the catalog must carry
// each family's official resize mode, confidence-filter semantics and
// default threshold — the dialog and the headless command seed from these
// rows, so any drift here silently changes the pipeline config.
TEST(QMultiViewReconCatalog, OfficialPipelineDefaults) {
    const auto models = MultiViewReconHelpers::catalogModels();
    if (models.isEmpty()) {
        GTEST_SKIP() << "AICore catalog unavailable in this build";
    }
    auto rowOf =
            [&](const QString& filename) -> const MultiViewReconModelEntry* {
        for (const auto& m : models)
            if (m.filename == filename) return &m;
        return nullptr;
    };
    struct Expectation {
        const char* filename;
        const char* variant;
        const char* resize;
        const char* filter;
        float minConf;
    };
    const Expectation kExpected[] = {
            // vggt-omega demo_gradio: balanced 512/16 + raw conf >= 3.0
            {"vggt-omega-1b-512-q8_0.gguf", "vggt-omega-1b-512", "balanced",
             "normalized", 0.67f},
            // Original VGGT preprocessing is black center-pad square 518.
            // Reconstruction uses the upstream e2e floor max(2, p20): on the
            // normalized (c-1)/c scale, 0.5 is exactly the c >= 2 floor.
            {"vggt-1b-q8_0.gguf", "vggt-1b", "square", "normalized", 0.5f},
            // MapAnything gradio: balanced + conf percentile 3.0
            {"mapanything-q8_0.gguf", "mapanything", "balanced", "percentile",
             3.0f},
            // Pi3: balanced; its conf head publishes raw logits
            {"pi3-q8_0.gguf", "pi3", "balanced", "normalized", 0.5f},
            // Pi4: balanced 512/16; official preview POINT_CONFIDENCE_THRESHOLD
            // on its published sigmoid probability
            {"pi4-q8_0.gguf", "pi4", "balanced", "normalized", 0.05f},
            // DUSt3R: official pair-wise pipeline is strictly 2 views
            {"dust3r-q8_0.gguf", "dust3r", "balanced", "normalized", 0.5f},
            // MoGe-2/MoGe-3: monocular metric depth/points, mask sigmoid 0.5
            {"moge2-q8_0.gguf", "moge2", "balanced", "normalized", 0.5f},
            {"moge3-q8_0.gguf", "moge3", "balanced", "normalized", 0.5f},
            // LoopMap: upstream load_images strict grid; no confidence map
            // (normalized filter configured, scene keeps every valid point)
            {"loopmap-q8_0.gguf", "loopmap", "strict", "normalized", 0.5f},
            {"loopmap-f16.gguf", "loopmap", "strict", "normalized", 0.5f},
    };
    for (const auto& e : kExpected) {
        const auto* m = rowOf(QString::fromUtf8(e.filename));
        ASSERT_NE(m, nullptr) << e.filename;
        EXPECT_EQ(m->variant.toStdString(), e.variant) << e.filename;
        EXPECT_EQ(m->defaultResizeMode.toStdString(), e.resize) << e.filename;
        EXPECT_EQ(m->confFilter.toStdString(), e.filter) << e.filename;
        EXPECT_FLOAT_EQ(m->defaultMinConf, e.minConf) << e.filename;
    }
}

// ---- shared GUI/headless driver helpers ------------------------------------

TEST(QMultiViewReconGeometry, PercentileIsLinearInterpolated) {
    // np.percentile / torch.quantile default (linear): rank p/100*(m-1).
    const float v[] = {4.0f, 1.0f, NAN, 3.0f, 2.0f};
    EXPECT_FLOAT_EQ(percentile_value(v, 5, 50.0f), 2.5f);
    EXPECT_FLOAT_EQ(percentile_value(v, 5, 0.0f), 1.0f);
    EXPECT_FLOAT_EQ(percentile_value(v, 5, 100.0f), 4.0f);
    EXPECT_FLOAT_EQ(percentile_value(v, 5, 20.0f), 1.6f);
    const float none[] = {NAN, INFINITY};
    EXPECT_TRUE(std::isnan(percentile_value(none, 2, 50.0f)));
}

TEST(QMultiViewReconGeometry, OfficialConfFloorClampsAtTwo) {
    const float low[] = {1.0f, 1.1f, 1.2f};
    EXPECT_FLOAT_EQ(official_conf_floor(low, 3, 20.0f), 2.0f);
    const float high[] = {3.0f, 4.0f, 5.0f, 6.0f};
    EXPECT_FLOAT_EQ(official_conf_floor(high, 4, 20.0f), 3.6f);
}

TEST(QMultiViewReconGeometry, PlanChunkStartsMatchesUpstreamWindow) {
    EXPECT_EQ(plan_chunk_starts(38, 64, 2), std::vector<int>({0}));
    EXPECT_EQ(plan_chunk_starts(38, 38, 2), std::vector<int>({0}));
    // range(0, 38, 14) -> 0, 14, 28 -> clamp 28 to 38-16 = 22.
    EXPECT_EQ(plan_chunk_starts(38, 16, 2), std::vector<int>({0, 14, 22}));
    EXPECT_EQ(plan_chunk_starts(20, 16, 2), std::vector<int>({0, 4}));
    // Every later chunk shares >= overlap frames with its predecessor.
    const std::vector<int> s = plan_chunk_starts(101, 7, 3);
    for (size_t i = 1; i < s.size(); ++i) EXPECT_LE(s[i] - s[i - 1], 7 - 3);
    EXPECT_EQ(s.back(), 101 - 7);
    EXPECT_TRUE(plan_chunk_starts(0, 16, 2).empty());
}

namespace {
void applySim3(const Sim3& s, const float* p, float* out) {
    apply_sim3(s.R, s.t, s.s, p, 1, out);
}
Sim3 testSim3(float yaw, float scale, float tx, float ty, float tz) {
    Sim3 s;
    s.s = scale;
    const float c = std::cos(yaw), si = std::sin(yaw);
    const float R[9] = {c, -si, 0, si, c, 0, 0, 0, 1};
    std::copy(R, R + 9, s.R);
    s.t[0] = tx;
    s.t[1] = ty;
    s.t[2] = tz;
    return s;
}
}  // namespace

TEST(QMultiViewReconGeometry, Sim3ComposeAppliesRightFirst) {
    const Sim3 a = testSim3(0.3f, 2.0f, 1, -2, 0.5f);
    const Sim3 b = testSim3(-1.1f, 0.5f, -3, 0.25f, 4);
    const float p[3] = {0.7f, -1.3f, 2.2f};
    float bp[3], abp[3], cp[3];
    applySim3(b, p, bp);
    applySim3(a, bp, abp);
    applySim3(sim3_compose(a, b), p, cp);
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(cp[k], abp[k], 1e-5f);
}

TEST(QMultiViewReconGeometry, Sim3MovesCameraCenterAndKeepsRotation) {
    const Sim3 s = testSim3(0.9f, 3.0f, 1, 2, 3);
    const float s45 = 0.70710678f;
    const float pose9[9] = {1, 2, 3, 0, s45, 0, s45, 1.0f, 1.0f};
    float c2w[16], moved[16];
    pose_enc_to_c2w(pose9, c2w);
    sim3_apply_c2w(s, c2w, moved);
    const float center[3] = {c2w[3], c2w[7], c2w[11]};
    float expect[3];
    applySim3(s, center, expect);
    EXPECT_NEAR(moved[3], expect[0], 1e-5f);
    EXPECT_NEAR(moved[7], expect[1], 1e-5f);
    EXPECT_NEAR(moved[11], expect[2], 1e-5f);
    // Rotation block stays orthonormal (scale acts on the position only).
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float dot = 0.0f;
            for (int k = 0; k < 3; ++k)
                dot += moved[4 * k + i] * moved[4 * k + j];
            EXPECT_NEAR(dot, i == j ? 1.0f : 0.0f, 1e-5f);
        }
    }
    EXPECT_FLOAT_EQ(moved[15], 1.0f);
}

TEST(QMultiViewReconGeometry, PoseEncC2wInvertsW2c) {
    const float pose9[9] = {0.4f,  -1.0f,     2.5f, 0.1f, 0.2f,
                            -0.3f, 0.927362f, 1.0f, 1.0f};
    float R[9], t[3], c2w[16];
    pose_enc_to_w2c(pose9, R, t);
    pose_enc_to_c2w(pose9, c2w);
    const float x[3] = {1.5f, -0.5f, 3.0f};
    float cam[3], back[3];
    for (int r = 0; r < 3; ++r) {
        cam[r] = R[3 * r] * x[0] + R[3 * r + 1] * x[1] + R[3 * r + 2] * x[2] +
                 t[r];
    }
    transform_by_c2w(c2w, cam, back);
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(back[k], x[k], 1e-5f);
}

TEST(QMultiViewReconGeometry, RobustSim3RecoversTransformDespiteOutlier) {
    const Sim3 truth = testSim3(0.6f, 1.7f, -2, 0.5f, 3);
    std::vector<float> src, dst;
    for (int i = 0; i < 40; ++i) {
        const float p[3] = {float(i % 5), float((i / 5) % 4) * 0.7f,
                            float(i % 3) - 1.0f + 0.1f * i};
        float q[3];
        applySim3(truth, p, q);
        if (i == 7) q[0] += 50.0f;  // gross outlier
        src.insert(src.end(), p, p + 3);
        dst.insert(dst.end(), q, q + 3);
    }
    Sim3 fit;
    ASSERT_EQ(robust_sim3(src.data(), dst.data(), 40, &fit.s, fit.R, fit.t), 0);
    EXPECT_NEAR(fit.s, truth.s, 1e-3f);
    for (int k = 0; k < 9; ++k) EXPECT_NEAR(fit.R[k], truth.R[k], 1e-3f);
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(fit.t[k], truth.t[k], 1e-2f);
}

namespace {
namespace MR = MultiViewReconReconstruction;
// Cloud with one point per confidence, x = conf; population == the points.
MR::Cloud makeCloud(const std::vector<std::vector<float>>& perView) {
    MR::Cloud c;
    c.populationOffset.push_back(0);
    for (size_t v = 0; v < perView.size(); ++v) {
        for (float conf : perView[v]) {
            c.xyz.insert(c.xyz.end(), {conf, 0.0f, 0.0f});
            c.rgb.insert(c.rgb.end(), {1, 2, 3});
            c.conf.push_back(conf);
            c.view.push_back((int32_t)v);
            c.confPopulation.push_back(conf);
        }
        c.populationOffset.push_back(c.confPopulation.size());
    }
    return c;
}
}  // namespace

TEST(QMultiViewReconFilter, MultiViewReconIsPerViewQuantileStrict) {
    // Per-view p50 = 2.5 / 25: a scene-wide threshold (p50 = 7) would
    // erase view 0 entirely - the old "0 points" defect class.
    MR::Cloud c = makeCloud({{1, 2, 3, 4}, {10, 20, 30, 40}});
    MR::FilterOptions o;
    o.minConf = 50.0f;
    const MR::FilterReport r = MR::filter_scene(c, "mapanything", o, true);
    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.rule, "percentile/view");
    EXPECT_TRUE(std::isnan(r.confFloor));
    EXPECT_EQ(r.input, 8U);
    ASSERT_EQ(r.kept, 4U);
    EXPECT_EQ(c.conf, std::vector<float>({3, 4, 30, 40}));
    EXPECT_EQ(c.view, std::vector<int32_t>({0, 0, 1, 1}));
    // Strict '>': p0 is the per-view minimum, which is itself dropped.
    MR::Cloud c0 = makeCloud({{1, 2, 3, 4}, {10, 20, 30, 40}});
    o.minConf = 0.0f;
    EXPECT_EQ(MR::filter_scene(c0, "mapanything", o, false).kept, 6U);
}

TEST(QMultiViewReconFilter, OneExpFamiliesUseSceneFloorThenNormalizedGate) {
    MR::Cloud c = makeCloud({{1.5f, 2.5f}, {3.0f, 5.0f}});
    MR::FilterOptions o;
    o.minConf = 0.0f;
    o.confPercentile = 20.0f;  // linear p20 = 2.1 > 2
    const MR::FilterReport r = MR::filter_scene(c, "vggt_omega", o, false);
    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.rule, "floor+normalized");
    EXPECT_NEAR(r.confFloor, 2.1f, 1e-6f);
    EXPECT_EQ(r.kept, 3U);
    EXPECT_FALSE(r.voxelApplied);  // learned frame: metric voxel is off
    // (c-1)/c >= 0.7: only 5 (0.8) survives; 3 (0.667) does not.
    MR::Cloud c2 = makeCloud({{1.5f, 2.5f}, {3.0f, 5.0f}});
    o.minConf = 0.7f;
    EXPECT_EQ(MR::filter_scene(c2, "dust3r", o, false).kept, 1U);
}

TEST(QMultiViewReconFilter, Pi3UsesStrictSigmoidOnLogits) {
    MR::Cloud c = makeCloud({{-1.0f, 0.0f, 2.0f}});
    MR::FilterOptions o;
    o.minConf = 0.5f;
    const MR::FilterReport r = MR::filter_scene(c, "pi3x", o, false);
    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.rule, "sigmoid");
    EXPECT_EQ(c.conf, std::vector<float>({2.0f}));
}

TEST(QMultiViewReconFilter, Pi4UsesDirectProbabilityThreshold) {
    // pi4 confidences are already sigmoid probabilities: no sigmoid, no
    // (c-1)/c. 0.05 is the official POINT_CONFIDENCE_THRESHOLD; a pi3-style
    // sigmoid gate would turn it into p > 0.512 and drop the whole scene.
    MR::Cloud c = makeCloud({{0.04f, 0.05f, 0.9f}});
    MR::FilterOptions o;
    o.minConf = 0.05f;
    const MR::FilterReport r = MR::filter_scene(c, "pi4", o, true);
    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.rule, "threshold");
    EXPECT_EQ(c.conf, std::vector<float>({0.05f, 0.9f}));
    // Pi4 points are already metric: the voxel fusion applies.
    EXPECT_TRUE(r.voxelApplied);
    MR::Cloud c2 = makeCloud({{0.04f, 0.05f, 0.9f}});
    o.minConf = 0.5f;
    EXPECT_EQ(MR::filter_scene(c2, "pi4", o, false).kept, 1U);
}

TEST(QMultiViewReconFilter, UnknownArchitectureFailsClosed) {
    MR::Cloud c = makeCloud({{1, 2}});
    const MR::FilterReport r = MR::filter_scene(c, "mystery", {}, true);
    EXPECT_FALSE(r.ok);
    EXPECT_EQ(c.size(), 2U);  // untouched
}

TEST(QMultiViewReconFilter, VoxelOnlyInMetricFrame) {
    MR::Cloud c;
    // Two points in one 0.02 voxel (first has the higher conf) + one apart.
    c.xyz = {0.001f, 0, 0, 0.002f, 0, 0, 1.0f, 0, 0};
    c.rgb = {1, 1, 1, 2, 2, 2, 3, 3, 3};
    c.view = {0, 0, 0};
    MR::FilterReport r = MR::filter_scene(c, "vggt", {}, false);
    EXPECT_EQ(r.rule, "none");
    EXPECT_FALSE(r.voxelApplied);
    r = MR::filter_scene(c, "vggt", {}, true);
    ASSERT_TRUE(r.voxelApplied);
    EXPECT_EQ(r.fused.size(), 2U);
    EXPECT_EQ(r.kept, 3U);
}

TEST(QMultiViewReconFilter, WritePlyHeaderAndPayload) {
    MR::Cloud c = makeCloud({{1, 2, 3}});
    QTemporaryDir directory;
    ASSERT_TRUE(directory.isValid());
    const std::string path =
            directory
                    .filePath(QString::fromUtf8(
                            u8"\u70b9\u4e91_\U0001f680 output.ply"))
                    .toUtf8()
                    .toStdString();
    const std::vector<size_t> idx = {0, 2};
    ASSERT_TRUE(MR::write_ply(path, c, &idx));
    std::ifstream in = cloudViewer::utility::filesystem::OpenInputStream(
            path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    const std::string marker = "end_header\n";
    const size_t body = bytes.find(marker);
    ASSERT_NE(body, std::string::npos);
    EXPECT_NE(bytes.find("element vertex 2\n"), std::string::npos);
    EXPECT_EQ(bytes.size() - body - marker.size(), 2U * (3 * 4 + 3));
    float x1 = 0.0f;
    std::memcpy(&x1, bytes.data() + body + marker.size() + 15, 4);
    EXPECT_FLOAT_EQ(x1, 3.0f);  // second record is index 2
    in.close();
    ASSERT_TRUE(QFile::remove(QString::fromUtf8(path.c_str())));
}

TEST(QMultiViewReconGeometry, MedianIsNumpyMedian) {
    EXPECT_FLOAT_EQ(median({3, 1, 2}), 2.0f);
    EXPECT_FLOAT_EQ(median({4, 1, 3, 2}), 2.5f);  // mean of the two middles
    EXPECT_TRUE(std::isnan(median({})));
}

TEST(QMultiViewReconAnchor, MapsCamerasAndCloudIntoReferenceFrame) {
    // Model frame = reference frame seen through `truth`^-1: the anchor must
    // recover `truth` from the camera centers alone and move the cloud and
    // every camera with it. View 2 has no reference (NaN) and is skipped.
    const Sim3 truth = testSim3(0.4f, 11.3f, 4, -5.6f, 1.7f);
    MR::Result r;
    r.views = 5;
    r.c2w.assign(5 * 16, 0.0f);
    std::vector<float> ref(5 * 3);
    const float centers[5][3] = {
            {0, 0, 0}, {1, 0, 0.2f}, {2, 0.5f, 0}, {0.3f, 1, 1}, {1, 1, 2}};
    for (int v = 0; v < 5; ++v) {
        float* M = &r.c2w[(size_t)v * 16];
        M[0] = M[5] = M[10] = M[15] = 1.0f;
        M[3] = centers[v][0];
        M[7] = centers[v][1];
        M[11] = centers[v][2];
        applySim3(truth, centers[v], &ref[(size_t)v * 3]);
    }
    ref[6] = std::numeric_limits<float>::quiet_NaN();
    r.cloud.xyz = {0.5f, 0.5f, 0.5f};
    float expect[3];
    applySim3(truth, r.cloud.xyz.data(), expect);

    MR::ReferenceAnchor a;
    ASSERT_TRUE(MR::anchor_to_reference(r, ref, &a));
    EXPECT_EQ(a.pairs, 4);
    EXPECT_NEAR(a.sim3.s, truth.s, 1e-3f);
    EXPECT_LT(a.residualMedian, 1e-3f);
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(r.cloud.xyz[k], expect[k], 1e-3f);
    float c2[3];
    applySim3(truth, centers[2], c2);  // unreferenced view moves too
    EXPECT_NEAR(r.c2w[2 * 16 + 3], c2[0], 1e-3f);
    EXPECT_NEAR(r.c2w[2 * 16 + 7], c2[1], 1e-3f);
    EXPECT_NEAR(r.c2w[2 * 16 + 11], c2[2], 1e-3f);

    // < 3 usable pairs: refused, result untouched.
    MR::Result few = r;
    std::vector<float> sparse(5 * 3, std::numeric_limits<float>::quiet_NaN());
    std::copy(ref.begin(), ref.begin() + 6, sparse.begin());
    EXPECT_FALSE(MR::anchor_to_reference(few, sparse, nullptr));
    EXPECT_EQ(few.cloud.xyz, r.cloud.xyz);
}

TEST(QMultiViewReconGeometry, Sim3InverseUndoes) {
    const Sim3 a = testSim3(0.7f, 2.5f, 1, -2, 3);
    const Sim3 id = sim3_compose(sim3_inverse(a), a);
    const float p[3] = {0.4f, -1.2f, 2.6f};
    float q[3];
    applySim3(id, p, q);
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(q[k], p[k], 1e-5f);
}

TEST(QMultiViewReconAnchor, StreamedSceneAnchorsEachChunkOnItsOwn) {
    // upstream e2e_full_scene.py --align gt: two chunks (views 0-2, 2-4)
    // whose model frames differ by a 1.4x scale drift. The chain left
    // chunk 1 in chunk 0's frame through an imperfect boundary fit
    // (`chain`); the per-chunk anchor must still put every view exactly on
    // its reference, which one Sim3 for the whole scene cannot.
    const float ref[5][3] = {
            {0, 0, 0}, {1, 0, 0.2f}, {2, 0.5f, 0}, {0.3f, 1, 1}, {1, 1, 2}};
    const Sim3 toChunk[2] = {testSim3(0.3f, 0.1f, 1, 2, 3),
                             testSim3(-0.5f, 0.14f, -1, 0, 2)};
    // Boundary fit = true chunk1 -> chunk0 map, 5% / 0.02 rad off.
    const Sim3 chain =
            sim3_compose(testSim3(0.02f, 1.05f, 0.01f, 0, 0),
                         sim3_compose(toChunk[0], sim3_inverse(toChunk[1])));
    MR::Result r;
    r.views = 5;
    r.c2w.assign(5 * 16, 0.0f);
    r.chunks.resize(2);
    for (int ci = 0; ci < 2; ++ci) {
        MR::Chunk& c = r.chunks[(size_t)ci];
        c.start = ci * 2;
        c.count = 3;
        if (ci == 1) c.toGlobal = chain;
        c.centers.resize(9);
        for (int i = 0; i < 3; ++i)
            applySim3(toChunk[ci], ref[c.start + i], &c.centers[(size_t)i * 3]);
    }
    // One cloud point per view at its camera, from its first chunk.
    for (int g = 0; g < 5; ++g) {
        const int ci = g < 3 ? 0 : 1;
        const MR::Chunk& c = r.chunks[(size_t)ci];
        float p[3];
        applySim3(c.toGlobal, &c.centers[(size_t)(g - c.start) * 3], p);
        float* M = &r.c2w[(size_t)g * 16];
        M[0] = M[5] = M[10] = M[15] = 1.0f;
        M[3] = p[0];
        M[7] = p[1];
        M[11] = p[2];
        r.cloud.xyz.insert(r.cloud.xyz.end(), p, p + 3);
        r.cloud.view.push_back(g);
    }
    std::vector<float> refs(&ref[0][0], &ref[0][0] + 15);

    MR::Result scene = r;
    MR::ReferenceAnchor a;
    std::string error;
    ASSERT_TRUE(MR::anchor_to_reference(r, refs, &a, &error)) << error;
    EXPECT_TRUE(a.perChunk);
    EXPECT_TRUE(a.perChunkRefused.empty());
    ASSERT_EQ(a.chunks.size(), 2u);
    EXPECT_EQ(a.chunks[0].pairs, 3);
    EXPECT_NEAR(a.chunks[0].sim3.s, 10.0f, 1e-2f);
    EXPECT_NEAR(a.chunks[1].sim3.s, 1.0f / 0.14f, 1e-2f);
    EXPECT_EQ(a.pairs, 5);
    EXPECT_LT(a.residualMedian, 1e-4f);
    for (int g = 0; g < 5; ++g) {
        for (int k = 0; k < 3; ++k) {
            EXPECT_NEAR(r.c2w[(size_t)g * 16 + 3 + 4 * k], ref[g][k], 1e-4f);
            EXPECT_NEAR(r.cloud.xyz[(size_t)g * 3 + k], ref[g][k], 1e-4f);
        }
    }
    EXPECT_NEAR(r.chunks[1].toGlobal.s, a.chunks[1].sim3.s, 1e-6f);

    // Chunk 1 with only 2 references: all-or-nothing -> one Sim3 for the
    // chained scene, reason recorded; that fit cannot absorb the drift.
    std::vector<float> partial = refs;
    partial[4 * 3] = std::numeric_limits<float>::quiet_NaN();
    ASSERT_TRUE(MR::anchor_to_reference(scene, partial, &a, &error)) << error;
    EXPECT_FALSE(a.perChunk);
    EXPECT_TRUE(a.chunks.empty());
    EXPECT_NE(a.perChunkRefused.find("chunk 1 (frames 2..4)"),
              std::string::npos)
            << a.perChunkRefused;
    EXPECT_GT(a.residualMedian, 1e-2f);
}

TEST(QMultiViewReconAnchor, SceneMetaDiscoveryAndCenters) {
    QTemporaryDir tmp;
    ASSERT_TRUE(tmp.isValid());
    const QDir root(tmp.path());
    ASSERT_TRUE(root.mkpath(QStringLiteral("images")));
    ASSERT_TRUE(root.mkpath(QStringLiteral("other")));
    const QStringList images = {root.filePath("images/DSC_1.png"),
                                root.filePath("images/DSC_2.v2.png")};
    // No scene_meta.json yet -> model frame.
    EXPECT_TRUE(MultiViewReconSceneMeta::discover(images).isEmpty());
    QFile meta(root.filePath("scene_meta.json"));
    ASSERT_TRUE(meta.open(QIODevice::WriteOnly));
    meta.write(R"({"frames":[
        {"frame_name":"DSC_1","transform_matrix":[[1,0,0,1.5],[0,1,0,-2],[0,0,1,3],[0,0,0,1]]},
        {"frame_name":"DSC_9","transform_matrix":[[1,0,0,9],[0,1,0,9],[0,0,1,9],[0,0,0,1]]},
        {"frame_name":"DSC_2.v2","transform_matrix":[[1,0,0,4],[0,1,0,5],[0,0,1,6],[0,0,0,1]]}]})");
    meta.close();
    const QString found = MultiViewReconSceneMeta::discover(images);
    EXPECT_EQ(QFileInfo(found).canonicalFilePath(),
              QFileInfo(meta.fileName()).canonicalFilePath());
    // Mixed directories or a directory not named images/ -> no discovery.
    EXPECT_TRUE(MultiViewReconSceneMeta::discover(
                        {images[0], root.filePath("other/DSC_3.png")})
                        .isEmpty());
    EXPECT_TRUE(
            MultiViewReconSceneMeta::discover({root.filePath("other/a.png")})
                    .isEmpty());

    std::vector<float> c;
    QString error;
    const QStringList three =
            images + QStringList{root.filePath("images/x.png")};
    ASSERT_TRUE(MultiViewReconSceneMeta::loadCenters(found, three, &c, &error));
    ASSERT_EQ(c.size(), 9U);
    EXPECT_EQ(std::vector<float>(c.begin(), c.begin() + 6),
              std::vector<float>({1.5f, -2, 3, 4, 5, 6}));
    EXPECT_TRUE(std::isnan(c[6]));  // frame absent from the meta
    EXPECT_FALSE(MultiViewReconSceneMeta::loadCenters(
            root.filePath("missing.json"), images, &c, &error));
    EXPECT_FALSE(error.isEmpty());
}

namespace {

QString writeText(const QDir& dir, const QString& name, const char* text) {
    QFile f(dir.filePath(name));
    f.open(QIODevice::WriteOnly | QIODevice::Truncate);
    f.write(text);
    return f.fileName();
}

}  // namespace

TEST(QMultiViewReconAnchor, Wgs84MatchesColmapGpsTransform) {
    // COLMAP src/colmap/geometry/gps_test.cc EllipsoidToECEFWGS84 vectors.
    const double lla[2][3] = {{48 + 8. / 60 + 51.70361 / 3600,
                               11 + 34. / 60 + 10.51777 / 3600, 561.1851},
                              {48 + 8. / 60 + 52.40575 / 3600,
                               11 + 34. / 60 + 11.77179 / 3600, 561.1509}};
    const double ecef[2][3] = {
            {4.177239709042750e6, 0.855153779923415e6, 4.728267404769168e6},
            {4.177218660452103e6, 0.855175931344048e6, 4.728281850382507e6}};
    for (int i = 0; i < 2; ++i) {
        double xyz[3];
        MultiViewReconSceneMeta::wgs84ToEcef(lla[i], xyz);
        for (int k = 0; k < 3; ++k) EXPECT_NEAR(xyz[k], ecef[i][k], 1e-6);
    }
    // ENU about point 0 (COLMAP EllipsoidToENUWGS84): the rotated ECEF
    // difference, and the origin maps to zero.
    double enu[3];
    MultiViewReconSceneMeta::wgs84ToEnu(lla[0], lla[0], enu);
    for (double e : enu) EXPECT_NEAR(e, 0.0, 1e-9);
    MultiViewReconSceneMeta::wgs84ToEnu(lla[1], lla[0], enu);
    const double d[3] = {ecef[1][0] - ecef[0][0], ecef[1][1] - ecef[0][1],
                         ecef[1][2] - ecef[0][2]};
    EXPECT_NEAR(std::sqrt(enu[0] * enu[0] + enu[1] * enu[1] + enu[2] * enu[2]),
                std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), 1e-6);
    EXPECT_GT(enu[0], 0.0);  // point 1 lies east (larger longitude) ...
    EXPECT_GT(enu[1], 0.0);  // ... and north (larger latitude)
}

TEST(QMultiViewReconAnchor, ColmapReferenceFileContract) {
    QTemporaryDir tmp;
    ASSERT_TRUE(tmp.isValid());
    const QDir root(tmp.path());
    ASSERT_TRUE(root.mkpath(QStringLiteral("a")));
    ASSERT_TRUE(root.mkpath(QStringLiteral("b")));
    const QStringList images = {
            root.filePath("a/f1.jpg"), root.filePath("a/f2.jpg"),
            root.filePath("b/f1.jpg"), root.filePath("a/f3.jpg")};
    MultiViewReconSceneMeta::ReferenceCenters r;
    QString error;

    // Bare names, trailing paths, comments, blank lines, trailing tokens and
    // unknown images (ignored, as in COLMAP).
    const QString ok = writeText(root, "ok.txt",
                                 "# name X Y Z\n"
                                 "\n"
                                 "a/f1.jpg 1 2 3\n"
                                 "f2.jpg  4\t5 6 extra\n"
                                 "b/f1.jpg -1 -2 -3\n"
                                 "other.jpg 9 9 9\n");
    ASSERT_TRUE(MultiViewReconSceneMeta::loadColmapReferences(ok, images, false,
                                                              &r, &error))
            << error.toStdString();
    EXPECT_EQ(r.matched, 3);
    ASSERT_EQ(r.centers.size(), 12U);
    EXPECT_EQ(std::vector<float>(r.centers.begin(), r.centers.begin() + 9),
              std::vector<float>({1, 2, 3, 4, 5, 6, -1, -2, -3}));
    EXPECT_TRUE(std::isnan(r.centers[9]));
    EXPECT_EQ(r.offset[0], 0.0);

    // Fail closed: ambiguous name, duplicate image, malformed, < 3 matched,
    // GPS out of range.
    EXPECT_FALSE(MultiViewReconSceneMeta::loadColmapReferences(
            writeText(root, "amb.txt", "f1.jpg 1 2 3\n"), images, false, &r,
            &error));
    EXPECT_TRUE(error.contains(QStringLiteral("matches both")));
    EXPECT_FALSE(MultiViewReconSceneMeta::loadColmapReferences(
            writeText(root, "dup.txt",
                      "a/f1.jpg 1 2 3\nf2.jpg 1 2 3\na/f1.jpg 1 2 3\n"),
            images, false, &r, &error));
    EXPECT_TRUE(error.contains(QStringLiteral("already has")));
    EXPECT_FALSE(MultiViewReconSceneMeta::loadColmapReferences(
            writeText(root, "bad.txt", "a/f1.jpg 1 two 3\n"), images, false, &r,
            &error));
    EXPECT_TRUE(error.contains(QStringLiteral(":1:")));
    EXPECT_FALSE(MultiViewReconSceneMeta::loadColmapReferences(
            writeText(root, "few.txt", "a/f1.jpg 1 2 3\nf2.jpg 1 2 3\n"),
            images, false, &r, &error));
    EXPECT_TRUE(error.contains(QStringLiteral("at least 3")));
    EXPECT_FALSE(MultiViewReconSceneMeta::loadColmapReferences(
            writeText(root, "gpsbad.txt",
                      "a/f1.jpg 4000000 2 3\nf2.jpg 1 2 3\nf3.jpg 1 2 3\n"),
            images, true, &r, &error));
    EXPECT_FALSE(MultiViewReconSceneMeta::loadColmapReferences(
            root.filePath("missing.txt"), images, false, &r, &error));

    // Large cartesian coordinates (UTM-like): per-axis offset from the FIRST
    // line, truncated to hundreds; locals keep sub-mm precision.
    const QString utm = writeText(root, "utm.txt",
                                  "a/f1.jpg 500123.4567 4100987.6543 12.5\n"
                                  "f2.jpg 500124.4567 4100988.6543 13.5\n"
                                  "f3.jpg 500125.0 4100986.0 14.0\n");
    ASSERT_TRUE(MultiViewReconSceneMeta::loadColmapReferences(
            utm, images, false, &r, &error));
    EXPECT_EQ(r.offset[0], 500100.0);
    EXPECT_EQ(r.offset[1], 4100900.0);
    EXPECT_EQ(r.offset[2], 0.0);  // below the threshold: kept as given
    EXPECT_NEAR(r.centers[0], 23.4567f, 1e-5f);
    EXPECT_NEAR(r.centers[1], 87.6543f, 1e-5f);
    EXPECT_NEAR(r.centers[3 * 3 + 0], 25.0f, 1e-5f);

    // GPS: local ENU about the first line (COLMAP --alignment_type enu).
    const QString gps = writeText(root, "gps.txt",
                                  "f3.jpg 48.0 11.0 500\n"
                                  "a/f1.jpg 48.001 11.0 500\n"
                                  "f2.jpg 48.0 11.001 510\n");
    ASSERT_TRUE(MultiViewReconSceneMeta::loadColmapReferences(gps, images, true,
                                                              &r, &error));
    EXPECT_TRUE(r.gps);
    EXPECT_EQ(r.enuOrigin[0], 48.0);
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(r.centers[9 + k], 0.0f, 1e-6f);
    EXPECT_NEAR(r.centers[0], 0.0f, 1e-3f);   // due north: no east
    EXPECT_NEAR(r.centers[1], 111.2f, 0.3f);  // 0.001 deg lat ~ 111.2 m
    EXPECT_NEAR(r.centers[3], 74.6f, 0.3f);   // 0.001 deg lon * cos(48)
    EXPECT_NEAR(r.centers[5], 10.0f, 0.01f);  // altitude difference
}

TEST(QMultiViewReconAnchor, RefusesCollinearReferenceCenters) {
    // Cameras along a straight walk (x axis) with centimetre jitter across
    // it, noisier predictions: the roll about x is unobservable.
    MR::Result r;
    r.views = 8;
    r.c2w.assign(8 * 16, 0.0f);
    std::vector<float> ref(8 * 3);
    for (int v = 0; v < 8; ++v) {
        float* M = &r.c2w[(size_t)v * 16];
        M[0] = M[5] = M[10] = M[15] = 1.0f;
        const float jitter = (v % 2 ? 0.01f : -0.01f);
        M[3] = (float)v;
        M[7] = (v % 3 - 1) * 0.05f;
        M[11] = ((v + 1) % 3 - 1) * 0.05f;
        ref[(size_t)v * 3] = (float)v;
        ref[(size_t)v * 3 + 1] = jitter;
        ref[(size_t)v * 3 + 2] = -jitter;
    }
    r.cloud.xyz = {0.5f, 0.5f, 0.5f};
    const MR::Result before = r;
    MR::ReferenceAnchor a;
    std::string error;
    EXPECT_FALSE(MR::anchor_to_reference(r, ref, &a, &error));
    EXPECT_NE(error.find("collinear"), std::string::npos) << error;
    EXPECT_EQ(r.cloud.xyz, before.cloud.xyz);  // untouched

    // The same path bent sideways by 1 m is well posed.
    for (int v = 0; v < 8; ++v) {
        const float bend = (v % 4 < 2 ? 0.0f : 1.0f);
        r.c2w[(size_t)v * 16 + 7] = bend;
        r.c2w[(size_t)v * 16 + 11] = 0.0f;
        ref[(size_t)v * 3 + 1] = bend;
        ref[(size_t)v * 3 + 2] = 0.0f;
    }
    ASSERT_TRUE(MR::anchor_to_reference(r, ref, &a, &error)) << error;
    EXPECT_GT(a.crossSpread, 0.4f);
    EXPECT_LT(a.residualMedian, 1e-4f);
}

TEST(QMultiViewReconReconstruction, WritePlyDoubleWithOffset) {
    MR::Cloud c = makeCloud({{1, 2, 3}});
    const std::string path =
            ::testing::TempDir() + "qmultiviewrecon_write_ply_offset.ply";
    const double offset[3] = {500100.0, 4100900.0, 0.0};
    ASSERT_TRUE(MR::write_ply(path, c, nullptr, offset));
    std::ifstream in(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    const std::string marker = "end_header\n";
    const size_t body = bytes.find(marker);
    ASSERT_NE(body, std::string::npos);
    EXPECT_NE(bytes.find("property double x\n"), std::string::npos);
    EXPECT_EQ(bytes.size() - body - marker.size(), c.size() * (3 * 8 + 3));
    double p[3];
    std::memcpy(p, bytes.data() + body + marker.size(), sizeof(p));
    EXPECT_EQ(p[0], double(c.xyz[0]) + offset[0]);
    EXPECT_EQ(p[1], double(c.xyz[1]) + offset[1]);
    EXPECT_EQ(p[2], double(c.xyz[2]));
    std::remove(path.c_str());
}

// ---- Pi4 scene (official Space 37c42173, pi4/io.py + viewer/*.js) -----------
// Reference vectors below were generated with numpy 2.2.6
// (np.random.default_rng(20261114).choice(..., replace=False) -> np.sort),
// colorsys.hls_to_rgb and node running viewer/point-sampling.js
// RandomPointSampler at revision 37c42173.

namespace {

using namespace MultiViewReconScene;

QString rowBits(const uint8_t* mask, int y, int w) {
    QString bits;
    for (int x = 0; x < w; ++x)
        bits += mask[(size_t)y * w + x] ? QLatin1Char('1') : QLatin1Char('0');
    return bits;
}

QVector<qint64> vec64(std::initializer_list<qint64> v) {
    return QVector<qint64>(v);
}

Scene budgetScene(int total) {
    Scene scene;
    Frame f;
    f.xyz.resize((size_t)total * 3);
    for (int i = 0; i < total; ++i) f.xyz[(size_t)i * 3] = float(i);
    scene.frames.push_back(f);
    return scene;
}

// Synthetic pi4 result: W x H dense grid, T frames fed as RGB images whose
// pixel (x, y) is (16x, 20y, 7); one NaN hole (idx 2), confidences 0.9 with
// idx 3 = 0.01 (ineligible), idx 5 = NaN and idx 7 = -1 (both publish 0).
MultiViewReconResult syntheticResult(int T, int W, int H) {
    const size_t plane = (size_t)W * H;
    MultiViewReconResult r;
    r.sourceLabel = QStringLiteral("kart.mp4");
    r.architecture = QStringLiteral("pi4");
    r.sourceFps = 30.0;
    r.denseWidth = W;
    r.denseHeight = H;
    r.hasMetricScale = true;
    r.metricScale = 1.0f;
    r.hasCameras = true;
    for (int g = 0; g < T; ++g) {
        r.sourceFrameIndices.append(30 * g);
        QVector<float> pts((size_t)plane * 3), conf((size_t)plane, 0.9f);
        QImage img(W, H, QImage::Format_RGB888);
        for (size_t i = 0; i < plane; ++i) {
            pts[i * 3] = float(i % W);
            pts[i * 3 + 1] = float(i / W);
            pts[i * 3 + 2] = 1.0f + 0.1f * g;
            uchar* px = img.scanLine(int(i / W)) + int(i % W) * 3;
            px[0] = uchar(16 * (i % W));
            px[1] = uchar(20 * (i / W));
            px[2] = 7;
        }
        for (int k = 0; k < 3; ++k)
            pts[2 * 3 + k] = std::numeric_limits<float>::quiet_NaN();
        conf[3] = 0.01f;
        conf[5] = std::numeric_limits<float>::quiet_NaN();
        conf[7] = -1.0f;
        r.framePoints.append(pts);
        r.frameConf.append(conf);
        r.frameImages.append(img);
        r.camPoses16.resize(16 * (g + 1));
        float* pose = r.camPoses16.data() + (size_t)g * 16;
        for (int k = 0; k < 16; ++k) pose[k] = 0.0f;
        for (int k = 0; k < 16; k += 5) pose[k] = 1.0f;
    }
    return r;
}

// Minimal ZIP reader for the round-trip check (local headers + raw inflate).
struct ZipMember {
    QString name;
    QByteArray data;
    quint16 method = 0;
    quint32 crc = 0;
    quint32 compressed = 0;
    quint32 size = 0;
};

quint32 rd32(const uchar* p) {
    return p[0] | (quint32(p[1]) << 8) | (quint32(p[2]) << 16) |
           (quint32(p[3]) << 24);
}
quint16 rd16(const uchar* p) { return quint16(p[0] | (quint16(p[1]) << 8)); }

bool readZip(const QByteArray& bytes, QVector<ZipMember>* out) {
    qint64 eocd = -1;
    for (qint64 i = bytes.size() - 22; i >= 0; --i) {
        if (rd32(reinterpret_cast<const uchar*>(bytes.constData()) + i) ==
            0x06054b50u) {
            eocd = i;
            break;
        }
    }
    if (eocd < 0) return false;
    const uchar* e = reinterpret_cast<const uchar*>(bytes.constData()) + eocd;
    const int count = rd16(e + 10);
    qint64 off = rd32(e + 16);
    const uchar* base = reinterpret_cast<const uchar*>(bytes.constData());
    for (int c = 0; c < count; ++c) {
        const uchar* cd = base + off;
        if (rd32(cd) != 0x02014b50u) return false;
        const int method = rd16(cd + 10), crc = int(rd32(cd + 16));
        const quint32 comp = rd32(cd + 20), size = rd32(cd + 24);
        const int nameLen = rd16(cd + 28), extraLen = rd16(cd + 30),
                  commentLen = rd16(cd + 32);
        const quint32 local = rd32(cd + 42);
        ZipMember m;
        m.name = QString::fromUtf8(reinterpret_cast<const char*>(cd + 46),
                                   nameLen);
        m.method = quint16(method);
        m.crc = crc;
        m.compressed = comp;
        m.size = size;
        const uchar* lh = base + local;
        if (rd32(lh) != 0x04034b50u) return false;
        const int lname = rd16(lh + 26), lextra = rd16(lh + 28);
        const uchar* payload = lh + 30 + lname + lextra;
        if (m.method == 8) {
            QByteArray inflated;
            inflated.resize(int(size));
            z_stream zs{};
            inflateInit2(&zs, -15);
            zs.next_in = const_cast<Bytef*>(payload);
            zs.avail_in = comp;
            zs.next_out = reinterpret_cast<Bytef*>(inflated.data());
            zs.avail_out = size;
            const int rc = inflate(&zs, Z_FINISH);
            inflateEnd(&zs);
            if (rc != Z_STREAM_END) return false;
            m.data = inflated;
        } else {
            m.data = QByteArray(reinterpret_cast<const char*>(payload),
                                int(comp));  // binary: explicit length
        }
        out->push_back(m);
        off += 46 + nameLen + extraLen + commentLen;
    }
    return true;
}

const ZipMember* member(const QVector<ZipMember>& zip, const QString& name) {
    for (const ZipMember& m : zip)
        if (m.name == name) return &m;
    return nullptr;
}

}  // namespace

TEST(QMultiViewReconScene, NumpyChoiceMatchesNumpyGenerator) {
    struct Ref {
        qint64 pop, size;
        QVector<qint64> sorted;
    };
    // Fresh default_rng(20261114): Floyd path (pop <= 10000 or sparse) and the
    // tail-shuffle path.
    const Ref fresh[] = {
            {10, 3, vec64({7, 8, 9})},
            {100, 10, vec64({1, 15, 19, 26, 37, 51, 69, 73, 85, 87})},
            {1000, 50,
             vec64({1,   10,  12,  59,  95,  112, 119, 144, 158, 187,
                    197, 254, 257, 275, 300, 325, 350, 355, 376, 378,
                    405, 414, 448, 476, 487, 501, 506, 532, 602, 611,
                    642, 670, 685, 706, 714, 724, 726, 730, 796, 823,
                    829, 853, 856, 886, 889, 891, 902, 904, 931, 981})},
            {100000, 500,
             vec64({146,  162,  187,  737,  967,  1049, 1084, 1268, 1413,
                    1447, 1645, 1687, 1884, 2260, 2301, 2641, 2749, 3077,
                    3082, 3207, 3228, 3415, 3600, 3932, 3955, 4103, 4510,
                    4767, 4851, 5103, 5238, 5355, 5404, 5553, 5639, 6039,
                    6067, 6170, 6252, 7209, 7216, 7224, 7312, 7349, 7816,
                    7825, 8508, 8601, 8630, 8799})},
    };
    for (const Ref& ref : fresh) {
        NumpyPcg64 rng(kPointSamplingSeed);
        const QVector<qint64> got = rng.choiceSorted(ref.pop, ref.size);
        ASSERT_EQ(got.size(), ref.size) << ref.pop << "/" << ref.size;
        for (int i = 0; i < ref.sorted.size(); ++i)
            EXPECT_EQ(got[i], ref.sorted[i])
                    << ref.pop << "/" << ref.size << " slot " << i;
    }
    // ONE generator shared by consecutive draws (pi4/io.py _save_viewer /
    // _save_preview): every draw must continue the previous stream.
    const Ref shared[] = {
            {1000, 50, fresh[2].sorted},
            {500, 20,
             vec64({8,   35,  53,  116, 121, 123, 161, 184, 186, 221,
                    236, 320, 355, 357, 364, 398, 436, 448, 482, 490})},
            {20000, 600,
             vec64({29,   31,   34,   63,   147,  177,  209,  270,  279,
                    284,  336,  378,  420,  445,  456,  458,  488,  523,
                    613,  617,  635,  638,  663,  672,  716,  772,  807,
                    826,  892,  954,  971,  1015, 1032, 1068, 1090, 1118,
                    1127, 1183, 1215, 1247, 1322, 1415, 1431, 1439, 1441,
                    1466, 1541, 1563, 1594, 1635})},
            {100000, 400,
             vec64({16,   778,  868,  952,  1095, 1266, 1438, 1721, 2008,
                    2058, 2552, 2703, 2910, 3309, 3313, 3341, 3440, 3959,
                    3964, 4087, 4335, 4415, 4488, 4794, 4825, 5205, 5980,
                    5989, 6055, 6285, 6326, 6545, 6685, 6768, 6852, 7195,
                    7569, 7622, 7649, 7658, 8054, 8215, 8349, 8576, 8578,
                    8605, 8931, 9083, 9584, 9589})},
            {10, 10, vec64({0, 1, 2, 3, 4, 5, 6, 7, 8, 9})},
            {4096, 100,
             vec64({7,    8,    77,   84,   104,  113,  131,  155,  156,
                    180,  192,  254,  306,  381,  385,  391,  409,  413,
                    451,  484,  633,  637,  650,  653,  673,  805,  838,
                    929,  943,  1009, 1020, 1129, 1248, 1298, 1308, 1323,
                    1357, 1395, 1428, 1465, 1593, 1616, 1678, 1701, 1753,
                    1792, 1918, 1931, 1970, 2007})},
    };
    NumpyPcg64 rng(kPointSamplingSeed);
    for (const Ref& ref : shared) {
        QVector<qint64> got = rng.choiceSorted(ref.pop, ref.size);
        EXPECT_EQ(got.size(), ref.size) << ref.pop << "/" << ref.size;
        for (int i = 0; i < ref.sorted.size(); ++i)
            EXPECT_EQ(got[i], ref.sorted[i])
                    << ref.pop << "/" << ref.size << " slot " << i;
    }
    // size > pop is clamped; degenerate draws are empty.
    EXPECT_EQ(NumpyPcg64(kPointSamplingSeed).choiceSorted(5, 9),
              vec64({0, 1, 2, 3, 4}));
    EXPECT_TRUE(NumpyPcg64(kPointSamplingSeed).choiceSorted(0, 3).isEmpty());
    EXPECT_TRUE(NumpyPcg64(kPointSamplingSeed).choiceSorted(10, 0).isEmpty());
}

TEST(QMultiViewReconScene, LinspaceMatchesNumpyInt64) {
    EXPECT_EQ(linspaceIndices(31, 23),
              (QVector<int>{0,  1,  2,  4,  5,  6,  8,  9,  10, 12, 13, 14,
                            16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 30}));
    EXPECT_EQ(linspaceIndices(10, 3), QVector<int>({0, 4, 9}));
    EXPECT_EQ(linspaceIndices(10, 4), QVector<int>({0, 3, 6, 9}));
    EXPECT_EQ(linspaceIndices(10, 1),
              QVector<int>({9}));  // count clamped to >= 1, last pinned
    EXPECT_EQ(linspaceIndices(10, 50),
              QVector<int>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));
    EXPECT_TRUE(linspaceIndices(0, 4).isEmpty());
}

TEST(QMultiViewReconScene, PointBudgetMatchesViewerSampler) {
    // viewer/point-sampling.js RandomPointSampler.sample(total, limit)
    // (inside-out Fisher-Yates, mulberry32 seed 20261114), first slots sorted.
    {
        Scene s = budgetScene(10);
        const QVector<int> idx = samplePointBudget(s, 3);
        ASSERT_EQ(idx.size(), 3);
        EXPECT_EQ(idx, (QVector<int>{2, 3, 9}));
    }
    {
        Scene s = budgetScene(1000);
        const QVector<int> idx = samplePointBudget(s, 10);
        ASSERT_EQ(idx.size(), 10);
        EXPECT_EQ(idx, (QVector<int>{58, 95, 119, 381, 523, 531, 564, 725, 811,
                                     885}));
        for (int i : idx)
            EXPECT_FLOAT_EQ(s.frames[0].xyz[(size_t)i * 3], float(i));
    }
    EXPECT_TRUE(samplePointBudget(budgetScene(10), 0).isEmpty());
    EXPECT_EQ(samplePointBudget(budgetScene(4), 100).size(), 4);
}

TEST(QMultiViewReconScene, QueryColorsMatchColorsys) {
    const auto colors = [](std::initializer_list<float> uv) {
        TrackArrays t;
        t.queryCount = int(uv.size()) / 2;
        t.queryUv = QVector<float>(uv);
        return queryColors(t, 16, 12);
    };
    EXPECT_EQ(colors({0, 0}), QVector<quint8>({128, 246, 156}));
    EXPECT_EQ(colors({0, 0, 10, 5, 3, 9}),
              QVector<quint8>({245, 106, 106, 131, 170, 246, 147, 247, 173}));
    EXPECT_EQ(colors({0.5f, 0.5f, 0.25f, 0.75f, 1, 0, 0, 1}),
              QVector<quint8>({128, 246, 156, 176, 247, 138, 106, 243, 245, 223,
                               247, 147}));
    EXPECT_TRUE(colors({}).isEmpty());
    // viewer/dynamic-tracks.js randomQueryRanks: a seeded permutation.
    const QVector<int> ranks = randomQueryRanks(6);
    ASSERT_EQ(ranks.size(), 6);
    QSet<int> seen;
    for (int r : ranks) seen.insert(r);
    EXPECT_EQ(seen.size(), 6);
    EXPECT_EQ(randomQueryRanks(0).size(), 0);
    // Linear-space x1.6 boost re-encoded to sRGB (point-cloud.js shader):
    // 200 -> 246, 100 -> 125 (NOT the raw-byte products 255 / 160).
    EXPECT_EQ(highlightChannel(200), 246);
    EXPECT_EQ(highlightChannel(100), 125);
    EXPECT_EQ(highlightChannel(0), 0);
    EXPECT_EQ(highlightChannel(255), 255);
}

TEST(QMultiViewReconGeometry, GeometryConfidenceMatchesTorch) {
    // pi4/postprocess.py geometry_confidence run with torch 2.13 on a 12x16
    // grid: two slanted planes separated by a depth jump at column 7
    // (z = 2 + 0.02x left / 3.5 + 0.02x right), conf(0,0) = -1,
    // conf(2,3) = NaN, point(5,5).z = NaN, point(6,9).z = -1.
    const int H = 12, W = 16;
    std::vector<float> pts((size_t)H * W * 3), conf((size_t)H * W, 0.8f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float* p = &pts[((size_t)y * W + x) * 3];
            p[0] = float(x);
            p[1] = float(y);
            p[2] = (x < 7 ? 2.0f : 3.5f) + 0.02f * x;
        }
    conf[0] = -1.0f;
    conf[(size_t)2 * W + 3] = std::numeric_limits<float>::quiet_NaN();
    pts[((size_t)5 * W + 5) * 3 + 2] = std::numeric_limits<float>::quiet_NaN();
    pts[((size_t)6 * W + 9) * 3 + 2] = -1.0f;
    std::vector<uint8_t> mask((size_t)H * W, 0);
    geometry_confidence_zero_mask(pts.data(), conf.data(), H, W, mask.data());
    const char* expected[] = {
            "1000001100000000", "0000001100000000", "0001001100000000",
            "0000001100000000", "0000001100000000", "0000011100000000",
            "0000001101000000", "0000001100000000", "0000001100000000",
            "0000001100000000", "0000001100000000", "0000001100000000",
    };
    for (int y = 0; y < H; ++y)
        EXPECT_EQ(rowBits(mask.data(), y, W), QString::fromLatin1(expected[y]))
                << "row " << y;
    // A flat valid plane with uniform confidence has no zeroed pixel.
    std::fill(pts.begin(), pts.end(), 0.0f);
    std::fill(conf.begin(), conf.end(), 0.5f);
    for (size_t i = 0; i < (size_t)H * W; ++i) {
        pts[i * 3] = float(i % W);
        pts[i * 3 + 1] = float(i / W);
        pts[i * 3 + 2] = 1.0f;
    }
    geometry_confidence_zero_mask(pts.data(), conf.data(), H, W, mask.data());
    for (uint8_t v : mask) EXPECT_EQ(v, 0);
}

TEST(QMultiViewReconScene, BuildAppliesOfficialSceneRules) {
    const int W = 16, H = 12, T = 2;
    const size_t plane = (size_t)W * H;
    MultiViewReconResult r = syntheticResult(T, W, H);
    r.tracking = true;
    r.queryFrame = 0;
    r.dynamicMask.fill(1.0f, int(T * plane));
    r.dynamicMask[(size_t)1 * plane + 5] = 0.4f;  // native 0, dilated 1
    r.tracks3d.resize(int(T * plane * 3));
    r.tracks.resize(int(T * plane * 2));
    r.trackVisibility.fill(0.7f, int(T * plane));
    r.trackConfidence.fill(0.9f, int(T * plane));
    for (size_t i = 0; i < plane; ++i) {
        for (int g = 0; g < T; ++g) {
            float* w = r.tracks3d.data() + ((size_t)g * plane + i) * 3;
            w[0] = float(i % W);
            w[1] = float(i / W);
            w[2] = 5.0f;
            float* p = r.tracks.data() + ((size_t)g * plane + i) * 2;
            p[0] = float(i % W) + 0.4f;
            p[1] = float(i / W);
        }
    }
    r.tracks3d[((size_t)0 * plane + (2 * W + 3)) * 3] =
            std::numeric_limits<float>::quiet_NaN();  // ineligible query
    r.trackVisibility[(size_t)1 * plane + (2 * W + 8)] =
            0.4f;  // invisible in frame 1
    r.tracks[((size_t)1 * plane + (3 * W + 2)) * 2] =
            -1.0f;  // off-frame in frame 1

    Scene scene;
    QString error;
    ASSERT_TRUE(build(r, &scene, &error)) << error.toStdString();
    EXPECT_EQ(scene.width, W);
    EXPECT_EQ(scene.height, H);
    EXPECT_EQ(scene.frameCount, T);
    EXPECT_EQ(scene.sourceLabel, QStringLiteral("kart.mp4"));
    EXPECT_EQ(scene.sourceFps, 30.0);
    EXPECT_EQ(scene.timestamps, (QVector<double>{0.0, 1.0}));
    EXPECT_EQ(scene.pointLimit, int(plane));  // below the byte budget
    EXPECT_EQ(scene.chunkCount, 1);
    ASSERT_EQ(scene.frames.size(), T);
    for (int g = 0; g < T; ++g) {
        const Frame& f = scene.frames[g];
        ASSERT_EQ(f.xyz.size() / 3, int(plane) - 1)
                << g;  // the NaN hole is dropped
        EXPECT_EQ(f.finitePoints, int(plane) - 1);
        // Every finite point is selected in ascending pixel order: slot k is
        // pixel k for k < 2 and pixel k + 1 after the hole at 2.
        EXPECT_FLOAT_EQ(f.conf[2], 0.01f);  // pixel 3
        EXPECT_EQ(f.conf[4], 0.0f);  // pixel 5: NaN publishes as 0, point kept
        EXPECT_EQ(f.conf[6], 0.0f);  // pixel 7: negative publishes as 0
        EXPECT_FLOAT_EQ(f.xyz[0], 0.0f);
        EXPECT_FLOAT_EQ(f.xyz[2], 1.0f + 0.1f * g);
        EXPECT_FLOAT_EQ(f.xyz[3 * 3], 4.0f);  // slot 3 = pixel 4
        EXPECT_EQ(f.rgb[(size_t)3 * 3], uchar(16 * 4));
        EXPECT_EQ(f.rgb[(size_t)3 * 3 + 1], uchar(0));
        EXPECT_EQ(f.rgb[(size_t)3 * 3 + 2], uchar(7));
        EXPECT_EQ(f.image, QStringLiteral("frames/%1.jpg")
                                   .arg(g, 6, 10, QLatin1Char('0')));
        EXPECT_FLOAT_EQ(f.cameraToWorld[5], 1.0f);
        EXPECT_EQ(f.start, g * (int(plane) - 1));  // chunk-relative
    }
    // Motion flags: bit0 native, bit1 dilated background.
    EXPECT_TRUE(scene.hasMotionMask);
    EXPECT_EQ(scene.frames[0].motion[0], 3);
    EXPECT_EQ(scene.frames[1].motion[0], 3);
    EXPECT_EQ(scene.frames[1].motion[4],
              2);  // pixel 5: 0.4 < 0.5 native, inside the 11x11 dilation
    EXPECT_EQ(scene.frames[1].motion[5], 3);  // pixel 6 is native again
    // Preview: every finite & conf >= 0.05 point, in concatenated order.
    EXPECT_EQ(scene.previewFinite,
              (QVector<int>{int(plane) - 1, int(plane) - 1}));
    EXPECT_EQ(scene.previewEligible,
              (QVector<int>{int(plane) - 4, int(plane) - 4}));
    ASSERT_EQ(scene.previewXyz.size() / 3, 2 * (int(plane) - 4));
    EXPECT_FLOAT_EQ(scene.previewXyz[0], 0.0f);
    EXPECT_FLOAT_EQ(scene.previewXyz[3], 1.0f);
    EXPECT_FLOAT_EQ(scene.previewXyz[6],
                    4.0f);  // idx 2 (hole) and 3 (conf) skipped
    EXPECT_EQ(scene.previewRgb[6], uchar(16 * 4));
    EXPECT_FLOAT_EQ(scene.previewXyz[(size_t)(int(plane) - 4) * 3 + 2], 1.1f);
    // Tracks: motion_only -> eligible queries are the eroded (5x5) trajectory
    // mask of the query frame with a finite world point: rows/cols 2..13
    // (12 x 8 = 96) minus the NaN at (3, 2).
    ASSERT_TRUE(scene.hasTracks);
    const TrackArrays& t = scene.tracks;
    EXPECT_EQ(t.queryFrame, 0);
    EXPECT_EQ(t.queryCount, 95);
    EXPECT_EQ(t.frameCount, T);
    EXPECT_TRUE(t.motionMaskFilter);
    EXPECT_EQ(t.queryUv[0], 2.0f);
    EXPECT_EQ(t.queryUv[1], 2.0f);
    EXPECT_EQ(t.queryUv[2], 4.0f);  // (3, 2) excluded
    EXPECT_EQ(t.queryUv[3], 2.0f);
    EXPECT_EQ(t.queryRgb[0], uchar(16 * 2));
    EXPECT_EQ(t.queryRgb[1], uchar(20 * 2));
    EXPECT_FLOAT_EQ(t.worldXyz[0], 2.0f);
    EXPECT_FLOAT_EQ(t.worldXyz[2], 5.0f);
    int valid0 = 0, valid1 = 0;
    for (int k = 0; k < t.queryCount; ++k) {
        valid0 += t.valid[k];
        valid1 += t.valid[t.queryCount + k];
    }
    EXPECT_EQ(valid0, 95);
    // Frame 1: the invisible and the off-frame query, plus the four eroded
    // queries (4..7, 2) around the non-motion pixel (5, 0) of its mask.
    EXPECT_EQ(valid1, 95 - 2 - 4);
    EXPECT_EQ(t.valid[t.queryCount + (4 - 2) - 1],
              0);  // (4, 2) is eroded in frame 1
    const int k40 = (2 * W + 8) - (2 * W + 2) -
                    1;  // rank of idx 40 after the excluded 35
    EXPECT_EQ(t.valid[(size_t)t.queryCount + k40], 0);
    EXPECT_EQ(t.valid[0], 1);
}

TEST(QMultiViewReconScene, BuildSharesOneNumpyStreamOverFrames) {
    // 128 frames of 128x128: point_limit = 40_000_000 // (128 * 20) = 15625
    // and every frame draws choice(16384, 15625) from the shared generator
    // (tail-shuffle path). numpy reference: first ten sorted indices of frame
    // 0 and frame 127.
    const int T = 128, W = 128, H = 128;
    MultiViewReconResult r = syntheticResult(T, W, H);
    Scene scene;
    QString error;
    ASSERT_TRUE(build(r, &scene, &error)) << error.toStdString();
    EXPECT_EQ(scene.pointLimit, 15625);
    EXPECT_EQ(scene.chunkCount, 16);
    ASSERT_EQ(scene.frames.size(), T);
    for (int g = 0; g < T; ++g) {
        ASSERT_EQ(scene.frames[g].xyz.size() / 3, 15625) << g;
        EXPECT_EQ(scene.frames[g].finitePoints, W * H - 1);  // the NaN hole
    }
    // Sorted positions inside the finite list (hole at pixel 2 skipped).
    const int frame0[10] = {0, 1, 3, 4, 5, 6, 7, 8, 9, 10};
    const int frame127[10] = {0, 1, 3, 4, 5, 6, 7, 8, 10, 11};
    for (int k = 0; k < 10; ++k) {
        EXPECT_FLOAT_EQ(scene.frames[0].xyz[(size_t)k * 3], float(frame0[k]));
        EXPECT_FLOAT_EQ(scene.frames[127].xyz[(size_t)k * 3],
                        float(frame127[k]));
    }
    EXPECT_EQ(scene.frames[8].chunk, 1);
    EXPECT_EQ(scene.frames[8].start, 0);
    EXPECT_EQ(scene.frames[1].start, 15625);
    EXPECT_FALSE(scene.hasTracks);
    EXPECT_FALSE(scene.hasMotionMask);
    // Preview: capped to 10 MB minus the header (181 bytes) at 15 bytes per
    // point (_save_preview); numpy reference: the first sorted positions of
    // default_rng(20261114).choice(2096640, 666654) are 0 2 5 6 10 13 17 21
    // into the eligible list [0 1 4 6 8 9 10 11 12 13 14 ...] of frame 0.
    EXPECT_EQ(scene.previewFinite[0], W * H - 1);
    EXPECT_EQ(scene.previewEligible[0], W * H - 4);
    EXPECT_EQ(scene.previewXyz.size() / 3, (kPreviewMaxBytes - 181) / 15);
    const float previewX[8] = {0, 4, 9, 10, 14, 17, 21, 25};
    for (int k = 0; k < 8; ++k)
        EXPECT_FLOAT_EQ(scene.previewXyz[(size_t)k * 3], previewX[k]) << k;
    // Degenerate results are refused with an accurate reason.
    MultiViewReconResult bad = syntheticResult(1, 4, 4);
    bad.frameConf.clear();
    EXPECT_FALSE(build(bad, &scene, &error));
    EXPECT_TRUE(error.contains(QStringLiteral("confidence")))
            << error.toStdString();
    bad = syntheticResult(1, 4, 4);
    bad.frameImages.clear();
    EXPECT_FALSE(build(bad, &scene, &error));
    EXPECT_TRUE(error.contains(QStringLiteral("images")))
            << error.toStdString();
}

TEST(QMultiViewReconSceneExport, ZipWriterRoundTrip) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QString path = dir.filePath(QStringLiteral("scene.zip"));
    QByteArray big;
    for (int i = 0; i < 20000; ++i) big.append(char('a' + (i % 26)));
    QByteArray stored =
            QByteArray("PK\3\4 raw bytes ", 15);  // embedded NUL bytes
    stored.append('\0');
    stored.append('\1');
    {
        ZipWriter zip(path);
        ASSERT_TRUE(zip.isOpen());
        EXPECT_TRUE(zip.addFile(QStringLiteral("deflated.txt"), big));
        EXPECT_TRUE(zip.addFile(QStringLiteral("stored.bin"), stored, false));
        QString error;
        EXPECT_TRUE(zip.finish(&error)) << error.toStdString();
    }
    QFile file(path);
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    QByteArray bytes = file.readAll();
    QVector<ZipMember> zip;
    ASSERT_TRUE(readZip(bytes, &zip));
    ASSERT_EQ(zip.size(), 2);
    EXPECT_EQ(zip[0].name, QStringLiteral("deflated.txt"));
    EXPECT_EQ(zip[0].method, 8);
    EXPECT_LT(zip[0].compressed, quint32(big.size()));
    EXPECT_EQ(zip[0].size, quint32(big.size()));
    EXPECT_EQ(zip[0].crc,
              crc32(0, reinterpret_cast<const Bytef*>(big.constData()),
                    uInt(big.size())));
    EXPECT_EQ(zip[0].data, big);
    EXPECT_EQ(zip[1].name, QStringLiteral("stored.bin"));
    EXPECT_EQ(zip[1].method, 0);
    EXPECT_EQ(zip[1].data, stored);
    EXPECT_EQ(zip[1].crc,
              crc32(0, reinterpret_cast<const Bytef*>(stored.constData()),
                    uInt(stored.size())));
}

TEST(QMultiViewReconSceneExport, SceneZipMatchesPi4SceneV1) {
    const int T = 10, W = 16, H = 12;
    const size_t plane = (size_t)W * H;
    MultiViewReconResult r = syntheticResult(T, W, H);
    r.tracking = true;
    r.queryFrame = 3;
    r.tracks3d.resize((size_t)T * plane * 3);
    r.tracks.resize((size_t)T * plane * 2);
    r.trackVisibility.fill(1.0f, int(T * plane));
    r.trackConfidence.fill(0.9f, int(T * plane));
    for (size_t i = 0; i < plane; ++i)
        for (int g = 0; g < T; ++g) {
            float* w = r.tracks3d.data() + ((size_t)g * plane + i) * 3;
            w[0] = float(i % W);
            w[1] = float(i / W);
            w[2] = 5.0f;
        }
    Scene scene;
    QString error;
    ASSERT_TRUE(build(r, &scene, &error)) << error.toStdString();
    ASSERT_TRUE(scene.hasTracks);
    EXPECT_FALSE(scene.tracks.motionMaskFilter);  // no motion mask published

    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QString path = dir.filePath(QStringLiteral("kart_scene.zip"));
    ASSERT_TRUE(writeSceneZip(scene, path, &error)) << error.toStdString();
    QFile file(path);
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    QByteArray bytes = file.readAll();
    EXPECT_LT(bytes.size(), 40 * 1000 * 1000 + 2 * 1000 * 1000);
    QVector<ZipMember> zip;
    ASSERT_TRUE(readZip(bytes, &zip));
    QStringList names;
    for (const ZipMember& m : zip) names << m.name;
    EXPECT_EQ(names.filter(QStringLiteral("frames/")).size(), T);
    EXPECT_EQ(names.filter(QStringLiteral("points/")).size(),
              2);  // 8-frame chunks
    EXPECT_TRUE(names.contains(QStringLiteral("pc_preview.ply")));
    EXPECT_TRUE(names.contains(QStringLiteral("tracks.bin")));
    EXPECT_TRUE(names.contains(QStringLiteral("points/000000.bin")));
    EXPECT_TRUE(names.contains(QStringLiteral("points/000008.bin")));
    EXPECT_TRUE(names.contains(QStringLiteral("scene.json")));
    EXPECT_EQ(names.last(), QStringLiteral("scene.json"));

    const ZipMember* json = member(zip, QStringLiteral("scene.json"));
    ASSERT_NE(json, nullptr);
    EXPECT_TRUE(json->data.endsWith('\n'));
    QJsonParseError perr;
    const QJsonDocument doc = QJsonDocument::fromJson(json->data, &perr);
    ASSERT_TRUE(doc.isObject()) << perr.errorString().toStdString();
    const QJsonObject root = doc.object();
    EXPECT_EQ(root.value(QStringLiteral("format")).toString(),
              QStringLiteral("pi4_scene_v1"));
    EXPECT_EQ(root.value(QStringLiteral("coordinates")).toString(),
              QStringLiteral("metric_world"));
    EXPECT_EQ(root.value(QStringLiteral("camera_convention")).toString(),
              QStringLiteral("camera_to_world"));
    EXPECT_EQ(root.value(QStringLiteral("metric_scale")).toDouble(), 1.0);
    const QJsonObject source = root.value(QStringLiteral("source")).toObject();
    EXPECT_EQ(source.value(QStringLiteral("source")).toString(),
              QStringLiteral("kart.mp4"));
    EXPECT_EQ(source.value(QStringLiteral("source_fps")).toDouble(), 30.0);
    EXPECT_EQ(source.value(QStringLiteral("source_timestamps_s"))
                      .toArray()
                      .size(),
              T);
    EXPECT_EQ(source.value(QStringLiteral("source_frame_indices"))
                      .toArray()[3]
                      .toInt(),
              90);
    const QJsonArray frames = root.value(QStringLiteral("frames")).toArray();
    ASSERT_EQ(frames.size(), T);
    const QJsonObject f0 = frames[0].toObject();
    EXPECT_EQ(f0.value(QStringLiteral("count")).toInt(), int(plane) - 1);
    EXPECT_EQ(f0.value(QStringLiteral("finite_points")).toInt(),
              int(plane) - 1);
    EXPECT_EQ(f0.value(QStringLiteral("chunk")).toInt(), 0);
    EXPECT_EQ(f0.value(QStringLiteral("start")).toInt(), 0);
    EXPECT_EQ(f0.value(QStringLiteral("image")).toString(),
              QStringLiteral("frames/000000.jpg"));
    EXPECT_EQ(frames[1].toObject().value(QStringLiteral("start")).toInt(),
              int(plane) - 1);
    EXPECT_EQ(frames[8].toObject().value(QStringLiteral("chunk")).toInt(), 1);
    EXPECT_EQ(frames[8].toObject().value(QStringLiteral("start")).toInt(), 0);
    EXPECT_EQ(f0.value(QStringLiteral("camera_to_world"))
                      .toArray()[0]
                      .toArray()[0]
                      .toDouble(),
              1.0);
    const QJsonObject preview =
            root.value(QStringLiteral("preview")).toObject();
    EXPECT_EQ(preview.value(QStringLiteral("sampling")).toString(),
              QStringLiteral("random_without_replacement_after_filtering"));
    EXPECT_EQ(preview.value(QStringLiteral("sampling_seed")).toDouble(),
              20261114.0);
    EXPECT_EQ(preview.value(QStringLiteral("confidence_threshold")).toDouble(),
              0.05);
    EXPECT_EQ(preview.value(QStringLiteral("points")).toInt(),
              scene.previewXyz.size() / 3);
    EXPECT_EQ(preview.value(QStringLiteral("depth_normal_edge"))
                      .toObject()
                      .contains(QStringLiteral("confidence_value")),
              false);
    EXPECT_EQ(preview.value(QStringLiteral("eligible_points_per_frame"))
                      .toArray()[0]
                      .toInt(),
              int(plane) - 4);
    const QJsonObject viewer = root.value(QStringLiteral("viewer")).toObject();
    EXPECT_EQ(viewer.value(QStringLiteral("sampling")).toString(),
              QStringLiteral("random_without_replacement"));
    EXPECT_EQ(viewer.value(QStringLiteral("sampling_seed")).toDouble(),
              20261114.0);
    EXPECT_EQ(viewer.value(QStringLiteral("chunk_frames")).toInt(), 8);
    EXPECT_EQ(viewer.value(QStringLiteral("pointcloud_mode")).toString(),
              QStringLiteral("confidence_filterable_preview"));
    EXPECT_EQ(viewer.value(QStringLiteral("max_bytes")).toDouble(), 40000000.0);
    EXPECT_EQ(viewer.value(QStringLiteral("has_motion_mask")).toBool(), false);
    EXPECT_TRUE(viewer.value(QStringLiteral("motion_mask_threshold")).isNull());
    EXPECT_EQ(viewer.value(QStringLiteral("confidence"))
                      .toObject()
                      .value(QStringLiteral("depth_normal_edge"))
                      .toObject()
                      .value(QStringLiteral("confidence_value"))
                      .toInt(),
              0);
    const QJsonArray chunks = viewer.value(QStringLiteral("chunks")).toArray();
    ASSERT_EQ(chunks.size(), 2);
    const QJsonObject c0 = chunks[0].toObject();
    EXPECT_EQ(c0.value(QStringLiteral("file")).toString(),
              QStringLiteral("points/000000.bin"));
    const ZipMember* bin = member(zip, QStringLiteral("points/000000.bin"));
    ASSERT_NE(bin, nullptr);
    EXPECT_EQ(bin->size, c0.value(QStringLiteral("bytes")).toInt());
    const QJsonObject arrays = c0.value(QStringLiteral("arrays")).toObject();
    EXPECT_EQ(arrays.value(QStringLiteral("position"))
                      .toObject()
                      .value(QStringLiteral("dtype"))
                      .toString(),
              QStringLiteral("<f4"));
    EXPECT_EQ(arrays.value(QStringLiteral("position"))
                      .toObject()
                      .value(QStringLiteral("offset"))
                      .toInt(),
              0);
    // The final two-frame chunk needs padding after the color and motion
    // arrays. Check that its offsets point past the padding.
    for (const QJsonValue& chunk : chunks) {
        const QJsonObject chunkArrays =
                chunk.toObject().value(QStringLiteral("arrays")).toObject();
        for (const QString& key : chunkArrays.keys()) {
            const QJsonObject array = chunkArrays.value(key).toObject();
            EXPECT_EQ(array.value(QStringLiteral("offset")).toInt() % 4, 0)
                    << key.toStdString();
        }
    }
    EXPECT_FLOAT_EQ(*reinterpret_cast<const float*>(
                            bin->data.constData() +
                            arrays.value(QStringLiteral("position"))
                                    .toObject()
                                    .value(QStringLiteral("offset"))
                                    .toInt()),
                    scene.frames[0].xyz[0]);
    const QJsonObject tracks = root.value(QStringLiteral("tracks")).toObject();
    EXPECT_EQ(tracks.value(QStringLiteral("file")).toString(),
              QStringLiteral("tracks.bin"));
    EXPECT_EQ(tracks.value(QStringLiteral("query_frame")).toInt(), 3);
    EXPECT_EQ(tracks.value(QStringLiteral("query_count")).toInt(),
              scene.tracks.queryCount);
    EXPECT_TRUE(tracks.value(QStringLiteral("motion_mask_filter")).isNull());
    const ZipMember* tb = member(zip, QStringLiteral("tracks.bin"));
    ASSERT_NE(tb, nullptr);
    EXPECT_EQ(tb->size, tracks.value(QStringLiteral("bytes")).toInt());
    for (const QJsonValue& v :
         tracks.value(QStringLiteral("arrays")).toObject())
        EXPECT_EQ(v.toObject().value(QStringLiteral("offset")).toInt() % 4, 0);
    const ZipMember* ply = member(zip, QStringLiteral("pc_preview.ply"));
    ASSERT_NE(ply, nullptr);
    EXPECT_TRUE(ply->data.startsWith(plyHeader(scene.previewXyz.size() / 3)));
    EXPECT_EQ(ply->size, plyHeader(scene.previewXyz.size() / 3).size() +
                                 scene.previewXyz.size() / 3 * 15);
    const ZipMember* jpg = member(zip, QStringLiteral("frames/000003.jpg"));
    ASSERT_NE(jpg, nullptr);
    QImage image = QImage::fromData(jpg->data);
    EXPECT_FALSE(image.isNull());
    EXPECT_EQ(image.size(), QSize(W, H));

    Scene imported;
    ASSERT_TRUE(readSceneZip(path, &imported, &error)) << error.toStdString();
    EXPECT_EQ(imported.width, scene.width);
    EXPECT_EQ(imported.height, scene.height);
    EXPECT_EQ(imported.sourceLabel, scene.sourceLabel);
    EXPECT_EQ(imported.sourceFrameIndices, scene.sourceFrameIndices);
    EXPECT_EQ(imported.timestamps, scene.timestamps);
    EXPECT_EQ(imported.previewXyz, scene.previewXyz);
    EXPECT_EQ(imported.previewRgb, scene.previewRgb);
    EXPECT_EQ(imported.previewFinite, scene.previewFinite);
    EXPECT_EQ(imported.previewEligible, scene.previewEligible);
    EXPECT_EQ(imported.tracks.queryFrame, scene.tracks.queryFrame);
    EXPECT_EQ(imported.tracks.queryUv, scene.tracks.queryUv);
    EXPECT_EQ(imported.tracks.queryRgb, scene.tracks.queryRgb);
    EXPECT_EQ(imported.tracks.worldXyz, scene.tracks.worldXyz);
    EXPECT_EQ(imported.tracks.pixelXy, scene.tracks.pixelXy);
    EXPECT_EQ(imported.tracks.visibility, scene.tracks.visibility);
    EXPECT_EQ(imported.tracks.confidence, scene.tracks.confidence);
    EXPECT_EQ(imported.tracks.valid, scene.tracks.valid);
    ASSERT_EQ(imported.frames.size(), scene.frames.size());
    for (int g = 0; g < T; ++g) {
        EXPECT_EQ(imported.frames[g].xyz, scene.frames[g].xyz);
        EXPECT_EQ(imported.frames[g].rgb, scene.frames[g].rgb);
        EXPECT_EQ(imported.frames[g].conf, scene.frames[g].conf);
        EXPECT_EQ(imported.frames[g].motion, scene.frames[g].motion);
        EXPECT_EQ(imported.frames[g].start, scene.frames[g].start);
        EXPECT_EQ(imported.images[g].size(), scene.images[g].size());
        for (int k = 0; k < 16; ++k)
            EXPECT_EQ(imported.frames[g].cameraToWorld[k],
                      scene.frames[g].cameraToWorld[k]);
    }
    const QString roundTrip = dir.filePath(QStringLiteral("round-trip.zip"));
    ASSERT_TRUE(writeSceneZip(imported, roundTrip, &error))
            << error.toStdString();
    Scene restored;
    ASSERT_TRUE(readSceneZip(roundTrip, &restored, &error))
            << error.toStdString();
    EXPECT_EQ(restored.tracks.worldXyz, scene.tracks.worldXyz);

    // Failed imports must leave the caller's existing scene intact.
    for (int bad = 0; bad < 3; ++bad) {
        QJsonObject broken = root;
        if (bad == 0) {
            QJsonObject v = viewer;
            QJsonArray cc = chunks;
            QJsonObject chunk = cc[0].toObject();
            QJsonObject aa = chunk.value(QStringLiteral("arrays")).toObject();
            QJsonObject position =
                    aa.value(QStringLiteral("position")).toObject();
            position.insert(QStringLiteral("offset"), 2147483644);
            aa.insert(QStringLiteral("position"), position);
            chunk.insert(QStringLiteral("arrays"), aa);
            cc[0] = chunk;
            v.insert(QStringLiteral("chunks"), cc);
            broken.insert(QStringLiteral("viewer"), v);
        } else {
            QJsonArray ff = frames;
            QJsonObject frame = ff[0].toObject();
            frame.insert(bad == 1 ? QStringLiteral("image")
                                  : QStringLiteral("camera_to_world"),
                         bad == 1 ? QJsonValue(QStringLiteral("../outside.jpg"))
                                  : QJsonValue(QJsonArray()));
            ff[0] = frame;
            broken.insert(QStringLiteral("frames"), ff);
        }
        const QString badImport =
                dir.filePath(QStringLiteral("bad-import-%1.zip").arg(bad));
        ZipWriter writer(badImport);
        ASSERT_TRUE(writer.isOpen());
        for (const ZipMember& entry : zip)
            ASSERT_TRUE(writer.addFile(
                    entry.name, entry.name == QStringLiteral("scene.json")
                                        ? QJsonDocument(broken).toJson()
                                        : entry.data));
        ASSERT_TRUE(writer.finish(&error));
        imported.sourceLabel = QStringLiteral("unchanged");
        EXPECT_FALSE(readSceneZip(badImport, &imported, &error));
        EXPECT_FALSE(error.isEmpty());
        EXPECT_EQ(imported.sourceLabel, QStringLiteral("unchanged"));
    }
    // The camera poses must be finite.
    Scene nan = scene;
    nan.frames[4].cameraToWorld[7] = std::numeric_limits<float>::quiet_NaN();
    const QString badPath = dir.filePath(QStringLiteral("bad.zip"));
    EXPECT_FALSE(writeSceneZip(nan, badPath, &error));
    EXPECT_FALSE(error.isEmpty());
    EXPECT_FALSE(QFile::exists(badPath));
    // scene.json alone carries no viewer block.
    const QByteArray plain = sceneJson(scene);
    EXPECT_FALSE(QJsonDocument::fromJson(plain).object().contains(
            QStringLiteral("viewer")));
}

// ---- Pi4 Space load_images contract (MultiViewReconPi4Sampling)
// ---------------

// Target = the first frame's aspect, longest side 512, every side a multiple
// of 16 (Python round(): half to even). These are the seven official example
// videos plus the half-even ties and an aspect beyond the [0.5, 2.0] crop the
// generic max_size mode would apply (the Space keeps the full frame).
TEST(Pi4Sampling, TargetSizeMatchesOfficialLoadImages) {
    struct Case {
        int w, h, tw, th;
    };
    const Case cases[] = {
            {512, 288, 512, 288},  // bmx / kart / figure_skating
            {288, 512, 288, 512},  // cycling
            {216, 384, 288, 512},  // modern_home
            {384, 216, 512, 288},  // waterfall_surfing
            {384, 156, 512, 208},  // rooftop_pursuit (2.46:1, no crop)
            {640, 256, 512, 208},  // 0.4:1, no crop
            {408, 512, 416, 512},  // 25.5 -> 26 (half to even)
            {424, 512, 416, 512},  // 26.5 -> 26
            {16, 16, 512, 512},    // smallest frame scales up like the rest
    };
    for (const Case& c : cases) {
        EXPECT_EQ(MultiViewReconPi4Sampling::targetSize(c.w, c.h, 512),
                  QSize(c.tw, c.th))
                << c.w << "x" << c.h;
    }
}

namespace {

QImage gradientFrame(int w, int h) {
    QImage image(w, h, QImage::Format_RGB888);
    for (int y = 0; y < h; ++y) {
        uchar* line = image.scanLine(y);
        for (int x = 0; x < w; ++x) {
            line[x * 3 + 0] = uchar((x * 7 + y * 3) & 255);
            line[x * 3 + 1] = uchar((x * 3 + y * 11) & 255);
            line[x * 3 + 2] = uchar((x * 13 + y * 5) & 255);
        }
    }
    return image;
}

}  // namespace

// Image branch: every frame takes the first frame's target; a frame already
// at the target is kept byte-for-byte (the model sees the official pixels).
TEST(Pi4Sampling, ResizeFramesSharesTheFirstFrameTarget) {
    QVector<QImage> frames;
    frames << gradientFrame(512, 288);
    const QByteArray exact(reinterpret_cast<const char*>(frames[0].constBits()),
                           frames[0].sizeInBytes());
    frames << gradientFrame(1024, 576) << gradientFrame(216, 384);
    ASSERT_TRUE(MultiViewReconPi4Sampling::resizeFrames(&frames, 512));
    ASSERT_EQ(frames.size(), 3);
    for (const QImage& f : frames) EXPECT_EQ(f.size(), QSize(512, 288));
    EXPECT_EQ(QByteArray(reinterpret_cast<const char*>(frames[0].constBits()),
                         frames[0].sizeInBytes()),
              exact);
    EXPECT_FALSE(frames[1].isNull());
    EXPECT_FALSE(frames[2].isNull());
    QVector<QImage> none;
    EXPECT_FALSE(MultiViewReconPi4Sampling::resizeFrames(&none, 512));
    QVector<QImage> portrait;
    portrait << gradientFrame(216, 384) << gradientFrame(384, 156);
    ASSERT_TRUE(MultiViewReconPi4Sampling::resizeFrames(&portrait, 512));
    EXPECT_EQ(portrait[0].size(), QSize(288, 512));
    EXPECT_EQ(portrait[1].size(), QSize(288, 512));
}

#ifdef HAS_OPENCV_FACE_CAPTURE
// Video branch: a 10-frame synthetic clip whose frame i is the gray level
// 20*i. The official loader samples index % stride == 0 counted from 0, so
// stride 3 keeps frames 0, 3, 6, 9 (a regression guard for the shared
// decoder reporting the NEXT frame position).
TEST(Pi4Sampling, SampleVideoUsesOfficialZeroBasedIndices) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QString path = dir.filePath(QStringLiteral("clip.avi"));
    const int W = 64, H = 48;
    cv::VideoWriter writer(path.toStdString(),
                           cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 15.0,
                           cv::Size(W, H));
    ASSERT_TRUE(writer.isOpened()) << "no MJPG video writer in this OpenCV";
    for (int i = 0; i < 10; ++i) {
        cv::Mat frame(H, W, CV_8UC3, cv::Scalar(i * 20, i * 20, i * 20));
        writer << frame;
    }
    writer.release();
    QVector<QImage> frames;
    QVector<int> indices;
    double fps = 0.0;
    QString error;
    ASSERT_TRUE(MultiViewReconPi4Sampling::sampleVideo(path, 3, 0, 64, &frames,
                                                       &indices, &fps, &error))
            << error.toStdString();
    EXPECT_EQ(indices, (QVector<int>{0, 3, 6, 9}));
    ASSERT_EQ(frames.size(), 4);
    EXPECT_NEAR(fps, 15.0, 0.5);
    for (int k = 0; k < frames.size(); ++k) {
        ASSERT_EQ(frames[k].size(), QSize(W, H));
        const QImage rgb = frames[k].convertToFormat(QImage::Format_RGB888);
        // MJPG is lossy: the flat gray level survives within a few LSB.
        const int level = rgb.constScanLine(H / 2)[(W / 2) * 3];
        EXPECT_NEAR(level, indices[k] * 20, 6) << k;
        EXPECT_NEAR(rgb.constScanLine(H / 4)[(W / 4) * 3 + 1], indices[k] * 20,
                    6)
                << k;
    }
    // Frame limit and stride 1.
    QVector<QImage> two;
    QVector<int> twoIdx;
    ASSERT_TRUE(MultiViewReconPi4Sampling::sampleVideo(path, 3, 2, 64, &two,
                                                       &twoIdx, &fps, &error));
    EXPECT_EQ(twoIdx, (QVector<int>{0, 3}));
    QVector<QImage> all;
    QVector<int> allIdx;
    ASSERT_TRUE(MultiViewReconPi4Sampling::sampleVideo(path, 1, 0, 512, &all,
                                                       &allIdx, &fps, &error));
    EXPECT_EQ(allIdx, (QVector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));
    // Upscale to the official 512 target: 64x48 -> 512x384.
    EXPECT_EQ(all[0].size(), QSize(512, 384));
    // Failures keep the outputs empty and name the reason.
    QVector<QImage> bad;
    QVector<int> badIdx;
    EXPECT_FALSE(MultiViewReconPi4Sampling::sampleVideo(
            dir.filePath(QStringLiteral("missing.mp4")), 1, 0, 512, &bad,
            &badIdx, &fps, &error));
    EXPECT_TRUE(bad.isEmpty());
    EXPECT_TRUE(badIdx.isEmpty());
    EXPECT_FALSE(error.isEmpty());
}
#endif  // HAS_OPENCV_FACE_CAPTURE

#ifdef HAS_OPENCV_FACE_CAPTURE
// LoopMap video helpers: scan (frame count / fps / size), keyframe
// extraction and Reconstruction-mode fps sampling follow the demo's
// _extract_sampled_video_frames / loopmap.slam scan_video contracts.
TEST(QMultiViewReconLoopSlam, VideoScanExtractAndFpsSampling) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QString path = dir.filePath(QStringLiteral("loop_clip.avi"));
    const int W = 64, H = 48;
    cv::VideoWriter writer(path.toStdString(),
                           cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 15.0,
                           cv::Size(W, H));
    ASSERT_TRUE(writer.isOpened()) << "no MJPG video writer in this OpenCV";
    for (int i = 0; i < 10; ++i) {
        cv::Mat frame(H, W, CV_8UC3, cv::Scalar(i * 20, i * 20, i * 20));
        writer << frame;
    }
    writer.release();

    int numFrames = 0, width = 0, height = 0;
    double fps = 0.0;
    QVector<double> presentationTimes;
    QString error;
    ASSERT_TRUE(MultiViewReconLoopSlam::scanVideo(path, &numFrames, &fps,
                                                  &width, &height,
                                                  &presentationTimes, &error))
            << error.toStdString();
    EXPECT_EQ(numFrames, 10);
    EXPECT_NEAR(fps, 15.0, 0.5);
    EXPECT_EQ(width, W);
    EXPECT_EQ(height, H);
    if (!presentationTimes.isEmpty()) {
        EXPECT_EQ(presentationTimes.size(), 10);
        for (int i = 1; i < presentationTimes.size(); ++i) {
            EXPECT_GT(presentationTimes[i], presentationTimes[i - 1]);
        }
    }

    QVector<QImage> frames;
    ASSERT_TRUE(MultiViewReconLoopSlam::extractVideoFrames(
            path, QVector<int>{0, 3, 9}, &frames, &error))
            << error.toStdString();
    ASSERT_EQ(frames.size(), 3);
    for (int k = 0; k < 3; ++k) {
        ASSERT_EQ(frames[k].size(), QSize(W, H));
        const QImage rgb = frames[k].convertToFormat(QImage::Format_RGB888);
        const int level = rgb.constScanLine(H / 2)[(W / 2) * 3];
        const int expected = (k == 0 ? 0 : (k == 1 ? 60 : 180));
        EXPECT_NEAR(level, expected, 8) << k;
    }
    EXPECT_FALSE(MultiViewReconLoopSlam::extractVideoFrames(
            path, QVector<int>{10}, &frames, &error));
    EXPECT_FALSE(error.isEmpty());

    // fps 2 on a 15 fps clip: every = round(15/2) = 8 (half to even).
    QVector<QImage> sampled;
    QVector<int> indices;
    int resolvedEvery = 0;
    ASSERT_TRUE(MultiViewReconLoopSlam::sampleVideoAtFps(
            path, 2.0, &sampled, &indices, &fps, &error, &resolvedEvery))
            << error.toStdString();
    EXPECT_EQ(indices, (QVector<int>{0, 8}));
    EXPECT_EQ(resolvedEvery, 8);
    ASSERT_EQ(sampled.size(), 2);
    EXPECT_EQ(sampled[0].size(), QSize(W, H));
    // Upstream loopmap-infer --video-every: index % every == 0.
    QVector<QImage> everyFrames;
    QVector<int> everyIdx;
    ASSERT_TRUE(MultiViewReconLoopSlam::sampleVideoEvery(
            path, 3, &everyFrames, &everyIdx, &fps, &error))
            << error.toStdString();
    EXPECT_EQ(everyIdx, (QVector<int>{0, 3, 6, 9}));
    ASSERT_EQ(everyFrames.size(), 4);
    EXPECT_EQ(everyFrames[0].size(), QSize(W, H));
    EXPECT_FALSE(MultiViewReconLoopSlam::sampleVideoEvery(
            path, 0, &everyFrames, &everyIdx, &fps, &error));
    EXPECT_FALSE(error.isEmpty());
    EXPECT_FALSE(MultiViewReconLoopSlam::sampleVideoAtFps(
            dir.filePath(QStringLiteral("missing.mp4")), 1.0, &sampled,
            &indices, &fps, &error));
}
#endif  // HAS_OPENCV_FACE_CAPTURE

// Official viewer camera-layer.js contract: Pi4 publishes no intrinsics, so
// the display focal is synthesized from the glyph corners (+-aspect, +-1,
// 2.5); published focals pass through untouched.
TEST(MultiViewReconCameraLayer, FocalFallbackMatchesOfficialGlyph) {
    EXPECT_FLOAT_EQ(MultiViewReconGeometry::camera_layer_focal_px(800.0f, 512),
                    800.0f);
    EXPECT_FLOAT_EQ(MultiViewReconGeometry::camera_layer_focal_px(0.0f, 512),
                    640.0f);
    EXPECT_FLOAT_EQ(MultiViewReconGeometry::camera_layer_focal_px(-1.0f, 384),
                    480.0f);
    // tan(vfov/2) = (H/2) / focal = 1/2.5 exactly (official corner depth).
    const float focal =
            MultiViewReconGeometry::camera_layer_focal_px(0.0f, 518);
    EXPECT_FLOAT_EQ(0.5f * 518.0f / focal, 0.4f);
}

// Official CameraLayer samples at most 72 cameras (point-sampling.js
// linspaceIndices): floor(i * (total-1) / (count-1)), endpoints included.
TEST(MultiViewReconCameraLayer, ViewIndicesLinspaceCap72) {
    const std::vector<int> many =
            MultiViewReconGeometry::camera_layer_view_indices(148);
    ASSERT_EQ(many.size(), 72u);
    EXPECT_EQ(many.front(), 0);
    EXPECT_EQ(many.back(), 147);
    for (size_t i = 0; i < many.size(); ++i) {
        EXPECT_EQ(many[i], int(i * 147 / 71));
        if (i > 0) {
            EXPECT_GT(many[i], many[i - 1]);
        }
    }
    const std::vector<int> few =
            MultiViewReconGeometry::camera_layer_view_indices(5);
    EXPECT_EQ(few, (std::vector<int>{0, 1, 2, 3, 4}));
    EXPECT_EQ(MultiViewReconGeometry::camera_layer_view_indices(1),
              (std::vector<int>{0}));
    EXPECT_TRUE(MultiViewReconGeometry::camera_layer_view_indices(0).empty());
}

namespace {

MultiViewReconEvaluation::Metric evalMetric(const char* group,
                                            const char* name,
                                            double value,
                                            bool valid = true) {
    MultiViewReconEvaluation::Metric m;
    m.group = QString::fromLatin1(group);
    m.name = QString::fromLatin1(name);
    m.value = value;
    m.valid = valid;
    return m;
}

MultiViewReconEvaluation::Report sampleLoopMapReport() {
    MultiViewReconEvaluation::Report r;
    r.attempted = true;
    r.ok = true;
    r.gtPath = QStringLiteral(
            "/data/multi_view_recon_test_data/courtyard/scene_meta.json");
    r.sceneName = QStringLiteral("courtyard");
    r.protocol = QStringLiteral("recon-alignment");
    r.architecture = QStringLiteral("loopmap");
    r.viewCount = 3;
    r.width = 520;
    r.height = 336;
    r.matchedViews = 3;
    r.gtFrames = 38;
    r.gtScale = 12.34;
    r.predScale = 12.31;
    r.metrics = {
            evalMetric("depth", "abs_rel", 0.0064341),
            evalMetric("depth", "rmse", 0.0135801),
            evalMetric("depth", "log10", 0.0031234),
            evalMetric("depth", "delta1", 0.99921),
            evalMetric("depth", "delta2", 0.99981),
            evalMetric("depth", "delta3", 0.99993),
            evalMetric("depth", "inlier_1_03", 0.98761),
            evalMetric("depth", "inlier_1_05", 0.99123),
            evalMetric("pose", "ate_rmse", 0.04049),
            evalMetric("pose", "ate_mean", 0.03123),
            evalMetric("pose", "ate_median", 0.02456),
            evalMetric("pose", "rpe_trans", 1.2345),
            evalMetric("pose", "rpe_rot", 0.56789),
            evalMetric("pose", "auc_5", 90.12),
            evalMetric("pose", "auc_15", 97.34),
            evalMetric("pose", "auc_30", 99.01),
            evalMetric("intrinsics", "focal_rel_err", 0.005009),
            evalMetric("intrinsics", "principal_point_err", 0.7969),
            evalMetric("cloud", "accuracy", 0.004209),
            evalMetric("cloud", "completeness", 0.009075),
            evalMetric("cloud", "chamfer", 0.006642),
            evalMetric("cloud", "fscore", 0.987446),
            evalMetric("cloud", "normal_consistency", 0.96246),
            evalMetric("ray", "mean_err_deg", 0.0, false),
    };
    auto makePass = [](int step, bool kstop, double signal, double absRel,
                       double rmse, double d1, double ate, double cham,
                       double fs) {
        MultiViewReconEvaluation::PassMetrics p;
        p.step = step;
        p.isKstop = kstop;
        p.signalRmse = signal;
        p.metrics = {
                evalMetric("depth", "abs_rel", absRel),
                evalMetric("depth", "rmse", rmse),
                evalMetric("depth", "delta1", d1),
                evalMetric("pose", "ate_rmse", ate),
                evalMetric("cloud", "chamfer", cham),
                evalMetric("cloud", "fscore", fs),
        };
        return p;
    };
    r.passes = {
            makePass(1, false, -1.0, 0.006434, 0.01358, 0.9992, 0.04049,
                     0.006642, 0.9874),
            makePass(2, false, 0.917075, 0.005264, 0.01211, 0.9995, 0.03123,
                     0.005901, 0.9901),
            makePass(4, true, 0.149333, 0.006434, 0.01358, 0.9992, 0.04049,
                     0.006642, 0.9874),
    };
    return r;
}

}  // namespace

TEST(MultiViewReconEvaluation, NoGtNoticeIsExact) {
    EXPECT_EQ(std::string(MultiViewReconEvaluation::kNoGtNotice),
              "No benchmark GT detected for current scene; accuracy evaluation "
              "skipped.");
}

TEST(MultiViewReconEvaluation, DiscoverGtPathPrefersExplicitAndFindsWai) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    ASSERT_TRUE(QDir(dir.path()).mkpath(QStringLiteral("scene/images")));
    const QString meta = dir.filePath(QStringLiteral("scene/scene_meta.json"));
    {
        QFile f(meta);
        ASSERT_TRUE(f.open(QIODevice::WriteOnly));
        f.write("{\"frames\":[]}");
    }
    const QStringList views = {
            dir.filePath(QStringLiteral("scene/images/a.png")),
            dir.filePath(QStringLiteral("scene/images/b.png"))};
    EXPECT_EQ(MultiViewReconEvaluation::discoverGtPath(views, QString()),
              QFileInfo(meta).absoluteFilePath());
    // Explicit GT_META wins (file or directory).
    EXPECT_EQ(MultiViewReconEvaluation::discoverGtPath(
                      views, dir.filePath(QStringLiteral("scene"))),
              QFileInfo(dir.filePath(QStringLiteral("scene")))
                      .absoluteFilePath());
    // Missing explicit path is not silently replaced by discovery.
    EXPECT_TRUE(MultiViewReconEvaluation::discoverGtPath(
                        views, dir.filePath(QStringLiteral("missing.json")))
                        .isEmpty());
    // Images outside an images/ directory carry no WAI GT.
    const QStringList loose = {dir.filePath(QStringLiteral("scene/a.png")),
                               dir.filePath(QStringLiteral("scene/b.png"))};
    EXPECT_TRUE(MultiViewReconEvaluation::discoverGtPath(loose, QString())
                        .isEmpty());
}

TEST(MultiViewReconEvaluation, ConsoleTableAlignedWithLoopMapEvolution) {
    const auto report = sampleLoopMapReport();
    const QStringList lines = MultiViewReconEvaluation::formatConsole(
            report, QStringLiteral("loopmap-q8_0"), QStringLiteral("offload"),
            QStringLiteral("crop_resize"), 4, 32, 3, 1, 1234.5);
    ASSERT_GE(lines.size(), 30);
    EXPECT_EQ(lines.at(0),
              QString::fromUtf8("\u2550\u2550\u2550\u2550\u2550\u2550 "
                                "MultiViewRecon Evaluation \u2014 courtyard "
                                "(loopmap-q8_0, offload, crop_resize) "
                                "\u2550\u2550\u2550\u2550\u2550\u2550"));
    const QString meta = lines.at(1);
    EXPECT_TRUE(meta.contains(QStringLiteral("Views 3/38 matched")));
    EXPECT_TRUE(meta.contains(QStringLiteral("Grid 520x336")));
    EXPECT_TRUE(meta.contains(QStringLiteral("Arch loopmap")));
    EXPECT_TRUE(meta.contains(QStringLiteral("GT scene_meta.json")));

    // LoopMap per-pass evolution rows: compact single lines, K_stop marker
    // and memory/chunk suffix only on the stopping pass.
    EXPECT_EQ(lines.at(2),
              QString::fromUtf8("LoopMap pass 1/32 (signal\u2193=n/a): "
                                "AbsRel\u2193=0.006434 "
                                "RMSE\u2193=0.01358  \u03b41\u2191=0.9992   "
                                "ATE\u2193=0.04049  "
                                "Cham\u2193=0.006642 FS\u2191=0.9874"));
    EXPECT_TRUE(lines.at(3).startsWith(
            QString::fromUtf8("LoopMap pass 2/32 (signal\u2193=0.9171): "
                              "AbsRel\u2193=0.005264 ")));
    EXPECT_TRUE(lines.at(4).startsWith(
            QString::fromUtf8("LoopMap pass 4/32 (signal\u2193=0.1493): "
                              "AbsRel\u2193=0.006434 ")));
    EXPECT_TRUE(lines.at(4).endsWith(
            QString::fromUtf8("[K_stop \u2713] [memory=offload, chunks=1]")));
    EXPECT_FALSE(lines.at(4).contains(QStringLiteral("  [K_stop")));
    EXPECT_FALSE(lines.at(2).contains(QStringLiteral("[K_stop")));
    EXPECT_FALSE(lines.at(2).contains(QStringLiteral("memory=")));
    for (int i = 2; i <= 4; ++i) {
        EXPECT_FALSE(lines.at(i).endsWith(QLatin1Char(' ')))
                << lines.at(i).toStdString();
    }

    // Column geometry: every metric row is
    // "  " + label(22) + value(12) + "  " + meaning.
    int tableRows = 0;
    bool sawAbsRel = false;
    bool sawNa = false;
    for (const QString& line : lines) {
        if (line.startsWith(QString::fromUtf8("\u2500\u2500 "))) {
            EXPECT_EQ(line.size(), 88) << line.toStdString();
            continue;
        }
        if (line.startsWith(QStringLiteral("  ")) && line.size() > 38 &&
            line.at(36) == QLatin1Char(' ') &&
            line.at(37) == QLatin1Char(' ')) {
            // Metric rows always separate the right-justified value column
            // from the meaning column with exactly two spaces.
            const QString label = line.mid(2, 22);
            const QString value = line.mid(24, 12).trimmed();
            const QString meaning = line.mid(38);
            EXPECT_FALSE(label.trimmed().isEmpty()) << line.toStdString();
            EXPECT_FALSE(value.isEmpty()) << line.toStdString();
            EXPECT_FALSE(meaning.isEmpty()) << line.toStdString();
            EXPECT_TRUE(meaning.startsWith(QLatin1Char('[')))
                    << "metric rows carry a [unit] tag: " << line.toStdString();
            EXPECT_TRUE(label.contains(QString::fromUtf8("\u2191")) ||
                        label.contains(QString::fromUtf8("\u2193")))
                    << "metric rows carry a direction arrow: "
                    << line.toStdString();
            EXPECT_EQ(line.at(23), QLatin1Char(' ')) << line.toStdString();
            EXPECT_NE(line.at(35), QLatin1Char(' ')) << line.toStdString();
            EXPECT_FALSE(line.endsWith(QLatin1Char(' '))) << line.toStdString();
            ++tableRows;
            if (label.trimmed() == QString::fromUtf8("AbsRel \u2193")) {
                sawAbsRel = true;
                EXPECT_EQ(value, QStringLiteral("0.006434"));
                EXPECT_TRUE(meaning.contains(QStringLiteral("mean")));
            }
            if (label.trimmed() == QString::fromUtf8("Ray mean (deg) \u2193")) {
                EXPECT_EQ(value, QStringLiteral("n/a"));
                sawNa = true;
            }
        }
    }
    // 8 depth + 8 pose + 2 intrinsics + 5 cloud = 23 rows.
    EXPECT_EQ(tableRows, 23);
    EXPECT_TRUE(sawAbsRel);
    EXPECT_FALSE(sawNa);  // mapanything-only ray section is absent.

    const QString joined = lines.join(QLatin1Char('\n'));
    EXPECT_TRUE(joined.contains(QStringLiteral("Depth (scale-normalized")));
    EXPECT_TRUE(joined.contains(QStringLiteral("Pose")));
    EXPECT_TRUE(joined.contains(QStringLiteral("Intrinsics")));
    EXPECT_TRUE(joined.contains(QStringLiteral("Cloud (camera-frame")));
    EXPECT_FALSE(joined.contains(QStringLiteral("Ray Directions")));
    EXPECT_TRUE(joined.contains(QString::fromUtf8("K_stop\u2193=4/32")));
    EXPECT_TRUE(joined.contains(QStringLiteral("3 decoded pass(es)")));
    EXPECT_TRUE(joined.contains(QStringLiteral("inference=1235 ms")));
    EXPECT_TRUE(joined.contains(QString::fromUtf8("F-Score@\u03c4 \u2191")));
    EXPECT_TRUE(joined.contains(QString::fromUtf8("\u03b4<1.25\u00b2 \u2191")));
    EXPECT_TRUE(joined.contains(QString::fromUtf8("AUC@5 (%) \u2191")));
    EXPECT_TRUE(
            joined.contains(QStringLiteral("Units: normalized scene units")));
    EXPECT_TRUE(joined.contains(
            QString::fromUtf8("\u2191=higher better, \u2193=lower better")));
}

TEST(MultiViewReconEvaluation, ConsoleUnavailableAndModelSpecificSections) {
    MultiViewReconEvaluation::Report dust;
    dust.ok = true;
    dust.sceneName = QStringLiteral("courtyard");
    dust.architecture = QStringLiteral("dust3r");
    dust.viewCount = 2;
    dust.width = 512;
    dust.height = 336;
    dust.matchedViews = 2;
    dust.gtFrames = 38;
    dust.metrics = {
            evalMetric("depth", "abs_rel", 0.2),
            evalMetric("cloud", "chamfer", 0.1),
    };
    const QString dustText =
            MultiViewReconEvaluation::formatConsole(
                    dust, QStringLiteral("dust3r-q8_0"), QString(),
                    QStringLiteral("strict"), 0, 0, 0, 1, 55.0)
                    .join(QLatin1Char('\n'));
    EXPECT_TRUE(dustText.contains(QStringLiteral(
            "skipped: pair-wise architecture has no global poses")));
    EXPECT_FALSE(dustText.contains(QStringLiteral("ATE-RMSE")));
    EXPECT_TRUE(dustText.contains(
            QStringLiteral("n/a (no predicted pixel intrinsics")));
    EXPECT_TRUE(dustText.contains(QStringLiteral(
            "pair-wise radial distance in view-0 common frame")));
    EXPECT_TRUE(dustText.contains(
            QStringLiteral("Cloud (view-0 common frame, tau=0.05)")));

    MultiViewReconEvaluation::Report moge = dust;
    moge.architecture = QStringLiteral("moge2");
    moge.viewCount = 1;
    moge.matchedViews = 1;
    const QString mogeText =
            MultiViewReconEvaluation::formatConsole(
                    moge, QStringLiteral("moge2-q8_0"), QString(),
                    QStringLiteral("strict"), 0, 0, 0, 1, 55.0)
                    .join(QLatin1Char('\n'));
    EXPECT_TRUE(mogeText.contains(
            QStringLiteral("skipped: monocular / single-view input")));

    MultiViewReconEvaluation::Report mapAny = dust;
    mapAny.architecture = QStringLiteral("mapanything");
    mapAny.metrics.push_back(evalMetric("ray", "mean_err_deg", 0.5914));
    mapAny.metrics.push_back(evalMetric("ray", "max_err_deg", 3.2));
    mapAny.metrics.push_back(evalMetric("ray", "p90_err_deg", 1.1));
    mapAny.metrics.push_back(evalMetric("mask", "iou", 0.8123));
    const QString mapText =
            MultiViewReconEvaluation::formatConsole(
                    mapAny, QStringLiteral("mapanything-q8_0"), QString(),
                    QStringLiteral("crop_resize"), 0, 0, 0, 1, 55.0)
                    .join(QLatin1Char('\n'));
    EXPECT_TRUE(mapText.contains(QStringLiteral("Ray Directions")));
    EXPECT_TRUE(mapText.contains(QString::fromUtf8("Ray mean (deg) \u2193")));
    EXPECT_TRUE(mapText.contains(
            QStringLiteral("ray-distance converted to z-depth")));
    EXPECT_TRUE(mapText.contains(QStringLiteral("Mask")));
    EXPECT_TRUE(mapText.contains(QStringLiteral("Mask IoU \u2191")));
    EXPECT_TRUE(mapText.contains(QStringLiteral("0.8123")));
}

TEST(MultiViewReconEvaluation, ConsoleNormalHeadAndTrackingSections) {
    MultiViewReconEvaluation::Report r;
    r.ok = true;
    r.gtPath = QStringLiteral("/data/courtyard/scene_meta.json");
    r.sceneName = QStringLiteral("courtyard");
    r.protocol = QStringLiteral("recon-alignment");
    r.architecture = QStringLiteral("moge3");
    r.viewCount = 1;
    r.width = 630;
    r.height = 420;
    r.matchedViews = 1;
    r.gtFrames = 38;
    r.metrics = {
            evalMetric("depth", "abs_rel", 0.01789),
            evalMetric("cloud", "chamfer", 0.01486),
            evalMetric("mask", "iou", 0.4200),
            evalMetric("normal", "head_consistency", 0.9709),
            evalMetric("tracking", "chamfer", 0.02345),
    };
    const QStringList lines = MultiViewReconEvaluation::formatConsole(
            r, QStringLiteral("moge3-q8_0"), QString(),
            QStringLiteral("balanced"), 0, 0, 0, 1, 1036.0);
    const QString joined = lines.join(QLatin1Char('\n'));
    EXPECT_TRUE(joined.contains(QString::fromUtf8("\u2500\u2500 Mask ")));
    EXPECT_TRUE(
            joined.contains(QString::fromUtf8("\u2500\u2500 Normal Head ")));
    EXPECT_TRUE(
            joined.contains(QString::fromUtf8("\u2500\u2500 Tracking (pi4) ")));
    EXPECT_TRUE(joined.contains(QString::fromUtf8("Mask IoU \u2191")));
    EXPECT_TRUE(joined.contains(QString::fromUtf8("Normal Head \u2191")));
    EXPECT_TRUE(joined.contains(QString::fromUtf8("Track-3D Chamfer \u2193")));
    EXPECT_TRUE(joined.contains(QStringLiteral("0.42")));
    EXPECT_TRUE(joined.contains(QStringLiteral("0.9709")));
    EXPECT_TRUE(joined.contains(QStringLiteral("0.02345")));
    for (const QString& line : lines) {
        if (line.startsWith(QStringLiteral("  ")) && line.size() > 38 &&
            line.at(36) == QLatin1Char(' ') &&
            line.at(37) == QLatin1Char(' ')) {
            const QString label = line.mid(2, 22);
            const QString value = line.mid(24, 12).trimmed();
            EXPECT_FALSE(value.isEmpty()) << line.toStdString();
            EXPECT_TRUE(label.contains(QString::fromUtf8("\u2191")) ||
                        label.contains(QString::fromUtf8("\u2193")))
                    << line.toStdString();
        }
    }
    const QJsonObject obj = MultiViewReconEvaluation::toJson(r);
    EXPECT_NEAR(obj.value(QStringLiteral("mask"))
                        .toObject()
                        .value(QStringLiteral("iou"))
                        .toDouble(),
                0.42, 1e-9);
    EXPECT_NEAR(obj.value(QStringLiteral("normal"))
                        .toObject()
                        .value(QStringLiteral("head_consistency"))
                        .toDouble(),
                0.9709, 1e-9);
    EXPECT_NEAR(obj.value(QStringLiteral("tracking"))
                        .toObject()
                        .value(QStringLiteral("chamfer"))
                        .toDouble(),
                0.02345, 1e-9);
}

TEST(MultiViewReconEvaluation, JsonReportCarriesGroupsAndLoopPasses) {
    const auto report = sampleLoopMapReport();
    const QJsonObject obj = MultiViewReconEvaluation::toJson(report);
    EXPECT_EQ(obj.value(QStringLiteral("protocol")).toString(),
              QStringLiteral("recon-alignment"));
    EXPECT_EQ(obj.value(QStringLiteral("architecture")).toString(),
              QStringLiteral("loopmap"));
    EXPECT_EQ(obj.value(QStringLiteral("matched_views")).toInt(), 3);
    EXPECT_EQ(obj.value(QStringLiteral("gt_frames")).toInt(), 38);
    const QJsonObject depth = obj.value(QStringLiteral("depth")).toObject();
    EXPECT_NEAR(depth.value(QStringLiteral("abs_rel")).toDouble(), 0.0064341,
                1e-9);
    EXPECT_NEAR(depth.value(QStringLiteral("inlier_1_05")).toDouble(), 0.99123,
                1e-9);
    const QJsonObject cloud = obj.value(QStringLiteral("cloud")).toObject();
    EXPECT_NEAR(cloud.value(QStringLiteral("chamfer")).toDouble(), 0.006642,
                1e-9);
    const QJsonObject pose = obj.value(QStringLiteral("pose")).toObject();
    EXPECT_NEAR(pose.value(QStringLiteral("ate_rmse")).toDouble(), 0.04049,
                1e-9);
    const QJsonObject ray = obj.value(QStringLiteral("ray")).toObject();
    EXPECT_TRUE(ray.value(QStringLiteral("mean_err_deg")).isNull());
    const QJsonArray passes =
            obj.value(QStringLiteral("loop_passes")).toArray();
    ASSERT_EQ(passes.size(), 3);
    EXPECT_EQ(passes.at(0).toObject().value(QStringLiteral("step")).toInt(), 1);
    EXPECT_TRUE(passes.at(0)
                        .toObject()
                        .value(QStringLiteral("signal_rmse"))
                        .isNull());
    EXPECT_FALSE(
            passes.at(1).toObject().value(QStringLiteral("is_kstop")).toBool());
    EXPECT_TRUE(
            passes.at(2).toObject().value(QStringLiteral("is_kstop")).toBool());
    EXPECT_NEAR(passes.at(2)
                        .toObject()
                        .value(QStringLiteral("cloud"))
                        .toObject()
                        .value(QStringLiteral("fscore"))
                        .toDouble(),
                0.9874, 1e-9);
}

// ---- LoopMap keyframe SLAM + demo export helpers ------------------------

namespace {

MultiViewReconResult makeLoopExportResult() {
    MultiViewReconResult result;
    result.architecture = QStringLiteral("loopmap");
    result.viewCount = 2;
    result.denseWidth = 6;
    result.denseHeight = 4;
    result.frameLabels << QStringLiteral("view_a.png")
                       << QStringLiteral("view_b.png");
    result.loopImages.resize(2);
    for (int v = 0; v < 2; ++v) {
        QImage image(6, 4, QImage::Format_RGB888);
        image.fill(v == 0 ? qRgb(255, 0, 0) : qRgb(0, 255, 0));
        result.loopImages[v] = image;
    }
    MultiViewReconLoopPass pass;
    pass.step = 2;
    pass.isStop = true;
    pass.camPoses16 = QVector<float>(2 * 16, 0.0f);
    for (int v = 0; v < 2; ++v) {
        float* p = &pass.camPoses16[v * 16];
        for (int i = 0; i < 16; ++i) p[i] = 0.0f;
        p[0] = p[5] = p[10] = p[15] = 1.0f;
    }
    pass.camPoses16[16 + 3] = 1.0f;
    pass.camPoses16[16 + 7] = 2.0f;
    pass.camPoses16[16 + 11] = 3.0f;
    pass.intrinsics = {6.0f, 6.0f, 3.0f, 2.0f, 6.0f, 6.0f, 3.0f, 2.0f};
    const float fx = 6.0f, fy = 6.0f, cx = 3.0f, cy = 2.0f;
    pass.depth = QVector<float>(2 * 4 * 6, 1.0f);
    pass.points.resize(2 * 4 * 6 * 3);
    for (int v = 0; v < 2; ++v) {
        const float tx = v == 0 ? 0.0f : 1.0f;
        const float ty = v == 0 ? 0.0f : 2.0f;
        const float tz = v == 0 ? 0.0f : 3.0f;
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 6; ++x) {
                const int idx = ((v * 4 + y) * 6 + x) * 3;
                pass.points[idx + 0] = (x - cx) / fx + tx;
                pass.points[idx + 1] = (y - cy) / fy + ty;
                pass.points[idx + 2] = 1.0f + tz;
            }
        }
    }
    pass.previewPoints = {-1.0f, -1.0f, 0.0f, 1.0f,  -1.0f, 0.0f,
                          1.0f,  1.0f,  0.0f, -1.0f, 1.0f,  0.0f};
    pass.previewColors = {255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255};
    pass.previewCount = 4;
    result.loopPasses.append(pass);
    result.loopStopStep = 2;
    return result;
}

struct NpyHeaderInfo {
    QString descr;
    QString shape;
    int headerBytes = 0;
    int payloadBytes = 0;
    bool ok = false;
};

NpyHeaderInfo parseNpy(const ZipMember* m) {
    NpyHeaderInfo info;
    if (m == nullptr || m->data.size() < 10) return info;
    if (!m->data.startsWith(QByteArray("\x93NUMPY", 6))) return info;
    const uchar* p = reinterpret_cast<const uchar*>(m->data.constData());
    const int headerLen = rd16(p + 8);
    info.headerBytes = 10 + headerLen;
    if (info.headerBytes > m->data.size()) return info;
    if (info.headerBytes % 64 != 0) return info;
    const QString header = QString::fromLatin1(m->data.mid(10, headerLen));
    const int d0 = header.indexOf(QStringLiteral("'descr': '"));
    const int d1 = d0 >= 0 ? header.indexOf(QLatin1Char('\''), d0 + 10) : -1;
    const int s0 = header.indexOf(QStringLiteral("'shape': "));
    const int s1 = s0 >= 0 ? header.indexOf(QStringLiteral(", }"), s0) : -1;
    if (d0 < 0 || d1 < 0 || s0 < 0 || s1 < 0) return info;
    info.descr = header.mid(d0 + 10, d1 - d0 - 10);
    info.shape = header.mid(s0 + 9, s1 - s0 - 9);
    info.payloadBytes = m->data.size() - info.headerBytes;
    info.ok = true;
    return info;
}

QJsonObject readGlbJson(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return QJsonObject();
    const QByteArray glb = file.readAll();
    if (glb.size() < 20 || glb.left(4) != QByteArray("glTF", 4))
        return QJsonObject();
    const int jsonLen = static_cast<int>(
            rd32(reinterpret_cast<const uchar*>(glb.constData()) + 12));
    if (20 + jsonLen > glb.size()) return QJsonObject();
    return QJsonDocument::fromJson(QByteArray(glb.constData() + 20, jsonLen))
            .object();
}

quint64 colmapPointsCount(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return 0;
    QVector<ZipMember> zip;
    if (!readZip(file.readAll(), &zip)) return 0;
    const ZipMember* bin = member(zip, QStringLiteral("sparse/0/points3D.bin"));
    if (bin == nullptr || bin->data.size() < 8) return 0;
    quint64 count = 0;
    std::memcpy(&count, bin->data.constData(), sizeof(count));
    return count;
}

}  // namespace

TEST(QMultiViewReconLoopSlam, InferenceSizeMatchesUpstream) {
    int h = 0, w = 0;
    ASSERT_TRUE(MultiViewReconLoopSlam::inferenceSizeHw(1080, 1920, &h, &w));
    EXPECT_EQ(h, 288);
    EXPECT_EQ(w, 512);
    ASSERT_TRUE(MultiViewReconLoopSlam::inferenceSizeHw(1920, 1080, &h, &w));
    EXPECT_EQ(h, 512);
    EXPECT_EQ(w, 288);
    ASSERT_TRUE(MultiViewReconLoopSlam::inferenceSizeHw(375, 500, &h, &w));
    EXPECT_EQ(h, 384);
    EXPECT_EQ(w, 512);
    EXPECT_FALSE(MultiViewReconLoopSlam::inferenceSizeHw(10, 10, &h, &w, 500));
    EXPECT_FALSE(MultiViewReconLoopSlam::inferenceSizeHw(0, 10, &h, &w));
}

TEST(QMultiViewReconLoopSlam, KeyframeStrideMatchesUpstream) {
    int stride = 0;
    QString error;
    // Official defaults on a short sequence: 100 frames, 32x18 patches.
    ASSERT_TRUE(MultiViewReconLoopSlam::keyframeStride(
            100, 576, MultiViewReconLoopSlam::kDefaultTokenBudget,
            MultiViewReconLoopSlam::kDefaultMaxKeyframes, 20.0, 0.0, 0.0,
            &stride, &error))
            << error.toStdString();
    EXPECT_EQ(stride, 1);
    // 4000 frames: max_keyframes=200 -> 1 + 3998//199 = 21.
    ASSERT_TRUE(MultiViewReconLoopSlam::keyframeStride(
            4000, 576, 1147968, 200, 30.0, 0.0, 0.0, &stride, &error))
            << error.toStdString();
    EXPECT_EQ(stride, 21);
    ASSERT_TRUE(MultiViewReconLoopSlam::keyframeStride(
            4000, 576, 1147968, 200, 30.0, 2.0, 0.0, &stride, &error))
            << error.toStdString();
    EXPECT_EQ(stride, 21);
    // min_keyframe_hz overrides the caps: floor(30 / 1.5) = 20.
    ASSERT_TRUE(MultiViewReconLoopSlam::keyframeStride(
            4000, 576, 1147968, 200, 30.0, 0.0, 1.5, &stride, &error))
            << error.toStdString();
    EXPECT_EQ(stride, 20);
    // Token budget alone: cap = 1147968 / 576 = 1993.
    ASSERT_TRUE(MultiViewReconLoopSlam::keyframeStride(
            4000, 576, 1147968, 0, 0.0, 0.0, 0.0, &stride, &error))
            << error.toStdString();
    EXPECT_EQ(stride, 1 + (4000 - 2) / (1993 - 1));
    ASSERT_TRUE(MultiViewReconLoopSlam::keyframeStride(
            1, 576, 1147968, 200, 20.0, 0.0, 0.0, &stride, &error));
    EXPECT_EQ(stride, 1);
    ASSERT_TRUE(MultiViewReconLoopSlam::keyframeStride(
            2, 576, 1147968, 2, 20.0, 0.0, 0.0, &stride, &error));
    EXPECT_EQ(stride, 1);
    error.clear();
    EXPECT_FALSE(MultiViewReconLoopSlam::keyframeStride(
            100, 576, 1147968, 200, 0.0, 2.0, 0.0, &stride, &error));
    EXPECT_FALSE(error.isEmpty());
    error.clear();
    EXPECT_FALSE(MultiViewReconLoopSlam::keyframeStride(
            100, 576, 1147968, 200, 10.0, 0.0, 20.0, &stride, &error));
    EXPECT_FALSE(error.isEmpty());
    error.clear();
    EXPECT_FALSE(MultiViewReconLoopSlam::keyframeStride(
            100, 576, 500, 0, 0.0, 0.0, 0.0, &stride, &error));
    EXPECT_FALSE(error.isEmpty());
}

TEST(QMultiViewReconLoopSlam, KeyframePositionsAndTimestamps) {
    EXPECT_EQ(MultiViewReconLoopSlam::keyframePositions(10, 3),
              (QVector<int>{0, 3, 6, 9}));
    EXPECT_EQ(MultiViewReconLoopSlam::keyframePositions(10, 4),
              (QVector<int>{0, 4, 8, 9}));
    EXPECT_EQ(MultiViewReconLoopSlam::keyframePositions(1, 5),
              (QVector<int>{0}));
    EXPECT_EQ(MultiViewReconLoopSlam::keyframePositions(10, 20),
              (QVector<int>{0, 9}));
    const QVector<double> ts = MultiViewReconLoopSlam::frameTimestamps(3, 2.0);
    ASSERT_EQ(ts.size(), 3);
    EXPECT_DOUBLE_EQ(ts[0], 0.0);
    EXPECT_DOUBLE_EQ(ts[1], 0.5);
    EXPECT_DOUBLE_EQ(ts[2], 1.0);
    const QVector<double> idx = MultiViewReconLoopSlam::frameTimestamps(3, 0.0);
    EXPECT_DOUBLE_EQ(idx[2], 2.0);
}

TEST(QMultiViewReconLoopSlam, SelectKeyframesAndTimelines) {
    MultiViewReconLoopSlam::KeyframeSelectionOptions options;
    options.numFrames = 100;
    options.sourceHeight = 288;
    options.sourceWidth = 512;
    options.longSide = 512;
    options.tokenBudget = MultiViewReconLoopSlam::kDefaultTokenBudget;
    options.maxKeyframes = 10;
    MultiViewReconLoopSlam::KeyframeSelection selection;
    QString error;
    ASSERT_TRUE(MultiViewReconLoopSlam::selectKeyframes(options, &selection,
                                                        &error))
            << error.toStdString();
    EXPECT_EQ(selection.height, 288);
    EXPECT_EQ(selection.width, 512);
    EXPECT_EQ(selection.patchesPerFrame, 576);
    // max_keyframes 10 -> 1 + (100 - 2) // 9 = 11.
    EXPECT_EQ(selection.stride, 11);
    EXPECT_EQ(selection.positions,
              (QVector<int>{0, 11, 22, 33, 44, 55, 66, 77, 88, 99}));

    // Explicit stride override bypasses the cap/rate rules.
    options.strideOverride = 25;
    ASSERT_TRUE(MultiViewReconLoopSlam::selectKeyframes(options, &selection,
                                                        &error));
    EXPECT_EQ(selection.stride, 25);
    EXPECT_EQ(selection.positions, (QVector<int>{0, 25, 50, 75, 99}));

    options.strideOverride = 0;
    options.longSide = 500;
    EXPECT_FALSE(MultiViewReconLoopSlam::selectKeyframes(options, &selection,
                                                         &error));
    EXPECT_FALSE(error.isEmpty());

    // Video timelines: explicit fps > PTS > video fps > fallback > index.
    const QVector<double> pts{0.0, 0.2, 0.5};
    MultiViewReconLoopSlam::SequenceTimeline timeline;
    MultiViewReconLoopSlam::VideoTimelineOptions videoOptions;
    ASSERT_TRUE(MultiViewReconLoopSlam::buildVideoTimeline(
            3, 30.0, pts, videoOptions, &timeline, &error))
            << error.toStdString();
    EXPECT_EQ(timeline.source, QStringLiteral("video_pts"));
    EXPECT_EQ(timeline.timestamps, pts);
    EXPECT_DOUBLE_EQ(timeline.streamHz, 30.0);

    // GUI rule (Gradio stream_fps): a PTS timeline without a video fps uses
    // the sequence-rate fallback (the GUI worker passes 20 Hz by default).
    videoOptions.fallbackRateHz = 20.0;
    ASSERT_TRUE(MultiViewReconLoopSlam::buildVideoTimeline(
            3, 0.0, pts, videoOptions, &timeline, &error));
    EXPECT_EQ(timeline.source, QStringLiteral("video_pts"));
    EXPECT_EQ(timeline.timestamps, pts);
    EXPECT_DOUBLE_EQ(timeline.streamHz, 20.0);
    // demo_slam rule (headless): without a fallback, stream_hz comes from
    // the presentation-time span (N - 1) / (t_last - t_first).
    videoOptions.fallbackRateHz = 0.0;
    videoOptions.deriveStreamHzFromPts = true;
    ASSERT_TRUE(MultiViewReconLoopSlam::buildVideoTimeline(
            3, 0.0, pts, videoOptions, &timeline, &error));
    EXPECT_EQ(timeline.source, QStringLiteral("video_pts"));
    EXPECT_EQ(timeline.timestamps, pts);
    EXPECT_DOUBLE_EQ(timeline.streamHz, 2.0 / 0.5);
    // A positive fallback (GUI stream_fps) wins over the PTS derivation.
    videoOptions.fallbackRateHz = 20.0;
    ASSERT_TRUE(MultiViewReconLoopSlam::buildVideoTimeline(
            3, 0.0, pts, videoOptions, &timeline, &error));
    EXPECT_DOUBLE_EQ(timeline.streamHz, 20.0);
    videoOptions.fallbackRateHz = 0.0;
    // A single frame has no span to derive a rate from.
    ASSERT_TRUE(MultiViewReconLoopSlam::buildVideoTimeline(
            1, 0.0, QVector<double>{0.0}, videoOptions, &timeline, &error));
    EXPECT_DOUBLE_EQ(timeline.streamHz, 0.0);
    videoOptions.deriveStreamHzFromPts = false;
    ASSERT_TRUE(MultiViewReconLoopSlam::buildVideoTimeline(
            3, 0.0, pts, videoOptions, &timeline, &error));
    EXPECT_EQ(timeline.source, QStringLiteral("video_pts"));
    EXPECT_DOUBLE_EQ(timeline.streamHz, 0.0);

    // Explicit override wins over PTS and the video fps.
    videoOptions.explicitFps = 10.0;
    ASSERT_TRUE(MultiViewReconLoopSlam::buildVideoTimeline(
            3, 30.0, pts, videoOptions, &timeline, &error));
    EXPECT_EQ(timeline.source, QStringLiteral("fps_override"));
    EXPECT_DOUBLE_EQ(timeline.streamHz, 10.0);
    EXPECT_DOUBLE_EQ(timeline.timestamps[2], 0.2);

    videoOptions.explicitFps = 0.0;
    ASSERT_TRUE(MultiViewReconLoopSlam::buildVideoTimeline(
            3, 15.0, {}, videoOptions, &timeline, &error));
    EXPECT_EQ(timeline.source, QStringLiteral("video_fps"));
    EXPECT_NEAR(timeline.timestamps[2], 2.0 / 15.0, 1e-12);
    EXPECT_DOUBLE_EQ(timeline.streamHz, 15.0);

    videoOptions.fallbackRateHz = 20.0;
    ASSERT_TRUE(MultiViewReconLoopSlam::buildVideoTimeline(
            3, 0.0, {}, videoOptions, &timeline, &error));
    EXPECT_EQ(timeline.source, QStringLiteral("fps_override"));
    EXPECT_DOUBLE_EQ(timeline.timestamps[1], 0.05);
    EXPECT_DOUBLE_EQ(timeline.streamHz, 20.0);

    videoOptions.fallbackRateHz = 0.0;
    ASSERT_TRUE(MultiViewReconLoopSlam::buildVideoTimeline(
            3, 0.0, {}, videoOptions, &timeline, &error));
    EXPECT_EQ(timeline.source, QStringLiteral("frame_index"));
    EXPECT_DOUBLE_EQ(timeline.timestamps[2], 2.0);
    EXPECT_DOUBLE_EQ(timeline.streamHz, 0.0);

    EXPECT_FALSE(MultiViewReconLoopSlam::buildVideoTimeline(
            3, 0.0, QVector<double>{0.0, 0.0, 1.0}, videoOptions, &timeline,
            &error));
    EXPECT_FALSE(error.isEmpty());

    const MultiViewReconLoopSlam::SequenceTimeline imageTimed =
            MultiViewReconLoopSlam::buildImageTimeline(3, 20.0);
    EXPECT_EQ(imageTimed.source, QStringLiteral("image_fps"));
    EXPECT_DOUBLE_EQ(imageTimed.timestamps[2], 0.1);
    EXPECT_DOUBLE_EQ(imageTimed.streamHz, 20.0);
    const MultiViewReconLoopSlam::SequenceTimeline imageIndex =
            MultiViewReconLoopSlam::buildImageTimeline(3, 0.0);
    EXPECT_EQ(imageIndex.source, QStringLiteral("frame_index"));
    EXPECT_DOUBLE_EQ(imageIndex.timestamps[2], 2.0);
    EXPECT_DOUBLE_EQ(imageIndex.streamHz, 0.0);
}

TEST(QMultiViewReconLoopSlam, InterpolateCamerasAndIntrinsics) {
    QString error;
    // Translation-only keyframes at positions 0, 2, 4 over 5 frames.
    QVector<float> poses(3 * 16, 0.0f);
    for (int k = 0; k < 3; ++k) {
        float* p = &poses[k * 16];
        for (int i = 0; i < 16; ++i) p[i] = 0.0f;
        p[0] = p[5] = p[10] = p[15] = 1.0f;
        p[3] = 10.0f * k;
    }
    const QVector<int> keyframes{0, 2, 4};
    QVector<float> out;
    ASSERT_TRUE(MultiViewReconLoopSlam::interpolateCameraToWorld(
            keyframes, poses, 5, {}, &out, &error))
            << error.toStdString();
    ASSERT_EQ(out.size(), 5 * 16);
    EXPECT_FLOAT_EQ(out[0 * 16 + 3], 0.0f);
    EXPECT_FLOAT_EQ(out[1 * 16 + 3], 5.0f);
    EXPECT_FLOAT_EQ(out[2 * 16 + 3], 10.0f);
    EXPECT_FLOAT_EQ(out[3 * 16 + 3], 15.0f);
    EXPECT_FLOAT_EQ(out[4 * 16 + 3], 20.0f);

    // 90 deg yaw keyframe -> 45 deg slerp at the midpoint.
    QVector<float> yawPoses(2 * 16, 0.0f);
    float* p0 = &yawPoses[0];
    for (int i = 0; i < 16; ++i) p0[i] = 0.0f;
    p0[0] = p0[5] = p0[10] = p0[15] = 1.0f;
    float* p1 = &yawPoses[16];
    for (int i = 0; i < 16; ++i) p1[i] = 0.0f;
    p1[0] = 0.0f;
    p1[1] = -1.0f;
    p1[4] = 1.0f;
    p1[5] = 0.0f;
    p1[10] = 1.0f;
    p1[15] = 1.0f;
    p1[3] = 4.0f;
    ASSERT_TRUE(MultiViewReconLoopSlam::interpolateCameraToWorld(
            QVector<int>{0, 2}, yawPoses, 3, {}, &out, &error))
            << error.toStdString();
    ASSERT_EQ(out.size(), 3 * 16);
    const float invSqrt2 = std::sqrt(0.5f);
    EXPECT_NEAR(out[16 + 0], invSqrt2, 1e-5f);
    EXPECT_NEAR(out[16 + 1], -invSqrt2, 1e-5f);
    EXPECT_NEAR(out[16 + 4], invSqrt2, 1e-5f);
    EXPECT_NEAR(out[16 + 5], invSqrt2, 1e-5f);
    EXPECT_NEAR(out[16 + 3], 2.0f, 1e-5f);

    // Non-affine timestamps steer the interpolation fraction.
    QVector<float> txPoses(2 * 16, 0.0f);
    for (int k = 0; k < 2; ++k) {
        float* p = &txPoses[k * 16];
        for (int i = 0; i < 16; ++i) p[i] = 0.0f;
        p[0] = p[5] = p[10] = p[15] = 1.0f;
        p[3] = 10.0f * k;
    }
    ASSERT_TRUE(MultiViewReconLoopSlam::interpolateCameraToWorld(
            QVector<int>{0, 2}, txPoses, 3, QVector<double>{0.0, 4.0, 10.0},
            &out, &error))
            << error.toStdString();
    EXPECT_NEAR(out[16 + 3], 4.0f, 1e-5f);
    EXPECT_FLOAT_EQ(out[0 * 16 + 3], 0.0f);
    EXPECT_FLOAT_EQ(out[2 * 16 + 3], 10.0f);

    // Outside the keyframe span the nearest pose is held.
    QVector<float> edgePoses(2 * 16, 0.0f);
    for (int k = 0; k < 2; ++k) {
        float* p = &edgePoses[k * 16];
        for (int i = 0; i < 16; ++i) p[i] = 0.0f;
        p[0] = p[5] = p[10] = p[15] = 1.0f;
        p[3] = 1.0f + 2.0f * k;
    }
    ASSERT_TRUE(MultiViewReconLoopSlam::interpolateCameraToWorld(
            QVector<int>{2, 4}, edgePoses, 6, {}, &out, &error))
            << error.toStdString();
    EXPECT_FLOAT_EQ(out[0 * 16 + 3], 1.0f);
    EXPECT_FLOAT_EQ(out[1 * 16 + 3], 1.0f);
    EXPECT_FLOAT_EQ(out[2 * 16 + 3], 1.0f);
    EXPECT_FLOAT_EQ(out[3 * 16 + 3], 2.0f);
    EXPECT_FLOAT_EQ(out[4 * 16 + 3], 3.0f);
    EXPECT_FLOAT_EQ(out[5 * 16 + 3], 3.0f);

    // Intrinsics: linear midpoint and clamp outside the keyframe span.
    const QVector<float> kValues{100.0f, 100.0f, 50.0f, 50.0f,
                                 200.0f, 200.0f, 60.0f, 60.0f};
    QVector<float> outK;
    ASSERT_TRUE(MultiViewReconLoopSlam::interpolateIntrinsics(
            QVector<int>{0, 2}, kValues, 3, {}, &outK, &error))
            << error.toStdString();
    ASSERT_EQ(outK.size(), 12);
    EXPECT_FLOAT_EQ(outK[4 + 0], 150.0f);
    EXPECT_FLOAT_EQ(outK[4 + 2], 55.0f);
    ASSERT_TRUE(MultiViewReconLoopSlam::interpolateIntrinsics(
            QVector<int>{1, 2}, kValues, 3, {}, &outK, &error));
    EXPECT_FLOAT_EQ(outK[0], 100.0f);
    EXPECT_FLOAT_EQ(outK[8], 200.0f);

    // Validation failures.
    EXPECT_FALSE(MultiViewReconLoopSlam::interpolateCameraToWorld(
            QVector<int>{0, 2}, txPoses, 3, QVector<double>{0.0, 1.0, 0.5},
            &out, &error));
    EXPECT_FALSE(MultiViewReconLoopSlam::interpolateCameraToWorld(
            QVector<int>{2, 0}, txPoses, 3, {}, &out, &error));
    QVector<float> badPose = txPoses;
    badPose[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(MultiViewReconLoopSlam::interpolateCameraToWorld(
            QVector<int>{0, 2}, badPose, 3, {}, &out, &error));
}

TEST(QMultiViewReconLoopExport, NpzGlbAndColmapMatchUpstreamLayout) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    MultiViewReconResult result = makeLoopExportResult();
    const MultiViewReconLoopPass& pass = result.loopPasses.first();
    QString error;
    ASSERT_TRUE(MultiViewReconLoopExport::available(
            result, pass, MultiViewReconLoopExport::Format::Npz));
    EXPECT_FALSE(MultiViewReconLoopExport::available(
            result, pass, MultiViewReconLoopExport::Format::TrajectoryNpz));

    const QString npzPath =
            dir.filePath(QStringLiteral("nested/npz/K_stop.npz"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            result, pass, MultiViewReconLoopExport::Format::Npz, npzPath,
            &error))
            << error.toStdString();
    QFile npzFile(npzPath);
    ASSERT_TRUE(npzFile.open(QIODevice::ReadOnly));
    QVector<ZipMember> npz;
    ASSERT_TRUE(readZip(npzFile.readAll(), &npz));
    const NpyHeaderInfo images =
            parseNpy(member(npz, QStringLiteral("images.npy")));
    ASSERT_TRUE(images.ok);
    EXPECT_EQ(images.descr, QStringLiteral("<f4"));
    EXPECT_EQ(images.shape, QStringLiteral("(2, 3, 4, 6)"));
    EXPECT_EQ(images.payloadBytes, 2 * 3 * 4 * 6 * 4);
    const ZipMember* imagesMember = member(npz, QStringLiteral("images.npy"));
    const float* imageFloats = reinterpret_cast<const float*>(
            imagesMember->data.constData() + images.headerBytes);
    for (int i = 0; i < 4 * 6; ++i) EXPECT_FLOAT_EQ(imageFloats[i], 1.0f);
    for (int i = 4 * 6; i < 2 * 4 * 6; ++i)
        EXPECT_FLOAT_EQ(imageFloats[i], 0.0f);
    // View 1 green channel (offset view*3*plane + plane = 72 + 24).
    for (int i = 0; i < 4 * 6; ++i)
        EXPECT_FLOAT_EQ(imageFloats[72 + 24 + i], 1.0f);
    const NpyHeaderInfo c2w =
            parseNpy(member(npz, QStringLiteral("camera_to_world.npy")));
    ASSERT_TRUE(c2w.ok);
    EXPECT_EQ(c2w.shape, QStringLiteral("(2, 4, 4)"));
    EXPECT_EQ(c2w.payloadBytes, 2 * 16 * 4);
    const NpyHeaderInfo depth =
            parseNpy(member(npz, QStringLiteral("depth.npy")));
    ASSERT_TRUE(depth.ok);
    EXPECT_EQ(depth.shape, QStringLiteral("(2, 4, 6)"));
    const NpyHeaderInfo points =
            parseNpy(member(npz, QStringLiteral("points.npy")));
    ASSERT_TRUE(points.ok);
    EXPECT_EQ(points.shape, QStringLiteral("(2, 4, 6, 3)"));
    EXPECT_EQ(points.payloadBytes, 2 * 4 * 6 * 3 * 4);
    const NpyHeaderInfo steps =
            parseNpy(member(npz, QStringLiteral("refinement_steps.npy")));
    ASSERT_TRUE(steps.ok);
    EXPECT_EQ(steps.descr, QStringLiteral("<i8"));
    EXPECT_EQ(steps.shape, QStringLiteral("()"));
    EXPECT_EQ(*reinterpret_cast<const qint64*>(
                      member(npz, QStringLiteral("refinement_steps.npy"))
                              ->data.constData() +
                      steps.headerBytes),
              2);
    const NpyHeaderInfo frames =
            parseNpy(member(npz, QStringLiteral("frames.npy")));
    ASSERT_TRUE(frames.ok);
    EXPECT_TRUE(frames.descr.startsWith(QStringLiteral("<U")));
    EXPECT_EQ(frames.shape, QStringLiteral("(2,)"));
    EXPECT_EQ(member(npz, QStringLiteral("keyframes.npy")), nullptr);

    // GLB: header, JSON chunk, points + two camera frustum nodes.
    const QString glbPath = dir.filePath(QStringLiteral("scene_K_stop.glb"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            result, pass, MultiViewReconLoopExport::Format::Glb, glbPath,
            &error))
            << error.toStdString();
    QFile glbFile(glbPath);
    ASSERT_TRUE(glbFile.open(QIODevice::ReadOnly));
    const QByteArray glb = glbFile.readAll();
    ASSERT_GE(glb.size(), 20);
    EXPECT_EQ(glb.left(4), QByteArray("glTF", 4));
    EXPECT_EQ(rd32(reinterpret_cast<const uchar*>(glb.constData()) + 4), 2);
    EXPECT_EQ(static_cast<int>(rd32(
                      reinterpret_cast<const uchar*>(glb.constData()) + 8)),
              glb.size());
    const int jsonLen = static_cast<int>(
            rd32(reinterpret_cast<const uchar*>(glb.constData()) + 12));
    EXPECT_EQ(rd32(reinterpret_cast<const uchar*>(glb.constData()) + 16),
              0x4E4F534Au);
    ASSERT_LE(20 + jsonLen, glb.size());
    QJsonParseError parseError{};
    const QJsonDocument glbJson = QJsonDocument::fromJson(
            QByteArray(glb.constData() + 20, jsonLen), &parseError);
    ASSERT_EQ(parseError.error, QJsonParseError::NoError);
    const QJsonObject root = glbJson.object();
    const QJsonArray meshes = root.value(QStringLiteral("meshes")).toArray();
    QStringList meshNames;
    for (const QJsonValue& mesh : meshes) {
        meshNames << mesh.toObject().value(QStringLiteral("name")).toString();
    }
    EXPECT_TRUE(meshNames.contains(QStringLiteral("points")));
    EXPECT_TRUE(meshNames.contains(QStringLiteral("camera_000")));
    EXPECT_TRUE(meshNames.contains(QStringLiteral("camera_001")));
    const QJsonObject sceneObj =
            root.value(QStringLiteral("scenes")).toArray().at(0).toObject();
    EXPECT_EQ(sceneObj.value(QStringLiteral("nodes")).toArray().size(), 3);
    const QJsonArray nodesArray = root.value(QStringLiteral("nodes")).toArray();
    bool checkedCamera = false;
    for (const QJsonValue& node : nodesArray) {
        const QJsonObject obj = node.toObject();
        if (obj.value(QStringLiteral("name")).toString() !=
            QStringLiteral("camera_001"))
            continue;
        const QJsonArray m = obj.value(QStringLiteral("matrix")).toArray();
        ASSERT_EQ(m.size(), 16);
        EXPECT_DOUBLE_EQ(m.at(0).toDouble(), 1.0);
        EXPECT_DOUBLE_EQ(m.at(5).toDouble(), 1.0);
        EXPECT_DOUBLE_EQ(m.at(10).toDouble(), 1.0);
        // The GLB selects points from the dense grid (upstream
        // select_points), so the scene center is the dense per-axis median
        // (5/12, 11/12, 5/2); camera_001 (1,2,3) minus center, flipped to
        // glTF axes.
        EXPECT_NEAR(m.at(12).toDouble(), 7.0 / 12.0, 1e-5);
        EXPECT_NEAR(m.at(13).toDouble(), -13.0 / 12.0, 1e-5);
        EXPECT_NEAR(m.at(14).toDouble(), -0.5, 1e-5);
        checkedCamera = true;
    }
    EXPECT_TRUE(checkedCamera);

    // COLMAP ZIP: sparse binary layout + matching PNG frames.
    const QString colmapPath =
            dir.filePath(QStringLiteral("nested/colmap/colmap_K_stop.zip"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            result, pass, MultiViewReconLoopExport::Format::Colmap, colmapPath,
            &error))
            << error.toStdString();
    QFile colmapFile(colmapPath);
    ASSERT_TRUE(colmapFile.open(QIODevice::ReadOnly));
    QVector<ZipMember> colmap;
    ASSERT_TRUE(readZip(colmapFile.readAll(), &colmap));
    for (const QString& name : {QStringLiteral("sparse/0/cameras.bin"),
                                QStringLiteral("sparse/0/images.bin"),
                                QStringLiteral("sparse/0/rigs.bin"),
                                QStringLiteral("sparse/0/frames.bin"),
                                QStringLiteral("sparse/0/points3D.bin"),
                                QStringLiteral("images/frame_000001.png"),
                                QStringLiteral("images/frame_000002.png")}) {
        EXPECT_NE(member(colmap, name), nullptr) << name.toStdString();
    }
    const ZipMember* camerasBin =
            member(colmap, QStringLiteral("sparse/0/cameras.bin"));
    ASSERT_NE(camerasBin, nullptr);
    ASSERT_EQ(camerasBin->data.size(), 8 + 2 * (4 + 4 + 8 + 8 + 4 * 8));
    const uchar* cb =
            reinterpret_cast<const uchar*>(camerasBin->data.constData());
    EXPECT_EQ(rd32(cb + 8), 1u);   // first camera id
    EXPECT_EQ(rd32(cb + 12), 1u);  // PINHOLE
    double paramCx = 0.0;
    std::memcpy(&paramCx, cb + 8 + 4 + 4 + 8 + 8 + 8 + 8, sizeof(double));
    EXPECT_DOUBLE_EQ(paramCx, 3.5);  // cx + 0.5
    const ZipMember* pointsBin =
            member(colmap, QStringLiteral("sparse/0/points3D.bin"));
    ASSERT_NE(pointsBin, nullptr);
    ASSERT_GE(pointsBin->data.size(), 8);
    EXPECT_EQ(*reinterpret_cast<const quint64*>(pointsBin->data.constData()),
              48u);
    const ZipMember* png0 =
            member(colmap, QStringLiteral("images/frame_000001.png"));
    ASSERT_NE(png0, nullptr);
    EXPECT_TRUE(png0->data.startsWith(QByteArray("\x89PNG", 4)));
    const ZipMember* imagesBin =
            member(colmap, QStringLiteral("sparse/0/images.bin"));
    ASSERT_NE(imagesBin, nullptr);
    EXPECT_TRUE(imagesBin->data.contains("frame_000001.png"));
    EXPECT_TRUE(imagesBin->data.contains("frame_000002.png"));
}

TEST(QMultiViewReconLoopExport, FilterFrameCameraAndSharedCenterOptions) {
    QTemporaryDir dir;
    QString error;
    MultiViewReconResult result = makeLoopExportResult();
    const MultiViewReconLoopPass& pass = result.loopPasses.at(0);
    const auto pointsCount = [](const QJsonObject& doc) -> int {
        for (const QJsonValue& meshValue :
             doc.value(QStringLiteral("meshes")).toArray()) {
            const QJsonObject mesh = meshValue.toObject();
            if (mesh.value(QStringLiteral("name")).toString() !=
                QStringLiteral("points"))
                continue;
            const QJsonArray prims =
                    mesh.value(QStringLiteral("primitives")).toArray();
            if (prims.isEmpty()) return -1;
            const int acc = prims.at(0)
                                    .toObject()
                                    .value(QStringLiteral("attributes"))
                                    .toObject()
                                    .value(QStringLiteral("POSITION"))
                                    .toInt();
            return doc.value(QStringLiteral("accessors"))
                    .toArray()
                    .at(acc)
                    .toObject()
                    .value(QStringLiteral("count"))
                    .toInt();
        }
        return -1;
    };
    const auto cameraMatrix = [](const QJsonObject& doc, const QString& name,
                                 QJsonArray* matrix) {
        for (const QJsonValue& nodeValue :
             doc.value(QStringLiteral("nodes")).toArray()) {
            const QJsonObject node = nodeValue.toObject();
            if (node.value(QStringLiteral("name")).toString() == name) {
                *matrix = node.value(QStringLiteral("matrix")).toArray();
                return true;
            }
        }
        return false;
    };
    // Frames dropdown filters the GLB points to one view.
    MultiViewReconLoopExport::ExportOptions frameOptions;
    frameOptions.filters.frameIndex = 1;
    const QString frameGlb = dir.filePath(QStringLiteral("frame1.glb"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            result, pass, MultiViewReconLoopExport::Format::Glb, frameGlb,
            frameOptions, &error))
            << error.toStdString();
    EXPECT_EQ(pointsCount(readGlbJson(frameGlb)), 24);

    // show_cameras off writes only the points node (and tolerates a pass
    // without decoded camera arrays).
    MultiViewReconLoopExport::ExportOptions noCams;
    noCams.includeCameras = false;
    noCams.includeTrajectory = false;
    const QString pointsOnlyGlb = dir.filePath(QStringLiteral("points.glb"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            result, pass, MultiViewReconLoopExport::Format::Glb, pointsOnlyGlb,
            noCams, &error))
            << error.toStdString();
    const QJsonObject pointsJson = readGlbJson(pointsOnlyGlb);
    EXPECT_EQ(pointsJson.value(QStringLiteral("meshes")).toArray().size(), 1);
    EXPECT_EQ(pointsCount(pointsJson), 48);
    MultiViewReconLoopPass bare = pass;
    bare.camPoses16.clear();
    bare.intrinsics.clear();
    const QString bareGlb = dir.filePath(QStringLiteral("bare.glb"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            result, bare, MultiViewReconLoopExport::Format::Glb, bareGlb,
            noCams, &error))
            << error.toStdString();
    EXPECT_EQ(pointsCount(readGlbJson(bareGlb)), 48);

    // Shared K_stop center: a shifted pass keeps the reference pass's center
    // for its camera node translation.
    MultiViewReconResult shifted = makeLoopExportResult();
    for (int i = 0; i < shifted.loopPasses[0].points.size(); i += 3)
        shifted.loopPasses[0].points[i] += 10.0f;
    MultiViewReconLoopExport::ExportOptions shared;
    shared.sharedCenterPass = &pass;
    const QString sharedGlb = dir.filePath(QStringLiteral("shared.glb"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            shifted, shifted.loopPasses[0],
            MultiViewReconLoopExport::Format::Glb, sharedGlb, shared, &error))
            << error.toStdString();
    QJsonArray sharedMatrix;
    ASSERT_TRUE(cameraMatrix(readGlbJson(sharedGlb),
                             QStringLiteral("camera_001"), &sharedMatrix));
    ASSERT_EQ(sharedMatrix.size(), 16);
    EXPECT_NEAR(sharedMatrix.at(12).toDouble(), 7.0 / 12.0, 1e-5);
    const QString ownGlb = dir.filePath(QStringLiteral("own.glb"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            shifted, shifted.loopPasses[0],
            MultiViewReconLoopExport::Format::Glb, ownGlb,
            MultiViewReconLoopExport::ExportOptions(), &error))
            << error.toStdString();
    QJsonArray ownMatrix;
    ASSERT_TRUE(cameraMatrix(readGlbJson(ownGlb), QStringLiteral("camera_001"),
                             &ownMatrix));
    EXPECT_NEAR(ownMatrix.at(12).toDouble(), 7.0 / 12.0 - 10.0, 1e-5);

    // COLMAP applies brightness/sky filters and ignores the Frames dropdown.
    MultiViewReconResult dark = makeLoopExportResult();
    dark.loopImages[0].fill(qRgb(0, 0, 0));
    MultiViewReconLoopExport::ExportOptions black;
    black.filters.filterBlack = true;
    const QString blackZip = dir.filePath(QStringLiteral("black.zip"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            dark, dark.loopPasses[0], MultiViewReconLoopExport::Format::Colmap,
            blackZip, black, &error))
            << error.toStdString();
    EXPECT_EQ(colmapPointsCount(blackZip), 24u);
    MultiViewReconLoopExport::ExportOptions frameIgnored;
    frameIgnored.filters.frameIndex = 1;
    const QString frameZip = dir.filePath(QStringLiteral("frame_colmap.zip"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            result, pass, MultiViewReconLoopExport::Format::Colmap, frameZip,
            frameIgnored, &error))
            << error.toStdString();
    EXPECT_EQ(colmapPointsCount(frameZip), 48u);
    MultiViewReconLoopExport::ExportOptions skyOnly;
    skyOnly.filters.maskSky = true;
    EXPECT_FALSE(MultiViewReconLoopExport::exportPass(
            result, pass, MultiViewReconLoopExport::Format::Colmap,
            dir.filePath(QStringLiteral("sky_missing.zip")), skyOnly, &error));
}

TEST(QMultiViewReconLoopExport, TumAndTrajectoryNpz) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    MultiViewReconResult result = makeLoopExportResult();
    MultiViewReconLoopPass& pass = result.loopPasses[0];
    QString error;
    const QString tumPath = dir.filePath(QStringLiteral("tum.txt"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            result, pass, MultiViewReconLoopExport::Format::Tum, tumPath,
            &error))
            << error.toStdString();
    QFile tumFile(tumPath);
    ASSERT_TRUE(tumFile.open(QIODevice::ReadOnly));
    QStringList lines =
            QString::fromUtf8(tumFile.readAll()).trimmed().split('\n');
    ASSERT_EQ(lines.size(), 3);
    EXPECT_EQ(lines[0], QStringLiteral("# timestamp tx ty tz qx qy qz qw"));
    QStringList row0 = lines[1].split(QLatin1Char(' '));
    ASSERT_EQ(row0.size(), 8);
    EXPECT_EQ(row0[0], QStringLiteral("0.000000000"));
    EXPECT_EQ(row0[4], QStringLiteral("0.000000000"));
    EXPECT_EQ(row0[7], QStringLiteral("1.000000000"));
    QStringList row1 = lines[2].split(QLatin1Char(' '));
    ASSERT_EQ(row1.size(), 8);
    EXPECT_EQ(row1[0], QStringLiteral("1.000000000"));
    EXPECT_EQ(row1[1], QStringLiteral("1.000000000"));
    EXPECT_EQ(row1[2], QStringLiteral("2.000000000"));
    EXPECT_EQ(row1[3], QStringLiteral("3.000000000"));

    // SLAM trajectory: interpolated full-sequence poses + timestamps.
    result.loopSlam = true;
    result.loopSourceFrameCount = 3;
    result.loopKeyframePositions = QVector<int>{0, 2};
    result.loopTimestamps = QVector<double>{0.0, 0.25, 1.0};
    result.loopSequenceLabels << QStringLiteral("000000")
                              << QStringLiteral("000001")
                              << QStringLiteral("000002");
    result.loopTimestampSource = QStringLiteral("video_pts");
    pass.trajectoryPoses16 = QVector<float>(3 * 16, 0.0f);
    for (int i = 0; i < 3; ++i) {
        float* p = &pass.trajectoryPoses16[i * 16];
        for (int k = 0; k < 16; ++k) p[k] = 0.0f;
        p[0] = p[5] = p[10] = p[15] = 1.0f;
        p[3] = 2.0f * i;
    }
    pass.trajectoryIntrinsics = {6.0f, 6.0f, 3.0f, 2.0f, 6.0f, 6.0f,
                                 3.0f, 2.0f, 6.0f, 6.0f, 3.0f, 2.0f};
    ASSERT_TRUE(MultiViewReconLoopExport::available(
            result, pass, MultiViewReconLoopExport::Format::TrajectoryNpz));
    const QString slamTumPath = dir.filePath(QStringLiteral("slam_tum.txt"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            result, pass, MultiViewReconLoopExport::Format::Tum, slamTumPath,
            &error))
            << error.toStdString();
    QFile slamTum(slamTumPath);
    ASSERT_TRUE(slamTum.open(QIODevice::ReadOnly));
    lines = QString::fromUtf8(slamTum.readAll()).trimmed().split('\n');
    ASSERT_EQ(lines.size(), 4);
    row1 = lines[2].split(QLatin1Char(' '));
    EXPECT_EQ(row1[0], QStringLiteral("0.250000000"));
    EXPECT_EQ(row1[1], QStringLiteral("2.000000000"));
    row1 = lines[3].split(QLatin1Char(' '));
    EXPECT_EQ(row1[0], QStringLiteral("1.000000000"));
    EXPECT_EQ(row1[1], QStringLiteral("4.000000000"));

    const QString trajPath =
            dir.filePath(QStringLiteral("nested/traj/trajectory.npz"));
    ASSERT_TRUE(MultiViewReconLoopExport::exportPass(
            result, pass, MultiViewReconLoopExport::Format::TrajectoryNpz,
            trajPath, &error))
            << error.toStdString();
    QFile trajFile(trajPath);
    ASSERT_TRUE(trajFile.open(QIODevice::ReadOnly));
    QVector<ZipMember> zip;
    ASSERT_TRUE(readZip(trajFile.readAll(), &zip));
    const NpyHeaderInfo c2w =
            parseNpy(member(zip, QStringLiteral("camera_to_world.npy")));
    ASSERT_TRUE(c2w.ok);
    EXPECT_EQ(c2w.descr, QStringLiteral("<f8"));
    EXPECT_EQ(c2w.shape, QStringLiteral("(3, 4, 4)"));
    EXPECT_EQ(c2w.payloadBytes, 3 * 16 * 8);
    const NpyHeaderInfo intrinsics =
            parseNpy(member(zip, QStringLiteral("intrinsics.npy")));
    ASSERT_TRUE(intrinsics.ok);
    EXPECT_EQ(intrinsics.descr, QStringLiteral("<f8"));
    EXPECT_EQ(intrinsics.shape, QStringLiteral("(3, 3, 3)"));
    EXPECT_EQ(intrinsics.payloadBytes, 3 * 9 * 8);
    const NpyHeaderInfo kfMask =
            parseNpy(member(zip, QStringLiteral("is_keyframe.npy")));
    ASSERT_TRUE(kfMask.ok);
    EXPECT_EQ(kfMask.shape, QStringLiteral("(3,)"));
    const ZipMember* kfMember = member(zip, QStringLiteral("is_keyframe.npy"));
    const char* kfBytes = kfMember->data.constData() + kfMask.headerBytes;
    EXPECT_EQ(kfBytes[0], 1);
    EXPECT_EQ(kfBytes[1], 0);
    EXPECT_EQ(kfBytes[2], 1);
    const NpyHeaderInfo kfPos =
            parseNpy(member(zip, QStringLiteral("keyframes.npy")));
    ASSERT_TRUE(kfPos.ok);
    EXPECT_EQ(kfPos.descr, QStringLiteral("<i8"));
    EXPECT_EQ(kfPos.shape, QStringLiteral("(2,)"));
    const NpyHeaderInfo timestamps =
            parseNpy(member(zip, QStringLiteral("timestamps.npy")));
    ASSERT_TRUE(timestamps.ok);
    EXPECT_EQ(timestamps.descr, QStringLiteral("<f8"));
    EXPECT_EQ(timestamps.shape, QStringLiteral("(3,)"));
    const double* tsFloats = reinterpret_cast<const double*>(
            member(zip, QStringLiteral("timestamps.npy"))->data.constData() +
            timestamps.headerBytes);
    EXPECT_DOUBLE_EQ(tsFloats[0], 0.0);
    EXPECT_DOUBLE_EQ(tsFloats[1], 0.25);
    EXPECT_DOUBLE_EQ(tsFloats[2], 1.0);
    const NpyHeaderInfo step =
            parseNpy(member(zip, QStringLiteral("trajectory_step.npy")));
    ASSERT_TRUE(step.ok);
    EXPECT_EQ(*reinterpret_cast<const qint64*>(
                      member(zip, QStringLiteral("trajectory_step.npy"))
                              ->data.constData() +
                      step.headerBytes),
              2);
    const NpyHeaderInfo passTraj =
            parseNpy(member(zip, QStringLiteral("camera_to_world_K2.npy")));
    ASSERT_TRUE(passTraj.ok);
    EXPECT_EQ(passTraj.descr, QStringLiteral("<f8"));
    EXPECT_EQ(passTraj.shape, QStringLiteral("(3, 4, 4)"));
    EXPECT_EQ(passTraj.payloadBytes, 3 * 16 * 8);
    const NpyHeaderInfo frames =
            parseNpy(member(zip, QStringLiteral("frames.npy")));
    ASSERT_TRUE(frames.ok);
    EXPECT_EQ(frames.descr, QStringLiteral("<U6"));
    EXPECT_EQ(frames.shape, QStringLiteral("(3,)"));
    const ZipMember* sourceMember =
            member(zip, QStringLiteral("timestamp_source.npy"));
    ASSERT_NE(sourceMember, nullptr);
    const NpyHeaderInfo sourceInfo = parseNpy(sourceMember);
    ASSERT_TRUE(sourceInfo.ok);
    EXPECT_EQ(sourceInfo.descr, QStringLiteral("<U9"));
    EXPECT_EQ(sourceInfo.shape, QStringLiteral("()"));
    ASSERT_EQ(sourceInfo.payloadBytes, 9 * 4);
    // UTF-32LE scalar "video_pts".
    const uchar* sourceBytes = reinterpret_cast<const uchar*>(
            sourceMember->data.constData() + sourceInfo.headerBytes);
    const QVector<uint> expectedSource = QStringLiteral("video_pts").toUcs4();
    ASSERT_EQ(expectedSource.size(), 9);
    for (int i = 0; i < 9; ++i) {
        const quint32 code = quint32(sourceBytes[i * 4]) |
                             (quint32(sourceBytes[i * 4 + 1]) << 8) |
                             (quint32(sourceBytes[i * 4 + 2]) << 16) |
                             (quint32(sourceBytes[i * 4 + 3]) << 24);
        EXPECT_EQ(code, expectedSource[i]) << i;
    }
}

TEST(QMultiViewReconLoopFilter, NonEdgeMasksMatchUpstreamRule) {
    const int W = 5;
    const int H = 5;
    const int plane = W * H;
    MultiViewReconResult result;
    result.viewCount = 1;
    result.denseWidth = W;
    result.denseHeight = H;
    QImage image(W, H, QImage::Format_RGB888);
    image.fill(qRgb(128, 128, 128));
    result.loopImages.append(image);
    MultiViewReconLoopPass pass;
    pass.step = 1;
    pass.isStop = true;
    pass.camPoses16 = QVector<float>(16, 0.0f);
    pass.camPoses16[0] = pass.camPoses16[5] = pass.camPoses16[10] =
            pass.camPoses16[15] = 1.0f;
    pass.intrinsics = {4.0f, 4.0f, 2.0f, 2.0f};
    pass.depth.resize(plane);
    pass.points.resize(plane * 3);
    auto fill = [&](int bump, float bumpDepth) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int i = y * W + x;
                const float z = i == bump ? bumpDepth : 1.0f;
                pass.depth[i] = z;
                pass.points[i * 3 + 0] = (x - 2.0f) / 4.0f * z;
                pass.points[i * 3 + 1] = (y - 2.0f) / 4.0f * z;
                pass.points[i * 3 + 2] = z;
            }
        }
    };
    QVector<quint8> masks;
    QString error;
    // A fronto-parallel plane has neither depth nor normal edges.
    fill(-1, 1.0f);
    ASSERT_TRUE(MultiViewReconLoopFilter::nonEdgeMasks(pass, 1, H, W, &masks,
                                                       &error))
            << error.toStdString();
    ASSERT_EQ(masks.size(), plane);
    for (quint8 v : masks) EXPECT_EQ(v, 1);
    // One forward pixel creates a depth + normal discontinuity.
    fill(12, 2.0f);
    ASSERT_TRUE(MultiViewReconLoopFilter::nonEdgeMasks(pass, 1, H, W, &masks,
                                                       &error));
    EXPECT_EQ(masks[12], 0);
    int kept = 0;
    for (quint8 v : masks) kept += v != 0 ? 1 : 0;
    EXPECT_LT(kept, plane);
    // The edge filter drops exactly the non-edge-mask zeros.
    MultiViewReconLoopFilter::Filters edgeFilters;
    edgeFilters.filterEdges = true;
    MultiViewReconLoopFilter::Selection selection;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, edgeFilters, {}, &selection, &error))
            << error.toStdString();
    EXPECT_EQ(selection.pointCount(), kept);
}

TEST(QMultiViewReconLoopFilter, BrightnessSkyAndMaxPointSelection) {
    const int W = 4;
    const int H = 4;
    const int plane = W * H;
    MultiViewReconResult result;
    result.viewCount = 1;
    result.denseWidth = W;
    result.denseHeight = H;
    QImage image(W, H, QImage::Format_RGB888);
    image.fill(qRgb(128, 128, 128));
    image.setPixel(0, 0, qRgb(0, 0, 0));        // black
    image.setPixel(1, 0, qRgb(255, 255, 255));  // white
    image.setPixel(2, 0, qRgb(16, 16, 16));     // sum 48 -> black edge
    image.setPixel(3, 0, qRgb(240, 240, 240));  // sum 720 -> white edge
    image.setPixel(0, 1, qRgb(17, 16, 16));     // sum 49 -> keep
    image.setPixel(1, 1, qRgb(239, 240, 240));  // sum 719 -> keep
    result.loopImages.append(image);
    MultiViewReconLoopPass pass;
    pass.step = 1;
    pass.isStop = true;
    pass.camPoses16 = QVector<float>(16, 0.0f);
    pass.camPoses16[0] = pass.camPoses16[5] = pass.camPoses16[10] =
            pass.camPoses16[15] = 1.0f;
    pass.intrinsics = {4.0f, 4.0f, 2.0f, 2.0f};
    pass.depth = QVector<float>(plane, 1.0f);
    pass.points.resize(plane * 3);
    for (int i = 0; i < plane; ++i) {
        pass.points[i * 3 + 0] = float(i);
        pass.points[i * 3 + 1] = 0.0f;
        pass.points[i * 3 + 2] = 1.0f;
    }
    MultiViewReconLoopFilter::Selection selection;
    QString error;
    MultiViewReconLoopFilter::Filters filters;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    EXPECT_EQ(selection.pointCount(), plane);
    EXPECT_EQ(selection.rgb[0], 0);
    EXPECT_EQ(selection.rgb[3], 255);
    filters.filterBlack = true;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    EXPECT_EQ(selection.pointCount(), plane - 2);
    filters.filterBlack = false;
    filters.filterWhite = true;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    EXPECT_EQ(selection.pointCount(), plane - 2);
    filters.filterBlack = true;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    EXPECT_EQ(selection.pointCount(), plane - 4);
    filters = MultiViewReconLoopFilter::Filters();
    QVector<quint8> nonSky(plane, 255);
    nonSky[5] = 0;
    nonSky[6] = 0;
    filters.maskSky = true;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, nonSky, &selection, &error));
    EXPECT_EQ(selection.pointCount(), plane - 2);
    for (int i = 0; i < selection.pointCount(); ++i) {
        EXPECT_NE(selection.xyz[i * 3], 5.0f);
        EXPECT_NE(selection.xyz[i * 3], 6.0f);
    }
    // maskSky without masks is refused.
    EXPECT_FALSE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    filters = MultiViewReconLoopFilter::Filters();
    filters.maxPoints = 5;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    EXPECT_EQ(selection.pointCount(), 5);
    filters.maxPoints = 0;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    EXPECT_EQ(selection.pointCount(), 0);
}

TEST(QMultiViewReconLoopFilter, FrameSelectionAndNumpyCapOrder) {
    const int W = 4;
    const int H = 4;
    const int plane = W * H;
    MultiViewReconResult result;
    result.viewCount = 2;
    result.denseWidth = W;
    result.denseHeight = H;
    QImage red(W, H, QImage::Format_RGB888);
    red.fill(qRgb(255, 0, 0));
    QImage green(W, H, QImage::Format_RGB888);
    green.fill(qRgb(0, 255, 0));
    result.loopImages << red << green;
    MultiViewReconLoopPass pass;
    pass.step = 1;
    pass.isStop = true;
    pass.camPoses16 = QVector<float>(2 * 16, 0.0f);
    for (int v = 0; v < 2; ++v) {
        float* p = &pass.camPoses16[v * 16];
        p[0] = p[5] = p[10] = p[15] = 1.0f;
    }
    pass.intrinsics = {4.0f, 4.0f, 2.0f, 2.0f, 4.0f, 4.0f, 2.0f, 2.0f};
    pass.depth = QVector<float>(2 * plane, 1.0f);
    pass.points.resize(2 * plane * 3);
    for (int v = 0; v < 2; ++v) {
        for (int p = 0; p < plane; ++p) {
            const int i = (v * plane + p) * 3;
            pass.points[i + 0] = float(v * 100 + p);
            pass.points[i + 1] = 0.0f;
            pass.points[i + 2] = 1.0f;
        }
    }
    MultiViewReconLoopFilter::Selection selection;
    MultiViewReconLoopFilter::Filters filters;
    QString error;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    EXPECT_EQ(selection.pointCount(), 2 * plane);
    EXPECT_FLOAT_EQ(selection.xyz[0], 0.0f);
    EXPECT_FLOAT_EQ(selection.xyz[plane * 3], 100.0f);
    // Frames dropdown: frame 1 keeps only view 1's points and colors.
    filters.frameIndex = 1;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    EXPECT_EQ(selection.pointCount(), plane);
    for (int p = 0; p < plane; ++p) {
        EXPECT_FLOAT_EQ(selection.xyz[p * 3], float(100 + p));
    }
    EXPECT_EQ(selection.rgb[0], 0);
    EXPECT_EQ(selection.rgb[1], 255);
    EXPECT_EQ(selection.rgb[2], 0);
    filters.frameIndex = 2;
    EXPECT_FALSE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    EXPECT_FALSE(error.isEmpty());
    filters.frameIndex = -2;
    EXPECT_FALSE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    // np.random.default_rng(0).choice(32, 5, replace=False) =
    // [18, 15, 8, 9, 23]; grouped by chunk ends [16, 32] ->
    // [15, 8, 9, 18, 23], i.e. x = 15, 8, 9, 102, 107.
    filters.frameIndex = -1;
    filters.maxPoints = 5;
    ASSERT_TRUE(MultiViewReconLoopFilter::selectDisplayPoints(
            result, pass, filters, {}, &selection, &error));
    ASSERT_EQ(selection.pointCount(), 5);
    const float expected[5] = {15.0f, 8.0f, 9.0f, 102.0f, 107.0f};
    for (int k = 0; k < 5; ++k) {
        EXPECT_FLOAT_EQ(selection.xyz[k * 3], expected[k]);
    }
}

TEST(QMultiViewReconLoopFilter, SkyCatalogAndCapPolicy) {
    MultiViewReconLoopFilter::SkySegModelInfo info;
    ASSERT_TRUE(MultiViewReconLoopFilter::skySegModelInfo(&info));
    EXPECT_TRUE(
            info.filename.startsWith(QStringLiteral("lingbot-map-skyseg-")));
    EXPECT_TRUE(info.url.contains(QStringLiteral("skyseg")));
    EXPECT_EQ(info.sha256.size(), 64);
    EXPECT_GT(info.sizeBytes, 0);
    const QString path = MultiViewReconLoopFilter::defaultSkySegModelPath();
    EXPECT_TRUE(path.endsWith(info.filename));
    QImage image(8, 8, QImage::Format_RGB888);
    image.fill(Qt::white);
    QVector<QImage> images;
    images.append(image);
    QVector<quint8> masks;
    QString error;
    EXPECT_FALSE(MultiViewReconLoopFilter::computeNonSkyMasks(
            images, QStringLiteral("missing_skyseg_model.gguf"), &masks,
            &error));
    EXPECT_FALSE(error.isEmpty());
    EXPECT_TRUE(masks.isEmpty());
    aicore_cancel_token* cancel = aicore_cancel_token_new();
    aicore_cancel_token_request(cancel);
    EXPECT_FALSE(MultiViewReconLoopFilter::computeNonSkyMasks(
            images, path, &masks, &error, cancel));
    EXPECT_EQ(error, QStringLiteral("cancelled"));
    EXPECT_TRUE(masks.isEmpty());
    aicore_cancel_token_free(cancel);
    EXPECT_EQ(MultiViewReconLoopFilter::viewerMaxPoints(3), 1333333);
    EXPECT_EQ(MultiViewReconLoopFilter::viewerMaxPoints(20), 200000);
    EXPECT_EQ(MultiViewReconLoopFilter::viewerMaxPoints(1), 4000000);
}

TEST(QMultiViewReconLoopFilter, SkyMaskCancellationStopsInFlight) {
    const QString modelPath =
            MultiViewReconLoopFilter::defaultSkySegModelPath();
    if (modelPath.isEmpty() || !QFileInfo::exists(modelPath)) {
        GTEST_SKIP() << "published SkySeg model is not cached";
    }
    QVector<QImage> images;
    for (int i = 0; i < 40; ++i) {
        QImage image(64, 64, QImage::Format_RGB888);
        image.fill(qRgb(100 + (i % 100), 120, 140));
        images.append(image);
    }
    aicore_cancel_token* cancel = aicore_cancel_token_new();
    std::thread canceller([cancel]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        aicore_cancel_token_request(cancel);
    });
    const auto t0 = std::chrono::steady_clock::now();
    QVector<quint8> masks;
    QString error;
    const bool ok = MultiViewReconLoopFilter::computeNonSkyMasks(
            images, modelPath, &masks, &error, cancel);
    const qint64 elapsedMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
    canceller.join();
    aicore_cancel_token_free(cancel);
    EXPECT_FALSE(ok);
    EXPECT_EQ(error, QStringLiteral("cancelled"));
    EXPECT_TRUE(masks.isEmpty());
    EXPECT_LT(elapsedMs, 20000);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
