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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "MultiViewReconGeometry.h"
#include "MultiViewReconModelCatalog.h"
#include "MultiViewReconPi4Sampling.h"
#include "MultiViewReconReconstruction.h"
#include "MultiViewReconScene.h"
#include "MultiViewReconSceneExport.h"
#include "MultiViewReconWorker.h"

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
    // Quantization layout mirrors the published HF repo (29 files): omega
    // family f16/q8_0/q6_K; pi4 f16/q8_0; mapanything f16/q8_0/q5_K; pi3x
    // and dust3r f16/q8_0/q6_K; pi3 f16/q8_0/q5_K; vggt-1b f16/q8_0; moge2
    // and moge3 f16/q8_0. No f32 row is published any more.
    EXPECT_EQ(models.size(), 29);
    const QStringList variants = MultiViewReconHelpers::catalogVariants();
    EXPECT_EQ(variants.size(), 11);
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
    // Degenerate results are refused.
    MultiViewReconResult bad = syntheticResult(1, 4, 4);
    bad.frameConf.clear();
    EXPECT_FALSE(build(bad, &scene, &error));
    EXPECT_FALSE(error.isEmpty());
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
        if (i > 0) EXPECT_GT(many[i], many[i - 1]);
    }
    const std::vector<int> few =
            MultiViewReconGeometry::camera_layer_view_indices(5);
    EXPECT_EQ(few, (std::vector<int>{0, 1, 2, 3, 4}));
    EXPECT_EQ(MultiViewReconGeometry::camera_layer_view_indices(1),
              (std::vector<int>{0}));
    EXPECT_TRUE(MultiViewReconGeometry::camera_layer_view_indices(0).empty());
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
