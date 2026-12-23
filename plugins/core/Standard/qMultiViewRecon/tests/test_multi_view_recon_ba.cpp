// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Hermetic contract tests of the optional bundle-adjustment stage
// (MultiViewReconBundleAdjust). No model, no images, no GPU: a synthetic
// pinhole scene is ray-cast against a sphere so the dense points, the
// intrinsics and the poses are exact by construction, and every assertion is
// about the stage's CONTRACT rather than about a particular solver's
// convergence:
//
//   * it runs and reports tracks / observations / reprojection RMSE;
//   * it never makes the reprojection error worse;
//   * it hands the poses back in the scene's own frame and unit (the Sim3
//     back-alignment), so the camera centers stay where the input put them;
//   * it fails closed when the scene cannot be adjusted at all (no pose ->
//     DUSt3R; a single view; no dense points);
//   * it fits the intrinsics when the model publishes none, and refuses when
//     the camera frame is not pinhole-consistent;
//   * it is deterministic.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "MultiViewReconBundleAdjust.h"
#include "MultiViewReconGeometry.h"

namespace {

constexpr int kW = 192;
constexpr int kH = 192;
constexpr float kFocal = 60.0f;
constexpr double kSphereRadius = 1.5;
constexpr double kPi = 3.14159265358979323846;

struct Cam {
    double R[9];  // camera-TO-world, row-major
    double C[3];
};

// Look-at camera: +Z forward, +Y down (image convention), +X right.
Cam look_at(const double* C, const double* target) {
    double f[3] = {target[0] - C[0], target[1] - C[1], target[2] - C[2]};
    const double fn = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    for (double& v : f) v /= fn;
    // down = world +Y projected off the forward axis.
    double d[3] = {0.0, 1.0, 0.0};
    const double dot = d[0] * f[0] + d[1] * f[1] + d[2] * f[2];
    for (int k = 0; k < 3; ++k) d[k] -= dot * f[k];
    const double dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    for (double& v : d) v /= dn;
    // right = down x forward
    double r[3] = {d[1] * f[2] - d[2] * f[1], d[2] * f[0] - d[0] * f[2],
                   d[0] * f[1] - d[1] * f[0]};
    Cam cam;
    // COLUMNS of R are the world directions of the camera axes, so that
    // world = R * cam + C.
    for (int k = 0; k < 3; ++k) {
        cam.R[k * 3 + 0] = r[k];
        cam.R[k * 3 + 1] = d[k];
        cam.R[k * 3 + 2] = f[k];
    }
    for (int k = 0; k < 3; ++k) cam.C[k] = C[k];
    return cam;
}

// Rotate a camera by a small angle about a fixed axis (Rodrigues).
Cam perturb(const Cam& in,
            const double* axis,
            double angle,
            const double* shift) {
    const double n = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] +
                               axis[2] * axis[2]);
    const double x = axis[0] / n, y = axis[1] / n, z = axis[2] / n;
    const double c = std::cos(angle), s = std::sin(angle), t = 1.0 - c;
    const double Rm[9] = {
            t * x * x + c,     t * x * y - s * z, t * x * z + s * y,
            t * x * y + s * z, t * y * y + c,     t * y * z - s * x,
            t * x * z - s * y, t * y * z + s * x, t * z * z + c};
    Cam out;
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
            double acc = 0.0;
            for (int k = 0; k < 3; ++k)
                acc += Rm[r * 3 + k] * in.R[k * 3 + col];
            out.R[r * 3 + col] = acc;
        }
    }
    for (int k = 0; k < 3; ++k) out.C[k] = in.C[k] + shift[k];
    return out;
}

// Ray-cast every pixel of \p cam against the sphere; NaN where the ray
// misses. \p K is fx, fy, cx, cy.
std::vector<float> raycast(const Cam& cam, const float* K) {
    std::vector<float> P((size_t)kW * kH * 3,
                         std::numeric_limits<float>::quiet_NaN());
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            // COLMAP / the stage's convention: pixel centers sit on INTEGER
            // coordinates, so x = fx * X/Z + cx round-trips exactly.
            const double d[3] = {(double(x) - double(K[2])) / double(K[0]),
                                 (double(y) - double(K[3])) / double(K[1]),
                                 1.0};
            double w[3];
            for (int r = 0; r < 3; ++r)
                w[r] = cam.R[r * 3 + 0] * d[0] + cam.R[r * 3 + 1] * d[1] +
                       cam.R[r * 3 + 2] * d[2];
            // |C + t w|^2 = r^2
            const double b =
                    cam.C[0] * w[0] + cam.C[1] * w[1] + cam.C[2] * w[2];
            const double cc = cam.C[0] * cam.C[0] + cam.C[1] * cam.C[1] +
                              cam.C[2] * cam.C[2] -
                              kSphereRadius * kSphereRadius;
            const double a = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
            const double disc = b * b - a * cc;
            if (!(disc > 0.0)) continue;
            const double t = (-b - std::sqrt(disc)) / a;
            if (!(t > 0.0)) continue;
            float* p = &P[((size_t)y * kW + x) * 3];
            for (int r = 0; r < 3; ++r) p[r] = float(cam.C[r] + t * w[r]);
        }
    }
    return P;
}

void to_c2w(const Cam& cam, float* m) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) m[r * 4 + c] = float(cam.R[r * 3 + c]);
        m[r * 4 + 3] = float(cam.C[r]);
    }
    m[12] = m[13] = m[14] = 0.0f;
    m[15] = 1.0f;
}

struct Scene {
    std::vector<MultiViewReconBundleAdjust::View> views;
    std::vector<std::vector<float>> points;
    std::vector<float> K;
};

// \p driftPerView: each view's DENSE points are ray-cast with its own
// perturbed camera while the reported pose stays nominal - exactly the
// per-view inconsistency a feed-forward model produces, and what gives the
// adjuster something to solve.
Scene make_scene(int views, bool publishK, double drift) {
    Scene s;
    s.K = {kFocal, kFocal, 0.5f * kW, 0.5f * kH};
    s.points.resize((size_t)views);
    s.views.resize((size_t)views);
    const double target[3] = {0.0, 0.0, 0.0};
    const double axis[3] = {0.3, 0.9, 0.2};
    const double shift[3] = {0.01 * drift, -0.008 * drift, 0.005 * drift};
    for (int v = 0; v < views; ++v) {
        const double a = 2.0 * kPi * double(v) / double(views);
        // Orbit radius 4.0 against a 1.5 sphere: the visible cap half-angle is
        // 53 deg, so with 16 cameras a surface point is seen by >= 3 of them
        // and the stage's default minTrackLength of 3 is satisfiable. A
        // 4-camera ring at 90 deg can never produce a 3-view track.
        const double C[3] = {4.0 * std::cos(a), 0.6 * std::sin(2.0 * a),
                             4.0 * std::sin(a)};
        const Cam nominal = look_at(C, target);
        const Cam drifted =
                drift > 0.0 ? perturb(nominal, axis, 0.006 * drift, shift)
                            : nominal;
        s.points[(size_t)v] = raycast(drifted, s.K.data());
        MultiViewReconBundleAdjust::View& view = s.views[(size_t)v];
        view.points = s.points[(size_t)v].data();
        to_c2w(nominal, view.c2w);
        for (int k = 0; k < 4; ++k)
            view.K[k] = publishK ? s.K[(size_t)k] : 0.0f;
    }
    return s;
}

double center_error(const Scene& s, const std::vector<float>& c2w) {
    double worst = 0.0;
    for (size_t v = 0; v < s.views.size(); ++v) {
        const float* m = &c2w[v * 16];
        const float* o = s.views[v].c2w;
        const double d =
                std::sqrt(double(m[3] - o[3]) * double(m[3] - o[3]) +
                          double(m[7] - o[7]) * double(m[7] - o[7]) +
                          double(m[11] - o[11]) * double(m[11] - o[11]));
        worst = std::max(worst, d);
    }
    return worst;
}

}  // namespace

TEST(multiviewrecon_ba, AvailableMatchesBuild) {
    // The CMake gate decides; the test only pins the two states apart so a
    // silent misconfiguration cannot pass as "BA ran".
    if (MultiViewReconBundleAdjust::available()) {
        EXPECT_STREQ("", MultiViewReconBundleAdjust::unavailableReason());
    } else {
        EXPECT_STRNE("", MultiViewReconBundleAdjust::unavailableReason());
    }
}

TEST(multiviewrecon_ba, RejectsInvalidArguments) {
    if (!MultiViewReconBundleAdjust::available()) GTEST_SKIP() << "no BA";
    std::string error;
    float c2w[32];
    float K[8];
    float K0[8];
    const MultiViewReconBundleAdjust::Report rep =
            MultiViewReconBundleAdjust::refine(1, kW, kH, nullptr, 0, {}, c2w,
                                               K, K0, &error);
    EXPECT_FALSE(rep.ok);
    EXPECT_FALSE(rep.message.empty());
    EXPECT_FALSE(error.empty());
}

TEST(multiviewrecon_ba, FailsClosedWithoutPoses) {
    if (!MultiViewReconBundleAdjust::available()) GTEST_SKIP() << "no BA";
    // DUSt3R shape: dense points but a NaN camera-to-world row.
    Scene s = make_scene(3, true, 0.0);
    for (int k = 0; k < 16; ++k) s.views[0].c2w[k] = std::nanf("");
    for (int k = 0; k < 16; ++k) s.views[1].c2w[k] = std::nanf("");
    std::vector<float> c2w((size_t)3 * 16, 0.0f);
    std::vector<float> K((size_t)3 * 4, 0.0f);
    std::vector<float> K0((size_t)3 * 4, 0.0f);
    std::string error;
    const MultiViewReconBundleAdjust::Report rep =
            MultiViewReconBundleAdjust::refine(3, kW, kH, s.views.data(), 0, {},
                                               c2w.data(), K.data(), K0.data(),
                                               &error);
    EXPECT_TRUE(rep.attempted);
    EXPECT_FALSE(rep.ok);
    EXPECT_NE(rep.message.find("pose"), std::string::npos) << rep.message;
}

TEST(multiviewrecon_ba, RefinesAndPreservesTheSceneFrame) {
    if (!MultiViewReconBundleAdjust::available()) GTEST_SKIP() << "no BA";
    Scene s = make_scene(16, true, 1.0);
    const size_t n = s.views.size();
    std::vector<float> c2w(n * 16, 0.0f);
    std::vector<float> K(n * 4, 0.0f);
    std::vector<float> K0(n * 4, 0.0f);
    std::string error;
    MultiViewReconBundleAdjust::Options options;
    // The synthetic drift keeps every cross-view depth pair inside the
    // stage's default tolerance; the test pins the looser value explicitly so
    // it stays about the contract, not about a magic threshold.
    options.depthRtol = 0.05f;
    const MultiViewReconBundleAdjust::Report rep =
            MultiViewReconBundleAdjust::refine((int)n, kW, kH, s.views.data(),
                                               0, options, c2w.data(), K.data(),
                                               K0.data(), &error);
    ASSERT_TRUE(rep.ok) << rep.message << " / " << error;
    EXPECT_GT(rep.tracks, 0);
    EXPECT_GT(rep.observations, 0);
    EXPECT_GT(rep.posedViews, 0);
    EXPECT_FALSE(rep.backend.empty());
    // The adjuster must never make the reprojection error worse.
    EXPECT_LE(rep.finalRmsePx, rep.initialRmsePx + 1e-6);
    // Frame contract: the refined poses come back in the scene's own frame
    // and unit, so the camera centers stay where the input put them.
    EXPECT_NEAR(rep.alignScale, 1.0, 0.05);
    EXPECT_LT(center_error(s, c2w), 0.25);
    for (size_t v = 0; v < n; ++v) {
        EXPECT_GT(K[v * 4], 0.0f);
        EXPECT_GT(K[v * 4 + 1], 0.0f);
        EXPECT_GT(K0[v * 4], 0.0f);
        EXPECT_TRUE(std::isfinite(c2w[v * 16 + 3]));
        EXPECT_TRUE(std::isfinite(c2w[v * 16 + 7]));
        EXPECT_TRUE(std::isfinite(c2w[v * 16 + 11]));
    }
}

TEST(multiviewrecon_ba, FitsIntrinsicsWhenNoneArePublished) {
    if (!MultiViewReconBundleAdjust::available()) GTEST_SKIP() << "no BA";
    // drift 0: the camera frame is exactly pinhole-consistent, so the fit has
    // a ground truth to recover.
    Scene s = make_scene(16, false, 0.0);
    const size_t n = s.views.size();
    std::vector<float> c2w(n * 16, 0.0f);
    std::vector<float> K(n * 4, 0.0f);
    std::vector<float> K0(n * 4, 0.0f);
    std::string error;
    MultiViewReconBundleAdjust::Options options;
    options.refineFocalLength = false;
    const MultiViewReconBundleAdjust::Report rep =
            MultiViewReconBundleAdjust::refine((int)n, kW, kH, s.views.data(),
                                               0, options, c2w.data(), K.data(),
                                               K0.data(), &error);
    ASSERT_TRUE(rep.ok) << rep.message << " / " << error;
    EXPECT_EQ(rep.fittedIntrinsics, (int)n);
    // The synthetic camera frame IS pinhole-consistent, so the fit must
    // recover the focal that built it.
    for (size_t v = 0; v < n; ++v) {
        EXPECT_NEAR(K0[v * 4], kFocal, 1.0);
        EXPECT_NEAR(K0[v * 4 + 1], kFocal, 1.0);
        EXPECT_NEAR(K0[v * 4 + 2], 0.5 * kW, 1.0);
        EXPECT_NEAR(K0[v * 4 + 3], 0.5 * kH, 1.0);
    }
}

TEST(multiviewrecon_ba, IsDeterministic) {
    if (!MultiViewReconBundleAdjust::available()) GTEST_SKIP() << "no BA";
    Scene s = make_scene(16, true, 1.0);
    const size_t n = s.views.size();
    std::vector<float> c2wA(n * 16, 0.0f), c2wB(n * 16, 0.0f);
    std::vector<float> KA(n * 4, 0.0f), KB(n * 4, 0.0f);
    std::vector<float> K0A(n * 4, 0.0f), K0B(n * 4, 0.0f);
    std::string error;
    MultiViewReconBundleAdjust::Options options;
    options.depthRtol = 0.05f;
    const MultiViewReconBundleAdjust::Report a =
            MultiViewReconBundleAdjust::refine((int)n, kW, kH, s.views.data(),
                                               0, options, c2wA.data(),
                                               KA.data(), K0A.data(), &error);
    const MultiViewReconBundleAdjust::Report b =
            MultiViewReconBundleAdjust::refine((int)n, kW, kH, s.views.data(),
                                               0, options, c2wB.data(),
                                               KB.data(), K0B.data(), &error);
    ASSERT_TRUE(a.ok) << a.message;
    ASSERT_TRUE(b.ok) << b.message;
    EXPECT_EQ(a.tracks, b.tracks);
    EXPECT_EQ(a.observations, b.observations);
    EXPECT_EQ(a.samples, b.samples);
    EXPECT_EQ(a.backend, b.backend);
    EXPECT_EQ(a.gridStride, b.gridStride);
    // Everything the stage itself owns must be bit-exact on ANY backend: the
    // sampling grid, the union-find tracks and therefore the point ids handed
    // to the solver, and the intrinsics - refineFocalLength is off, so K is
    // the published / fitted value the solver never touches. A hash-order leak
    // would show up here first.
    EXPECT_EQ(KA, KB);
    EXPECT_EQ(K0A, K0B);
    // The solved poses are the SOLVER's output, not the stage's. Caspar
    // reduces on the GPU and its stream-k partitioning follows the ACHIEVED
    // occupancy, so a co-resident process on the same device changes the
    // reduction order and moves the solution (measured under load: 1.5e-3 on
    // a translation component of a 4.0-radius orbit, against 1e-7 for the same
    // run pair on an idle device). A fixed absolute epsilon cannot express
    // that - a translation component of 0.03 and a rotation element of 1.0
    // live on different scales - so every entry is compared against the
    // magnitude of its own view's matrix. IsBitExactOnTheCpuBackend pins the
    // strict contract where it actually holds.
    for (size_t v = 0; v < n; ++v) {
        float scale = 0.0f;
        for (size_t k = 0; k < 16; ++k) {
            scale = std::max(scale, std::max(std::fabs(c2wA[v * 16 + k]),
                                             std::fabs(c2wB[v * 16 + k])));
        }
        const float tolerance = 1e-3f + 1e-3f * scale;
        for (size_t k = 0; k < 16; ++k) {
            EXPECT_NEAR(c2wA[v * 16 + k], c2wB[v * 16 + k], tolerance)
                    << "c2w[" << v << "][" << k << "] (view scale " << scale
                    << ")";
        }
    }
}

TEST(multiviewrecon_ba, IsBitExactOnTheCpuBackend) {
    if (!MultiViewReconBundleAdjust::available()) GTEST_SKIP() << "no BA";
    // The CPU backend (Ceres) is deterministic, so the whole output must be
    // bit-identical across runs. This is the strict half of the determinism
    // contract; IsDeterministic covers the GPU backend's tolerance.
    Scene s = make_scene(16, true, 1.0);
    const size_t n = s.views.size();
    std::vector<float> c2wA(n * 16, 0.0f), c2wB(n * 16, 0.0f);
    std::vector<float> KA(n * 4, 0.0f), KB(n * 4, 0.0f);
    std::vector<float> K0A(n * 4, 0.0f), K0B(n * 4, 0.0f);
    std::string error;
    MultiViewReconBundleAdjust::Options options;
    options.depthRtol = 0.05f;
    options.preferCaspar = false;
    const MultiViewReconBundleAdjust::Report a =
            MultiViewReconBundleAdjust::refine((int)n, kW, kH, s.views.data(),
                                               0, options, c2wA.data(),
                                               KA.data(), K0A.data(), &error);
    const MultiViewReconBundleAdjust::Report b =
            MultiViewReconBundleAdjust::refine((int)n, kW, kH, s.views.data(),
                                               0, options, c2wB.data(),
                                               KB.data(), K0B.data(), &error);
    ASSERT_TRUE(a.ok) << a.message;
    ASSERT_TRUE(b.ok) << b.message;
    EXPECT_EQ(a.backend, std::string("ceres"));
    EXPECT_EQ(c2wA, c2wB);
    EXPECT_EQ(KA, KB);
    EXPECT_EQ(K0A, K0B);
}

TEST(multiviewrecon_ba, RefusesANonPinholeCameraFrame) {
    if (!MultiViewReconBundleAdjust::available()) GTEST_SKIP() << "no BA";
    // Scramble the camera frame: a sheared "camera" whose points no longer
    // satisfy x/z * fx = u - cx must be refused rather than adjusted with a
    // bogus focal.
    Scene s = make_scene(16, false, 0.0);
    for (std::vector<float>& P : s.points) {
        for (size_t k = 0; k + 2 < P.size(); k += 3) {
            if (!std::isfinite(P[k])) continue;
            P[k] += 0.8f * P[k + 2];
        }
    }
    const size_t n = s.views.size();
    std::vector<float> c2w(n * 16, 0.0f);
    std::vector<float> K(n * 4, 0.0f);
    std::vector<float> K0(n * 4, 0.0f);
    std::string error;
    MultiViewReconBundleAdjust::Options options;
    const MultiViewReconBundleAdjust::Report rep =
            MultiViewReconBundleAdjust::refine((int)n, kW, kH, s.views.data(),
                                               0, options, c2w.data(), K.data(),
                                               K0.data(), &error);
    EXPECT_TRUE(rep.attempted);
    EXPECT_FALSE(rep.ok);
    EXPECT_NE(rep.message.find("pinhole"), std::string::npos) << rep.message;
}

TEST(multiviewrecon_ba, AllNaNOmittedConfidenceIsTreatedAsAbsent) {
    if (!MultiViewReconBundleAdjust::available()) GTEST_SKIP() << "no BA";
    // Confidence-less architectures (LoopMap) publish no confidence head; a
    // NaN-filled dense conf array must behave exactly like nullptr instead of
    // filtering out every sampled pixel.
    Scene s = make_scene(16, true, 1.0);
    const size_t n = s.views.size();
    std::vector<float> c2wA(n * 16, 0.0f), c2wB(n * 16, 0.0f);
    std::vector<float> KA(n * 4, 0.0f), KB(n * 4, 0.0f);
    std::vector<float> K0A(n * 4, 0.0f), K0B(n * 4, 0.0f);
    std::string error;
    MultiViewReconBundleAdjust::Options options;
    options.depthRtol = 0.05f;
    options.preferCaspar = false;
    const MultiViewReconBundleAdjust::Report a =
            MultiViewReconBundleAdjust::refine((int)n, kW, kH, s.views.data(),
                                               0, options, c2wA.data(),
                                               KA.data(), K0A.data(), &error);
    ASSERT_TRUE(a.ok) << a.message;
    std::vector<std::vector<float>> nanConf(
            n, std::vector<float>((size_t)kW * kH,
                                  std::numeric_limits<float>::quiet_NaN()));
    for (size_t v = 0; v < n; ++v) s.views[v].conf = nanConf[v].data();
    const MultiViewReconBundleAdjust::Report b =
            MultiViewReconBundleAdjust::refine((int)n, kW, kH, s.views.data(),
                                               0, options, c2wB.data(),
                                               KB.data(), K0B.data(), &error);
    ASSERT_TRUE(b.ok) << b.message;
    EXPECT_EQ(a.tracks, b.tracks);
    EXPECT_EQ(c2wA, c2wB);
    EXPECT_EQ(KA, KB);
    EXPECT_EQ(K0A, K0B);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
