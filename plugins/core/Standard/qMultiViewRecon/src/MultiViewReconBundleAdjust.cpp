// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconBundleAdjust.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

#include "MultiViewReconGeometry.h"

#ifdef MULTIVIEWRECON_WITH_BA

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "estimators/bundle_adjustment.h"
#include "estimators/bundle_adjustment_caspar.h"
#include "estimators/bundle_adjustment_ceres.h"
#include "scene/camera.h"
#include "scene/image.h"
#include "scene/point2d.h"
#include "scene/point3d.h"
#include "scene/reconstruction.h"
#include "scene/track.h"
#include "sensor/models/pinhole.h"

#endif  // MULTIVIEWRECON_WITH_BA

namespace MultiViewReconBundleAdjust {

namespace {

bool finite3(const float* p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

void set_error(std::string* error, const std::string& message) {
    if (error != nullptr) *error = message;
}

}  // namespace

#ifndef MULTIVIEWRECON_WITH_BA

bool available() { return false; }

const char* unavailableReason() {
    return "this build has no 3D Reconstruction library "
           "(BUILD_RECONSTRUCTION=OFF)";
}

Report refine(int,
              int,
              int,
              const View*,
              int,
              const Options&,
              float*,
              float*,
              float*,
              std::string* error) {
    Report rep;
    rep.attempted = true;
    rep.message = unavailableReason();
    set_error(error, rep.message);
    return rep;
}

#else  // MULTIVIEWRECON_WITH_BA

bool available() { return true; }

const char* unavailableReason() { return ""; }

namespace {

// ---- per-view camera geometry -------------------------------------------

struct ViewGeom {
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // camera-TO-world, row-major
    double C[3] = {0, 0, 0};                    // camera center, scene frame
    double K[4] = {1, 1, 0, 0};                 // fx, fy, cx, cy
    bool posed = false;
    bool fitted = false;
};

// cam = R^T * (X - C)
inline void world_to_cam(const ViewGeom& g, const double* X, double* cam) {
    const double dx = X[0] - g.C[0];
    const double dy = X[1] - g.C[1];
    const double dz = X[2] - g.C[2];
    cam[0] = g.R[0] * dx + g.R[3] * dy + g.R[6] * dz;
    cam[1] = g.R[1] * dx + g.R[4] * dy + g.R[7] * dz;
    cam[2] = g.R[2] * dx + g.R[5] * dy + g.R[8] * dz;
}

bool geometry_from_c2w(const float* m, ViewGeom* g) {
    if (m == nullptr || !std::isfinite(m[0]) || !std::isfinite(m[5]) ||
        !std::isfinite(m[10]) || !std::isfinite(m[3]) || !std::isfinite(m[7]) ||
        !std::isfinite(m[11])) {
        return false;
    }
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) g->R[r * 3 + c] = double(m[r * 4 + c]);
    g->C[0] = double(m[3]);
    g->C[1] = double(m[7]);
    g->C[2] = double(m[11]);
    g->posed = true;
    return true;
}

// Robust least-squares fx / fy with the principal point pinned at the dense
// grid center: every pixel's camera-frame point gives a = x/z, b = y/z with
// a * fx = u - cx and b * fy = v - cy. Two MAD rejection rounds, then a
// median-residual gate - a camera frame that is not pinhole-consistent must
// refuse the stage rather than drag every pose with a wrong focal.
bool fit_intrinsics(const View& view,
                    const ViewGeom& g,
                    int W,
                    int H,
                    float maxResidualPx,
                    double* outK,
                    std::string* why) {
    const double cx = 0.5 * double(W);
    const double cy = 0.5 * double(H);
    std::vector<float> res;
    std::vector<uint8_t> keep;
    double fx = 0.0;
    double fy = 0.0;
    double median = 0.0;
    for (int round = 0; round < 3; ++round) {
        double sa2 = 0.0, sax = 0.0, sb2 = 0.0, sby = 0.0;
        size_t used = 0;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = (size_t)y * W + x;
                if (!keep.empty() && !keep[idx]) continue;
                const float* P = view.points + idx * 3;
                if (!finite3(P)) continue;
                const double X[3] = {double(P[0]), double(P[1]), double(P[2])};
                double cam[3];
                world_to_cam(g, X, cam);
                if (!(cam[2] > 1e-9) || !std::isfinite(cam[2])) continue;
                const double a = cam[0] / cam[2];
                const double b = cam[1] / cam[2];
                sa2 += a * a;
                sax += a * (double(x) - cx);
                sb2 += b * b;
                sby += b * (double(y) - cy);
                ++used;
            }
        }
        if (used < 256 || !(sa2 > 1e-12) || !(sb2 > 1e-12)) {
            set_error(why,
                      "too few usable camera-frame points to fit a focal "
                      "length");
            return false;
        }
        fx = sax / sa2;
        fy = sby / sb2;
        if (!(fx > 1e-6) || !(fy > 1e-6) || !std::isfinite(fx) ||
            !std::isfinite(fy)) {
            set_error(why, "fitted focal length is not positive and finite");
            return false;
        }
        // Residual pass over every usable pixel (the median is robust, so the
        // rejection below only narrows the NEXT fit).
        res.clear();
        res.reserve(used);
        keep.assign((size_t)H * W, 1);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = (size_t)y * W + x;
                const float* P = view.points + idx * 3;
                if (!finite3(P)) {
                    keep[idx] = 0;
                    continue;
                }
                const double X[3] = {double(P[0]), double(P[1]), double(P[2])};
                double cam[3];
                world_to_cam(g, X, cam);
                if (!(cam[2] > 1e-9) || !std::isfinite(cam[2])) {
                    keep[idx] = 0;
                    continue;
                }
                const double eu = cam[0] / cam[2] * fx - (double(x) - cx);
                const double ev = cam[1] / cam[2] * fy - (double(y) - cy);
                const double e = std::sqrt(eu * eu + ev * ev);
                if (!std::isfinite(e)) {
                    keep[idx] = 0;
                    continue;
                }
                res.push_back((float)e);
            }
        }
        median = double(MultiViewReconGeometry::median(res));
        if (round == 2) break;
        // MAD rejection: drop residuals beyond median + 3 * 1.4826 * MAD.
        std::vector<float> dev(res.size());
        for (size_t k = 0; k < res.size(); ++k)
            dev[k] = std::fabs(res[k] - (float)median);
        const double mad = double(MultiViewReconGeometry::median(dev));
        if (!(mad > 0.0)) break;
        const double thr = median + 3.0 * 1.4826 * mad;
        size_t w = 0;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = (size_t)y * W + x;
                if (!keep[idx]) continue;
                if (double(res[w]) > thr) keep[idx] = 0;
                ++w;
            }
        }
    }
    if (!(median <= double(maxResidualPx))) {
        set_error(why,
                  "camera frame is not pinhole-consistent: median "
                  "reprojection residual " +
                          std::to_string(median) + " px > " +
                          std::to_string(maxResidualPx) + " px");
        return false;
    }
    outK[0] = fx;
    outK[1] = fy;
    outK[2] = cx;
    outK[3] = cy;
    return true;
}

// ---- nodes / union-find --------------------------------------------------

struct Node {
    int view = 0;
    int pixel = 0;  // y * W + x
    double X[3] = {0, 0, 0};
};

int find_root(std::vector<int>& parent, int i) {
    int r = i;
    while (parent[(size_t)r] != r) r = parent[(size_t)r];
    while (parent[(size_t)i] != r) {
        const int next = parent[(size_t)i];
        parent[(size_t)i] = r;
        i = next;
    }
    return r;
}

void unite(std::vector<int>& parent, int a, int b) {
    const int ra = find_root(parent, a);
    const int rb = find_root(parent, b);
    if (ra == rb) return;
    // Deterministic: the lower root wins, so the merge never depends on the
    // traversal direction.
    if (ra < rb) {
        parent[(size_t)rb] = ra;
    } else {
        parent[(size_t)ra] = rb;
    }
}

struct Track {
    std::vector<int> nodes;
    double X[3] = {0, 0, 0};
};

double reprojection_rmse(const std::vector<Track>& tracks,
                         const std::vector<ViewGeom>& geom,
                         const std::vector<std::vector<double>>& obsXY,
                         const std::vector<std::vector<int>>& obsTrack) {
    double sum = 0.0;
    size_t n = 0;
    for (size_t v = 0; v < geom.size(); ++v) {
        const ViewGeom& g = geom[v];
        if (!g.posed) continue;
        for (size_t k = 0; k < obsTrack[v].size(); ++k) {
            const Track& t = tracks[(size_t)obsTrack[v][k]];
            double cam[3];
            world_to_cam(g, t.X, cam);
            if (!(cam[2] > 1e-9)) continue;
            const double u = g.K[0] * cam[0] / cam[2] + g.K[2];
            const double vv = g.K[1] * cam[1] / cam[2] + g.K[3];
            const double du = u - obsXY[v][k * 2];
            const double dv = vv - obsXY[v][k * 2 + 1];
            if (!std::isfinite(du) || !std::isfinite(dv)) continue;
            sum += du * du + dv * dv;
            ++n;
        }
    }
    return n > 0 ? std::sqrt(sum / double(n)) : 0.0;
}

}  // namespace

Report refine(int viewCount,
              int width,
              int height,
              const View* views,
              int queryFrame,
              const Options& options,
              float* outC2w,
              float* outK,
              float* outK0,
              std::string* error) {
    Report rep;
    rep.attempted = true;
    rep.views = viewCount;
    const auto started = std::chrono::steady_clock::now();
    auto finish = [&]() {
        rep.elapsedMs = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - started)
                                .count();
        return rep;
    };

    if (viewCount < 2 || width <= 0 || height <= 0 || views == nullptr ||
        outC2w == nullptr || outK == nullptr || outK0 == nullptr) {
        rep.message = "invalid arguments";
        set_error(error, rep.message);
        return finish();
    }
    const int W = width;
    const int H = height;
    // Caspar needs the generated kernels (RECONSTRUCTION_CASPAR_ENABLED) and a
    // CUDA device; the CMake gate sets MULTIVIEWRECON_BA_CASPAR only then.
#ifdef MULTIVIEWRECON_BA_CASPAR
    const bool preferCaspar = options.preferCaspar;
#else
    const bool preferCaspar = false;
#endif

    // ---- 1. per-view geometry + intrinsics --------------------------------
    std::vector<ViewGeom> geom((size_t)viewCount);
    std::vector<double> K0((size_t)viewCount * 4, 0.0);
    for (int v = 0; v < viewCount; ++v) {
        const View& view = views[v];
        if (!geometry_from_c2w(view.c2w, &geom[(size_t)v]) ||
            view.points == nullptr) {
            continue;
        }
        ++rep.posedViews;
        const bool published =
                std::isfinite(view.K[0]) && std::isfinite(view.K[1]) &&
                std::isfinite(view.K[2]) && std::isfinite(view.K[3]) &&
                view.K[0] > 0.0f && view.K[1] > 0.0f;
        if (published) {
            for (int k = 0; k < 4; ++k)
                K0[(size_t)v * 4 + k] = double(view.K[k]);
        } else {
            std::string why;
            double k[4] = {0, 0, 0, 0};
            if (!fit_intrinsics(view, geom[(size_t)v], W, H,
                                options.maxIntrinsicsResidualPx, k, &why)) {
                rep.message = "view " + std::to_string(v) + ": " + why;
                set_error(error, rep.message);
                return finish();
            }
            for (int i = 0; i < 4; ++i) K0[(size_t)v * 4 + i] = k[i];
            geom[(size_t)v].fitted = true;
            ++rep.fittedIntrinsics;
        }
        for (int k = 0; k < 4; ++k)
            geom[(size_t)v].K[k] = K0[(size_t)v * 4 + k];
    }
    if (rep.posedViews < 2) {
        rep.message =
                "fewer than 2 posed views: this architecture publishes "
                "no camera pose (DUSt3R), so bundle adjustment is "
                "unavailable";
        set_error(error, rep.message);
        return finish();
    }

    // ---- 2. sampling grid --------------------------------------------------
    int stride = std::max(1, options.gridStride);
    const int gridBudget = std::max(1, options.maxSamples / 2);
    while (stride < std::max(W, H) &&
           (int64_t)viewCount * ((H + stride - 1) / stride) *
                           ((W + stride - 1) / stride) >
                   (int64_t)gridBudget) {
        ++stride;
    }
    rep.gridStride = stride;

    // ---- 3. nodes ----------------------------------------------------------
    std::vector<Node> nodes;
    std::vector<int> parent;
    nodes.reserve((size_t)options.maxSamples);
    parent.reserve((size_t)options.maxSamples);
    std::unordered_map<uint64_t, int> nodeOf;
    nodeOf.reserve((size_t)options.maxSamples * 2);
    auto node_key = [](int view, int pixel) {
        return (uint64_t(uint32_t(view)) << 32) | uint64_t(uint32_t(pixel));
    };
    auto node_for = [&](int view, int pixel, const double* X) -> int {
        const uint64_t key = node_key(view, pixel);
        const auto it = nodeOf.find(key);
        if (it != nodeOf.end()) return it->second;
        if ((int)nodes.size() >= options.maxSamples) return -1;
        Node n;
        n.view = view;
        n.pixel = pixel;
        n.X[0] = X[0];
        n.X[1] = X[1];
        n.X[2] = X[2];
        nodes.push_back(n);
        const int id = (int)nodes.size() - 1;
        parent.push_back(id);
        nodeOf.emplace(key, id);
        return id;
    };

    // pi4 tracking head: the query frame's grid pixels already carry a dense
    // correspondence in every view, so no geometric search is needed.
    const bool haveTracker = queryFrame >= 0 && queryFrame < viewCount &&
                             views[queryFrame].tracks != nullptr &&
                             views[queryFrame].visibility != nullptr &&
                             views[queryFrame].points != nullptr;

    std::vector<float> confScratch;
    for (int v = 0; v < viewCount; ++v) {
        const View& view = views[v];
        if (!geom[(size_t)v].posed || view.points == nullptr) continue;
        // Confidence-less architectures may arrive with a NaN-filled dense
        // confidence array (the model has no confidence head): treat an
        // all-non-finite array as absent instead of rejecting every sample.
        const float* conf = view.conf;
        if (conf != nullptr) {
            bool anyFinite = false;
            for (size_t i = 0; i < (size_t)W * H; ++i) {
                if (std::isfinite(conf[i])) {
                    anyFinite = true;
                    break;
                }
            }
            if (!anyFinite) conf = nullptr;
        }
        // Per-view confidence floor over the SAMPLED population only.
        float thr = -std::numeric_limits<float>::infinity();
        if (conf != nullptr && options.confPercentile > 0.0f) {
            confScratch.clear();
            for (int y = stride / 2; y < H; y += stride) {
                for (int x = stride / 2; x < W; x += stride) {
                    const float c = conf[(size_t)y * W + x];
                    if (std::isfinite(c)) confScratch.push_back(c);
                }
            }
            if (!confScratch.empty()) {
                thr = MultiViewReconGeometry::percentile_value(
                        confScratch.data(), confScratch.size(),
                        std::min(99.0f,
                                 std::max(0.0f, options.confPercentile)));
            }
        }
        for (int y = stride / 2; y < H; y += stride) {
            for (int x = stride / 2; x < W; x += stride) {
                const size_t idx = (size_t)y * W + x;
                const float* P = view.points + idx * 3;
                if (!finite3(P)) continue;
                if (conf != nullptr) {
                    const float c = conf[idx];
                    if (!std::isfinite(c) || c < thr) continue;
                }
                const double X[3] = {double(P[0]), double(P[1]), double(P[2])};
                node_for(v, (int)idx, X);
            }
        }
    }
    if (nodes.size() < 3) {
        rep.message = "no usable pixels on the sampling grid";
        set_error(error, rep.message);
        return finish();
    }

    if (haveTracker) {
        // tracks[v][queryPixel] = (x, y) in view v; visibility[v][queryPixel].
        const View& q = views[queryFrame];
        for (int y = stride / 2; y < H; y += stride) {
            for (int x = stride / 2; x < W; x += stride) {
                const size_t qIdx = (size_t)y * W + x;
                const float* qP = q.points + qIdx * 3;
                if (!finite3(qP)) continue;
                const double qX[3] = {double(qP[0]), double(qP[1]),
                                      double(qP[2])};
                const int qNode = node_for(queryFrame, (int)qIdx, qX);
                if (qNode < 0) continue;
                for (int v = 0; v < viewCount; ++v) {
                    if (v == queryFrame) continue;
                    const View& tv = views[v];
                    if (!geom[(size_t)v].posed || tv.tracks == nullptr ||
                        tv.visibility == nullptr || tv.points == nullptr) {
                        continue;
                    }
                    if (!(tv.visibility[qIdx] >= 0.5f)) continue;
                    const float tx = tv.tracks[qIdx * 2];
                    const float ty = tv.tracks[qIdx * 2 + 1];
                    if (!std::isfinite(tx) || !std::isfinite(ty)) continue;
                    const int ui = (int)std::lround(double(tx));
                    const int vi = (int)std::lround(double(ty));
                    if (ui < 0 || ui >= W || vi < 0 || vi >= H) continue;
                    const size_t tIdx = (size_t)vi * W + ui;
                    const float* tP = tv.points + tIdx * 3;
                    if (!finite3(tP)) continue;
                    const double tX[3] = {double(tP[0]), double(tP[1]),
                                          double(tP[2])};
                    const int tNode = node_for(v, (int)tIdx, tX);
                    if (tNode < 0) continue;
                    unite(parent, qNode, tNode);
                }
            }
        }
    } else {
        // Geometric consistency: project every sampled world point into every
        // other view and accept the pair when the target's OWN depth agrees
        // with the projected depth.
        const double rtol = double(std::max(1e-6f, options.depthRtol));
        const size_t gridNodes = nodes.size();
        for (size_t s = 0; s < gridNodes; ++s) {
            const Node src = nodes[s];
            for (int v = 0; v < viewCount; ++v) {
                if (v == src.view) continue;
                const ViewGeom& g = geom[(size_t)v];
                const View& tv = views[v];
                if (!g.posed || tv.points == nullptr) continue;
                double cam[3];
                world_to_cam(g, src.X, cam);
                if (!(cam[2] > 1e-9) || !std::isfinite(cam[2])) continue;
                const double u = g.K[0] * cam[0] / cam[2] + g.K[2];
                const double vv = g.K[1] * cam[1] / cam[2] + g.K[3];
                if (!std::isfinite(u) || !std::isfinite(vv)) continue;
                const int ui = (int)std::lround(u);
                const int vi = (int)std::lround(vv);
                if (ui < 0 || ui >= W || vi < 0 || vi >= H) continue;
                const size_t tIdx = (size_t)vi * W + ui;
                const float* tP = tv.points + tIdx * 3;
                if (!finite3(tP)) continue;
                const double tX[3] = {double(tP[0]), double(tP[1]),
                                      double(tP[2])};
                double tcam[3];
                world_to_cam(g, tX, tcam);
                if (!(tcam[2] > 1e-9) || !std::isfinite(tcam[2])) continue;
                if (std::fabs(tcam[2] - cam[2]) > rtol * cam[2]) continue;
                const int tNode = node_for(v, (int)tIdx, tX);
                if (tNode < 0) continue;
                unite(parent, (int)s, tNode);
            }
        }
    }
    rep.samples = (int)nodes.size();

    // ---- 4. materialize tracks --------------------------------------------
    // std::map keeps the track order deterministic (the point ids handed out
    // below must not depend on a hash iteration order).
    std::map<int, std::vector<int>> groups;
    for (size_t k = 0; k < nodes.size(); ++k) {
        groups[find_root(parent, (int)k)].push_back((int)k);
    }
    std::vector<Track> tracks;
    tracks.reserve(groups.size());
    for (const auto& entry : groups) {
        const std::vector<int>& members = entry.second;
        if ((int)members.size() < std::max(2, options.minTrackLength)) continue;
        Track t;
        std::vector<uint8_t> seen((size_t)viewCount, 0);
        double acc[3] = {0, 0, 0};
        for (int id : members) {
            const Node& n = nodes[(size_t)id];
            // A track may hold at most one observation per image.
            if (seen[(size_t)n.view]) continue;
            seen[(size_t)n.view] = 1;
            t.nodes.push_back(id);
            acc[0] += n.X[0];
            acc[1] += n.X[1];
            acc[2] += n.X[2];
        }
        if ((int)t.nodes.size() < std::max(2, options.minTrackLength)) continue;
        const double inv = 1.0 / double(t.nodes.size());
        t.X[0] = acc[0] * inv;
        t.X[1] = acc[1] * inv;
        t.X[2] = acc[2] * inv;
        tracks.push_back(std::move(t));
    }
    std::stable_sort(tracks.begin(), tracks.end(),
                     [](const Track& a, const Track& b) {
                         return a.nodes.size() > b.nodes.size();
                     });
    if ((int)tracks.size() > options.maxTracks) {
        tracks.resize((size_t)options.maxTracks);
    }
    rep.tracks = (int)tracks.size();
    if (tracks.size() < 3) {
        rep.message =
                "fewer than 3 multi-view tracks: the scene gives no "
                "cross-view correspondences to adjust";
        set_error(error, rep.message);
        return finish();
    }

    // ---- 5. build the COLMAP problem ---------------------------------------
    // Per-view 2D observation lists (point2D index == position in the list).
    std::vector<std::vector<double>> obsXY((size_t)viewCount);
    std::vector<std::vector<int>> obsTrack((size_t)viewCount);
    std::vector<std::vector<int>> trackPoint2D(tracks.size());
    for (size_t ti = 0; ti < tracks.size(); ++ti) {
        const Track& t = tracks[ti];
        trackPoint2D[ti].assign(t.nodes.size(), -1);
        for (size_t k = 0; k < t.nodes.size(); ++k) {
            const Node& n = nodes[(size_t)t.nodes[k]];
            const int p2d = (int)obsXY[(size_t)n.view].size() / 2;
            obsXY[(size_t)n.view].push_back(double(n.pixel % W));
            obsXY[(size_t)n.view].push_back(double(n.pixel / W));
            obsTrack[(size_t)n.view].push_back((int)ti);
            trackPoint2D[ti][k] = p2d;
            ++rep.observations;
        }
    }

    std::vector<int> active;
    for (int v = 0; v < viewCount; ++v) {
        if (!obsXY[(size_t)v].empty()) active.push_back(v);
    }
    if (active.size() < 2) {
        rep.message = "tracks touch fewer than 2 views";
        set_error(error, rep.message);
        return finish();
    }

    auto build = [&](colmap::Reconstruction* recon,
                     std::vector<ViewGeom>* outGeom) {
        outGeom->assign((size_t)viewCount, ViewGeom());
        for (int v : active) {
            const ViewGeom& g = geom[(size_t)v];
            colmap::Camera camera = colmap::Camera::CreateFromModelId(
                    colmap::camera_t(v), colmap::PinholeCameraModel::model_id,
                    0.5 * (g.K[0] + g.K[1]), (size_t)W, (size_t)H);
            camera.SetParams({g.K[0], g.K[1], g.K[2], g.K[3]});
            recon->AddCameraWithTrivialRig(std::move(camera));

            std::vector<Eigen::Vector2d> pts2D;
            const std::vector<double>& xy = obsXY[(size_t)v];
            pts2D.reserve(xy.size() / 2);
            for (size_t k = 0; k + 1 < xy.size(); k += 2) {
                pts2D.emplace_back(xy[k], xy[k + 1]);
            }
            colmap::Image image;
            image.SetImageId(colmap::image_t(v));
            image.SetCameraId(colmap::camera_t(v));
            image.SetName("view_" + std::to_string(v));
            image.SetPoints2D(pts2D);
            // camera-FROM-world: X_cam = Rwc^T * (X - C), so the rotation is
            // the TRANSPOSE of the camera-to-world matrix this module stores.
            Eigen::Matrix3d Rwc;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) Rwc(r, c) = g.R[r * 3 + c];
            const Eigen::Vector3d C(g.C[0], g.C[1], g.C[2]);
            const Eigen::Quaterniond q(Rwc.transpose());
            const colmap::Rigid3d cam_from_world(q.normalized(),
                                                 -(Rwc.transpose() * C));
            recon->AddImageWithTrivialFrame(std::move(image), cam_from_world);
            // The pose-carrying overload seeds the FRAME only; the fork keeps a
            // second legacy per-image pose track (qvec_ / tvec_) that
            // AddImageWithTrivialFrame leaves default-constructed. The Caspar
            // adapter forward-syncs image.Qvec()/Tvec() back into the frame
            // before solving (bundle_adjustment_caspar.cc), so a stale legacy
            // buffer would silently overwrite every pose and the solve would
            // diverge. Mirror the pose into both tracks.
            recon->Image(colmap::image_t(v)).SetCamFromWorld(cam_from_world);
            (*outGeom)[(size_t)v] = g;
        }
        for (size_t ti = 0; ti < tracks.size(); ++ti) {
            const Eigen::Vector3d xyz(tracks[ti].X[0], tracks[ti].X[1],
                                      tracks[ti].X[2]);
            const colmap::point3D_t pid =
                    recon->AddPoint3D(xyz, colmap::Track());
            for (size_t k = 0; k < tracks[ti].nodes.size(); ++k) {
                const Node& n = nodes[(size_t)tracks[ti].nodes[k]];
                recon->AddObservation(
                        pid, colmap::TrackElement(
                                     colmap::image_t(n.view),
                                     colmap::point2D_t(trackPoint2D[ti][k])));
            }
        }
    };

    auto solve = [&](colmap::BundleAdjustmentBackend backend, bool pinFirstPose,
                     colmap::Reconstruction* recon,
                     std::vector<ViewGeom>* solvedGeom,
                     int* iterations) -> bool {
        colmap::BundleAdjustmentConfig config;
        for (int v : active) config.AddImage(colmap::image_t(v));
        // Deliberately NO AddVariablePoint: every track is already reachable
        // through its images' point2D links, so the Ceres path adds the same
        // residuals, while the Caspar adapter REJECTS a non-empty variable
        // point set (estimators/bundle_adjustment_caspar.cc IsRepresentable)
        // and would silently drop the preferred backend.
        config.FixGauge(colmap::BundleAdjustmentGauge::TWO_CAMS_FROM_WORLD);
        if (pinFirstPose) {
            // The Caspar adapter has no FixGauge: it rejects a constant tvec
            // and only honours a CONSTANT POSE, which moves those images into
            // its kFixedPose / kFixedPoint factor pools. Pinning one pose
            // removes the 6-DoF null space; the remaining global scale is
            // exactly what the Sim3 back-alignment below absorbs.
            config.SetConstantPose(colmap::image_t(active.front()));
        }

        colmap::BundleAdjustmentOptions opts;
        opts.refine_focal_length = options.refineFocalLength;
        // A Pinhole camera has no extra parameter group, so tying it to the
        // focal is semantically neutral - and REQUIRED: the Caspar adapter
        // rejects a problem whose focal / extra refinement flags disagree
        // (IsRepresentable), which would silently drop the preferred backend.
        opts.refine_extra_params = options.refineFocalLength;
        opts.refine_principal_point = options.refinePrincipalPoint;
        opts.refine_points3D = options.refinePoints3D;
        // Tracks are already length-filtered here; Caspar ignores the option
        // and would only warn about it.
        opts.min_track_length = 0;
        opts.print_summary = false;
        opts.backend = backend;
        opts.check_if_stopped = options.cancelled;
        if (opts.ceres) {
            opts.ceres->solver_options.max_num_iterations =
                    std::max(1, options.maxIterations);
        }
        if (opts.caspar) {
            opts.caspar->solver_iter_max = std::max(1, options.maxIterations);
        }

        std::unique_ptr<colmap::BundleAdjuster> adjuster =
                colmap::CreateDefaultBundleAdjuster(opts, config);
        if (!adjuster->Solve(recon)) return false;
        *iterations = (int)adjuster->Summary().iterations.size();
        for (int v : active) {
            const colmap::Image& image = recon->Image(colmap::image_t(v));
            const colmap::Rigid3d cam_from_world = image.CamFromWorld();
            // camera-FROM-world: X_cam = Rcw * X_world + t. The camera
            // center is C = -Rcw^T * t and the camera-TO-world rotation this
            // module stores is Rcw^T.
            const Eigen::Matrix3d Rcw =
                    cam_from_world.rotation().toRotationMatrix();
            const Eigen::Vector3d t = cam_from_world.translation();
            const Eigen::Vector3d C = -(Rcw.transpose() * t);
            ViewGeom g = geom[(size_t)v];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) g.R[r * 3 + c] = Rcw(c, r);
            g.C[0] = C.x();
            g.C[1] = C.y();
            g.C[2] = C.z();
            const std::vector<double>& params =
                    recon->Camera(colmap::camera_t(v)).Params();
            if (params.size() >= 4) {
                g.K[0] = params[0];
                g.K[1] = params[1];
                g.K[2] = params[2];
                g.K[3] = params[3];
            }
            (*solvedGeom)[(size_t)v] = g;
        }
        return true;
    };

    // Point ids are handed out in creation order (1..N), so track ti owns id
    // ti + 1 in every reconstruction built above.
    auto read_points = [&](const colmap::Reconstruction& recon) {
        for (size_t ti = 0; ti < tracks.size(); ++ti) {
            const colmap::Point3D& p = recon.Point3D(colmap::point3D_t(ti + 1));
            tracks[ti].X[0] = p.XYZ().x();
            tracks[ti].X[1] = p.XYZ().y();
            tracks[ti].X[2] = p.XYZ().z();
        }
    };

    colmap::Reconstruction baseline;
    std::vector<ViewGeom> initialGeom;
    build(&baseline, &initialGeom);
    const std::vector<Track> initialTracks = tracks;
    rep.initialRmsePx = reprojection_rmse(tracks, initialGeom, obsXY, obsTrack);

    // Frame contract + fail-closed guards for ONE candidate solution. BA is
    // free to drift in its own gauge, so the solved track points are mapped
    // back onto their pre-BA positions with one robust Horn Sim3; a solve that
    // left the scene's own unit, produced non-finite cameras, or failed to
    // reduce the reprojection error is refused HERE, so the caller can retry
    // on the next backend with the model's own solution restored.
    auto finalize = [&](const std::vector<Track>& solvedTracks,
                        const std::vector<ViewGeom>& solvedGeom,
                        std::vector<ViewGeom>* outGeom,
                        std::string* why) -> bool {
        std::vector<float> src, dst;
        src.reserve(solvedTracks.size() * 3);
        dst.reserve(solvedTracks.size() * 3);
        for (size_t ti = 0; ti < solvedTracks.size(); ++ti) {
            src.push_back((float)solvedTracks[ti].X[0]);
            src.push_back((float)solvedTracks[ti].X[1]);
            src.push_back((float)solvedTracks[ti].X[2]);
            dst.push_back((float)initialTracks[ti].X[0]);
            dst.push_back((float)initialTracks[ti].X[1]);
            dst.push_back((float)initialTracks[ti].X[2]);
        }
        MultiViewReconGeometry::Sim3 align;
        if (MultiViewReconGeometry::robust_sim3(src.data(), dst.data(),
                                                solvedTracks.size(), &align.s,
                                                align.R, align.t) != 0) {
            *why = "degenerate frame alignment after bundle adjustment";
            return false;
        }
        std::vector<ViewGeom> aligned = solvedGeom;
        for (int v : active) {
            ViewGeom& g = aligned[(size_t)v];
            const double s = double(align.s);
            double R2[9], C2[3];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < 3; ++k)
                        acc += double(align.R[r * 3 + k]) * g.R[k * 3 + c];
                    R2[r * 3 + c] = acc;
                }
                double acc = double(align.t[r]);
                for (int k = 0; k < 3; ++k)
                    acc += s * double(align.R[r * 3 + k]) * g.C[k];
                C2[r] = acc;
            }
            for (int k = 0; k < 9; ++k) g.R[k] = R2[k];
            for (int k = 0; k < 3; ++k) g.C[k] = C2[k];
        }
        std::vector<Track> alignedTracks = solvedTracks;
        for (Track& t : alignedTracks) {
            const float p[3] = {(float)t.X[0], (float)t.X[1], (float)t.X[2]};
            float q[3];
            MultiViewReconGeometry::apply_sim3(align.R, align.t, align.s, p, 1,
                                               q);
            t.X[0] = double(q[0]);
            t.X[1] = double(q[1]);
            t.X[2] = double(q[2]);
        }
        const double finalRmse =
                reprojection_rmse(alignedTracks, aligned, obsXY, obsTrack);
        rep.alignScale = double(align.s);
        rep.finalRmsePx = finalRmse;
        // A solver that traded the focal for depth, or drifted out of the
        // scene's unit, must never reach the caller.
        for (int v : active) {
            const ViewGeom& g = aligned[(size_t)v];
            if (!(g.K[0] > 0.0) || !(g.K[1] > 0.0) || !std::isfinite(g.K[0]) ||
                !std::isfinite(g.K[1]) || !std::isfinite(g.C[0]) ||
                !std::isfinite(g.C[1]) || !std::isfinite(g.C[2])) {
                *why = "the adjusted cameras are not finite / positive "
                       "(diverged solve)";
                return false;
            }
        }
        if (!(double(align.s) > 0.5) || !(double(align.s) < 2.0)) {
            *why = "the adjusted scene left its own unit (Sim3 scale " +
                   std::to_string(double(align.s)) + ")";
            return false;
        }
        if (!(finalRmse <= rep.initialRmsePx * 1.02 + 1e-9)) {
            *why = "bundle adjustment did not reduce the reprojection error (" +
                   std::to_string(rep.initialRmsePx) + " -> " +
                   std::to_string(finalRmse) + " px)";
            return false;
        }
        *outGeom = std::move(aligned);
        return true;
    };

    // Caspar first when the build allows it, Ceres otherwise - and Ceres
    // again whenever the preferred backend "solves" into something the guards
    // above refuse. The Caspar adapter applies NO gauge fixing (its
    // IsRepresentable rejects a constant tvec, and FixGauge only reaches the
    // Ceres path), so a Caspar solution can slide along the 7-DoF null space;
    // that must cost a retry, never the whole stage.
    std::vector<colmap::BundleAdjustmentBackend> backends;
    if (preferCaspar) {
        backends.push_back(colmap::BundleAdjustmentBackend::CASPAR);
    }
    backends.push_back(colmap::BundleAdjustmentBackend::CERES);

    std::vector<ViewGeom> alignedGeom;
    std::string refusal;
    for (const colmap::BundleAdjustmentBackend backend : backends) {
        const char* name = backend == colmap::BundleAdjustmentBackend::CASPAR
                                   ? "caspar"
                                   : "ceres";
        colmap::Reconstruction recon;
        std::vector<ViewGeom> solvedGeom;
        build(&recon, &solvedGeom);
        int iterations = 0;
        bool solved = false;
        std::string failure;
        try {
            solved = solve(backend,
                           backend == colmap::BundleAdjustmentBackend::CASPAR,
                           &recon, &solvedGeom, &iterations);
        } catch (const std::exception& e) {
            failure = e.what();
        }
        if (!solved) {
            refusal = std::string(name) + ": " +
                      (failure.empty() ? "the backend refused the problem"
                                       : failure);
            tracks = initialTracks;
            continue;
        }
        read_points(recon);
        const std::vector<Track> solvedTracks = tracks;
        tracks = initialTracks;
        std::string why;
        if (!finalize(solvedTracks, solvedGeom, &alignedGeom, &why)) {
            refusal = std::string(name) + ": " + why;
            continue;
        }
        rep.backend = name;
        rep.iterations = iterations;
        rep.gauge = "two_cams_from_world";
        refusal.clear();
        break;
    }
    if (rep.backend.empty()) {
        rep.message = "keeping the model solution (" +
                      (refusal.empty() ? std::string("bundle adjustment failed")
                                       : refusal) +
                      ")";
        set_error(error, rep.message);
        return finish();
    }

    // ---- 7. write the outputs ---------------------------------------------
    for (int v = 0; v < viewCount; ++v) {
        float* M = outC2w + (size_t)v * 16;
        float* K = outK + (size_t)v * 4;
        float* Kinit = outK0 + (size_t)v * 4;
        for (int k = 0; k < 4; ++k) Kinit[k] = (float)K0[(size_t)v * 4 + k];
        const ViewGeom& g = alignedGeom[(size_t)v];
        if (g.posed && !obsXY[(size_t)v].empty()) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c)
                    M[r * 4 + c] = (float)g.R[r * 3 + c];
                M[r * 4 + 3] = (float)g.C[r];
            }
            M[12] = 0.0f;
            M[13] = 0.0f;
            M[14] = 0.0f;
            M[15] = 1.0f;
            for (int k = 0; k < 4; ++k) K[k] = (float)g.K[k];
        } else {
            std::memcpy(M, views[v].c2w, 16 * sizeof(float));
            for (int k = 0; k < 4; ++k) K[k] = Kinit[k];
        }
        const double f0 = K0[(size_t)v * 4];
        const double f1 = double(K[0]);
        if (f0 > 0.0 && std::isfinite(f1)) {
            rep.maxFocalChangePct = std::max(rep.maxFocalChangePct,
                                             std::fabs(f1 - f0) / f0 * 100.0);
        }
    }

    rep.ok = true;
    return finish();
}

#endif  // MULTIVIEWRECON_WITH_BA

}  // namespace MultiViewReconBundleAdjust
