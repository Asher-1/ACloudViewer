// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tracker.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace aicore {
namespace tracking {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

bool is_angled(float angle) {
    return !std::isnan(angle) && angle >= -3.1515927f && angle <= 3.1515927f;
}

// ---- Kalman filter (kalman_filter.py: KalmanFilterXYAH / KalmanFilterXYWH)
// ----

enum class KFKind { XYAH, XYWH };

struct KalmanFilter {
    KFKind kind = KFKind::XYAH;
    double std_weight_position = 1.0 / 20;
    double std_weight_velocity = 1.0 / 160;

    // mean is [8] (box, box velocity), cov is [8][8] row-major, both float64 to
    // match the numpy float64 state upstream.
    void initiate(const double meas[4], double mean[8], double cov[64]) const {
        std::memset(mean, 0, sizeof(double) * 8);
        for (int i = 0; i < 4; i++) mean[i] = meas[i];
        std::memset(cov, 0, sizeof(double) * 64);
        double std[8];
        if (kind == KFKind::XYAH) {
            const double h = meas[3];
            const double v[] = {2 * std_weight_position * h,
                                2 * std_weight_position * h,
                                1e-2,
                                2 * std_weight_position * h,
                                10 * std_weight_velocity * h,
                                10 * std_weight_velocity * h,
                                1e-5,
                                10 * std_weight_velocity * h};
            std::copy(v, v + 8, std);
        } else {
            const double w = meas[2], h = meas[3];
            const double v[] = {
                    2 * std_weight_position * w,  2 * std_weight_position * h,
                    2 * std_weight_position * w,  2 * std_weight_position * h,
                    10 * std_weight_velocity * w, 10 * std_weight_velocity * h,
                    10 * std_weight_velocity * w, 10 * std_weight_velocity * h};
            std::copy(v, v + 8, std);
        }
        for (int i = 0; i < 8; i++) cov[i * 8 + i] = std[i] * std[i];
    }

    void predict(const double mean_in[8],
                 const double cov_in[64],
                 double mean_out[8],
                 double cov_out[64]) const {
        double sqr[8];
        if (kind == KFKind::XYAH) {
            const double h = mean_in[3];
            const double pos[] = {std_weight_position * h,
                                  std_weight_position * h, 1e-2,
                                  std_weight_position * h};
            const double vel[] = {std_weight_velocity * h,
                                  std_weight_velocity * h, 1e-5,
                                  std_weight_velocity * h};
            std::copy(pos, pos + 4, sqr);
            std::copy(vel, vel + 4, sqr + 4);
        } else {
            const double w = mean_in[2], h = mean_in[3];
            const double pos[] = {
                    std_weight_position * w, std_weight_position * h,
                    std_weight_position * w, std_weight_position * h};
            const double vel[] = {
                    std_weight_velocity * w, std_weight_velocity * h,
                    std_weight_velocity * w, std_weight_velocity * h};
            std::copy(pos, pos + 4, sqr);
            std::copy(vel, vel + 4, sqr + 4);
        }
        // F = [[I, I], [0, I]] with dt = 1: mean' = mean + mean[4:]; F cov F^T
        // adds the upper-right / lower-left cross blocks to the diagonal
        // blocks.
        for (int i = 0; i < 4; i++) mean_out[i] = mean_in[i] + mean_in[4 + i];
        for (int i = 4; i < 8; i++) mean_out[i] = mean_in[i];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++) {
                double v = cov_in[r * 8 + c];
                if (c < 4)
                    v += cov_in[r * 8 + c +
                                4];  // F * cov: col c <- col c + col c+4 (c<4)
                if (r < 4) v += cov_in[(r + 4) * 8 + c];
                if (r < 4 && c < 4) v += cov_in[(r + 4) * 8 + c + 4];
                cov_out[r * 8 + c] = v;
            }
        for (int i = 0; i < 8; i++) cov_out[i * 8 + i] += sqr[i] * sqr[i];
    }

    // Project to measurement space; confidence enables the NSA-Kalman noise
    // scaling (StrongSORT) used by TrackTrack.
    void project(const double mean[8],
                 const double cov[64],
                 double proj_mean[4],
                 double proj_cov[16],
                 double confidence) const {
        double std[4];
        if (kind == KFKind::XYAH) {
            const double h = mean[3];
            const double v[] = {std_weight_position * h,
                                std_weight_position * h, 1e-1,
                                std_weight_position * h};
            std::copy(v, v + 4, std);
        } else {
            const double w = mean[2], h = mean[3];
            const double v[] = {
                    std_weight_position * w, std_weight_position * h,
                    std_weight_position * w, std_weight_position * h};
            std::copy(v, v + 4, std);
        }
        double scale =
                std::isnan(confidence) ? 1.0 : std::max(1.0 - confidence, 0.05);
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) proj_cov[r * 4 + c] = cov[r * 8 + c];
        for (int i = 0; i < 4; i++)
            proj_cov[i * 4 + i] += std[i] * std[i] * scale;
        for (int i = 0; i < 4; i++) proj_mean[i] = mean[i];
    }

    void update(const double mean[8],
                const double cov[64],
                const double meas[4],
                double confidence,
                double mean_out[8],
                double cov_out[64]) const {
        double proj_mean[4], proj_cov[16];
        project(mean, cov, proj_mean, proj_cov, confidence);
        // K = H @ inv(P') where H = cov[:, :4] (8x4); solve P' Y = H^T, K =
        // Y^T.
        double k[32];  // 8x4 row-major: K[b][a] = k[b * 4 + a]
        for (int b = 0; b < 8;
             b++) {  // K row b: solve P' x = (cov row b, first 4 entries)
            // Gauss-Jordan with partial pivoting on a copy of [P' | v_b].
            double m[4][5];
            for (int r = 0; r < 4; r++) {
                for (int c = 0; c < 4; c++) m[r][c] = proj_cov[r * 4 + c];
                m[r][4] = cov[b * 8 + r];
            }
            for (int col = 0; col < 4; col++) {
                int piv = col;
                for (int r = col + 1; r < 4; r++)
                    if (std::fabs(m[r][col]) > std::fabs(m[piv][col])) piv = r;
                if (piv != col)
                    for (int c = 0; c < 5; c++) std::swap(m[col][c], m[piv][c]);
                const double d = m[col][col];
                if (std::fabs(d) < 1e-300) continue;
                for (int c = 0; c < 5; c++) m[col][c] /= d;
                for (int r = 0; r < 4; r++) {
                    if (r == col) continue;
                    const double f = m[r][col];
                    if (f == 0.0) continue;
                    for (int c = 0; c < 5; c++) m[r][c] -= f * m[col][c];
                }
            }
            for (int r = 0; r < 4; r++)
                k[b * 4 + r] = m[r][4];  // K[b][r] = (P'^-1 H^T)^T[b][r]
        }
        double innovation[4];
        for (int i = 0; i < 4; i++) innovation[i] = meas[i] - proj_mean[i];
        for (int i = 0; i < 8; i++) {
            double acc = 0;
            for (int j = 0; j < 4; j++) acc += k[i * 4 + j] * innovation[j];
            mean_out[i] = mean[i] + acc;
        }
        // cov - K P' K^T
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++) {
                double acc = 0;
                for (int j = 0; j < 4; j++) {
                    double kcj = 0;
                    for (int l = 0; l < 4; l++)
                        kcj += k[r * 4 + l] * proj_cov[l * 4 + j];
                    acc += kcj * k[c * 4 + j];
                }
                cov_out[r * 8 + c] = cov[r * 8 + c] - acc;
            }
    }
};

// tlwh <-> center/xyah measurement conversions (byte_tracker.py STrack /
// bot_sort.py BOTrack).
void tlwh_to_meas(const float tlwh[4], KFKind kind, double meas[4]) {
    const double cx = tlwh[0] + tlwh[2] / 2.0, cy = tlwh[1] + tlwh[3] / 2.0;
    if (kind == KFKind::XYAH) {
        meas[0] = cx;
        meas[1] = cy;
        meas[2] = tlwh[2] / tlwh[3];
        meas[3] = tlwh[3];
    } else {
        meas[0] = cx;
        meas[1] = cy;
        meas[2] = tlwh[2];
        meas[3] = tlwh[3];
    }
}

// ---- matching (matching.py + metrics.bbox_ioa / batch_probiou) ----

struct Box {  // xyxy
    float x1, y1, x2, y2;
};

float box_iou_xyxy(const Box& a, const Box& b) {
    const float xx1 = std::max(a.x1, b.x1), yy1 = std::max(a.y1, b.y1);
    const float xx2 = std::min(a.x2, b.x2), yy2 = std::min(a.y2, b.y2);
    const float w = std::max(0.0f, xx2 - xx1), h = std::max(0.0f, yy2 - yy1);
    const float inter = w * h;
    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1),
                area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return uni > 0 ? inter / uni : 0.0f;
}

// Intersection over b's area (bbox_ioa default), used by FastTracker coverage
// and TAI NMS.
float box_ioa(const Box& a, const Box& b) {
    const float xx1 = std::max(a.x1, b.x1), yy1 = std::max(a.y1, b.y1);
    const float xx2 = std::min(a.x2, b.x2), yy2 = std::min(a.y2, b.y2);
    const float inter = std::max(0.0f, xx2 - xx1) * std::max(0.0f, yy2 - yy1);
    const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return area_b > 0 ? inter / area_b : 0.0f;
}

// probiou (metrics._get_covariance_matrix + probiou) between two xywhr boxes.
float probiou(float cx1,
              float cy1,
              float w1,
              float h1,
              float r1,
              float cx2,
              float cy2,
              float w2,
              float h2,
              float r2) {
    auto cov_terms = [](float w, float h, float r, double& a, double& b,
                        double& c) {
        const double wh = w / 2.0, hh = h / 2.0;
        const double co = std::cos((double)r), si = std::sin((double)r);
        a = (wh * co) * (wh * co) + (hh * si) * (hh * si);
        b = (wh * si) * (wh * si) + (hh * co) * (hh * co);
        c = wh * hh * std::sin(2.0 * r);
    };
    double a1, b1, c1, a2, b2, c2;
    cov_terms(w1, h1, r1, a1, b1, c1);
    cov_terms(w2, h2, r2, a2, b2, c2);
    const double dx = (double)cx1 - cx2, dy = (double)cy1 - cy2;
    const double sa = a1 + a2, sb = b1 + b2, sc = c1 + c2;
    const double denom = sa * sb - sc * sc;
    const double t1 = ((sa * dy * dy + sb * dx * dx) / (denom + 1e-7)) * 0.25;
    const double t2 = ((sc * (cx2 - cx1) * (cy1 - cy2)) / (denom + 1e-7)) * 0.5;
    const double t3 =
            std::log(
                    denom / (4.0 * std::sqrt(std::max(0.0, a1 * b1 - c1 * c1) *
                                             std::max(0.0, a2 * b2 - c2 * c2)) +
                             1e-7) +
                    1e-7) *
            0.5;
    const double bd = std::clamp(t1 + t2 + t3, 1e-7, 100.0);
    const double hd = std::sqrt(1.0 - std::exp(-bd) + 1e-7);
    return (float)(1.0 - hd);
}

Box det_box_xyxy(const TrackDet& d) {
    return {d.cx - d.w / 2, d.cy - d.h / 2, d.cx + d.w / 2, d.cy + d.h / 2};
}

// iou_distance: 1 - IoU (axis-aligned) or 1 - probiou (angled), matching
// matching.iou_distance's xyxy/xywha switch.
std::vector<float> iou_distance(const std::vector<TrackDet>& a,
                                const std::vector<TrackDet>& b) {
    const size_t n = a.size(), m = b.size();
    std::vector<float> cost(n * m, 0.0f);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < m; j++) {
            if (is_angled(a[i].angle) && is_angled(b[j].angle)) {
                cost[i * m + j] =
                        1.0f - probiou(a[i].cx, a[i].cy, a[i].w, a[i].h,
                                       a[i].angle, b[j].cx, b[j].cy, b[j].w,
                                       b[j].h, b[j].angle);
            } else {
                cost[i * m + j] = 1.0f - box_iou_xyxy(det_box_xyxy(a[i]),
                                                      det_box_xyxy(b[j]));
            }
        }
    return cost;
}

std::vector<float> fuse_score(const std::vector<float>& cost,
                              int n,
                              const std::vector<TrackDet>& dets) {
    // fuse_sim = iou_sim * det_scores; cost = 1 - fuse_sim
    // (matching.fuse_score).
    std::vector<float> out(cost);
    for (int i = 0; i < n; i++)
        for (size_t j = 0; j < dets.size(); j++)
            out[(size_t)i * dets.size() + j] =
                    1.0f -
                    (1.0f - cost[(size_t)i * dets.size() + j]) * dets[j].score;
    return out;
}

// ---- linear assignment (matching.linear_assignment / lap.lapjv semantics)
// ----
//
// Rectangular min-cost assignment via shortest augmenting paths with dual
// variables (the Jonker-Volgenant family lapjv belongs to). The shorter side is
// fully assigned; pairs above `thresh` are dropped, matching lapjv's
// extend_cost + cost_limit behavior.
struct Assignment {
    std::vector<std::pair<int, int>> matches;  // (a-index, b-index)
    std::vector<int> unmatched_a, unmatched_b;
};

Assignment linear_assignment(const std::vector<float>& cost,
                             int n,
                             int m,
                             float thresh) {
    Assignment res;
    res.unmatched_a.reserve(n);
    res.unmatched_b.reserve(m);
    if (n == 0 || m == 0) {
        for (int i = 0; i < n; i++) res.unmatched_a.push_back(i);
        for (int j = 0; j < m; j++) res.unmatched_b.push_back(j);
        return res;
    }
    // Work orientation: rows = the side to fully assign, so transpose when n >
    // m. lapjv's cost_limit forbids above-threshold entries during the solve
    // (they may only be "assigned" when no allowed column remains, which drops
    // the pair); mirroring that here preserves every below-threshold match that
    // the unconstrained optimum would otherwise sacrifice.
    const double forbidden = 1e9;
    const bool transposed = n > m;
    const int rows = transposed ? m : n, cols = transposed ? n : m;
    std::vector<double> a((size_t)rows * cols);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            // cost is [n x m] row-major; the transposed view reads cost[c][r]
            // with the original row stride m.
            const double raw = transposed ? cost[(size_t)c * m + r]
                                          : cost[(size_t)r * m + c];
            a[(size_t)r * cols + c] = raw > thresh ? forbidden : raw;
        }
    // 1-based shortest-augmenting-path Hungarian (e-maxx formulation): the
    // virtual unmatched column is index 0, real columns are 1..cols.
    std::vector<double> u(rows + 1, 0), v(cols + 1, 0);
    std::vector<int> p(cols + 1, 0), way(cols + 1, 0);
    for (int i = 1; i <= rows; i++) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(cols + 1, kInf);
        std::vector<char> used(cols + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = p[j0];
            double delta = kInf;
            int j1 = -1;
            for (int j = 1; j <= cols; j++)
                if (!used[j]) {
                    const double cur =
                            a[(size_t)(i0 - 1) * cols + (j - 1)] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            if (j1 < 0) break;
            for (int j = 0; j <= cols; j++) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0);
    }
    std::vector<char> row_matched(rows, 0), col_matched(cols, 0);
    for (int j = 1; j <= cols; j++)
        if (p[j] != 0) {
            const int r = p[j] - 1, c = j - 1;
            const double cval = a[(size_t)r * cols + c];
            if (cval <= thresh) {
                res.matches.emplace_back(transposed ? c : r,
                                         transposed ? r : c);
                row_matched[r] = 1;
                col_matched[c] = 1;
            }
        }
    if (!transposed) {
        for (int r = 0; r < rows; r++)
            if (!row_matched[r]) res.unmatched_a.push_back(r);
        for (int c = 0; c < cols; c++)
            if (!col_matched[c]) res.unmatched_b.push_back(c);
    } else {
        for (int r = 0; r < rows; r++)
            if (!row_matched[r]) res.unmatched_b.push_back(r);
        for (int c = 0; c < cols; c++)
            if (!col_matched[c]) res.unmatched_a.push_back(c);
    }
    return res;
}

// ---- track state (basetrack.py + byte_tracker.STrack + subclasses) ----

enum class TrackState { New = 0, Tracked = 1, Lost = 2, Removed = 3 };

struct STrack {
    // BaseTrack
    int track_id = 0;
    bool is_activated = false;
    TrackState state = TrackState::New;
    int start_frame = 0, frame_id = 0;
    int tracklet_len = 0;
    // STrack
    float tlwh_det[4] = {0, 0, 0,
                         0};  // detection _tlwh (mean is None upstream)
    float score = 0;
    int cls = 0, idx = 0;
    float angle = -10.0f;
    bool angled() const { return is_angled(angle); }
    // Appearance features (BoT-SORT family only; empty when ReID is off or
    // the stream carries no features). Official smooth_feature contract:
    // curr_feat is the normalized latest update, smooth_feat the normalized
    // EMA state; both are the matching.embedding_distance inputs.
    std::vector<float> curr_feat, smooth_feat;
    // DeepOCSortTrack knobs (only meaningful when deep_reid is set).
    bool deep_reid = false;
    float alpha_fixed_emb = 0.95f;
    // det_thresh comes from args.track_high_thresh upstream
    // (deep_oc_sort.py init_track: det_thresh=self.args.track_high_thresh).
    float det_thresh = 0.25f;

    // EMA blend factor for the next feature update. BOTrack: fixed 0.9;
    // DeepOCSortTrack: confidence-adaptive around alpha_fixed_emb with
    // det_thresh from the config (low-trust detections keep the existing
    // state); TTSTrack: score-adaptive beta = 0.95 + 0.05 * (1 - score).
    virtual float feature_alpha() const {
        if (deep_reid) {
            if (score <= det_thresh) return 1.0f;
            const float trust =
                    (score - det_thresh) / std::max(1.0f - det_thresh, 1e-9f);
            return alpha_fixed_emb + (1.0f - alpha_fixed_emb) * (1.0f - trust);
        }
        return 0.9f;
    }

    // Official smooth_feature (trackers/utils/reid.py): L2-normalize the
    // feature and blend it into the EMA state; a zero-norm feature carries
    // no appearance information and keeps the current state.
    void update_features(const std::vector<float>& feat) {
        if (feat.empty()) return;
        float norm = 0.0f;
        for (float v : feat) norm += v * v;
        norm = std::sqrt(norm);
        if (norm < 1e-12f) return;
        curr_feat.resize(feat.size());
        for (size_t i = 0; i < feat.size(); i++) curr_feat[i] = feat[i] / norm;
        if (smooth_feat.empty()) {
            smooth_feat = curr_feat;
            return;
        }
        const float a = feature_alpha();
        for (size_t i = 0; i < smooth_feat.size(); i++)
            smooth_feat[i] = a * smooth_feat[i] + (1.0f - a) * curr_feat[i];
        float sn = 0.0f;
        for (float v : smooth_feat) sn += v * v;
        sn = std::sqrt(sn);
        if (sn > 0.0f)
            for (float& v : smooth_feat) v /= sn;
    }
    // Kalman state (mean is None until activate upstream)
    bool has_mean = false;
    double mean[8] = {0}, cov[64] = {0};
    KFKind kind = KFKind::XYAH;
    const KalmanFilter* kf = nullptr;

    virtual ~STrack() = default;
    STrack(const TrackDet& d, KFKind k)
        : score(d.score), cls(d.class_id), idx(d.idx), angle(d.angle), kind(k) {
        tlwh_det[0] = d.cx - d.w / 2;
        tlwh_det[1] = d.cy - d.h / 2;
        tlwh_det[2] = d.w;
        tlwh_det[3] = d.h;
    }

    int end_frame() const { return frame_id; }
    int* id_count = nullptr;
    int next_id() {
        if (*id_count == std::numeric_limits<int>::max())
            throw std::overflow_error("tracking ID range exhausted");
        return ++*id_count;
    }
    void mark_lost() { state = TrackState::Lost; }
    void mark_removed() { state = TrackState::Removed; }

    // convert_coords: tlwh -> XYAH (cx, cy, w/h, h) or XYWH (cx, cy, w, h).
    void convert_coords(const float tlwh[4], double meas[4]) const {
        tlwh_to_meas(tlwh, kind, meas);
    }

    // tlwh from the current Kalman state (byte_tracker STrack.tlwh / bot_sort
    // BOTrack.tlwh).
    void state_tlwh(float out[4]) const {
        if (!has_mean) {
            std::copy(tlwh_det, tlwh_det + 4, out);
            return;
        }
        if (kind == KFKind::XYAH) {
            const float a = (float)mean[2], h = (float)mean[3];
            const float w = a * h;
            out[0] = (float)mean[0] - w / 2;
            out[1] = (float)mean[1] - h / 2;
            out[2] = w;
            out[3] = h;
        } else {
            const float w = (float)mean[2], h = (float)mean[3];
            out[0] = (float)mean[0] - w / 2;
            out[1] = (float)mean[1] - h / 2;
            out[2] = w;
            out[3] = h;
        }
    }

    void state_xyxy(float out[4]) const {
        float t[4];
        state_tlwh(t);
        out[0] = t[0];
        out[1] = t[1];
        out[2] = t[0] + t[2];
        out[3] = t[1] + t[3];
    }

    void state_xywh(float out[4]) const {
        float t[4];
        state_tlwh(t);
        out[0] = t[0] + t[2] / 2;
        out[1] = t[1] + t[3] / 2;
        out[2] = t[2];
        out[3] = t[3];
    }

    // predict(): zero the appropriate velocity dims for non-Tracked state —
    // index 7 (vh) for XYAH, indices 6 and 7 (vw, vh) for XYWH.
    void predict() {
        if (!has_mean) return;
        double m[8];
        std::copy(mean, mean + 8, m);
        if (state != TrackState::Tracked) {
            m[7] = 0;
            if (kind == KFKind::XYWH) m[6] = 0;
        }
        kf->predict(m, cov, mean, cov);
        has_mean = true;
    }

    virtual void activate(const KalmanFilter& f, int fid) {
        kf = &f;
        track_id = next_id();
        double meas[4];
        convert_coords(tlwh_det, meas);
        f.initiate(meas, mean, cov);
        has_mean = true;
        tracklet_len = 0;
        state = TrackState::Tracked;
        if (fid == 1) is_activated = true;
        frame_id = start_frame = fid;
    }

    virtual void re_activate(const STrack& nw, int fid, bool new_id = false) {
        float t[4];
        nw.state_tlwh(t);
        double meas[4];
        convert_coords(t, meas);
        kf->update(mean, cov, meas, kNaN, mean,
                   cov);  // no confidence on the BYTETracker paths
        has_mean = true;
        tracklet_len = 0;
        state = TrackState::Tracked;
        is_activated = true;
        frame_id = fid;
        if (new_id) track_id = next_id();
        score = nw.score;
        cls = nw.cls;
        angle = nw.angle;
        idx = nw.idx;
        // BOTrack.re_activate: refresh the appearance state from the new
        // detection's current feature.
        if (!nw.curr_feat.empty()) update_features(nw.curr_feat);
    }

    virtual void update(const STrack& nw, int fid) {
        frame_id = fid;
        tracklet_len++;
        float t[4];
        nw.state_tlwh(t);
        double meas[4];
        convert_coords(t, meas);
        kf->update(mean, cov, meas, kNaN, mean, cov);
        has_mean = true;
        state = TrackState::Tracked;
        is_activated = true;
        score = nw.score;
        cls = nw.cls;
        angle = nw.angle;
        idx = nw.idx;
        // BOTrack.update: refresh the appearance state from the new
        // detection's current feature.
        if (!nw.curr_feat.empty()) update_features(nw.curr_feat);
    }
};

// matching.embedding_distance: cosine distance 1 - dot on the normalized
// feature rows (track side smooth_feat, detection side curr_feat;
// a freshly created detection has smooth_feat == curr_feat). Pairs with a
// missing side yield 1.0 — upstream stacks a zero placeholder and forces the
// pair to 2.0; under the /2 and the appearance/proximity gates both constants
// can never lower the motion cost, so the fusion is the exact no-op the
// upstream "missing feature" behavior demands.
std::vector<float> embedding_distance(const std::vector<STrack*>& tracks,
                                      const std::vector<STrack*>& dets) {
    std::vector<float> out(tracks.size() * dets.size(), 1.0f);
    const int m = (int)dets.size();
    for (size_t i = 0; i < tracks.size(); i++) {
        const std::vector<float>& tf = tracks[i]->smooth_feat;
        if (tf.empty()) continue;
        for (int j = 0; j < m; j++) {
            const std::vector<float>& df = dets[j]->curr_feat;
            if (df.empty() || df.size() != tf.size()) continue;
            float dot = 0.0f;
            for (size_t k = 0; k < tf.size(); k++) dot += tf[k] * df[k];
            out[i * m + j] = 1.0f - dot;
        }
    }
    return out;
}

// OCSortTrack (oc_sort.py): observation-centric state for ORU/OCM/OCR.
struct OCSortTrack : STrack {
    float last_observation[4] = {-1, -1, -1, -1};  // xyxy
    std::unordered_map<int, std::array<float, 4>> observations;
    bool has_velocity = false;
    float velocity[2] = {0, 0};
    int delta_t = 3;
    bool has_saved = false;
    double saved_mean[8] = {0}, saved_cov[64] = {0};

    OCSortTrack(const TrackDet& d, int dt)
        : STrack(d, KFKind::XYAH), delta_t(dt) {}

    static void xyxy_center(const float b[4], float c[2]) {
        c[0] = (b[0] + b[2]) / 2;
        c[1] = (b[1] + b[3]) / 2;
    }

    void record_observation(const float xyxy[4], int fid) {
        std::copy(xyxy, xyxy + 4, last_observation);
        observations[fid] = {xyxy[0], xyxy[1], xyxy[2], xyxy[3]};
        const size_t max_keep = (size_t)delta_t + 2;
        if (observations.size() > max_keep) {
            std::vector<int> frames;
            frames.reserve(observations.size());
            for (const auto& [f, _] : observations) frames.push_back(f);
            std::sort(frames.begin(), frames.end());
            const size_t drop = observations.size() - max_keep;
            for (size_t i = 0; i < drop; i++) observations.erase(frames[i]);
        }
    }

    void compute_velocity() {
        if (observations.size() < 2) {
            has_velocity = false;
            return;
        }
        int current_frame = std::numeric_limits<int>::min();
        for (const auto& [f, _] : observations)
            current_frame = std::max(current_frame, f);
        float cur[2];
        xyxy_center(observations[current_frame].data(), cur);
        // Most recent observation at least delta_t frames before current.
        std::vector<int> frames;
        frames.reserve(observations.size());
        for (const auto& [f, _] : observations) frames.push_back(f);
        std::sort(frames.begin(), frames.end(), std::greater<int>());
        const float* prev_obs = nullptr;
        for (int f : frames)
            if (f < current_frame - delta_t + 1) {
                prev_obs = observations[f].data();
                break;
            }
        // Fallback: the earliest observation if nothing is delta_t frames back.
        if (!prev_obs) {
            int earliest = std::numeric_limits<int>::max();
            for (int f : frames) earliest = std::min(earliest, f);
            if (earliest == current_frame) {
                has_velocity = false;
                return;
            }
            prev_obs = observations[earliest].data();
        }
        float pc[2];
        xyxy_center(prev_obs, pc);
        const float dx = cur[0] - pc[0], dy = cur[1] - pc[1];
        const float norm = std::sqrt(dx * dx + dy * dy);
        if (norm < 1e-6f) {
            velocity[0] = velocity[1] = 0;
        } else {
            velocity[0] = dx / norm;
            velocity[1] = dy / norm;
        }
        has_velocity = true;
    }

    void save_state() {
        std::copy(mean, mean + 8, saved_mean);
        std::copy(cov, cov + 64, saved_cov);
        has_saved = true;
    }

    void activate(const KalmanFilter& f, int fid) override {
        STrack::activate(f, fid);
        float b[4];
        state_xyxy(b);  // detection-space precision at activation
        record_observation(b, fid);
        save_state();
    }

    void update(const STrack& nw, int fid) override {
        float b[4];
        nw.state_xyxy(b);
        record_observation(b, fid);
        STrack::update(nw, fid);
        save_state();
        compute_velocity();
    }

    void re_activate(const STrack& nw, int fid, bool new_id = false) override {
        float b[4];
        nw.state_xyxy(b);
        record_observation(b, fid);
        STrack::re_activate(nw, fid, new_id);
        save_state();
        compute_velocity();
    }

    // ORU: replay predict-updates on virtual observations across the gap.
    void apply_oru(const float new_xyxy[4], int current_fid) {
        if (!has_saved || observations.empty()) return;
        int last_frame = -1;
        for (const auto& [f, _] : observations)
            last_frame = std::max(last_frame, f);
        const int gap = current_fid - last_frame;
        if (gap <= 1) return;
        std::copy(saved_mean, saved_mean + 8, mean);
        std::copy(saved_cov, saved_cov + 64, cov);
        const float* last_obs = observations[last_frame].data();
        for (int t = 1; t < gap; t++) {
            const float alpha = (float)t / gap;
            const float virt[4] = {
                    (1 - alpha) * last_obs[0] + alpha * new_xyxy[0],
                    (1 - alpha) * last_obs[1] + alpha * new_xyxy[1],
                    (1 - alpha) * last_obs[2] + alpha * new_xyxy[2],
                    (1 - alpha) * last_obs[3] + alpha * new_xyxy[3]};
            const float ltwh[4] = {virt[0], virt[1], virt[2] - virt[0],
                                   virt[3] - virt[1]};
            double meas[4], m[8], c[64];
            tlwh_to_meas(ltwh, KFKind::XYAH, meas);
            kf->predict(mean, cov, m, c);
            std::copy(m, m + 8, mean);
            std::copy(c, c + 64, cov);
            kf->update(mean, cov, meas, kNaN, mean, cov);
        }
        double m[8], c[64];
        kf->predict(mean, cov, m, c);
        std::copy(m, m + 8, mean);
        std::copy(c, c + 64, cov);
    }
};

// FastSTrack (fast_tracker.py): bounded Kalman history + occlusion bookkeeping.
struct FastSTrack : STrack {
    std::deque<std::pair<std::array<double, 8>, std::array<double, 64>>>
            mean_history;
    size_t history_cap = 16;
    int not_matched = 0;
    bool is_occluded = false;
    int occluded_len = 0;
    int last_occluded_frame = -1;
    bool was_recently_occluded = false;

    FastSTrack(const TrackDet& d, size_t history_len)
        : STrack(d, KFKind::XYAH), history_cap(history_len) {}

    void push_history() {
        if (!has_mean) return;
        std::pair<std::array<double, 8>, std::array<double, 64>> snap;
        std::copy(mean, mean + 8, snap.first.begin());
        std::copy(cov, cov + 64, snap.second.begin());
        if (mean_history.size() >= history_cap) mean_history.pop_front();
        mean_history.push_back(std::move(snap));
    }

    void activate(const KalmanFilter& f, int fid) override {
        STrack::activate(f, fid);
        push_history();
    }

    void re_activate(const STrack& nw, int fid, bool new_id = false) override {
        STrack::re_activate(nw, fid, new_id);
        is_occluded = false;
        occluded_len = 0;
        not_matched = 0;
        was_recently_occluded = false;
        last_occluded_frame = -1;
        push_history();
    }

    void update(const STrack& nw, int fid) override {
        STrack::update(nw, fid);
        push_history();
    }
};

// TTSTrack (track_tracker.py): XYWH state, NSA-Kalman updates, corner velocity.
struct TTSTrack : STrack {
    static constexpr int kCornerDx[4] = {0, 0, 2, 2};
    static constexpr int kCornerDy[4] = {1, 3, 1, 3};
    float prev_score = 0;
    float velocity[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
    std::deque<std::pair<int, std::array<float, 4>>>
            history;  // (frame_id, xyxy), maxlen delta_t + 1
    int delta_t = 3;
    int min_track_len = 3;

    TTSTrack(const TrackDet& d, int dt, int mtl)
        : STrack(d, KFKind::XYWH), delta_t(dt), min_track_len(mtl) {}

    // TTSTrack.update_features: score-adaptive beta = _alpha + (1 - _alpha)
    // * (1 - score) with _alpha = 0.95 (track_tracker.py TTSTrack._alpha).
    float feature_alpha() const override {
        return 0.95f + 0.05f * (1.0f - score);
    }

    void push_history(int fid) {
        float b[4];
        state_xyxy(b);
        if (history.size() >= (size_t)delta_t + 1) history.pop_front();
        history.push_back({fid, {b[0], b[1], b[2], b[3]}});
    }

    void history_box(int fid, int dt, float out[4]) const {
        const int target = fid - dt;
        for (const auto& [f, b] : history)
            if (f == target) {
                std::copy(b.begin(), b.end(), out);
                return;
            }
        if (!history.empty()) {
            std::copy(history.back().second.begin(),
                      history.back().second.end(), out);
            return;
        }
        state_xyxy(out);
    }

    void activate(const KalmanFilter& f, int fid) override {
        kf = &f;
        track_id = next_id();
        double meas[4];
        convert_coords(tlwh_det, meas);
        f.initiate(meas, mean, cov);
        has_mean = true;
        push_history(fid);
        tracklet_len = 0;
        // track_tracker.py TTSTrack.activate: min_track_len <= 1 confirms
        // immediately, otherwise the track stays New until promoted in
        // update().
        state = min_track_len <= 1 ? TrackState::Tracked : TrackState::New;
        is_activated = fid == 1 || state == TrackState::Tracked;
        frame_id = start_frame = fid;
    }

    void re_activate(const STrack& nw, int fid, bool new_id = false) override {
        prev_score = score;
        float t[4];
        nw.state_tlwh(t);
        double meas[4];
        convert_coords(t, meas);
        kf->update(mean, cov, meas, nw.score, mean, cov);  // NSA-Kalman
        has_mean = true;
        push_history(fid);
        score = nw.score;  // set before update_features so the EMA weight
                           // uses the current confidence (upstream order)
        if (!nw.curr_feat.empty()) update_features(nw.curr_feat);
        tracklet_len = 0;
        state = TrackState::Tracked;
        is_activated = true;
        frame_id = fid;
        if (new_id) track_id = next_id();
        cls = nw.cls;
        angle = nw.angle;
        idx = nw.idx;
    }

    void update(const STrack& nw, int fid) override {
        frame_id = fid;
        tracklet_len++;
        prev_score = score;
        float t[4];
        nw.state_tlwh(t);
        double meas[4];
        convert_coords(t, meas);
        kf->update(mean, cov, meas, nw.score, mean, cov);  // NSA-Kalman
        has_mean = true;
        float nb[4];
        nw.state_xyxy(nb);
        if (history.size() >= (size_t)delta_t + 1) history.pop_front();
        history.push_back({fid, {nb[0], nb[1], nb[2], nb[3]}});
        float velocity_acc[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
        for (int dt = 1; dt <= delta_t; dt++) {
            float hb[4];
            history_box(fid, dt, hb);
            for (int k = 0; k < 4; k++) {
                const float dx = nb[kCornerDx[k]] - hb[kCornerDx[k]];
                const float dy = nb[kCornerDy[k]] - hb[kCornerDy[k]];
                const float norm = std::sqrt(dx * dx + dy * dy) + 1e-5f;
                velocity_acc[k][0] += (dx / norm) / dt;
                velocity_acc[k][1] += (dy / norm) / dt;
            }
        }
        for (int k = 0; k < 4; k++) {
            velocity[k][0] = velocity_acc[k][0] / delta_t;
            velocity[k][1] = velocity_acc[k][1] / delta_t;
        }
        score = nw.score;  // set before update_features so the EMA weight
                           // uses the current confidence (upstream order)
        if (!nw.curr_feat.empty()) update_features(nw.curr_feat);
        // track_tracker.py: confirm on the (tracklet_len + 1)-th history
        // entry reaching min_track_len — i.e. one update earlier than
        // tracklet_len >= min_track_len.
        if (state == TrackState::Tracked || tracklet_len + 1 >= min_track_len) {
            state = TrackState::Tracked;
            is_activated = true;
        }
        cls = nw.cls;
        angle = nw.angle;
        idx = nw.idx;
    }
};

// ---- pool helpers (utils/stracks.py) ----

void joint_stracks(std::vector<STrack*>& out, const std::vector<STrack*>& add) {
    for (STrack* t : add)
        if (std::find(out.begin(), out.end(), t) == out.end()) out.push_back(t);
}

// joint_stracks by track_id: entries in `a` win on id collisions (upstream keys
// on id).
void joint_by_id(std::vector<STrack*>& a, const std::vector<STrack*>& b) {
    for (STrack* t : b) {
        bool dup = false;
        for (STrack* s : a)
            if (s->track_id == t->track_id) {
                dup = true;
                break;
            }
        if (!dup) a.push_back(t);
    }
}

void sub_stracks(std::vector<STrack*>& a, const std::vector<STrack*>& b) {
    std::vector<STrack*> keep;
    keep.reserve(a.size());
    for (STrack* t : a) {
        bool found = false;
        for (STrack* s : b)
            if (s->track_id == t->track_id) {
                found = true;
                break;
            }
        if (!found) keep.push_back(t);
    }
    a.swap(keep);
}

void remove_duplicate_stracks(std::vector<STrack*>& a,
                              std::vector<STrack*>& b) {
    const float dup_thresh = 0.15f;
    std::vector<char> dupa(a.size(), 0), dupb(b.size(), 0);
    for (size_t p = 0; p < a.size(); p++) {
        float pa[4];
        a[p]->state_xyxy(pa);
        for (size_t q = 0; q < b.size(); q++) {
            float pb[4];
            b[q]->state_xyxy(pb);
            if (1.0f - box_iou_xyxy({pa[0], pa[1], pa[2], pa[3]},
                                    {pb[0], pb[1], pb[2], pb[3]}) >=
                dup_thresh)
                continue;
            const int timep = a[p]->frame_id - a[p]->start_frame;
            const int timeq = b[q]->frame_id - b[q]->start_frame;
            if (timep > timeq)
                dupb[q] = 1;
            else
                dupa[p] = 1;
        }
    }
    auto filter = [](std::vector<STrack*>& v, const std::vector<char>& dup) {
        std::vector<STrack*> keep;
        keep.reserve(v.size());
        for (size_t i = 0; i < v.size(); i++)
            if (!dup[i]) keep.push_back(v[i]);
        v.swap(keep);
    };
    filter(a, dupa);
    filter(b, dupb);
}

void merge_track_pools(std::vector<STrack*>& tracked,
                       std::vector<STrack*>& lost,
                       std::vector<STrack*>& removed,
                       const std::vector<STrack*>& activated,
                       const std::vector<STrack*>& refind,
                       const std::vector<STrack*>& lost_in,
                       const std::vector<STrack*>& removed_in,
                       int removed_buffer = 1000) {
    tracked.erase(std::remove_if(tracked.begin(), tracked.end(),
                                 [](const STrack* t) {
                                     return t->state != TrackState::Tracked;
                                 }),
                  tracked.end());
    joint_stracks(tracked, activated);
    joint_stracks(tracked, refind);
    sub_stracks(lost, tracked);
    for (STrack* t : lost_in) lost.push_back(t);
    sub_stracks(lost, removed);
    remove_duplicate_stracks(tracked, lost);
    for (STrack* t : removed_in) removed.push_back(t);
    if ((int)removed.size() > removed_buffer)
        removed.erase(removed.begin(), removed.end() - removed_buffer);
}

// Standard multi_gmc: rotate all four (dim, velocity) pairs block-diagonally
// (XYWH spatial state) and translate position (utils/stracks.multi_gmc).
void multi_gmc(const std::vector<STrack*>& stracks, const float H[6]) {
    const double R[2][2] = {{H[0], H[1]}, {H[3], H[4]}}, t[2] = {H[2], H[5]};
    for (STrack* st : stracks) {
        double m[8], c[64];
        for (int pair = 0; pair < 4; pair++) {
            const double x = st->mean[pair * 2], y = st->mean[pair * 2 + 1];
            m[pair * 2] = R[0][0] * x + R[0][1] * y;
            m[pair * 2 + 1] = R[1][0] * x + R[1][1] * y;
        }
        m[0] += t[0];
        m[1] += t[1];
        // cov' = R8 cov R8^T: each 2x2 pair block transforms as R C R^T.
        for (int pr = 0; pr < 4; pr++)
            for (int pc = 0; pc < 4; pc++)
                for (int ir = 0; ir < 2; ir++)
                    for (int ic = 0; ic < 2; ic++) {
                        double acc = 0;
                        for (int l = 0; l < 2; l++)
                            for (int k = 0; k < 2; k++)
                                acc += R[ir][l] *
                                       st->cov[((pr * 2 + l) * 8) +
                                               (pc * 2 + k)] *
                                       R[ic][k];
                        c[((pr * 2 + ir) * 8) + (pc * 2 + ic)] = acc;
                    }
        std::copy(m, m + 8, st->mean);
        std::copy(c, c + 64, st->cov);
    }
}

// ---- GMC (utils/gmc.py) ----
// Native camera-motion estimation. No image processing runtime is linked.
struct GrayImage {
    int w = 0, h = 0;
    std::vector<uint8_t> px;
};

int reflect101(int x, int length) {
    if (length <= 1) return 0;
    while (x < 0 || x >= length) x = x < 0 ? -x : length * 2 - x - 2;
    return x;
}

int gray_pixel(const GrayImage& image, int x, int y) {
    return image.px[size_t(reflect101(y, image.h)) * image.w +
                    reflect101(x, image.w)];
}

GrayImage to_gray_downscaled(const RgbFrame& frame, int downscale) {
    // Match the original operation order: integer BGR-to-gray, then linear
    // resize. The annotation adapter deliberately supplies RGB to that BGR
    // operation; changing its channel convention changes the frozen workflow.
    GrayImage full{frame.w, frame.h, {}};
    full.px.resize(size_t(full.w) * full.h);
    const size_t stride = frame.row_stride_bytes ? frame.row_stride_bytes
                                                 : size_t(frame.w) * 3;
    for (int y = 0; y < full.h; ++y)
        for (int x = 0; x < full.w; ++x) {
            const uint8_t* p = frame.rgb + size_t(y) * stride + size_t(x) * 3;
            full.px[size_t(y) * full.w + x] = uint8_t(
                    (3735 * p[0] + 19235 * p[1] + 9798 * p[2] + (1 << 14)) >>
                    15);
        }
    if (downscale <= 1) return full;
    GrayImage result{std::max(1, frame.w / downscale),
                     std::max(1, frame.h / downscale),
                     {}};
    result.px.resize(size_t(result.w) * result.h);
    for (int y = 0; y < result.h; ++y)
        for (int x = 0; x < result.w; ++x) {
            const double sx = (x + 0.5) * full.w / result.w - 0.5;
            const double sy = (y + 0.5) * full.h / result.h - 0.5;
            const int ix = int(std::floor(sx)), iy = int(std::floor(sy));
            const double ax = sx - ix, ay = sy - iy;
            const auto at = [&](int xx, int yy) {
                return full.px[size_t(std::clamp(yy, 0, full.h - 1)) * full.w +
                               std::clamp(xx, 0, full.w - 1)];
            };
            result.px[size_t(y) * result.w + x] = uint8_t(std::floor(
                    (1 - ay) * ((1 - ax) * at(ix, iy) + ax * at(ix + 1, iy)) +
                    ay * ((1 - ax) * at(ix, iy + 1) + ax * at(ix + 1, iy + 1)) +
                    0.5));
        }
    return result;
}

// Shi-Tomasi with Sobel-3 derivatives, a 3x3 covariance sum, reflect101
// borders and deterministic response/position ordering (minDistance=1).
std::vector<std::pair<float, float>> shi_tomasi(const GrayImage& g) {
    const int w = g.w, h = g.h;
    std::vector<float> gx(size_t(w) * h), gy(gx.size()), score(gx.size());
    const float scale = 1.f / (4 * 3 * 255);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int dx = 0, dy = 0;
            for (int k = -1; k <= 1; ++k) {
                const int weight = k == 0 ? 2 : 1;
                dx += weight * (gray_pixel(g, x + 1, y + k) -
                                gray_pixel(g, x - 1, y + k));
                dy += weight * (gray_pixel(g, x + k, y + 1) -
                                gray_pixel(g, x + k, y - 1));
            }
            gx[size_t(y) * w + x] = dx * scale;
            gy[size_t(y) * w + x] = dy * scale;
        }
    float maximum = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            // Sum horizontally before vertically, as the separable box filter.
            float a = 0, b = 0, c = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                float aa = 0, bb = 0, cc = 0;
                for (int dx = -1; dx <= 1; ++dx) {
                    const size_t k = size_t(reflect101(y + dy, h)) * w +
                                     reflect101(x + dx, w);
                    aa += gx[k] * gx[k];
                    bb += gx[k] * gy[k];
                    cc += gy[k] * gy[k];
                }
                a += aa;
                b += bb;
                c += cc;
            }
            a *= .5f;
            c *= .5f;
            const float value = (a + c) - std::sqrt((a - c) * (a - c) + b * b);
            score[size_t(y) * w + x] = value;
            maximum = std::max(maximum, value);
        }
    std::vector<size_t> candidates;
    for (int y = 1; y < h - 1; ++y)
        for (int x = 1; x < w - 1; ++x) {
            const size_t i = size_t(y) * w + x;
            if (!(score[i] > maximum * .01f)) continue;
            bool keep = true;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (score[size_t(y + dy) * w + x + dx] > score[i])
                        keep = false;
            if (keep) candidates.push_back(i);
        }
    std::sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
        return score[a] == score[b] ? a > b : score[a] > score[b];
    });
    if (candidates.size() > 1000) candidates.resize(1000);
    std::vector<std::pair<float, float>> result;
    result.reserve(candidates.size());
    for (size_t i : candidates) result.emplace_back(float(i % w), float(i / w));
    return result;
}

std::vector<GrayImage> build_pyramid(const GrayImage& g, int levels) {
    std::vector<GrayImage> pyramid{g};
    constexpr int kernel[] = {1, 4, 6, 4, 1};
    for (int l = 0; l < levels; ++l) {
        const GrayImage& previous = pyramid.back();
        const int w = (previous.w + 1) / 2, h = (previous.h + 1) / 2;
        // LK's 21x21 window determines the last usable pyramid level.
        if (w <= 21 || h <= 21) break;
        GrayImage next{w, h, std::vector<uint8_t>(size_t(w) * h)};
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                int value = 0;
                for (int dy = -2; dy <= 2; ++dy)
                    for (int dx = -2; dx <= 2; ++dx)
                        value += kernel[dy + 2] * kernel[dx + 2] *
                                 gray_pixel(previous, x * 2 + dx, y * 2 + dy);
                next.px[size_t(y) * w + x] = uint8_t((value + 128) >> 8);
            }
        pyramid.push_back(std::move(next));
    }
    return pyramid;
}

// Integer interpolation follows the reference LK patch precision: 14-bit
// weights, intensity scaled by 32, Scharr derivatives and zero derivative
// padding. Image padding is reflect101, including windows crossing an edge.
bool lk_track_point(const std::vector<GrayImage>& previous,
                    const std::vector<GrayImage>& current,
                    float px,
                    float py,
                    float& out_dx,
                    float& out_dy) {
    float nx = 0, ny = 0;
    const auto weights = [](float x, float y, int v[4]) {
        v[0] = int(std::lrint((1.f - x) * (1.f - y) * 16384));
        v[1] = int(std::lrint(x * (1.f - y) * 16384));
        v[2] = int(std::lrint((1.f - x) * y * 16384));
        v[3] = 16384 - v[0] - v[1] - v[2];
    };
    const auto sample = [](const GrayImage& image, int x, int y,
                           const int v[4]) {
        return (gray_pixel(image, x, y) * v[0] +
                gray_pixel(image, x + 1, y) * v[1] +
                gray_pixel(image, x, y + 1) * v[2] +
                gray_pixel(image, x + 1, y + 1) * v[3] + 256) >>
               9;
    };
    for (int level = int(previous.size()) - 1; level >= 0; --level) {
        const GrayImage& a = previous[level];
        const GrayImage& b = current[level];
        const float ox = px / float(1 << level), oy = py / float(1 << level);
        if (level == int(previous.size()) - 1) {
            nx = ox;
            ny = oy;
        } else {
            nx *= 2;
            ny *= 2;
        }
        const int ax = int(std::floor(ox - 10)), ay = int(std::floor(oy - 10));
        if (ax < -21 || ay < -21 || ax >= a.w || ay >= a.h) {
            if (level == 0) return false;
            continue;
        }
        int v[4];
        weights(ox - 10 - ax, oy - 10 - ay, v);
        int patch[441], dx[441], dy[441];
        const auto gradient = [&](int x, int y, bool vertical) {
            if (x < 0 || y < 0 || x >= a.w || y >= a.h) return 0;
            int value = 0;
            for (int k = -1; k <= 1; ++k) {
                const int weight = k == 0 ? 10 : 3;
                value += weight *
                         (vertical ? gray_pixel(a, x + k, y + 1) -
                                             gray_pixel(a, x + k, y - 1)
                                   : gray_pixel(a, x + 1, y + k) -
                                             gray_pixel(a, x - 1, y + k));
            }
            return value;
        };
        float aa = 0, ab = 0, bb = 0;
        for (int y = 0; y < 21; ++y)
            for (int x = 0; x < 21; ++x) {
                const int i = y * 21 + x, xx = ax + x, yy = ay + y;
                patch[i] = sample(a, xx, yy, v);
                int* derivatives[] = {dx, dy};
                for (int axis = 0; axis < 2; ++axis)
                    derivatives[axis][i] =
                            (gradient(xx, yy, axis) * v[0] +
                             gradient(xx + 1, yy, axis) * v[1] +
                             gradient(xx, yy + 1, axis) * v[2] +
                             gradient(xx + 1, yy + 1, axis) * v[3] + 8192) >>
                            14;
                aa += float(dx[i] * dx[i]);
                ab += float(dx[i] * dy[i]);
                bb += float(dy[i] * dy[i]);
            }
        constexpr float scale = 1.f / (1 << 20);
        aa *= scale;
        ab *= scale;
        bb *= scale;
        const float det = aa * bb - ab * ab;
        const float eigen =
                (aa + bb - std::sqrt((aa - bb) * (aa - bb) + 4 * ab * ab)) /
                882;
        if (eigen < 1e-4f || det < std::numeric_limits<float>::epsilon()) {
            if (level == 0) return false;
            continue;
        }
        float previous_dx = 0, previous_dy = 0;
        for (int iteration = 0; iteration < 30; ++iteration) {
            const int bx = int(std::floor(nx - 10)),
                      by = int(std::floor(ny - 10));
            if (bx < -21 || by < -21 || bx >= b.w || by >= b.h) {
                if (level == 0) return false;
                break;
            }
            weights(nx - 10 - bx, ny - 10 - by, v);
            float ex = 0, ey = 0;
            for (int y = 0; y < 21; ++y)
                for (int x = 0; x < 21; ++x) {
                    const int i = y * 21 + x;
                    const int difference =
                            sample(b, bx + x, by + y, v) - patch[i];
                    ex += float(difference * dx[i]);
                    ey += float(difference * dy[i]);
                }
            ex *= scale;
            ey *= scale;
            const float step_x = (ab * ey - bb * ex) / det;
            const float step_y = (ab * ex - aa * ey) / det;
            nx += step_x;
            ny += step_y;
            if (step_x * step_x + step_y * step_y <= 1e-4f) break;
            if (iteration > 0 && std::abs(step_x + previous_dx) < .01f &&
                std::abs(step_y + previous_dy) < .01f) {
                nx -= step_x * .5f;
                ny -= step_y * .5f;
                break;
            }
            previous_dx = step_x;
            previous_dy = step_y;
        }
    }
    out_dx = nx - px;
    out_dy = ny - py;
    return std::isfinite(out_dx) && std::isfinite(out_dy);
}

// Least-squares similarity transform (Umeyama 2D, no reflection) over point
// pairs.
void fit_similarity(const std::vector<std::pair<float, float>>& prev,
                    const std::vector<std::pair<float, float>>& curr,
                    float H[6]) {
    const size_t n = prev.size();
    double mcx = 0, mcy = 0, ncx = 0, ncy = 0;
    for (size_t i = 0; i < n; i++) {
        mcx += prev[i].first;
        mcy += prev[i].second;
        ncx += curr[i].first;
        ncy += curr[i].second;
    }
    mcx /= n;
    mcy /= n;
    ncx /= n;
    ncy /= n;
    double sx = 0, sy = 0, denom = 0;
    for (size_t i = 0; i < n; i++) {
        const double ax = prev[i].first - mcx, ay = prev[i].second - mcy;
        const double bx = curr[i].first - ncx, by = curr[i].second - ncy;
        sx += ax * bx + ay * by;
        sy += ax * by - ay * bx;
        denom += ax * ax + ay * ay;
    }
    // M = s·R = [[sx, -sy], [sy, sx]] / Σ|a|²; identity when the fit
    // degenerates.
    double a = 1, b = 0;
    if (denom > 1e-9) {
        a = sx / denom;
        b = sy / denom;
    }
    // curr ≈ [[a, -b], [b, a]] (prev - mean_prev) + mean_curr
    H[0] = (float)a;
    H[1] = (float)-b;
    H[2] = (float)(ncx - (a * mcx - b * mcy));
    H[3] = (float)b;
    H[4] = (float)a;
    H[5] = (float)(ncy - (b * mcx + a * mcy));
}

// estimateAffinePartial2D(prev, curr, RANSAC, reproj 3.0): similarity model.
void ransac_similarity(const std::vector<std::pair<float, float>>& prev,
                       const std::vector<std::pair<float, float>>& curr,
                       float H[6]) {
    const size_t n = prev.size();
    fit_similarity(prev, curr, H);  // fallback / final refit base
    if (n < 2) return;
    uint64_t seed = UINT64_MAX;
    auto random = [&seed]() {
        seed = static_cast<uint64_t>(static_cast<uint32_t>(seed)) *
                       4164903690u +
               static_cast<uint32_t>(seed >> 32);
        return static_cast<uint32_t>(seed);
    };
    size_t best_count = 0;
    std::vector<std::pair<float, float>> best_prev, best_curr;
    int iterations = 2000;
    for (int it = 0; it < iterations; ++it) {
        const size_t i = random() % n;
        size_t j;
        do {
            j = random() % n;
        } while (i == j);
        const double ux = static_cast<double>(prev[j].first) - prev[i].first;
        const double uy = static_cast<double>(prev[j].second) - prev[i].second;
        const double vx = static_cast<double>(curr[j].first) - curr[i].first;
        const double vy = static_cast<double>(curr[j].second) - curr[i].second;
        const double denominator = ux * ux + uy * uy;
        if (denominator <= 0) continue;
        const double a = (vx * ux + vy * uy) / denominator,
                     b = (vy * ux - vx * uy) / denominator;
        const double tx =
                curr[i].first - a * prev[i].first + b * prev[i].second;
        const double ty =
                curr[i].second - b * prev[i].first - a * prev[i].second;
        std::vector<std::pair<float, float>> pin, cin;
        for (size_t k = 0; k < n; ++k) {
            const double ex =
                    a * prev[k].first - b * prev[k].second + tx - curr[k].first;
            const double ey = b * prev[k].first + a * prev[k].second + ty -
                              curr[k].second;
            if (static_cast<float>(ex * ex + ey * ey) <= 9.f) {
                pin.push_back(prev[k]);
                cin.push_back(curr[k]);
            }
        }
        if (pin.size() > std::max(best_count, size_t(1))) {
            best_count = pin.size();
            best_prev = std::move(pin);
            best_curr = std::move(cin);
            const double inlier_fraction = static_cast<double>(best_count) / n;
            const double probability = 1 - inlier_fraction * inlier_fraction;
            if (probability < std::numeric_limits<double>::min())
                iterations = 0;
            else {
                const double limit = std::log(.01) / std::log(probability);
                if (limit < iterations)
                    iterations = static_cast<int>(std::lrint(limit));
            }
        }
    }
    if (best_count >= 2) fit_similarity(best_prev, best_curr, H);
}

/*********************************************************************
 * Software License Agreement (BSD License)
 *
 *  Copyright (c) 2009, Willow Garage, Inc.
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the Willow Garage nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *********************************************************************/

/** Authors: Ethan Rublee, Vincent Rabaud, Gary Bradski */

static constexpr int kOrbPattern[256 * 4] = {
        8,   -3,  9,   5 /*mean (0), correlation (0)*/,
        4,   2,   7,   -12 /*mean (1.12461e-05), correlation (0.0437584)*/,
        -11, 9,   -8,  2 /*mean (3.37382e-05), correlation (0.0617409)*/,
        7,   -12, 12,  -13 /*mean (5.62303e-05), correlation (0.0636977)*/,
        2,   -13, 2,   12 /*mean (0.000134953), correlation (0.085099)*/,
        1,   -7,  1,   6 /*mean (0.000528565), correlation (0.0857175)*/,
        -2,  -10, -2,  -4 /*mean (0.0188821), correlation (0.0985774)*/,
        -13, -13, -11, -8 /*mean (0.0363135), correlation (0.0899616)*/,
        -13, -3,  -12, -9 /*mean (0.121806), correlation (0.099849)*/,
        10,  4,   11,  9 /*mean (0.122065), correlation (0.093285)*/,
        -13, -8,  -8,  -9 /*mean (0.162787), correlation (0.0942748)*/,
        -11, 7,   -9,  12 /*mean (0.21561), correlation (0.0974438)*/,
        7,   7,   12,  6 /*mean (0.160583), correlation (0.130064)*/,
        -4,  -5,  -3,  0 /*mean (0.228171), correlation (0.132998)*/,
        -13, 2,   -12, -3 /*mean (0.00997526), correlation (0.145926)*/,
        -9,  0,   -7,  5 /*mean (0.198234), correlation (0.143636)*/,
        12,  -6,  12,  -1 /*mean (0.0676226), correlation (0.16689)*/,
        -3,  6,   -2,  12 /*mean (0.166847), correlation (0.171682)*/,
        -6,  -13, -4,  -8 /*mean (0.101215), correlation (0.179716)*/,
        11,  -13, 12,  -8 /*mean (0.200641), correlation (0.192279)*/,
        4,   7,   5,   1 /*mean (0.205106), correlation (0.186848)*/,
        5,   -3,  10,  -3 /*mean (0.234908), correlation (0.192319)*/,
        3,   -7,  6,   12 /*mean (0.0709964), correlation (0.210872)*/,
        -8,  -7,  -6,  -2 /*mean (0.0939834), correlation (0.212589)*/,
        -2,  11,  -1,  -10 /*mean (0.127778), correlation (0.20866)*/,
        -13, 12,  -8,  10 /*mean (0.14783), correlation (0.206356)*/,
        -7,  3,   -5,  -3 /*mean (0.182141), correlation (0.198942)*/,
        -4,  2,   -3,  7 /*mean (0.188237), correlation (0.21384)*/,
        -10, -12, -6,  11 /*mean (0.14865), correlation (0.23571)*/,
        5,   -12, 6,   -7 /*mean (0.222312), correlation (0.23324)*/,
        5,   -6,  7,   -1 /*mean (0.229082), correlation (0.23389)*/,
        1,   0,   4,   -5 /*mean (0.241577), correlation (0.215286)*/,
        9,   11,  11,  -13 /*mean (0.00338507), correlation (0.251373)*/,
        4,   7,   4,   12 /*mean (0.131005), correlation (0.257622)*/,
        2,   -1,  4,   4 /*mean (0.152755), correlation (0.255205)*/,
        -4,  -12, -2,  7 /*mean (0.182771), correlation (0.244867)*/,
        -8,  -5,  -7,  -10 /*mean (0.186898), correlation (0.23901)*/,
        4,   11,  9,   12 /*mean (0.226226), correlation (0.258255)*/,
        0,   -8,  1,   -13 /*mean (0.0897886), correlation (0.274827)*/,
        -13, -2,  -8,  2 /*mean (0.148774), correlation (0.28065)*/,
        -3,  -2,  -2,  3 /*mean (0.153048), correlation (0.283063)*/,
        -6,  9,   -4,  -9 /*mean (0.169523), correlation (0.278248)*/,
        8,   12,  10,  7 /*mean (0.225337), correlation (0.282851)*/,
        0,   9,   1,   3 /*mean (0.226687), correlation (0.278734)*/,
        7,   -5,  11,  -10 /*mean (0.00693882), correlation (0.305161)*/,
        -13, -6,  -11, 0 /*mean (0.0227283), correlation (0.300181)*/,
        10,  7,   12,  1 /*mean (0.125517), correlation (0.31089)*/,
        -6,  -3,  -6,  12 /*mean (0.131748), correlation (0.312779)*/,
        10,  -9,  12,  -4 /*mean (0.144827), correlation (0.292797)*/,
        -13, 8,   -8,  -12 /*mean (0.149202), correlation (0.308918)*/,
        -13, 0,   -8,  -4 /*mean (0.160909), correlation (0.310013)*/,
        3,   3,   7,   8 /*mean (0.177755), correlation (0.309394)*/,
        5,   7,   10,  -7 /*mean (0.212337), correlation (0.310315)*/,
        -1,  7,   1,   -12 /*mean (0.214429), correlation (0.311933)*/,
        3,   -10, 5,   6 /*mean (0.235807), correlation (0.313104)*/,
        2,   -4,  3,   -10 /*mean (0.00494827), correlation (0.344948)*/,
        -13, 0,   -13, 5 /*mean (0.0549145), correlation (0.344675)*/,
        -13, -7,  -12, 12 /*mean (0.103385), correlation (0.342715)*/,
        -13, 3,   -11, 8 /*mean (0.134222), correlation (0.322922)*/,
        -7,  12,  -4,  7 /*mean (0.153284), correlation (0.337061)*/,
        6,   -10, 12,  8 /*mean (0.154881), correlation (0.329257)*/,
        -9,  -1,  -7,  -6 /*mean (0.200967), correlation (0.33312)*/,
        -2,  -5,  0,   12 /*mean (0.201518), correlation (0.340635)*/,
        -12, 5,   -7,  5 /*mean (0.207805), correlation (0.335631)*/,
        3,   -10, 8,   -13 /*mean (0.224438), correlation (0.34504)*/,
        -7,  -7,  -4,  5 /*mean (0.239361), correlation (0.338053)*/,
        -3,  -2,  -1,  -7 /*mean (0.240744), correlation (0.344322)*/,
        2,   9,   5,   -11 /*mean (0.242949), correlation (0.34145)*/,
        -11, -13, -5,  -13 /*mean (0.244028), correlation (0.336861)*/,
        -1,  6,   0,   -1 /*mean (0.247571), correlation (0.343684)*/,
        5,   -3,  5,   2 /*mean (0.000697256), correlation (0.357265)*/,
        -4,  -13, -4,  12 /*mean (0.00213675), correlation (0.373827)*/,
        -9,  -6,  -9,  6 /*mean (0.0126856), correlation (0.373938)*/,
        -12, -10, -8,  -4 /*mean (0.0152497), correlation (0.364237)*/,
        10,  2,   12,  -3 /*mean (0.0299933), correlation (0.345292)*/,
        7,   12,  12,  12 /*mean (0.0307242), correlation (0.366299)*/,
        -7,  -13, -6,  5 /*mean (0.0534975), correlation (0.368357)*/,
        -4,  9,   -3,  4 /*mean (0.099865), correlation (0.372276)*/,
        7,   -1,  12,  2 /*mean (0.117083), correlation (0.364529)*/,
        -7,  6,   -5,  1 /*mean (0.126125), correlation (0.369606)*/,
        -13, 11,  -12, 5 /*mean (0.130364), correlation (0.358502)*/,
        -3,  7,   -2,  -6 /*mean (0.131691), correlation (0.375531)*/,
        7,   -8,  12,  -7 /*mean (0.160166), correlation (0.379508)*/,
        -13, -7,  -11, -12 /*mean (0.167848), correlation (0.353343)*/,
        1,   -3,  12,  12 /*mean (0.183378), correlation (0.371916)*/,
        2,   -6,  3,   0 /*mean (0.228711), correlation (0.371761)*/,
        -4,  3,   -2,  -13 /*mean (0.247211), correlation (0.364063)*/,
        -1,  -13, 1,   9 /*mean (0.249325), correlation (0.378139)*/,
        7,   1,   8,   -6 /*mean (0.000652272), correlation (0.411682)*/,
        1,   -1,  3,   12 /*mean (0.00248538), correlation (0.392988)*/,
        9,   1,   12,  6 /*mean (0.0206815), correlation (0.386106)*/,
        -1,  -9,  -1,  3 /*mean (0.0364485), correlation (0.410752)*/,
        -13, -13, -10, 5 /*mean (0.0376068), correlation (0.398374)*/,
        7,   7,   10,  12 /*mean (0.0424202), correlation (0.405663)*/,
        12,  -5,  12,  9 /*mean (0.0942645), correlation (0.410422)*/,
        6,   3,   7,   11 /*mean (0.1074), correlation (0.413224)*/,
        5,   -13, 6,   10 /*mean (0.109256), correlation (0.408646)*/,
        2,   -12, 2,   3 /*mean (0.131691), correlation (0.416076)*/,
        3,   8,   4,   -6 /*mean (0.165081), correlation (0.417569)*/,
        2,   6,   12,  -13 /*mean (0.171874), correlation (0.408471)*/,
        9,   -12, 10,  3 /*mean (0.175146), correlation (0.41296)*/,
        -8,  4,   -7,  9 /*mean (0.183682), correlation (0.402956)*/,
        -11, 12,  -4,  -6 /*mean (0.184672), correlation (0.416125)*/,
        1,   12,  2,   -8 /*mean (0.191487), correlation (0.386696)*/,
        6,   -9,  7,   -4 /*mean (0.192668), correlation (0.394771)*/,
        2,   3,   3,   -2 /*mean (0.200157), correlation (0.408303)*/,
        6,   3,   11,  0 /*mean (0.204588), correlation (0.411762)*/,
        3,   -3,  8,   -8 /*mean (0.205904), correlation (0.416294)*/,
        7,   8,   9,   3 /*mean (0.213237), correlation (0.409306)*/,
        -11, -5,  -6,  -4 /*mean (0.243444), correlation (0.395069)*/,
        -10, 11,  -5,  10 /*mean (0.247672), correlation (0.413392)*/,
        -5,  -8,  -3,  12 /*mean (0.24774), correlation (0.411416)*/,
        -10, 5,   -9,  0 /*mean (0.00213675), correlation (0.454003)*/,
        8,   -1,  12,  -6 /*mean (0.0293635), correlation (0.455368)*/,
        4,   -6,  6,   -11 /*mean (0.0404971), correlation (0.457393)*/,
        -10, 12,  -8,  7 /*mean (0.0481107), correlation (0.448364)*/,
        4,   -2,  6,   7 /*mean (0.050641), correlation (0.455019)*/,
        -2,  0,   -2,  12 /*mean (0.0525978), correlation (0.44338)*/,
        -5,  -8,  -5,  2 /*mean (0.0629667), correlation (0.457096)*/,
        7,   -6,  10,  12 /*mean (0.0653846), correlation (0.445623)*/,
        -9,  -13, -8,  -8 /*mean (0.0858749), correlation (0.449789)*/,
        -5,  -13, -5,  -2 /*mean (0.122402), correlation (0.450201)*/,
        8,   -8,  9,   -13 /*mean (0.125416), correlation (0.453224)*/,
        -9,  -11, -9,  0 /*mean (0.130128), correlation (0.458724)*/,
        1,   -8,  1,   -2 /*mean (0.132467), correlation (0.440133)*/,
        7,   -4,  9,   1 /*mean (0.132692), correlation (0.454)*/,
        -2,  1,   -1,  -4 /*mean (0.135695), correlation (0.455739)*/,
        11,  -6,  12,  -11 /*mean (0.142904), correlation (0.446114)*/,
        -12, -9,  -6,  4 /*mean (0.146165), correlation (0.451473)*/,
        3,   7,   7,   12 /*mean (0.147627), correlation (0.456643)*/,
        5,   5,   10,  8 /*mean (0.152901), correlation (0.455036)*/,
        0,   -4,  2,   8 /*mean (0.167083), correlation (0.459315)*/,
        -9,  12,  -5,  -13 /*mean (0.173234), correlation (0.454706)*/,
        0,   7,   2,   12 /*mean (0.18312), correlation (0.433855)*/,
        -1,  2,   1,   7 /*mean (0.185504), correlation (0.443838)*/,
        5,   11,  7,   -9 /*mean (0.185706), correlation (0.451123)*/,
        3,   5,   6,   -8 /*mean (0.188968), correlation (0.455808)*/,
        -13, -4,  -8,  9 /*mean (0.191667), correlation (0.459128)*/,
        -5,  9,   -3,  -3 /*mean (0.193196), correlation (0.458364)*/,
        -4,  -7,  -3,  -12 /*mean (0.196536), correlation (0.455782)*/,
        6,   5,   8,   0 /*mean (0.1972), correlation (0.450481)*/,
        -7,  6,   -6,  12 /*mean (0.199438), correlation (0.458156)*/,
        -13, 6,   -5,  -2 /*mean (0.211224), correlation (0.449548)*/,
        1,   -10, 3,   10 /*mean (0.211718), correlation (0.440606)*/,
        4,   1,   8,   -4 /*mean (0.213034), correlation (0.443177)*/,
        -2,  -2,  2,   -13 /*mean (0.234334), correlation (0.455304)*/,
        2,   -12, 12,  12 /*mean (0.235684), correlation (0.443436)*/,
        -2,  -13, 0,   -6 /*mean (0.237674), correlation (0.452525)*/,
        4,   1,   9,   3 /*mean (0.23962), correlation (0.444824)*/,
        -6,  -10, -3,  -5 /*mean (0.248459), correlation (0.439621)*/,
        -3,  -13, -1,  1 /*mean (0.249505), correlation (0.456666)*/,
        7,   5,   12,  -11 /*mean (0.00119208), correlation (0.495466)*/,
        4,   -2,  5,   -7 /*mean (0.00372245), correlation (0.484214)*/,
        -13, 9,   -9,  -5 /*mean (0.00741116), correlation (0.499854)*/,
        7,   1,   8,   6 /*mean (0.0208952), correlation (0.499773)*/,
        7,   -8,  7,   6 /*mean (0.0220085), correlation (0.501609)*/,
        -7,  -4,  -7,  1 /*mean (0.0233806), correlation (0.496568)*/,
        -8,  11,  -7,  -8 /*mean (0.0236505), correlation (0.489719)*/,
        -13, 6,   -12, -8 /*mean (0.0268781), correlation (0.503487)*/,
        2,   4,   3,   9 /*mean (0.0323324), correlation (0.501938)*/,
        10,  -5,  12,  3 /*mean (0.0399235), correlation (0.494029)*/,
        -6,  -5,  -6,  7 /*mean (0.0420153), correlation (0.486579)*/,
        8,   -3,  9,   -8 /*mean (0.0548021), correlation (0.484237)*/,
        2,   -12, 2,   8 /*mean (0.0616622), correlation (0.496642)*/,
        -11, -2,  -10, 3 /*mean (0.0627755), correlation (0.498563)*/,
        -12, -13, -7,  -9 /*mean (0.0829622), correlation (0.495491)*/,
        -11, 0,   -10, -5 /*mean (0.0843342), correlation (0.487146)*/,
        5,   -3,  11,  8 /*mean (0.0929937), correlation (0.502315)*/,
        -2,  -13, -1,  12 /*mean (0.113327), correlation (0.48941)*/,
        -1,  -8,  0,   9 /*mean (0.132119), correlation (0.467268)*/,
        -13, -11, -12, -5 /*mean (0.136269), correlation (0.498771)*/,
        -10, -2,  -10, 11 /*mean (0.142173), correlation (0.498714)*/,
        -3,  9,   -2,  -13 /*mean (0.144141), correlation (0.491973)*/,
        2,   -3,  3,   2 /*mean (0.14892), correlation (0.500782)*/,
        -9,  -13, -4,  0 /*mean (0.150371), correlation (0.498211)*/,
        -4,  6,   -3,  -10 /*mean (0.152159), correlation (0.495547)*/,
        -4,  12,  -2,  -7 /*mean (0.156152), correlation (0.496925)*/,
        -6,  -11, -4,  9 /*mean (0.15749), correlation (0.499222)*/,
        6,   -3,  6,   11 /*mean (0.159211), correlation (0.503821)*/,
        -13, 11,  -5,  5 /*mean (0.162427), correlation (0.501907)*/,
        11,  11,  12,  6 /*mean (0.16652), correlation (0.497632)*/,
        7,   -5,  12,  -2 /*mean (0.169141), correlation (0.484474)*/,
        -1,  12,  0,   7 /*mean (0.169456), correlation (0.495339)*/,
        -4,  -8,  -3,  -2 /*mean (0.171457), correlation (0.487251)*/,
        -7,  1,   -6,  7 /*mean (0.175), correlation (0.500024)*/,
        -13, -12, -8,  -13 /*mean (0.175866), correlation (0.497523)*/,
        -7,  -2,  -6,  -8 /*mean (0.178273), correlation (0.501854)*/,
        -8,  5,   -6,  -9 /*mean (0.181107), correlation (0.494888)*/,
        -5,  -1,  -4,  5 /*mean (0.190227), correlation (0.482557)*/,
        -13, 7,   -8,  10 /*mean (0.196739), correlation (0.496503)*/,
        1,   5,   5,   -13 /*mean (0.19973), correlation (0.499759)*/,
        1,   0,   10,  -13 /*mean (0.204465), correlation (0.49873)*/,
        9,   12,  10,  -1 /*mean (0.209334), correlation (0.49063)*/,
        5,   -8,  10,  -9 /*mean (0.211134), correlation (0.503011)*/,
        -1,  11,  1,   -13 /*mean (0.212), correlation (0.499414)*/,
        -9,  -3,  -6,  2 /*mean (0.212168), correlation (0.480739)*/,
        -1,  -10, 1,   12 /*mean (0.212731), correlation (0.502523)*/,
        -13, 1,   -8,  -10 /*mean (0.21327), correlation (0.489786)*/,
        8,   -11, 10,  -6 /*mean (0.214159), correlation (0.488246)*/,
        2,   -13, 3,   -6 /*mean (0.216993), correlation (0.50287)*/,
        7,   -13, 12,  -9 /*mean (0.223639), correlation (0.470502)*/,
        -10, -10, -5,  -7 /*mean (0.224089), correlation (0.500852)*/,
        -10, -8,  -8,  -13 /*mean (0.228666), correlation (0.502629)*/,
        4,   -6,  8,   5 /*mean (0.22906), correlation (0.498305)*/,
        3,   12,  8,   -13 /*mean (0.233378), correlation (0.503825)*/,
        -4,  2,   -3,  -3 /*mean (0.234323), correlation (0.476692)*/,
        5,   -13, 10,  -12 /*mean (0.236392), correlation (0.475462)*/,
        4,   -13, 5,   -1 /*mean (0.236842), correlation (0.504132)*/,
        -9,  9,   -4,  3 /*mean (0.236977), correlation (0.497739)*/,
        0,   3,   3,   -9 /*mean (0.24314), correlation (0.499398)*/,
        -12, 1,   -6,  1 /*mean (0.243297), correlation (0.489447)*/,
        3,   2,   4,   -8 /*mean (0.00155196), correlation (0.553496)*/,
        -10, -10, -10, 9 /*mean (0.00239541), correlation (0.54297)*/,
        8,   -13, 12,  12 /*mean (0.0034413), correlation (0.544361)*/,
        -8,  -12, -6,  -5 /*mean (0.003565), correlation (0.551225)*/,
        2,   2,   3,   7 /*mean (0.00835583), correlation (0.55285)*/,
        10,  6,   11,  -8 /*mean (0.00885065), correlation (0.540913)*/,
        6,   8,   8,   -12 /*mean (0.0101552), correlation (0.551085)*/,
        -7,  10,  -6,  5 /*mean (0.0102227), correlation (0.533635)*/,
        -3,  -9,  -3,  9 /*mean (0.0110211), correlation (0.543121)*/,
        -1,  -13, -1,  5 /*mean (0.0113473), correlation (0.550173)*/,
        -3,  -7,  -3,  4 /*mean (0.0140913), correlation (0.554774)*/,
        -8,  -2,  -8,  3 /*mean (0.017049), correlation (0.55461)*/,
        4,   2,   12,  12 /*mean (0.01778), correlation (0.546921)*/,
        2,   -5,  3,   11 /*mean (0.0224022), correlation (0.549667)*/,
        6,   -9,  11,  -13 /*mean (0.029161), correlation (0.546295)*/,
        3,   -1,  7,   12 /*mean (0.0303081), correlation (0.548599)*/,
        11,  -1,  12,  4 /*mean (0.0355151), correlation (0.523943)*/,
        -3,  0,   -3,  6 /*mean (0.0417904), correlation (0.543395)*/,
        4,   -11, 4,   12 /*mean (0.0487292), correlation (0.542818)*/,
        2,   -4,  2,   1 /*mean (0.0575124), correlation (0.554888)*/,
        -10, -6,  -8,  1 /*mean (0.0594242), correlation (0.544026)*/,
        -13, 7,   -11, 1 /*mean (0.0597391), correlation (0.550524)*/,
        -13, 12,  -11, -13 /*mean (0.0608974), correlation (0.55383)*/,
        6,   0,   11,  -13 /*mean (0.065126), correlation (0.552006)*/,
        0,   -1,  1,   4 /*mean (0.074224), correlation (0.546372)*/,
        -13, 3,   -9,  -2 /*mean (0.0808592), correlation (0.554875)*/,
        -9,  8,   -6,  -3 /*mean (0.0883378), correlation (0.551178)*/,
        -13, -6,  -8,  -2 /*mean (0.0901035), correlation (0.548446)*/,
        5,   -9,  8,   10 /*mean (0.0949843), correlation (0.554694)*/,
        2,   7,   3,   -9 /*mean (0.0994152), correlation (0.550979)*/,
        -1,  -6,  -1,  -1 /*mean (0.10045), correlation (0.552714)*/,
        9,   5,   11,  -2 /*mean (0.100686), correlation (0.552594)*/,
        11,  -3,  12,  -8 /*mean (0.101091), correlation (0.532394)*/,
        3,   0,   3,   5 /*mean (0.101147), correlation (0.525576)*/,
        -1,  4,   0,   10 /*mean (0.105263), correlation (0.531498)*/,
        3,   -6,  4,   5 /*mean (0.110785), correlation (0.540491)*/,
        -13, 0,   -10, 5 /*mean (0.112798), correlation (0.536582)*/,
        5,   8,   12,  11 /*mean (0.114181), correlation (0.555793)*/,
        8,   9,   9,   -6 /*mean (0.117431), correlation (0.553763)*/,
        7,   -4,  8,   -12 /*mean (0.118522), correlation (0.553452)*/,
        -10, 4,   -10, 9 /*mean (0.12094), correlation (0.554785)*/,
        7,   3,   12,  4 /*mean (0.122582), correlation (0.555825)*/,
        9,   -7,  10,  -2 /*mean (0.124978), correlation (0.549846)*/,
        7,   0,   12,  -2 /*mean (0.127002), correlation (0.537452)*/,
        -1,  -6,  0,   -11 /*mean (0.127148), correlation (0.547401)*/
};
// Separable Gaussian filtering, preserving the quantized gray image boundary.
GrayImage gaussian_gray(const GrayImage& image,
                        int radius,
                        double sigma,
                        bool fixed_point = true) {
    std::vector<double> kernel(2 * radius + 1);
    double total = 0;
    for (int i = -radius; i <= radius; ++i)
        total += (kernel[i + radius] = std::exp(-i * i / (2 * sigma * sigma)));
    for (auto& v : kernel) v /= total;
    if (!fixed_point) {
        std::vector<float> temp(image.px.size());
        GrayImage result{image.w, image.h,
                         std::vector<uint8_t>(image.px.size())};
        auto convolve = [&](const auto& pixel) {
            float value = static_cast<float>(kernel[radius]) * pixel(0);
            for (int k = 1; k <= radius; ++k)
                value += static_cast<float>(kernel[radius + k]) *
                         (pixel(-k) + pixel(k));
            return value;
        };
        for (int y = 0; y < image.h; ++y)
            for (int x = 0; x < image.w; ++x)
                temp[static_cast<size_t>(y) * image.w + x] = convolve(
                        [&](int k) { return gray_pixel(image, x + k, y); });
        for (int y = 0; y < image.h; ++y)
            for (int x = 0; x < image.w; ++x) {
                const float value = convolve([&](int k) {
                    return temp[static_cast<size_t>(
                                        reflect101(y + k, image.h)) *
                                        image.w +
                                x];
                });
                result.px[static_cast<size_t>(y) * image.w + x] =
                        static_cast<uint8_t>(std::clamp(
                                static_cast<int>(std::lrint(value)), 0, 255));
            }
        return result;
    }
    std::vector<int> fixed(kernel.size());
    int sum = 0;
    double remainder = 0;
    for (int i = 0; i < radius; ++i) {
        const double adjusted = kernel[i] * 256 + remainder;
        fixed[i] = fixed[2 * radius - i] =
                static_cast<int>(std::lrint(adjusted));
        remainder = adjusted - fixed[i];
        sum += 2 * fixed[i];
    }
    fixed[radius] = 256 - sum;
    GrayImage result{image.w, image.h, std::vector<uint8_t>(image.px.size())};
    std::vector<int> horizontal(image.px.size());
    for (int y = 0; y < image.h; ++y)
        for (int x = 0; x < image.w; ++x) {
            int v = 0;
            for (int k = -radius; k <= radius; ++k)
                v += fixed[k + radius] * gray_pixel(image, x + k, y);
            horizontal[static_cast<size_t>(y) * image.w + x] = v;
        }
    for (int y = 0; y < image.h; ++y)
        for (int x = 0; x < image.w; ++x) {
            int v = 0;
            for (int k = -radius; k <= radius; ++k)
                v += fixed[k + radius] *
                     horizontal[static_cast<size_t>(
                                        reflect101(y + k, image.h)) *
                                        image.w +
                                x];
            result.px[static_cast<size_t>(y) * image.w + x] =
                    static_cast<uint8_t>((v + 32768) >> 16);
        }
    return result;
}
struct GmcFeature {
    float x = 0, y = 0, scale = 0, angle = 0;
    std::vector<float> descriptor;
};

std::vector<GmcFeature> orb_features(const GrayImage& image,
                                     const std::vector<uint8_t>& mask) {
    constexpr int ring[16][2] = {{0, 3},  {1, 3},   {2, 2},   {3, 1},
                                 {3, 0},  {3, -1},  {2, -2},  {1, -3},
                                 {0, -3}, {-1, -3}, {-2, -2}, {-3, -1},
                                 {-3, 0}, {-3, 1},  {-2, 2},  {-1, 3}};
    std::vector<int> response(image.px.size());
    for (int y = 3; y < image.h - 3; ++y)
        for (int x = 3; x < image.w - 3; ++x) {
            const int center = image.px[static_cast<size_t>(y) * image.w + x];
            int best = 0;
            for (int start = 0; start < 16; ++start) {
                int bright = 255, dark = 255;
                for (int k = 0; k < 9; ++k) {
                    const auto& offset = ring[(start + k) % 16];
                    const int diff =
                            gray_pixel(image, x + offset[0], y + offset[1]) -
                            center;
                    bright = std::min(bright, diff);
                    dark = std::min(dark, -diff);
                }
                best = std::max({best, bright - 1, dark - 1});
            }
            if (best >= 20)
                response[static_cast<size_t>(y) * image.w + x] = best;
        }
    // ORB filters its padded pyramid ROI using floating coefficients. The
    // standalone uint8 fixed-point Gaussian has different rounding here.
    const auto smooth = gaussian_gray(image, 3, 2, false);
    const float angle = -3.14159265358979323846f / 180;
    const float a = std::cos(angle), b = std::sin(angle);
    std::vector<GmcFeature> features;
    // FAST-created keypoints have octave=0 and angle=-1. ORB.compute keeps
    // these supplied values; running ORB's detector/orientation would differ.
    for (int y = 31; y < image.h - 31; ++y)
        for (int x = 31; x < image.w - 31; ++x) {
            const size_t index = static_cast<size_t>(y) * image.w + x;
            const int value = response[index];
            if (!value || !mask[index]) continue;
            bool peak = true;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if ((dx || dy) &&
                        value <=
                                response[static_cast<size_t>(y + dy) * image.w +
                                         x + dx])
                        peak = false;
            if (!peak) continue;
            GmcFeature feature;
            feature.x = x;
            feature.y = y;
            feature.descriptor.resize(32);
            for (int byte = 0; byte < 32; ++byte) {
                int bits = 0;
                for (int bit = 0; bit < 8; ++bit) {
                    const int* pattern = kOrbPattern + 4 * (byte * 8 + bit);
                    const int x0 = static_cast<int>(
                            std::lrint(pattern[0] * a - pattern[1] * b));
                    const int y0 = static_cast<int>(
                            std::lrint(pattern[0] * b + pattern[1] * a));
                    const int x1 = static_cast<int>(
                            std::lrint(pattern[2] * a - pattern[3] * b));
                    const int y1 = static_cast<int>(
                            std::lrint(pattern[2] * b + pattern[3] * a));
                    if (gray_pixel(smooth, x + x0, y + y0) <
                        gray_pixel(smooth, x + x1, y + y1))
                        bits |= 1 << bit;
                }
                feature.descriptor[byte] = static_cast<float>(bits);
            }
            features.push_back(std::move(feature));
        }
    return features;
}

struct FloatImage {
    int w = 0, h = 0;
    std::vector<float> pixels;
    float at(int x, int y) const {
        return pixels[static_cast<size_t>(y) * w + x];
    }
    float border(int x, int y) const {
        return at(reflect101(x, w), reflect101(y, h));
    }
};
FloatImage gaussian_float(const FloatImage& image, double sigma) {
    const int size = static_cast<int>(std::lrint(sigma * 8 + 1)) | 1,
              radius = size / 2;
    std::vector<float> kernel(size);
    double sum = 0;
    for (int i = -radius; i <= radius; ++i)
        sum += std::exp(-i * i / (2 * sigma * sigma));
    for (int i = -radius; i <= radius; ++i)
        kernel[i + radius] = static_cast<float>(
                std::exp(-i * i / (2 * sigma * sigma)) / sum);
    FloatImage temp{image.w, image.h, std::vector<float>(image.pixels.size())},
            out = temp;
    for (int y = 0; y < image.h; ++y)
        for (int x = 0; x < image.w; ++x) {
            float v = 0;
            for (int k = -radius; k <= radius; ++k)
                v += kernel[k + radius] * image.border(x + k, y);
            temp.pixels[static_cast<size_t>(y) * image.w + x] = v;
        }
    for (int y = 0; y < image.h; ++y)
        for (int x = 0; x < image.w; ++x) {
            float v = 0;
            for (int k = -radius; k <= radius; ++k)
                v += kernel[k + radius] * temp.border(x, y + k);
            out.pixels[static_cast<size_t>(y) * image.w + x] = v;
        }
    return out;
}
bool solve_three(const double A[9], const double b[3], double out[3]) {
    double m[3][4];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) m[i][j] = A[i * 3 + j];
        m[i][3] = b[i];
    }
    for (int k = 0; k < 3; ++k) {
        int pivot = k;
        for (int i = k + 1; i < 3; ++i)
            if (std::abs(m[i][k]) > std::abs(m[pivot][k])) pivot = i;
        if (std::abs(m[pivot][k]) < 1e-12) return false;
        for (int j = k; j < 4; ++j) std::swap(m[k][j], m[pivot][j]);
        double d = m[k][k];
        for (int j = k; j < 4; ++j) m[k][j] /= d;
        for (int i = 0; i < 3; ++i)
            if (i != k) {
                d = m[i][k];
                for (int j = k; j < 4; ++j) m[i][j] -= d * m[k][j];
            }
    }
    for (int i = 0; i < 3; ++i) out[i] = m[i][3];
    return true;
}
float polar_angle(float y, float x) {
    // Seventh-degree minimax angle approximation used by the frozen SIFT
    // reference. Exact atan2 changes orientation bins and correspondence order.
    constexpr float degrees = 180 / 3.14159265358979323846f;
    constexpr float p1 = .9997878412794807f * degrees,
                    p3 = -.3258083974640975f * degrees;
    constexpr float p5 = .1555786518463281f * degrees,
                    p7 = -.04432655554792128f * degrees;
    const float ax = std::abs(x), ay = std::abs(y);
    const float r =
            std::min(ax, ay) /
            (std::max(ax, ay) +
             static_cast<float>(std::numeric_limits<double>::epsilon()));
    const float r2 = r * r;
    float angle = (((p7 * r2 + p5) * r2 + p3) * r2 + p1) * r;
    if (ax < ay) angle = 90 - angle;
    if (x < 0) angle = 180 - angle;
    if (y < 0) angle = 360 - angle;
    return angle;
}
std::vector<GmcFeature> sift_features(const GrayImage& image,
                                      const std::vector<uint8_t>& mask) {
    FloatImage base{image.w * 2, image.h * 2,
                    std::vector<float>(image.px.size() * 4)};
    for (int y = 0; y < base.h; ++y)
        for (int x = 0; x < base.w; ++x) {
            const float sx = (x + .5f) * .5f - .5f, sy = (y + .5f) * .5f - .5f;
            const int ix = static_cast<int>(std::floor(sx)),
                      iy = static_cast<int>(std::floor(sy));
            const float fx = sx - ix, fy = sy - iy;
            auto pixel = [&](int dx, int dy) {
                return image.px[static_cast<size_t>(
                                        std::clamp(iy + dy, 0, image.h - 1)) *
                                        image.w +
                                std::clamp(ix + dx, 0, image.w - 1)];
            };
            base.pixels[static_cast<size_t>(y) * base.w + x] =
                    (pixel(0, 0) * (1 - fx) + pixel(1, 0) * fx) * (1 - fy) +
                    (pixel(0, 1) * (1 - fx) + pixel(1, 1) * fx) * fy;
        }
    base = gaussian_float(base, std::sqrt(1.6 * 1.6 - 1));
    const int octaves = std::max(
            1, static_cast<int>(
                       std::lrint(std::log2(std::min(base.w, base.h)) - 2)) +
                       1);
    std::vector<std::array<FloatImage, 6>> pyramid(octaves);
    std::vector<std::array<FloatImage, 5>> dogs(octaves);
    const double k = std::pow(2., 1. / 3);
    for (int o = 0; o < octaves; ++o) {
        for (int l = 0; l < 6; ++l) {
            auto& dst = pyramid[o][l];
            if (!o && !l)
                dst = base;
            else if (!l) {
                const auto& source = pyramid[o - 1][3];
                dst = {source.w / 2, source.h / 2, {}};
                dst.pixels.resize(static_cast<size_t>(dst.w) * dst.h);
                for (int y = 0; y < dst.h; ++y)
                    for (int x = 0; x < dst.w; ++x)
                        dst.pixels[static_cast<size_t>(y) * dst.w + x] =
                                source.at(x * 2, y * 2);
            } else {
                const double previous = 1.6 * std::pow(k, l - 1);
                dst = gaussian_float(
                        pyramid[o][l - 1],
                        std::sqrt(previous * previous * (k * k - 1)));
            }
        }
        for (int l = 0; l < 5; ++l) {
            dogs[o][l] = pyramid[o][l];
            for (size_t i = 0; i < dogs[o][l].pixels.size(); ++i)
                dogs[o][l].pixels[i] =
                        pyramid[o][l + 1].pixels[i] - pyramid[o][l].pixels[i];
        }
    }
    std::vector<GmcFeature> features;
    for (int o = 0; o < octaves; ++o)
        for (int initial = 1; initial <= 3; ++initial) {
            const auto& dog = dogs[o][initial];
            for (int yy = 5; yy < dog.h - 5; ++yy)
                for (int xx = 5; xx < dog.w - 5; ++xx) {
                    const float value = dog.at(xx, yy);
                    if (std::abs(value) <= std::floor(.5 * .02 / 3 * 255))
                        continue;
                    bool extremum = true;
                    for (int dl = -1; dl <= 1 && extremum; ++dl)
                        for (int dy = -1; dy <= 1 && extremum; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) {
                                if (!dl && !dy && !dx) continue;
                                const float other = dogs[o][initial + dl].at(
                                        xx + dx, yy + dy);
                                if (value > 0 ? value < other : value > other) {
                                    extremum = false;
                                    break;
                                }
                            }
                    if (!extremum) continue;
                    int x = xx, y = yy, l = initial, iteration = 0;
                    double delta[3]{}, gradient[3]{}, H[9]{};
                    for (; iteration < 5; ++iteration) {
                        const auto& d = dogs[o][l];
                        const auto& prev = dogs[o][l - 1];
                        const auto& next = dogs[o][l + 1];
                        const float v = d.at(x, y) * 2;
                        gradient[0] =
                                (d.at(x + 1, y) - d.at(x - 1, y)) * .5f / 255;
                        gradient[1] =
                                (d.at(x, y + 1) - d.at(x, y - 1)) * .5f / 255;
                        gradient[2] =
                                (next.at(x, y) - prev.at(x, y)) * .5f / 255;
                        H[0] = (d.at(x + 1, y) + d.at(x - 1, y) - v) / 255;
                        H[4] = (d.at(x, y + 1) + d.at(x, y - 1) - v) / 255;
                        H[8] = (next.at(x, y) + prev.at(x, y) - v) / 255;
                        H[1] = H[3] =
                                (d.at(x + 1, y + 1) - d.at(x - 1, y + 1) -
                                 d.at(x + 1, y - 1) + d.at(x - 1, y - 1)) *
                                .25f / 255;
                        H[2] = H[6] = (next.at(x + 1, y) - next.at(x - 1, y) -
                                       prev.at(x + 1, y) + prev.at(x - 1, y)) *
                                      .25f / 255;
                        H[5] = H[7] = (next.at(x, y + 1) - next.at(x, y - 1) -
                                       prev.at(x, y + 1) + prev.at(x, y - 1)) *
                                      .25f / 255;
                        if (!solve_three(H, gradient, delta)) {
                            iteration = 5;
                            break;
                        }
                        for (auto& a : delta) a = -a;
                        if (std::abs(delta[0]) < .5 &&
                            std::abs(delta[1]) < .5 && std::abs(delta[2]) < .5)
                            break;
                        if (std::abs(delta[0]) > INT32_MAX / 3. ||
                            std::abs(delta[1]) > INT32_MAX / 3. ||
                            std::abs(delta[2]) > INT32_MAX / 3.) {
                            iteration = 5;
                            break;
                        }
                        x += static_cast<int>(std::lrint(delta[0]));
                        y += static_cast<int>(std::lrint(delta[1]));
                        l += static_cast<int>(std::lrint(delta[2]));
                        if (l < 1 || l > 3 || x < 5 || y < 5 ||
                            x >= dog.w - 5 || y >= dog.h - 5) {
                            iteration = 5;
                            break;
                        }
                    }
                    if (iteration >= 5) continue;
                    const double contrast = dogs[o][l].at(x, y) / 255. +
                                            .5 * (gradient[0] * delta[0] +
                                                  gradient[1] * delta[1] +
                                                  gradient[2] * delta[2]);
                    const double trace = H[0] + H[4],
                                 det = H[0] * H[4] - H[1] * H[1];
                    if (std::abs(contrast) * 3 < .02 || det <= 0 ||
                        trace * trace * 20 >= 21 * 21 * det)
                        continue;
                    const float scale =
                            1.6f * std::pow(2.f, static_cast<float>(
                                                         (l + delta[2]) / 3));
                    const float factor = std::ldexp(.5f, o),
                                cx = static_cast<float>(x + delta[0]) * factor,
                                cy = static_cast<float>(y + delta[1]) * factor;
                    const int maskx = static_cast<int>(std::lrint(cx)),
                              masky = static_cast<int>(std::lrint(cy));
                    if (maskx < 0 || masky < 0 || maskx >= image.w ||
                        masky >= image.h ||
                        !mask[static_cast<size_t>(masky) * image.w + maskx])
                        continue;
                    const auto& gaussian = pyramid[o][l];
                    float histogram[36]{}, smoothed[36]{};
                    const float orientation_sigma = 1.5f * scale;
                    const int radius =
                            static_cast<int>(std::lrint(4.5f * scale));
                    for (int dy = -radius; dy <= radius; ++dy)
                        for (int dx = -radius; dx <= radius; ++dx) {
                            const int px = x + dx, py = y + dy;
                            if (px <= 0 || py <= 0 || px >= gaussian.w - 1 ||
                                py >= gaussian.h - 1)
                                continue;
                            const float gx = gaussian.at(px + 1, py) -
                                             gaussian.at(px - 1, py),
                                        gy = gaussian.at(px, py - 1) -
                                             gaussian.at(px, py + 1);
                            const int bin =
                                    static_cast<int>(std::lrint(
                                            polar_angle(gy, gx) * .1f)) %
                                    36;
                            histogram[bin] += std::exp(-(dx * dx + dy * dy) /
                                                       (2 * orientation_sigma *
                                                        orientation_sigma)) *
                                              std::sqrt(gx * gx + gy * gy);
                        }
                    float peak = 0;
                    for (int b = 0; b < 36; ++b) {
                        smoothed[b] = (histogram[(b + 34) % 36] +
                                       histogram[(b + 2) % 36]) /
                                              16 +
                                      (histogram[(b + 35) % 36] +
                                       histogram[(b + 1) % 36]) /
                                              4 +
                                      histogram[b] * .375f;
                        peak = std::max(peak, smoothed[b]);
                    }
                    for (int b = 0; b < 36; ++b) {
                        const float left = smoothed[(b + 35) % 36],
                                    right = smoothed[(b + 1) % 36];
                        if (smoothed[b] < .8f * peak || smoothed[b] <= left ||
                            smoothed[b] <= right)
                            continue;
                        float bin =
                                b + .5f * (left - right) /
                                            (left - 2 * smoothed[b] + right);
                        if (bin < 0) bin += 36;
                        if (bin >= 36) bin -= 36;
                        float keypoint_angle = 360 - 10 * bin;
                        if (std::abs(keypoint_angle - 360) <
                            std::numeric_limits<float>::epsilon())
                            keypoint_angle = 0;
                        float orientation = 360 - keypoint_angle;
                        if (std::abs(orientation - 360) <
                            std::numeric_limits<float>::epsilon())
                            orientation = 0;
                        const float radians =
                                orientation * 3.14159265358979323846f / 180;
                        const float width = 3 * scale,
                                    co = std::cos(radians) / width,
                                    si = std::sin(radians) / width;
                        const int dcx = static_cast<int>(
                                          std::lrint(x + delta[0])),
                                  dcy = static_cast<int>(
                                          std::lrint(y + delta[1]));
                        const int descriptor_radius = std::min(
                                static_cast<int>(std::lrint(
                                        width * 1.4142135623730951f * 2.5f)),
                                static_cast<int>(std::sqrt(
                                        static_cast<double>(gaussian.w) *
                                                gaussian.w +
                                        static_cast<double>(gaussian.h) *
                                                gaussian.h)));
                        float hist[6 * 6 * 10]{};
                        for (int dy = -descriptor_radius;
                             dy <= descriptor_radius; ++dy)
                            for (int dx = -descriptor_radius;
                                 dx <= descriptor_radius; ++dx) {
                                const float col = dx * co - dy * si,
                                            row = dx * si + dy * co,
                                            rb = row + 1.5f, cb = col + 1.5f;
                                const int px = dcx + dx, py = dcy + dy;
                                if (rb <= -1 || rb >= 4 || cb <= -1 ||
                                    cb >= 4 || px <= 0 || py <= 0 ||
                                    px >= gaussian.w - 1 ||
                                    py >= gaussian.h - 1)
                                    continue;
                                const float gx = gaussian.at(px + 1, py) -
                                                 gaussian.at(px - 1, py),
                                            gy = gaussian.at(px, py - 1) -
                                                 gaussian.at(px, py + 1);
                                const float ob =
                                        (polar_angle(gy, gx) - orientation) /
                                        45;
                                const int ri = static_cast<int>(std::floor(rb)),
                                          ci = static_cast<int>(std::floor(cb)),
                                          oi = static_cast<int>(std::floor(ob));
                                const float rf = rb - ri, cf = cb - ci,
                                            of = ob - oi;
                                const float magnitude =
                                        std::exp(-(col * col + row * row) / 8) *
                                        std::sqrt(gx * gx + gy * gy);
                                for (int dr = 0; dr < 2; ++dr)
                                    for (int dc = 0; dc < 2; ++dc)
                                        for (int db = 0; db < 2; ++db) {
                                            const int bin =
                                                    ((oi + db) % 8 + 8) % 8;
                                            hist[((ri + dr + 1) * 6 + ci + dc +
                                                  1) * 10 +
                                                 bin] += magnitude *
                                                         (dr ? rf : 1 - rf) *
                                                         (dc ? cf : 1 - cf) *
                                                         (db ? of : 1 - of);
                                        }
                            }
                        GmcFeature feature;
                        feature.x = cx;
                        feature.y = cy;
                        feature.scale = scale * factor;
                        feature.angle = keypoint_angle;
                        feature.descriptor.resize(128);
                        double norm = 0;
                        for (int row = 0; row < 4; ++row)
                            for (int col = 0; col < 4; ++col)
                                for (int bin = 0; bin < 8; ++bin) {
                                    const float v = hist[((row + 1) * 6 + col +
                                                          1) * 10 +
                                                         bin];
                                    feature.descriptor[(row * 4 + col) * 8 +
                                                       bin] = v;
                                    norm += v * v;
                                }
                        const float threshold =
                                static_cast<float>(std::sqrt(norm) * .2);
                        norm = 0;
                        for (float& v : feature.descriptor) {
                            v = std::min(v, threshold);
                            norm += v * v;
                        }
                        const float normalization = static_cast<float>(
                                512 /
                                std::max(std::sqrt(norm),
                                         static_cast<double>(
                                                 std::numeric_limits<
                                                         float>::epsilon())));
                        for (float& v : feature.descriptor)
                            v = static_cast<float>(std::clamp(
                                    static_cast<int>(
                                            std::lrint(v * normalization)),
                                    0, 255));
                        features.push_back(std::move(feature));
                    }
                }
        }
    std::stable_sort(features.begin(), features.end(),
                     [](const GmcFeature& a, const GmcFeature& b) {
                         if (a.x != b.x) return a.x < b.x;
                         if (a.y != b.y) return a.y < b.y;
                         if (a.scale != b.scale) return a.scale > b.scale;
                         return a.angle < b.angle;
                     });
    features.erase(std::unique(features.begin(), features.end(),
                               [](const GmcFeature& a, const GmcFeature& b) {
                                   return a.x == b.x && a.y == b.y &&
                                          a.scale == b.scale &&
                                          a.angle == b.angle;
                               }),
                   features.end());
    return features;
}

// Enhanced correlation coefficient, Euclidean (angle,tx,ty) update. Native
// float images use the original 1/32-pixel bilinear interpolation grid.
bool ecc_transform(const GrayImage& target,
                   const GrayImage& source,
                   float H[6]) {
    if (target.w != source.w || target.h != source.h || target.w < 3 ||
        target.h < 3)
        return false;
    const size_t count = source.px.size();
    std::vector<float> gx(count), gy(count), warped(count), wx(count),
            wy(count);
    std::vector<uint8_t> mask(count);
    for (int y = 0; y < source.h; ++y)
        for (int x = 0; x < source.w; ++x) {
            const size_t i = static_cast<size_t>(y) * source.w + x;
            gx[i] = .5f * (gray_pixel(source, x + 1, y) -
                           gray_pixel(source, x - 1, y));
            gy[i] = .5f * (gray_pixel(source, x, y + 1) -
                           gray_pixel(source, x, y - 1));
        }
    auto sample = [&](const auto& values, int x, int y, int fx, int fy) {
        float sum = 0;
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx)
                if (x + dx >= 0 && x + dx < source.w && y + dy >= 0 &&
                    y + dy < source.h)
                    sum += values[static_cast<size_t>(y + dy) * source.w + x +
                                  dx] *
                           ((dx ? fx : 32 - fx) * (dy ? fy : 32 - fy) / 1024.f);
        return sum;
    };
    auto solve = [](const double A[9], const double b[3], double out[3]) {
        double m[3][4];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) m[i][j] = A[i * 3 + j];
            m[i][3] = b[i];
        }
        for (int k = 0; k < 3; ++k) {
            int pivot = k;
            for (int i = k + 1; i < 3; ++i)
                if (std::abs(m[i][k]) > std::abs(m[pivot][k])) pivot = i;
            if (std::abs(m[pivot][k]) < 1e-12) return false;
            for (int j = k; j < 4; ++j) std::swap(m[k][j], m[pivot][j]);
            double d = m[k][k];
            for (int j = k; j < 4; ++j) m[k][j] /= d;
            for (int i = 0; i < 3; ++i)
                if (i != k) {
                    d = m[i][k];
                    for (int j = k; j < 4; ++j) m[i][j] -= d * m[k][j];
                }
        }
        for (int i = 0; i < 3; ++i) out[i] = m[i][3];
        return true;
    };
    double rho = -1, last = -1e-6;
    for (int iteration = 0; iteration < 5000 && std::abs(rho - last) >= 1e-6;
         ++iteration) {
        double mt = 0, ms = 0;
        size_t valid = 0;
        for (int y = 0; y < source.h; ++y)
            for (int x = 0; x < source.w; ++x) {
                const size_t i = static_cast<size_t>(y) * source.w + x;
                // The affine sampler rounds the row and column contributions
                // separately on a 10-bit grid before its 5-bit interpolation
                // map.
                const int ax = static_cast<int>(
                        std::lrint(static_cast<double>(H[0]) * x * 1024));
                const int ay = static_cast<int>(
                        std::lrint(static_cast<double>(H[3]) * x * 1024));
                const int bx = static_cast<int>(std::lrint(
                        (static_cast<double>(H[1]) * y + H[2]) * 1024));
                const int by = static_cast<int>(std::lrint(
                        (static_cast<double>(H[4]) * y + H[5]) * 1024));
                const int qx = (ax + bx + 16) >> 5, qy = (ay + by + 16) >> 5;
                const int ix = qx >> 5, iy = qy >> 5, fx = qx & 31,
                          fy = qy & 31;
                const int nx = (ax + bx + 512) >> 10,
                          ny = (ay + by + 512) >> 10;
                mask[i] = nx >= 0 && nx < source.w && ny >= 0 && ny < source.h;
                warped[i] = sample(source.px, ix, iy, fx, fy);
                wx[i] = sample(gx, ix, iy, fx, fy);
                wy[i] = sample(gy, ix, iy, fx, fy);
                if (mask[i]) {
                    mt += target.px[i];
                    ms += warped[i];
                    ++valid;
                }
            }
        if (valid < 3) return false;
        mt /= valid;
        ms /= valid;
        double A[9]{}, ip[3]{}, tp[3]{}, correlation = 0, tnorm = 0, snorm = 0;
        for (int y = 0; y < source.h; ++y)
            for (int x = 0; x < source.w; ++x) {
                size_t i = static_cast<size_t>(y) * source.w + x;
                if (!mask[i]) continue;
                const float t = target.px[i] - static_cast<float>(mt),
                            s = warped[i] - static_cast<float>(ms);
                const float j[3] = {wx[i] * (-H[3] * x - H[0] * y) +
                                            wy[i] * (H[0] * x - H[3] * y),
                                    wx[i], wy[i]};
                correlation += t * s;
                tnorm += t * t;
                snorm += s * s;
                for (int a = 0; a < 3; ++a) {
                    ip[a] += j[a] * s;
                    tp[a] += j[a] * t;
                    for (int b = 0; b < 3; ++b) A[a * 3 + b] += j[a] * j[b];
                }
            }
        if (tnorm <= 0 || snorm <= 0) return false;
        last = rho;
        rho = correlation / std::sqrt(tnorm * snorm);
        double projection[3];
        if (!solve(A, ip, projection)) return false;
        double numerator = snorm, denominator = correlation;
        for (int i = 0; i < 3; ++i) {
            numerator -= ip[i] * projection[i];
            denominator -= tp[i] * projection[i];
        }
        if (denominator <= 0 || !std::isfinite(rho)) return false;
        const double lambda = numerator / denominator;
        double error[3], delta[3];
        for (int i = 0; i < 3; ++i) error[i] = lambda * tp[i] - ip[i];
        if (!solve(A, error, delta)) return false;
        const float theta = static_cast<float>(
                std::asin(std::clamp(H[3], -1.f, 1.f)) + delta[0]);
        H[0] = H[4] = std::cos(theta);
        H[3] = std::sin(theta);
        H[1] = -H[3];
        H[2] += delta[1];
        H[5] += delta[2];
    }
    return true;
}

struct GMC {
    std::string method;  // sparseOptFlow|orb|sift|ecc; empty disables GMC.
    int downscale = 2;
    bool has_prev = false;
    GrayImage prev_frame;
    std::vector<std::pair<float, float>> prev_keypoints;
    std::vector<GmcFeature> prev_features;

    explicit GMC(std::string m) : method(std::move(m)) {
        if (method == "none" || method == "None") method.clear();
    }
    bool enabled() const { return !method.empty(); }

    // Returns the 2x3 affine warp (row-major) mapping the previous frame to
    // this one. detections: this frame's high-score detections (mask out boxes
    // like the upstream apply_features mask); ignored by the sparseOptFlow
    // method.
    void apply(const RgbFrame& frame,
               const std::vector<TrackDet>& detections,
               float H[6]) {
        H[0] = H[4] = 1;
        H[1] = H[2] = H[3] = H[5] = 0;
        if (!enabled()) return;
        if (method == "ecc") {
            const auto gray = to_gray_downscaled(frame, 1);
            const auto smooth = gaussian_gray(gray, 1, 1.5);
            std::vector<uint8_t> rgb(smooth.px.size() * 3);
            for (size_t i = 0; i < smooth.px.size(); ++i)
                rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = smooth.px[i];
            const auto cur = to_gray_downscaled(
                    {smooth.w, smooth.h, rgb.data()}, downscale);
            if (!has_prev) {
                prev_frame = cur;
                has_prev = true;
                return;
            }
            // The frozen original retains its first template and returns
            // downscaled translations without multiplying by downscale.
            ecc_transform(prev_frame, cur, H);
            return;
        }
        const GrayImage cur = to_gray_downscaled(frame, downscale);
        if (method == "orb" || method == "sift") {
            apply_features(cur, detections, H);
            return;
        }
        const auto kps = shi_tomasi(cur);
        if (!has_prev) {
            prev_frame = cur;
            prev_keypoints = kps;
            has_prev = true;
            return;
        }
        if (prev_keypoints.empty()) {
            prev_frame = cur;
            prev_keypoints = kps;
            return;
        }
        auto prev_pyr = build_pyramid(prev_frame, 3);
        auto next_pyr = build_pyramid(cur, 3);
        std::vector<std::pair<float, float>> prev_pts, curr_pts;
        for (const auto& [px, py] : prev_keypoints) {
            if (px < 0 || py < 0 || px >= prev_frame.w || py >= prev_frame.h)
                continue;
            float dx = 0, dy = 0;
            if (lk_track_point(prev_pyr, next_pyr, px, py, dx, dy))
                curr_pts.emplace_back(px + dx, py + dy),
                        prev_pts.emplace_back(px, py);
        }
        prev_frame = cur;
        prev_keypoints = kps;
        if (prev_pts.size() <= 4)
            return;  // "not enough matching points": keep identity
        ransac_similarity(prev_pts, curr_pts, H);
        if (downscale > 1) {
            H[2] *= downscale;
            H[5] *= downscale;
        }
    }

    void apply_features(const GrayImage& image,
                        const std::vector<TrackDet>& detections,
                        float H[6]) {
        std::vector<uint8_t> mask(image.px.size());
        for (int y = static_cast<int>(.02 * image.h);
             y < static_cast<int>(.98 * image.h); ++y)
            for (int x = static_cast<int>(.02 * image.w);
                 x < static_cast<int>(.98 * image.w); ++x)
                mask[static_cast<size_t>(y) * image.w + x] = 255;
        auto bound = [](int x, int length) {
            return std::clamp(x < 0 ? x + length : x, 0, length);
        };
        for (const auto& d : detections) {
            const int x0 = bound(static_cast<int>((d.cx - d.w / 2) / downscale),
                                 image.w);
            const int x1 = bound(static_cast<int>((d.cx + d.w / 2) / downscale),
                                 image.w);
            const int y0 = bound(static_cast<int>((d.cy - d.h / 2) / downscale),
                                 image.h);
            const int y1 = bound(static_cast<int>((d.cy + d.h / 2) / downscale),
                                 image.h);
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x)
                    mask[static_cast<size_t>(y) * image.w + x] = 0;
        }
        auto features = method == "orb" ? orb_features(image, mask)
                                        : sift_features(image, mask);
        std::vector<std::pair<float, float>> prev, curr, spatial;
        if (has_prev && features.size() >= 2) {
            // Exact nearest-two matching is O(P*C*D), as the original
            // BFMatcher.
            for (const auto& p : prev_features) {
                float best = std::numeric_limits<float>::infinity(),
                      second = best;
                size_t index = 0;
                for (size_t i = 0; i < features.size(); ++i) {
                    float distance = 0;
                    for (size_t j = 0; j < p.descriptor.size(); ++j) {
                        if (method == "orb") {
                            unsigned bits =
                                    static_cast<unsigned>(p.descriptor[j]) ^
                                    static_cast<unsigned>(
                                            features[i].descriptor[j]);
                            while (bits) {
                                distance += bits & 1u;
                                bits >>= 1;
                            }
                        } else {
                            const float delta =
                                    p.descriptor[j] - features[i].descriptor[j];
                            distance += delta * delta;
                        }
                    }
                    if (distance < best) {
                        second = best;
                        best = distance;
                        index = i;
                    } else if (distance < second)
                        second = distance;
                }
                const auto& c = features[index];
                const float dx = p.x - c.x, dy = p.y - c.y;
                if (best < (method == "orb" ? .9f : .81f) * second &&
                    std::abs(dx) < .25f * image.w &&
                    std::abs(dy) < .25f * image.h) {
                    prev.emplace_back(p.x, p.y);
                    curr.emplace_back(c.x, c.y);
                    spatial.emplace_back(dx, dy);
                }
            }
        }
        if (!spatial.empty()) {
            double mx = 0, my = 0, sx = 0, sy = 0;
            for (const auto& d : spatial) {
                mx += d.first;
                my += d.second;
            }
            mx /= spatial.size();
            my /= spatial.size();
            for (const auto& d : spatial) {
                sx += (d.first - mx) * (d.first - mx);
                sy += (d.second - my) * (d.second - my);
            }
            sx = std::sqrt(sx / spatial.size());
            sy = std::sqrt(sy / spatial.size());
            std::vector<std::pair<float, float>> p, c;
            for (size_t i = 0; i < spatial.size(); ++i)
                if (spatial[i].first - mx < 2.5 * sx &&
                    spatial[i].second - my < 2.5 * sy) {
                    p.push_back(prev[i]);
                    c.push_back(curr[i]);
                }
            if (p.size() > 4) {
                ransac_similarity(p, c, H);
                H[2] *= downscale;
                H[5] *= downscale;
            }
        }
        prev_features = std::move(features);
        has_prev = true;
    }

    void reset_params() {
        has_prev = false;
        prev_frame = {};
        prev_keypoints.clear();
        prev_features.clear();
    }
};

}  // namespace

// One tracked output row: the track state box in center format, mirroring the
// Python result row [coords..., id, score, cls, idx].
TrackedBox track_to_box(const STrack* t) {
    TrackDet d;
    float xywh[4];
    t->state_xywh(xywh);
    d.cx = xywh[0];
    d.cy = xywh[1];
    d.w = xywh[2];
    d.h = xywh[3];
    d.angle = t->angled() ? t->angle : -10.0f;
    d.score = t->score;
    d.class_id = t->cls;
    d.idx = t->idx;
    return {d, t->track_id};
}

// ---- BYTETracker (byte_tracker.py): two-stage high/low-score association ----

class BYTETracker : public Tracker {
public:
    explicit BYTETracker(const TrackConfig& c) : cfg(c) {
        max_frames_lost = c.track_buffer;
        kf.kind = KFKind::XYAH;
        id_count = 0;
    }

    std::vector<TrackedBox> update(const FrameInput& in) override {
        frame_id++;
        std::vector<STrack*> activated, refind, lost, removed;

        // _split_detections: high band, low band, degenerate boxes dropped.
        // Features ride along, index-aligned (official _input_for slices
        // the per-detection feature rows with the same band masks).
        std::vector<TrackDet> high, low;
        std::vector<std::vector<float>> high_feats, low_feats;
        for (size_t i = 0; i < in.dets.size(); i++) {
            const TrackDet& d = in.dets[i];
            if (d.w <= 0 || d.h <= 0) continue;
            static const std::vector<float> kNoFeat;
            const std::vector<float>& f =
                    i < in.feats.size() ? in.feats[i] : kNoFeat;
            if (d.score >= cfg.track_high_thresh) {
                high.push_back(d);
                high_feats.push_back(f);
            } else if (d.score > cfg.track_low_thresh &&
                       d.score < cfg.track_high_thresh) {
                low.push_back(d);
                low_feats.push_back(f);
            }
        }
        std::vector<STrack*> detections = init_track(high, high_feats);
        std::vector<STrack*> detections_second = init_track(low, low_feats);

        // _split_tracked + strack_pool
        std::vector<STrack*> unconfirmed, tracked;
        for (STrack* t : tracked_stracks)
            (t->is_activated ? tracked : unconfirmed).push_back(t);
        std::vector<STrack*> strack_pool = tracked;
        joint_by_id(strack_pool, lost_stracks);
        for (STrack* t : strack_pool) t->predict();
        pre_first_associate(strack_pool, unconfirmed, in, high);

        // _first_association
        std::vector<int> u_track, u_detection;
        {
            const CostPack pack = dists_and_sizes(strack_pool, detections);
            const Assignment res = linear_assignment(pack.cost, pack.na,
                                                     pack.nb, cfg.match_thresh);
            apply_matches(res.matches, strack_pool, detections, activated,
                          refind);
            u_track = res.unmatched_a;
            u_detection = res.unmatched_b;
        }
        // _post_first_association (OCR hook in OC-SORT; no-op base). Both
        // unmatched lists flow through: OC-SORT remaps u_detection so
        // detections consumed by the OCR pass cannot be re-consumed by the
        // unconfirmed stage or the new-track spawn (byte_tracker.py update).
        const auto post =
                post_first_association(strack_pool, detections, u_track,
                                       u_detection, activated, refind);
        u_track = post.first;
        u_detection = post.second;

        // _second_association
        second_association(strack_pool, u_track, detections_second, activated,
                           refind, lost);

        // _unconfirmed_association
        {
            std::vector<STrack*> leftover;
            for (int i : u_detection) leftover.push_back(detections[i]);
            if (!unconfirmed.empty()) {
                const CostPack pack = dists_and_sizes(unconfirmed, leftover);
                const Assignment res =
                        linear_assignment(pack.cost, pack.na, pack.nb, 0.7f);
                for (const auto& [itracked, idet] : res.matches) {
                    unconfirmed[itracked]->update(*leftover[idet], frame_id);
                    activated.push_back(unconfirmed[itracked]);
                }
                for (int it : res.unmatched_a) {
                    unconfirmed[it]->mark_removed();
                    removed.push_back(unconfirmed[it]);
                }
                u_detection = res.unmatched_b;
                detections = leftover;
            }
        }

        // _init_new_tracks
        init_new_tracks(u_detection, detections, activated, refind);
        // _remove_stale_lost
        remove_stale_lost(removed);

        merge_track_pools(tracked_stracks, lost_stracks, removed_stracks,
                          activated, refind, lost, removed);
        prune_arena();
        return format_output();
    }

    void reset() override {
        tracked_stracks.clear();
        lost_stracks.clear();
        removed_stracks.clear();
        arena.clear();
        frame_id = 0;
        kf.kind = KFKind::XYAH;
        id_count = 0;
    }

protected:
    const TrackConfig cfg;
    int frame_id = 0;
    int id_count = 0;
    int max_frames_lost = 30;
    KalmanFilter kf;
    std::vector<std::unique_ptr<STrack>>
            arena;  // owns every STrack ever created
    std::vector<STrack*> tracked_stracks, lost_stracks, removed_stracks;
    std::optional<GMC>
            gmc;  // set by BOTSORT (mirrors hasattr(self, "gmc") upstream)

    virtual STrack* make_track(const TrackDet& d) {
        return new STrack(d, KFKind::XYAH);
    }

    std::vector<STrack*> init_track(
            const std::vector<TrackDet>& dets,
            const std::vector<std::vector<float>>& feats = {}) {
        std::vector<STrack*> out;
        out.reserve(dets.size());
        for (size_t i = 0; i < dets.size(); i++) {
            arena.emplace_back(make_track(dets[i]));
            STrack* st = arena.back().get();
            st->id_count = &id_count;
            // init_track(feat): the EMA blend factor comes from the track's
            // virtual feature_alpha (BoT-SORT family semantics).
            if (i < feats.size() && !feats[i].empty())
                st->update_features(feats[i]);
            out.push_back(st);
        }
        return out;
    }

    // Track-state views for matching.iou_distance(tracks, detections).
    static std::vector<TrackDet> track_views(
            const std::vector<STrack*>& tracks) {
        std::vector<TrackDet> out;
        out.reserve(tracks.size());
        for (const STrack* t : tracks) {
            TrackDet d;
            if (t->angled()) {
                float xywh[4];
                t->state_xywh(xywh);
                d.cx = xywh[0];
                d.cy = xywh[1];
                d.w = xywh[2];
                d.h = xywh[3];
                d.angle = t->angle;
            } else {
                float xyxy[4];
                t->state_xyxy(xyxy);
                d.cx = (xyxy[0] + xyxy[2]) / 2;
                d.cy = (xyxy[1] + xyxy[3]) / 2;
                d.w = xyxy[2] - xyxy[0];
                d.h = xyxy[3] - xyxy[1];
                d.angle = -10.0f;
            }
            d.score = t->score;
            d.class_id = t->cls;
            d.idx = t->idx;
            out.push_back(d);
        }
        return out;
    }

    // get_dists + the shapes linear_assignment needs.
    struct CostPack {
        std::vector<float> cost;
        int na, nb;
    };
    virtual CostPack dists_and_sizes(const std::vector<STrack*>& tracks,
                                     const std::vector<STrack*>& dets) {
        const std::vector<TrackDet> tv = track_views(tracks),
                                    dv = track_views(dets);
        CostPack pack{iou_distance(tv, dv), (int)tracks.size(),
                      (int)dets.size()};
        if (cfg.fuse_score) pack.cost = fuse_score(pack.cost, pack.na, dv);
        return pack;
    }

    virtual void pre_first_associate(const std::vector<STrack*>& pool,
                                     const std::vector<STrack*>& unconfirmed,
                                     const FrameInput& in,
                                     const std::vector<TrackDet>& high) {
        if (gmc && gmc->enabled() && in.frame) {
            float H[6];
            gmc->apply(*in.frame, high, H);
            multi_gmc(pool, H);
            multi_gmc(unconfirmed, H);
        }
    }

    // Returns the (possibly remapped) unmatched-track and unmatched-detection
    // index lists (default: unchanged).
    virtual std::pair<std::vector<int>, std::vector<int>>
    post_first_association(const std::vector<STrack*>&,
                           const std::vector<STrack*>&,
                           std::vector<int> u_track,
                           std::vector<int> u_detection,
                           std::vector<STrack*>&,
                           std::vector<STrack*>&) {
        return {std::move(u_track), std::move(u_detection)};
    }

    virtual void apply_match(STrack* track,
                             STrack* det,
                             std::vector<STrack*>& activated,
                             std::vector<STrack*>& refind) {
        if (track->state == TrackState::Tracked) {
            track->update(*det, frame_id);
            activated.push_back(track);
        } else {
            track->re_activate(*det, frame_id, false);
            refind.push_back(track);
        }
    }

    void apply_matches(const std::vector<std::pair<int, int>>& matches,
                       const std::vector<STrack*>& pool,
                       const std::vector<STrack*>& dets,
                       std::vector<STrack*>& activated,
                       std::vector<STrack*>& refind) {
        for (const auto& [itracked, idet] : matches)
            apply_match(pool[itracked], dets[idet], activated, refind);
    }

    virtual void second_association(const std::vector<STrack*>& strack_pool,
                                    std::vector<int>& u_track,
                                    std::vector<STrack*>& detections_second,
                                    std::vector<STrack*>& activated,
                                    std::vector<STrack*>& refind,
                                    std::vector<STrack*>& lost) {
        // IoU-only by design (ByteTrack paper sec. 3.2); fixed 0.5 threshold.
        std::vector<STrack*> r_tracked;
        for (int i : u_track)
            if (strack_pool[i]->state == TrackState::Tracked)
                r_tracked.push_back(strack_pool[i]);
        if (!r_tracked.empty() && !detections_second.empty()) {
            const std::vector<float> cost = iou_distance(
                    track_views(r_tracked), track_views(detections_second));
            const Assignment res =
                    linear_assignment(cost, (int)r_tracked.size(),
                                      (int)detections_second.size(), 0.5f);
            apply_matches(res.matches, r_tracked, detections_second, activated,
                          refind);
            u_track = res.unmatched_a;
        } else {
            u_track.clear();
            for (size_t i = 0; i < r_tracked.size(); i++)
                u_track.push_back((int)i);
        }
        for (int it : u_track) {
            STrack* track = r_tracked[it];
            if (track->state != TrackState::Lost) {
                track->mark_lost();
                lost.push_back(track);
            }
        }
    }

    // refind feeds the FASTTRACKER suppression stack; the base ignores it
    // (byte_tracker.py _init_new_tracks takes it for signature parity too).
    virtual void init_new_tracks(const std::vector<int>& u_detection,
                                 const std::vector<STrack*>& detections,
                                 std::vector<STrack*>& activated,
                                 const std::vector<STrack*>& /*refind*/) {
        for (int inew : u_detection) {
            STrack* track = detections[inew];
            if (track->score < cfg.new_track_thresh) continue;
            track->activate(kf, frame_id);
            activated.push_back(track);
        }
    }

    virtual void remove_stale_lost(std::vector<STrack*>& removed) {
        for (STrack* track : lost_stracks)
            if (frame_id - track->end_frame() > max_frames_lost) {
                track->mark_removed();
                removed.push_back(track);
            }
    }

    virtual std::vector<TrackedBox> format_output() {
        std::vector<TrackedBox> out;
        for (const STrack* t : tracked_stracks)
            if (t->is_activated) out.push_back(track_to_box(t));
        return out;
    }

    // Free detection STracks that never entered a pool (upstream lets GC do
    // this).
    void prune_arena() {
        std::vector<STrack*> keep;
        keep.reserve(tracked_stracks.size() + lost_stracks.size() +
                     removed_stracks.size());
        keep.insert(keep.end(), tracked_stracks.begin(), tracked_stracks.end());
        keep.insert(keep.end(), lost_stracks.begin(), lost_stracks.end());
        keep.insert(keep.end(), removed_stracks.begin(), removed_stracks.end());
        std::sort(keep.begin(), keep.end());
        arena.erase(std::remove_if(arena.begin(), arena.end(),
                                   [&](const std::unique_ptr<STrack>& p) {
                                       return !std::binary_search(keep.begin(),
                                                                  keep.end(),
                                                                  p.get());
                                   }),
                    arena.end());
    }
};

// ---- BOTSORT (bot_sort.py): BYTETracker + XYWH state + GMC (ReID path
// omitted) ----

class BOTSORT : public BYTETracker {
public:
    explicit BOTSORT(const TrackConfig& c) : BYTETracker(c) {
        kf.kind = KFKind::XYWH;  // get_kalmanfilter -> KalmanFilterXYWH
        gmc.emplace(c.gmc_method);
    }

    void reset() override {
        BYTETracker::reset();
        kf.kind = KFKind::XYWH;
        gmc->reset_params();
    }

protected:
    STrack* make_track(const TrackDet& d) override {
        return new STrack(d, KFKind::XYWH);
    }

    // Official get_dists (bot_sort.py BOTSORT): IoU distance + fuse_score,
    // then the ReID cosine term — halved, gated by the appearance
    // threshold and the pre-fusion proximity mask, and min-fused into the
    // motion cost (appearance can only lower it). Without features the
    // embedding rows are all-missing and the fusion is a no-op, which is
    // exactly the upstream "feats missing" behavior.
    CostPack dists_and_sizes(const std::vector<STrack*>& tracks,
                             const std::vector<STrack*>& dets) override {
        const std::vector<TrackDet> tv = track_views(tracks),
                                    dv = track_views(dets);
        std::vector<float> dists = iou_distance(tv, dv);
        std::vector<char> proximity_mask(dists.size(), 0);
        for (size_t k = 0; k < dists.size(); k++)
            proximity_mask[k] = dists[k] > (1.0f - cfg.proximity_thresh);
        if (cfg.fuse_score) dists = fuse_score(dists, (int)tracks.size(), dv);
        if (cfg.with_reid && !dists.empty()) {
            std::vector<float> emb = embedding_distance(tracks, dets);
            for (size_t k = 0; k < dists.size(); k++) {
                float e = emb[k] / 2.0f;
                if (e > 1.0f - cfg.appearance_thresh) e = 1.0f;
                if (proximity_mask[k]) e = 1.0f;
                dists[k] = std::min(dists[k], e);
            }
        }
        return {std::move(dists), (int)tracks.size(), (int)dets.size()};
    }
    // The pre-fusion proximity mask gates the ReID term exactly like the
    // upstream dists_mask (bot_sort.py BOTSORT.get_dists).
};

// ---- OC-SORT (oc_sort.py): OCM / OCR / ORU on the BYTETracker frame ----

class OCSORT : public BYTETracker {
public:
    OCSORT(const TrackConfig& c)
        : BYTETracker(c),
          delta_t(c.delta_t),
          inertia(c.inertia),
          use_byte(c.use_byte) {}

protected:
    int delta_t;
    float inertia;
    bool use_byte;

    STrack* make_track(const TrackDet& d) override {
        return new OCSortTrack(d, delta_t);
    }

    // Hook combining motion cost with appearance cost; pass-through (no ReID).
    virtual std::vector<float> fuse_appearance(std::vector<float> dists,
                                               const std::vector<STrack*>&,
                                               const std::vector<STrack*>&,
                                               const std::vector<float>&) {
        return dists;
    }

    CostPack dists_and_sizes(const std::vector<STrack*>& tracks,
                             const std::vector<STrack*>& dets) override {
        const std::vector<TrackDet> tv = track_views(tracks),
                                    dv = track_views(dets);
        const std::vector<float> iou_dists = iou_distance(tv, dv);
        CostPack pack{cfg.fuse_score
                              ? fuse_score(iou_dists, (int)tracks.size(), dv)
                              : iou_dists,
                      (int)tracks.size(), (int)dets.size()};
        // get_dists: base + inertia * OCM velocity-consistency cost.
        const std::vector<float> ocm = velocity_direction_cost(tracks, dv);
        for (size_t k = 0; k < pack.cost.size(); k++)
            pack.cost[k] += inertia * ocm[k];
        pack.cost = fuse_appearance(pack.cost, tracks, dets, iou_dists);
        return pack;
    }

    // OCM: angular difference between the track's historical motion direction
    // and the direction to each candidate detection, in [0, 1].
    std::vector<float> velocity_direction_cost(
            const std::vector<STrack*>& tracks,
            const std::vector<TrackDet>& dv) const {
        std::vector<float> out(tracks.size() * dv.size(), 0.0f);
        const int m = (int)dv.size();
        for (size_t i = 0; i < tracks.size(); i++) {
            const OCSortTrack* t = static_cast<const OCSortTrack*>(tracks[i]);
            if (!t->has_velocity || t->last_observation[0] < 0) continue;
            float tc[2];
            OCSortTrack::xyxy_center(t->last_observation, tc);
            for (int j = 0; j < m; j++) {
                const float dx = dv[j].cx - tc[0], dy = dv[j].cy - tc[1];
                const float norm = std::sqrt(dx * dx + dy * dy);
                if (norm <= 1e-6f) continue;
                const float dot =
                        std::clamp((dx / norm) * t->velocity[0] +
                                           (dy / norm) * t->velocity[1],
                                   -1.0f, 1.0f);
                out[i * m + j] = std::acos(dot) / 3.14159265f;
            }
        }
        return out;
    }

    std::pair<std::vector<int>, std::vector<int>> post_first_association(
            const std::vector<STrack*>& strack_pool,
            const std::vector<STrack*>& detections,
            std::vector<int> u_track,
            std::vector<int> u_detection_in,
            std::vector<STrack*>& activated,
            std::vector<STrack*>& refind) override {
        // OCR passes after the first stage: active tracks get first pick.
        std::vector<STrack*> ocr_dets;
        for (int i : u_detection_in) ocr_dets.push_back(detections[i]);
        if (ocr_dets.empty())
            return {std::move(u_track), std::move(u_detection_in)};
        std::vector<int> tracked_idx, other_idx;
        for (int i : u_track)
            (strack_pool[i]->state == TrackState::Tracked ? tracked_idx
                                                          : other_idx)
                    .push_back(i);
        const auto [u_t1, u_d1] = ocr_associate(
                indexed(strack_pool, tracked_idx), ocr_dets, activated, refind);
        std::vector<STrack*> remaining;
        for (int j : u_d1) remaining.push_back(ocr_dets[j]);
        const auto [u_t2, u_d2] = ocr_associate(indexed(strack_pool, other_idx),
                                                remaining, activated, refind);
        std::vector<int> u_track_out;
        for (int i : u_t1) u_track_out.push_back(tracked_idx[i]);
        for (int i : u_t2) u_track_out.push_back(other_idx[i]);
        // Remap the unmatched detections through both OCR passes so detections
        // consumed by OCR never reach the unconfirmed stage or the new-track
        // spawn (oc_sort.py _post_first_association return value).
        std::vector<int> u_det_out;
        for (int j : u_d2) u_det_out.push_back(u_detection_in[u_d1[j]]);
        return {std::move(u_track_out), std::move(u_det_out)};
    }

    void second_association(const std::vector<STrack*>& strack_pool,
                            std::vector<int>& u_track,
                            std::vector<STrack*>& detections_second,
                            std::vector<STrack*>& activated,
                            std::vector<STrack*>& refind,
                            std::vector<STrack*>& lost) override {
        if (!use_byte) {
            for (int i : u_track) {
                STrack* track = strack_pool[i];
                if (track->state == TrackState::Tracked) {
                    track->mark_lost();
                    lost.push_back(track);
                }
            }
            return;
        }
        BYTETracker::second_association(strack_pool, u_track, detections_second,
                                        activated, refind, lost);
    }

private:
    static std::vector<STrack*> indexed(const std::vector<STrack*>& v,
                                        const std::vector<int>& idx) {
        std::vector<STrack*> out;
        out.reserve(idx.size());
        for (int i : idx) out.push_back(v[i]);
        return out;
    }

    // IoU distance on last observations (OCR); OBB falls back to predicted
    // boxes.
    std::vector<float> ocr_distance(const std::vector<STrack*>& tracks,
                                    const std::vector<STrack*>& dets) {
        std::vector<TrackDet> dv = track_views(dets);
        std::vector<TrackDet> tv;
        tv.reserve(tracks.size());
        const bool angled = !tracks.empty() && tracks[0]->angled();
        for (const STrack* t : tracks) {
            const OCSortTrack* ot = static_cast<const OCSortTrack*>(t);
            TrackDet d;
            if (angled) {
                float xywh[4];
                t->state_xywh(xywh);
                d.cx = xywh[0];
                d.cy = xywh[1];
                d.w = xywh[2];
                d.h = xywh[3];
                d.angle = t->angle;
            } else if (ot->last_observation[0] >= 0) {
                const float* b = ot->last_observation;
                d.cx = (b[0] + b[2]) / 2;
                d.cy = (b[1] + b[3]) / 2;
                d.w = b[2] - b[0];
                d.h = b[3] - b[1];
                d.angle = -10.0f;
            } else {
                float xyxy[4];
                t->state_xyxy(xyxy);
                d.cx = (xyxy[0] + xyxy[2]) / 2;
                d.cy = (xyxy[1] + xyxy[3]) / 2;
                d.w = xyxy[2] - xyxy[0];
                d.h = xyxy[3] - xyxy[1];
                d.angle = -10.0f;
            }
            d.score = t->score;
            d.class_id = t->cls;
            d.idx = t->idx;
            tv.push_back(d);
        }
        return iou_distance(tv, dv);
    }

    std::pair<std::vector<int>, std::vector<int>> ocr_associate(
            const std::vector<STrack*>& tracks,
            const std::vector<STrack*>& dets,
            std::vector<STrack*>& activated,
            std::vector<STrack*>& refind) {
        if (tracks.empty() || dets.empty()) {
            std::vector<int> ta(tracks.size()), da(dets.size());
            for (size_t i = 0; i < tracks.size(); i++) ta[i] = (int)i;
            for (size_t i = 0; i < dets.size(); i++) da[i] = (int)i;
            return {ta, da};
        }
        const std::vector<float> raw_ocr = ocr_distance(tracks, dets);
        std::vector<float> dists = raw_ocr;
        if (cfg.fuse_score)
            dists = fuse_score(dists, (int)tracks.size(), track_views(dets));
        // _fuse_appearance receives the RAW OCR IoU distances so the ReID
        // proximity gate stays tied to the pre-fusion motion cost (oc_sort.py
        // _ocr_associate: iou_dists=iou_dists).
        dists = fuse_appearance(dists, tracks, dets, raw_ocr);
        const Assignment res = linear_assignment(
                dists, (int)tracks.size(), (int)dets.size(), cfg.match_thresh);
        for (const auto& [itracked, idet] : res.matches) {
            STrack* track = tracks[itracked];
            STrack* det = dets[idet];
            if (track->state == TrackState::Tracked) {
                track->update(*det, frame_id);
                activated.push_back(track);
            } else {
                float b[4];
                det->state_xyxy(b);
                static_cast<OCSortTrack*>(track)->apply_oru(b, frame_id);
                track->re_activate(*det, frame_id, false);
                refind.push_back(track);
            }
        }
        return {res.unmatched_a, res.unmatched_b};
    }
};

// Deep OC-SORT (deep_oc_sort.py): OC-SORT + GMC with the XYAH-safe warp that
// also transforms stored last observations. The ReID/EMA additions are inert
// without an encoder, which the C++ runtime does not ship.
void multi_gmc_xyah(const std::vector<STrack*>& stracks, const float H[6]) {
    const double R[2][2] = {{H[0], H[1]}, {H[3], H[4]}}, t[2] = {H[2], H[5]};
    // T = I8 with the position (0:2) and velocity (4:6) blocks rotated; the
    // aspect/height dims stay identity
    // (deep_oc_sort.DeepOCSortTrack.multi_gmc).
    double T[8][8] = {};
    for (int i = 0; i < 8; i++) T[i][i] = 1;
    T[0][0] = R[0][0];
    T[0][1] = R[0][1];
    T[1][0] = R[1][0];
    T[1][1] = R[1][1];
    T[4][4] = R[0][0];
    T[4][5] = R[0][1];
    T[5][4] = R[1][0];
    T[5][5] = R[1][1];
    for (STrack* st : stracks) {
        double m[8], c[64];
        for (int r = 0; r < 8; r++) {
            m[r] = 0;
            for (int k = 0; k < 8; k++) m[r] += T[r][k] * st->mean[k];
        }
        for (int r = 0; r < 8; r++)
            for (int c2 = 0; c2 < 8; c2++) {
                double acc = 0;
                for (int l = 0; l < 8; l++)
                    for (int k = 0; k < 8; k++)
                        acc += T[r][l] * st->cov[l * 8 + k] * T[c2][k];
                c[r * 8 + c2] = acc;
            }
        m[0] += t[0];
        m[1] += t[1];
        std::copy(m, m + 8, st->mean);
        std::copy(c, c + 64, st->cov);
        // Warp the stored last observation so OCR/ORU stay consistent.
        OCSortTrack* ot = static_cast<OCSortTrack*>(st);
        if (ot->last_observation[0] >= 0) {
            float b[4];
            std::copy(ot->last_observation, ot->last_observation + 4, b);
            const float w = b[2] - b[0], h = b[3] - b[1];
            const float cx = (float)(R[0][0] * (b[0] + w / 2) +
                                     R[0][1] * (b[1] + h / 2) + t[0]);
            const float cy = (float)(R[1][0] * (b[0] + w / 2) +
                                     R[1][1] * (b[1] + h / 2) + t[1]);
            ot->last_observation[0] = cx - w / 2;
            ot->last_observation[1] = cy - h / 2;
            ot->last_observation[2] = cx + w / 2;
            ot->last_observation[3] = cy + h / 2;
        }
    }
}

class DEEPOCSORT : public OCSORT {
public:
    explicit DEEPOCSORT(const TrackConfig& c) : OCSORT(c), gmc_(c.gmc_method) {}

    void reset() override {
        OCSORT::reset();
        gmc_.reset_params();
    }

protected:
    GMC gmc_;

    STrack* make_track(const TrackDet& d) override {
        // DeepOCSortTrack: the confidence-adaptive ReID EMA around
        // alpha_fixed_emb lives on the track row; det_thresh follows
        // args.track_high_thresh (deep_oc_sort.py init_track).
        OCSortTrack* t = new OCSortTrack(d, delta_t);
        t->deep_reid = true;
        t->alpha_fixed_emb = cfg.alpha_fixed_emb;
        t->det_thresh = cfg.track_high_thresh;
        return t;
    }

    // Official _fuse_appearance (deep_oc_sort.py): min-fuse the halved
    // cosine distance, gated by appearance_thresh and the RAW IoU
    // proximity mask, into the motion cost (BoT-SORT-style).
    std::vector<float> fuse_appearance(
            std::vector<float> dists,
            const std::vector<STrack*>& tracks,
            const std::vector<STrack*>& dets,
            const std::vector<float>& iou_dists) override {
        if (!cfg.with_reid || tracks.empty() || dets.empty()) return dists;
        std::vector<float> emb = embedding_distance(tracks, dets);
        const int m = (int)dets.size();
        for (size_t i = 0; i < tracks.size(); i++) {
            for (int j = 0; j < m; j++) {
                float e = emb[(size_t)i * m + j] / 2.0f;
                if (e > 1.0f - cfg.appearance_thresh) e = 1.0f;
                if (!iou_dists.empty() && iou_dists[(size_t)i * m + j] >
                                                  (1.0f - cfg.proximity_thresh))
                    e = 1.0f;
                dists[(size_t)i * m + j] =
                        std::min(dists[(size_t)i * m + j], e);
            }
        }
        return dists;
    }

    void pre_first_associate(const std::vector<STrack*>& pool,
                             const std::vector<STrack*>& unconfirmed,
                             const FrameInput& in,
                             const std::vector<TrackDet>& high) override {
        if (!in.frame || !gmc_.enabled()) return;
        float H[6];
        gmc_.apply(*in.frame, high, H);
        multi_gmc_xyah(pool, H);
        multi_gmc_xyah(unconfirmed, H);
    }
};

// ---- FASTTracker (fast_tracker.py): occlusion-aware ByteTrack variant ----

class FASTTRACKER : public BYTETracker {
public:
    explicit FASTTRACKER(const TrackConfig& c)
        : BYTETracker(c),
          reset_velocity_offset_occ(c.reset_velocity_offset_occ),
          reset_pos_offset_occ(c.reset_pos_offset_occ),
          enlarge_bbox_occ(c.enlarge_bbox_occ),
          dampen_motion_occ(c.dampen_motion_occ),
          active_occ_to_lost_thresh(c.active_occ_to_lost_thresh),
          init_iou_suppress(c.init_iou_suppress),
          occ_cover_thresh(c.occ_cover_thresh),
          occ_reappear_window(c.occ_reappear_window),
          history_len((size_t)std::max(c.reset_velocity_offset_occ,
                                       c.reset_pos_offset_occ) +
                      4) {}

protected:
    int reset_velocity_offset_occ, reset_pos_offset_occ;
    float enlarge_bbox_occ, dampen_motion_occ;
    int active_occ_to_lost_thresh;
    float init_iou_suppress, occ_cover_thresh;
    int occ_reappear_window;
    size_t history_len;

    STrack* make_track(const TrackDet& d) override {
        return new FastSTrack(d, history_len);
    }

    void apply_match(STrack* track,
                     STrack* det,
                     std::vector<STrack*>& activated,
                     std::vector<STrack*>& refind) override {
        BYTETracker::apply_match(track, det, activated, refind);
        FastSTrack* f = static_cast<FastSTrack*>(track);
        f->is_occluded = false;
        f->not_matched = 0;
        f->occluded_len = 0;
    }

    // Second-stage association + occlusion handling (replaces the base
    // mark-lost loop).
    void second_association(const std::vector<STrack*>& strack_pool,
                            std::vector<int>& u_track,
                            std::vector<STrack*>& detections_second,
                            std::vector<STrack*>& activated,
                            std::vector<STrack*>& refind,
                            std::vector<STrack*>& lost) override {
        std::vector<STrack*> r_tracked;
        for (int i : u_track)
            if (strack_pool[i]->state == TrackState::Tracked)
                r_tracked.push_back(strack_pool[i]);
        if (!r_tracked.empty() && !detections_second.empty()) {
            const std::vector<float> cost = iou_distance(
                    track_views(r_tracked), track_views(detections_second));
            const Assignment res =
                    linear_assignment(cost, (int)r_tracked.size(),
                                      (int)detections_second.size(), 0.5f);
            apply_matches(res.matches, r_tracked, detections_second, activated,
                          refind);
            u_track = res.unmatched_a;
        } else {
            u_track.clear();
            for (size_t i = 0; i < r_tracked.size(); i++)
                u_track.push_back((int)i);
        }
        handle_occlusions(r_tracked, u_track, activated, lost);
    }

    // Suppress new tracks that heavily overlap already-active ones. The
    // suppression stack mirrors fast_tracker.py _init_new_tracks: this
    // frame's activated tracks, the re-found tracks, and the still-Tracked
    // in-register pool entries.
    void init_new_tracks(const std::vector<int>& u_detection,
                         const std::vector<STrack*>& detections,
                         std::vector<STrack*>& activated,
                         const std::vector<STrack*>& refind) override {
        std::vector<TrackDet> active_stack;
        for (const STrack* t : activated)
            if (t->is_activated) active_stack.push_back(state_view(t));
        for (const STrack* t : refind)
            if (t->is_activated) active_stack.push_back(state_view(t));
        for (const STrack* t : tracked_stracks)
            if (t->state == TrackState::Tracked)
                active_stack.push_back(state_view(t));
        const bool suppress_on = init_iou_suppress < 1.0f;
        for (int inew : u_detection) {
            STrack* track = detections[inew];
            if (track->score < cfg.new_track_thresh) continue;
            if (suppress_on && !active_stack.empty()) {
                const TrackDet dv = state_view(track);
                float worst = 0;
                for (const TrackDet& a : active_stack)
                    worst = std::max(worst, box_iou_xyxy(det_box_xyxy(dv),
                                                         det_box_xyxy(a)));
                if (worst >= init_iou_suppress) continue;
            }
            track->activate(kf, frame_id);
            activated.push_back(track);
            active_stack.push_back(state_view(track));
        }
    }

    // Lost tracks get a grace window when recently occluded.
    void remove_stale_lost(std::vector<STrack*>& removed) override {
        for (STrack* track : lost_stracks) {
            const FastSTrack* f = static_cast<const FastSTrack*>(track);
            const bool recently_occluded =
                    f->was_recently_occluded &&
                    (frame_id - f->last_occluded_frame <= occ_reappear_window);
            if (!recently_occluded &&
                frame_id - track->end_frame() > max_frames_lost) {
                track->mark_removed();
                removed.push_back(track);
            }
        }
    }

    // Only emit tracks updated this frame (avoids stale idx values).
    std::vector<TrackedBox> format_output() override {
        std::vector<TrackedBox> out;
        for (const STrack* t : tracked_stracks)
            if (t->is_activated && t->frame_id == frame_id)
                out.push_back(track_to_box(t));
        return out;
    }

private:
    static TrackDet state_view(const STrack* t) { return track_to_box(t).det; }

    // Flag unmatched tracked tracks as occluded when covered by an active
    // neighbor.
    void handle_occlusions(const std::vector<STrack*>& r_tracked,
                           const std::vector<int>& u_track,
                           const std::vector<STrack*>& activated,
                           std::vector<STrack*>& lost) {
        if (u_track.empty()) return;
        std::vector<const FastSTrack*> active;
        for (const STrack* t : activated) {
            const FastSTrack* f = static_cast<const FastSTrack*>(t);
            if (f->is_activated && !f->is_occluded) active.push_back(f);
        }
        std::vector<const FastSTrack*> unmatched;
        for (int i : u_track)
            unmatched.push_back(static_cast<const FastSTrack*>(r_tracked[i]));

        std::vector<float> max_cov(unmatched.size(), 0.0f);
        if (!active.empty()) {
            for (size_t u = 0; u < unmatched.size(); u++) {
                float ub[4];
                unmatched[u]->state_xyxy(ub);
                for (const FastSTrack* a : active) {
                    if (a->track_id == unmatched[u]->track_id)
                        continue;  // no self-match
                    float ab[4];
                    a->state_xyxy(ab);
                    max_cov[u] = std::max(
                            max_cov[u], box_ioa({ab[0], ab[1], ab[2], ab[3]},
                                                {ub[0], ub[1], ub[2], ub[3]}));
                }
            }
        }

        for (size_t i = 0; i < unmatched.size(); i++) {
            FastSTrack* track = const_cast<FastSTrack*>(unmatched[i]);
            track->not_matched++;
            if (max_cov[i] > occ_cover_thresh && !track->is_occluded &&
                track->state == TrackState::Tracked) {
                track->is_occluded = true;
                track->occluded_len = 1;
                track->last_occluded_frame = frame_id;
                track->was_recently_occluded = true;
                const auto& hist = track->mean_history;
                if (track->has_mean && !hist.empty()) {
                    if (hist.size() >= (size_t)reset_velocity_offset_occ)
                        for (int k = 0; k < 4; k++)
                            track->mean[4 + k] =
                                    hist[hist.size() -
                                         (size_t)reset_velocity_offset_occ]
                                            .first[(size_t)4 + k];
                    if (hist.size() >= (size_t)reset_pos_offset_occ) {
                        const auto& snap = hist[hist.size() -
                                                (size_t)reset_pos_offset_occ];
                        for (int k = 0; k < 4; k++)
                            track->mean[k] = snap.first[(size_t)k];
                        std::copy(snap.second.begin(), snap.second.end(),
                                  track->cov);
                    }
                    // Enlarge height once (XYAH: w scales via w = a * h) and
                    // dampen motion.
                    track->mean[3] *= enlarge_bbox_occ;
                    for (int k = 4; k < 8; k++)
                        track->mean[k] *= dampen_motion_occ;
                }
            } else if (track->is_occluded) {
                track->occluded_len++;
            }
            if (track->was_recently_occluded &&
                frame_id - track->last_occluded_frame > occ_reappear_window)
                track->was_recently_occluded = false;
            // Grace period before marking lost.
            if (track->state != TrackState::Lost && track->not_matched > 2 &&
                (!track->is_occluded ||
                 track->occluded_len > active_occ_to_lost_thresh)) {
                track->mark_lost();
                lost.push_back(track);
            }
        }
    }
};

// ---- TRACKTRACK (track_tracker.py): multi-cue iterative association + TAI
// ----

// HMIoU distance: (iou_sim, 1 - HIoU * IoU) with HIoU = vertical overlap /
// union.
std::pair<std::vector<float>, std::vector<float>> hmiou_distance(
        const std::vector<TrackDet>& a, const std::vector<TrackDet>& b) {
    const size_t n = a.size(), m = b.size();
    std::vector<float> iou_sim(n * m, 0.0f), hmiou(n * m, 1.0f);
    if (n == 0 || m == 0) return {iou_sim, hmiou};
    for (size_t i = 0; i < n; i++) {
        const Box ba = det_box_xyxy(a[i]);
        for (size_t j = 0; j < m; j++) {
            const Box bb = det_box_xyxy(b[j]);
            const float iou = box_iou_xyxy(ba, bb);
            iou_sim[i * m + j] = iou;
            const float h_over =
                    std::min(ba.y2, bb.y2) - std::max(ba.y1, bb.y1);
            const float h_union =
                    std::max(ba.y2, bb.y2) - std::min(ba.y1, bb.y1);
            const float h_iou =
                    std::clamp(h_over / (h_union + 1e-9f), 0.0f, 1.0f);
            hmiou[i * m + j] = 1.0f - h_iou * iou;
        }
    }
    return {iou_sim, hmiou};
}

// Absolute difference between each track's projected score and each detection's
// confidence.
std::vector<float> confidence_distance(const std::vector<TTSTrack*>& tracks,
                                       const std::vector<TrackDet>& dets) {
    const size_t n = tracks.size(), m = dets.size();
    std::vector<float> out(n * m, 1.0f);
    if (n == 0 || m == 0) return out;
    for (size_t i = 0; i < n; i++) {
        const float proj =
                tracks[i]->score +
                (tracks[i]->score -
                 tracks[i]->prev_score);  // first-order extrapolation
        for (size_t j = 0; j < m; j++)
            out[i * m + j] = std::fabs(proj - dets[j].score);
    }
    return out;
}

// Angle distance over the supported pairs (delta_t = 3 fixed, the Python
// default). Greedy mutually-nearest matching with a threshold that shrinks each
// iteration.
struct IterResult {
    std::vector<std::pair<int, int>> matches;
    std::vector<int> unmatched_tracks, unmatched_dets;
};

IterResult iterative_associate(const std::vector<float>& cost_in,
                               int n,
                               int m,
                               float match_thr,
                               float reduce_step) {
    IterResult res;
    std::vector<float> cost(cost_in);
    constexpr float kBig = std::numeric_limits<float>::infinity();
    while (n > 0 && m > 0) {
        std::vector<int> nearest_det(n, -1), nearest_track(m, -1);
        for (int i = 0; i < n; i++) {
            float best = kBig;
            for (int j = 0; j < m; j++)
                if (cost[(size_t)i * m + j] < best) {
                    best = cost[(size_t)i * m + j];
                    nearest_det[i] = j;
                }
        }
        for (int j = 0; j < m; j++) {
            float best = kBig;
            for (int i = 0; i < n; i++)
                if (cost[(size_t)i * m + j] < best) {
                    best = cost[(size_t)i * m + j];
                    nearest_track[j] = i;
                }
        }
        std::vector<std::pair<int, int>> new_matches;
        for (int i = 0; i < n; i++) {
            const int j = nearest_det[i];
            if (j >= 0 && nearest_track[j] == i &&
                cost[(size_t)i * m + j] < match_thr)
                new_matches.push_back({i, j});
        }
        if (new_matches.empty()) break;
        for (const auto& [i, j] : new_matches) {
            for (int jj = 0; jj < m; jj++) cost[(size_t)i * m + jj] = kBig;
            for (int ii = 0; ii < n; ii++) cost[(size_t)ii * m + j] = kBig;
        }
        res.matches.insert(res.matches.end(), new_matches.begin(),
                           new_matches.end());
        match_thr -= reduce_step;
    }
    std::vector<char> tdone(n, 0), ddone(m, 0);
    for (const auto& [i, j] : res.matches) tdone[i] = ddone[j] = 1;
    for (int i = 0; i < n; i++)
        if (!tdone[i]) res.unmatched_tracks.push_back(i);
    for (int j = 0; j < m; j++)
        if (!ddone[j]) res.unmatched_dets.push_back(j);
    return res;
}

// TAI NMS: suppress detections that heavily overlap an existing track or a
// stronger detection.
std::vector<char> track_aware_nms(const std::vector<TrackDet>& tracks,
                                  const std::vector<TrackDet>& dets,
                                  float tai_thr,
                                  float new_track_thresh) {
    const size_t n_tracks = tracks.size(), n_dets = dets.size();
    std::vector<char> allow(n_dets, 0);
    for (size_t j = 0; j < n_dets; j++)
        allow[j] = dets[j].score > new_track_thresh;
    if (n_tracks + n_dets < 2 || n_dets == 0) return allow;
    const size_t total = n_tracks + n_dets;
    std::vector<Box> boxes;
    boxes.reserve(total);
    for (const TrackDet& t : tracks) boxes.push_back(det_box_xyxy(t));
    for (const TrackDet& d : dets) boxes.push_back(det_box_xyxy(d));
    std::vector<float> iou((size_t)total * total, 0.0f);
    for (size_t i = 0; i < total; i++)
        for (size_t j = 0; j < total; j++)
            if (i != j) iou[i * total + j] = box_iou_xyxy(boxes[i], boxes[j]);
    if (n_tracks) {
        for (size_t j = 0; j < n_dets; j++) {
            float worst = 0;
            for (size_t t = 0; t < n_tracks; t++)
                worst = std::max(worst, iou[(n_tracks + j) * total + t]);
            if (worst > tai_thr) allow[j] = 0;
        }
    }
    // Score-descending suppression among detections.
    std::vector<size_t> order(n_dets);
    for (size_t j = 0; j < n_dets; j++) order[j] = j;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return dets[a].score > dets[b].score;
    });
    for (size_t oi : order) {
        if (!allow[oi]) continue;
        for (size_t j = 0; j < n_dets; j++) {
            if (j == oi) continue;
            if (iou[(n_tracks + oi) * total + (n_tracks + j)] > tai_thr)
                allow[j] = 0;
        }
    }
    return allow;
}

class TRACKTRACK : public Tracker {
public:
    explicit TRACKTRACK(const TrackConfig& c)
        : cfg(c),
          match_thr(c.match_thresh),
          lost_match_thr(c.lost_match_thr),
          penalty_p(c.penalty_p),
          penalty_q(c.penalty_q),
          reduce_step(c.reduce_step),
          iou_weight(c.iou_weight),
          reid_weight(c.reid_weight),
          conf_weight(c.conf_weight),
          angle_weight(c.angle_weight),
          tai_thr(c.tai_thr),
          new_track_thresh(c.new_track_thresh),
          min_track_len(c.min_track_len),
          max_time_lost(c.track_buffer),
          gmc_(c.gmc_method) {
        kf.kind = KFKind::XYWH;
    }

    std::vector<TrackedBox> update(const FrameInput& in) override {
        frame_id++;
        std::vector<STrack*> activated, refind, lost, removed;

        std::vector<TrackDet> high, low;
        std::vector<std::vector<float>> high_feats, low_feats;
        for (size_t i = 0; i < in.dets.size(); i++) {
            const TrackDet& d = in.dets[i];
            static const std::vector<float> kNoFeat;
            const std::vector<float>& f =
                    i < in.feats.size() ? in.feats[i] : kNoFeat;
            if (d.score >= cfg.track_high_thresh) {
                high.push_back(d);
                high_feats.push_back(f);
            } else if (d.score > cfg.track_low_thresh &&
                       d.score < cfg.track_high_thresh) {
                low.push_back(d);
                low_feats.push_back(f);
            }
        }
        std::vector<STrack*> dets_high = init_track(high, high_feats);
        std::vector<STrack*> dets_low = init_track(low, low_feats);
        std::vector<STrack*> dets_recovered;
        if (!in.dets_del.empty()) {
            std::vector<TrackDet> recovered;
            for (const TrackDet& d : in.dets_del)
                if (d.score > cfg.track_high_thresh) {
                    TrackDet r = d;
                    r.idx = -1;  // recovered detections carry a -1 index
                                 // upstream
                    recovered.push_back(r);
                }
            dets_recovered = init_track(recovered);
        }

        std::vector<STrack*> unconfirmed, tracked;
        // Route by state: frame-1 tracks are visible (is_activated) but still
        // New, so they must stay unconfirmed (track_tracker.py update).
        for (STrack* t : tracked_stracks)
            (t->state == TrackState::Tracked ? tracked : unconfirmed)
                    .push_back(t);
        std::vector<STrack*> pool = tracked;
        joint_by_id(pool, lost_stracks);

        if (in.frame && gmc_.enabled()) {
            float H[6];
            gmc_.apply(*in.frame, high, H);
            multi_gmc(pool, H);
            multi_gmc(unconfirmed, H);
        }
        for (STrack* t : pool) t->predict();
        // multi_predict(unconfirmed): the unconfirmed pool enters the second
        // association through Kalman-updated states, exactly like the main
        // pool (track_tracker.py update).
        for (STrack* t : unconfirmed) t->predict();

        // Main association: pool vs (high + low + recovered), per-bucket cost
        // penalties.
        std::vector<STrack*> all_dets = dets_high;
        all_dets.insert(all_dets.end(), dets_low.begin(), dets_low.end());
        all_dets.insert(all_dets.end(), dets_recovered.begin(),
                        dets_recovered.end());
        const int n_high = (int)dets_high.size(), n_low = (int)dets_low.size();
        std::vector<float> cost = cost_matrix(pool, all_dets);
        const int m = (int)all_dets.size();
        for (int i = 0; i < (int)pool.size(); i++) {
            for (int j = n_high; j < n_high + n_low; j++)
                cost[(size_t)i * m + j] += penalty_p;
            for (int j = n_high + n_low; j < m; j++)
                cost[(size_t)i * m + j] += penalty_q;
        }
        for (float& v : cost) v = std::clamp(v, 0.0f, 1.0f);

        const IterResult res = iterative_associate(cost, (int)pool.size(), m,
                                                   match_thr, reduce_step);
        for (const auto& [ti, di] : res.matches) {
            STrack* track = pool[ti];
            STrack* det = all_dets[di];
            if (track->state == TrackState::Tracked) {
                track->update(*det, frame_id);
                activated.push_back(track);
            } else {
                track->re_activate(*det, frame_id, false);
                refind.push_back(track);
            }
        }
        for (int ti : res.unmatched_tracks) {
            STrack* track = pool[ti];
            if (track->state != TrackState::Lost) {
                track->mark_lost();
                lost.push_back(track);
            }
        }

        // Second association: unconfirmed tracks vs leftover high-confidence
        // detections.
        std::vector<STrack*> leftover;
        for (int di : res.unmatched_dets)
            if (di < n_high) leftover.push_back(all_dets[di]);
        if (!unconfirmed.empty() && !leftover.empty()) {
            const std::vector<float> uc_cost =
                    cost_matrix(unconfirmed, leftover);
            const IterResult uc = iterative_associate(
                    uc_cost, (int)unconfirmed.size(), (int)leftover.size(),
                    match_thr, reduce_step);
            for (const auto& [ti, di] : uc.matches) {
                unconfirmed[ti]->update(*leftover[di], frame_id);
                activated.push_back(unconfirmed[ti]);
            }
            for (int ti : uc.unmatched_tracks) {
                unconfirmed[ti]->mark_removed();
                removed.push_back(unconfirmed[ti]);
            }
            std::vector<STrack*> remaining;
            for (int di : uc.unmatched_dets) remaining.push_back(leftover[di]);
            leftover = remaining;
        } else {
            for (STrack* t : unconfirmed) {
                t->mark_removed();
                removed.push_back(t);
            }
        }

        // Optional relaxed rebind for still-Lost tracks (disabled when
        // lost_match_thr <= 0).
        if (lost_match_thr > 0 && !leftover.empty()) {
            std::vector<STrack*> unmatched_lost;
            for (STrack* t : pool)
                if (t->state == TrackState::Lost &&
                    std::find(lost.begin(), lost.end(), t) == lost.end())
                    unmatched_lost.push_back(t);
            if (!unmatched_lost.empty()) {
                const std::vector<float> lost_cost =
                        cost_matrix(unmatched_lost, leftover);
                const IterResult lr = iterative_associate(
                        lost_cost, (int)unmatched_lost.size(),
                        (int)leftover.size(), lost_match_thr, reduce_step);
                for (const auto& [ti, di] : lr.matches) {
                    unmatched_lost[ti]->re_activate(*leftover[di], frame_id,
                                                    false);
                    refind.push_back(unmatched_lost[ti]);
                }
                std::vector<STrack*> remaining;
                for (int di : lr.unmatched_dets)
                    remaining.push_back(leftover[di]);
                leftover = remaining;
            }
        }

        // TAI: spawn new tracks from leftover detections that survive NMS
        // against active tracks.
        std::vector<STrack*> active = tracked;
        for (STrack* t : tracked_stracks)
            if (t->state == TrackState::Tracked &&
                std::find(active.begin(), active.end(), t) == active.end())
                active.push_back(t);
        active.insert(active.end(), activated.begin(), activated.end());
        const std::vector<TrackDet> active_views = views(active),
                                    leftover_views = views(leftover);
        const std::vector<char> allow = track_aware_nms(
                active_views, leftover_views, tai_thr, new_track_thresh);
        for (size_t i = 0; i < leftover.size(); i++)
            if (allow[i]) {
                leftover[i]->activate(kf, frame_id);
                activated.push_back(leftover[i]);
            }

        for (STrack* track : lost_stracks)
            if (frame_id - track->end_frame() > max_time_lost) {
                track->mark_removed();
                removed.push_back(track);
            }

        merge_track_pools(tracked_stracks, lost_stracks, removed_stracks,
                          activated, refind, lost, removed);
        prune_arena();
        std::vector<TrackedBox> out;
        for (const STrack* t : tracked_stracks)
            if (t->is_activated && t->frame_id == frame_id)
                out.push_back(track_to_box(t));
        return out;
    }

    void reset() override {
        tracked_stracks.clear();
        lost_stracks.clear();
        removed_stracks.clear();
        arena.clear();
        frame_id = 0;
        kf.kind = KFKind::XYWH;
        id_count = 0;
        gmc_.reset_params();
    }

private:
    int id_count = 0;
    const TrackConfig cfg;
    int frame_id = 0;
    float match_thr, lost_match_thr, penalty_p, penalty_q, reduce_step;
    float iou_weight, reid_weight, conf_weight, angle_weight, tai_thr,
            new_track_thresh;
    int min_track_len, max_time_lost;
    KalmanFilter kf;
    GMC gmc_;
    std::vector<std::unique_ptr<STrack>> arena;
    std::vector<STrack*> tracked_stracks, lost_stracks, removed_stracks;

    STrack* make_track(const TrackDet& d) {
        return new TTSTrack(d, 3, min_track_len);
    }

    std::vector<STrack*> init_track(
            const std::vector<TrackDet>& dets,
            const std::vector<std::vector<float>>& feats = {}) {
        std::vector<STrack*> out;
        out.reserve(dets.size());
        for (size_t i = 0; i < dets.size(); i++) {
            arena.emplace_back(make_track(dets[i]));
            STrack* st = arena.back().get();
            st->id_count = &id_count;
            // TTSTrack.update_features: score-adaptive beta blending.
            if (i < feats.size() && !feats[i].empty())
                st->update_features(feats[i]);
            out.push_back(st);
        }
        return out;
    }

    static std::vector<TrackDet> views(const std::vector<STrack*>& tracks) {
        std::vector<TrackDet> out;
        out.reserve(tracks.size());
        for (const STrack* t : tracks) {
            TrackDet d;
            float xywh[4];
            t->state_xywh(xywh);
            d.cx = xywh[0];
            d.cy = xywh[1];
            d.w = xywh[2];
            d.h = xywh[3];
            d.angle = t->angled() ? t->angle : -10.0f;
            d.score = t->score;
            d.class_id = t->cls;
            d.idx = t->idx;
            out.push_back(d);
        }
        return out;
    }

    // Multi-cue cost: HMIoU (+ ReID cosine + confidence + angle), gated by
    // IoU support. The ReID term follows _cost_matrix: cosine between the
    // track's smooth (or current) feature and the detection's current
    // feature, fused as iou_weight * hmiou + reid_weight * cos; pairs with
    // a missing side fall back to pure HMIoU (the embedding neither helps
    // nor penalizes them), which also covers the no-feature runtime.
    std::vector<float> cost_matrix(const std::vector<STrack*>& tracks,
                                   const std::vector<STrack*>& dets) {
        const std::vector<TrackDet> tv = views(tracks), dv = views(dets);
        const auto [iou_sim, hmiou] = hmiou_distance(tv, dv);
        std::vector<TTSTrack*> tt;
        tt.reserve(tracks.size());
        for (STrack* t : tracks) tt.push_back(static_cast<TTSTrack*>(t));
        std::vector<float> cost = hmiou;
        if (cfg.with_reid && !tracks.empty() && !dets.empty()) {
            const int m = (int)dets.size();
            for (int i = 0; i < (int)tracks.size(); i++) {
                // Python: tfeat = smooth_feat if not None else curr_feat.
                const std::vector<float>& tf = tt[i]->smooth_feat.empty()
                                                       ? tt[i]->curr_feat
                                                       : tt[i]->smooth_feat;
                for (int j = 0; j < m; j++) {
                    const std::vector<float>& df = dets[j]->curr_feat;
                    if (tf.empty() || df.empty() || tf.size() != df.size())
                        continue;  // NaN cos -> pure HMIoU for this pair
                    float dot = 0.0f;
                    for (size_t k = 0; k < tf.size(); k++) dot += tf[k] * df[k];
                    const size_t idx = (size_t)i * m + j;
                    cost[idx] =
                            iou_weight * cost[idx] + reid_weight * (1.0f - dot);
                }
            }
        }
        const std::vector<float> cd = confidence_distance(tt, dv);
        for (size_t k = 0; k < cost.size(); k++) cost[k] += conf_weight * cd[k];
        const int m = (int)dv.size();
        std::vector<std::pair<int, int>> pairs;
        for (int i = 0; i < (int)tracks.size(); i++)
            for (int j = 0; j < m; j++)
                if (iou_sim[(size_t)i * m + j] > 0.10f) pairs.push_back({i, j});
        if (!pairs.empty()) {
            const std::vector<float> ad =
                    angle_distance_impl(tt, dv, frame_id, pairs);
            for (size_t k = 0; k < pairs.size(); k++) {
                const auto& [i, j] = pairs[k];
                cost[(size_t)i * m + j] += angle_weight * ad[k];
            }
            std::vector<char> supported((size_t)tracks.size() * m, 0);
            for (const auto& [i, j] : pairs) supported[(size_t)i * m + j] = 1;
            for (int i = 0; i < (int)tracks.size(); i++)
                for (int j = 0; j < m; j++)
                    if (!supported[(size_t)i * m + j])
                        cost[(size_t)i * m + j] = 1.0f;
        } else {
            for (float& v : cost) v = 1.0f;
        }
        for (float& v : cost) v = std::clamp(v, 0.0f, 1.0f);
        (void)iou_weight;
        return cost;
    }

    // Corner-angle distance over the supported pairs (Python _angle_distance).
    std::vector<float> angle_distance_impl(
            const std::vector<TTSTrack*>& tracks,
            const std::vector<TrackDet>& dets,
            int fid,
            const std::vector<std::pair<int, int>>& pairs) {
        static constexpr int kCornerDx[4] = {0, 0, 2, 2};
        static constexpr int kCornerDy[4] = {1, 3, 1, 3};
        std::vector<float> out;
        out.reserve(pairs.size());
        for (const auto& [ti, dj] : pairs) {
            float tb[4];
            tracks[ti]->history_box(
                    fid, 3, tb);  // delta_t = 3, the Python function default
            const float db[4] = {
                    dets[dj].cx - dets[dj].w / 2, dets[dj].cy - dets[dj].h / 2,
                    dets[dj].cx + dets[dj].w / 2, dets[dj].cy + dets[dj].h / 2};
            float acc = 0;
            for (int k = 0; k < 4; k++) {
                float dx = db[kCornerDx[k]] - tb[kCornerDx[k]];
                float dy = db[kCornerDy[k]] - tb[kCornerDy[k]];
                const float norm = std::sqrt(dx * dx + dy * dy) + 1e-5f;
                dx /= norm;
                dy /= norm;
                const float dot =
                        std::clamp(tracks[ti]->velocity[k][0] * dx +
                                           tracks[ti]->velocity[k][1] * dy,
                                   -1.0f, 1.0f);
                acc += std::fabs(std::acos(dot));
            }
            out.push_back(acc / 4.0f / 3.14159265f * dets[dj].score);
        }
        return out;
    }

    void prune_arena() {
        std::vector<STrack*> keep;
        keep.reserve(tracked_stracks.size() + lost_stracks.size() +
                     removed_stracks.size());
        keep.insert(keep.end(), tracked_stracks.begin(), tracked_stracks.end());
        keep.insert(keep.end(), lost_stracks.begin(), lost_stracks.end());
        keep.insert(keep.end(), removed_stracks.begin(), removed_stracks.end());
        std::sort(keep.begin(), keep.end());
        arena.erase(std::remove_if(arena.begin(), arena.end(),
                                   [&](const std::unique_ptr<STrack>& p) {
                                       return !std::binary_search(keep.begin(),
                                                                  keep.end(),
                                                                  p.get());
                                   }),
                    arena.end());
    }
};

// ---- configuration ---------------------------------------------------------

bool default_tracker_config(const std::string& type, TrackConfig& out) {
    out = TrackConfig();
    out.tracker_type = type;
    if (type == "bytetrack") {
        // mirrors ultralytics/cfg/trackers/bytetrack.yaml
    } else if (type == "botsort") {
        // mirrors ultralytics/cfg/trackers/botsort.yaml
        out.gmc_method = "sparseOptFlow";
        out.proximity_thresh = 0.5f;
        out.appearance_thresh = 0.8f;
        out.with_reid = false;
        out.model = "auto";
    } else if (type == "ocsort") {
        // mirrors ultralytics/cfg/trackers/ocsort.yaml
        out.delta_t = 3;
        out.inertia = 0.2f;
        out.use_byte = false;
    } else if (type == "deepocsort") {
        // mirrors ultralytics/cfg/trackers/deepocsort.yaml
        out.track_high_thresh = 0.3f;
        out.new_track_thresh = 0.3f;
        out.delta_t = 3;
        out.inertia = 0.2f;
        out.use_byte = false;
        out.gmc_method = "none";
        out.proximity_thresh = 0.5f;
        out.appearance_thresh = 0.9f;
        out.alpha_fixed_emb = 0.95f;
    } else if (type == "fasttrack") {
        // mirrors ultralytics/cfg/trackers/fasttrack.yaml
        out.reset_velocity_offset_occ = 5;
        out.reset_pos_offset_occ = 3;
        out.enlarge_bbox_occ = 1.1f;
        out.dampen_motion_occ = 0.5f;
        out.active_occ_to_lost_thresh = 10;
        out.occ_cover_thresh = 0.7f;
        out.occ_reappear_window = 40;
        out.init_iou_suppress = 0.7f;
    } else if (type == "tracktrack") {
        // mirrors ultralytics/cfg/trackers/tracktrack.yaml
        out.track_high_thresh = 0.6f;
        out.track_low_thresh = 0.25f;
        out.new_track_thresh = 0.7f;
        out.match_thresh = 0.7f;
        out.lost_match_thr = 0.0f;
        out.penalty_p = 0.2f;
        out.penalty_q = 0.4f;
        out.reduce_step = 0.05f;
        out.tai_thr = 0.55f;
        out.min_track_len = 3;
        out.gmc_method = "sparseOptFlow";
        out.with_reid = false;
    } else {
        return false;
    }
    return true;
}

bool load_tracker_config_yaml(const std::string& path, TrackConfig& result) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) {
        fprintf(stderr, "failed to open tracker config %s\n", path.c_str());
        return false;
    }
    const std::string content((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
    if (f.bad()) return false;

    TrackConfig out = result;
    auto trim = [](std::string s) {
        const auto b = s.find_first_not_of(" \t\r");
        if (b == std::string::npos) return std::string();
        const auto e = s.find_last_not_of(" \t\r");
        return s.substr(b, e - b + 1);
    };
    size_t pos = 0;
    try {
        while (pos < content.size()) {
            size_t eol = content.find('\n', pos);
            if (eol == std::string::npos) eol = content.size();
            std::string line = content.substr(pos, eol - pos);
            pos = eol + 1;
            const size_t hash = line.find('#');
            if (hash != std::string::npos) line = line.substr(0, hash);
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            const std::string key = trim(line.substr(0, colon));
            std::string value = trim(line.substr(colon + 1));
            if (key.empty() || value.empty()) continue;
            if (value.size() >= 2 && value.front() == '"' &&
                value.back() == '"')
                value = value.substr(1, value.size() - 2);
            auto invalid = [&]() {
                return std::invalid_argument("invalid tracker YAML value for " +
                                             key);
            };
            auto as_f = [&]() {
                char* end = nullptr;
                errno = 0;
                const float number = std::strtof(value.c_str(), &end);
                if (end == value.c_str() || *end || errno == ERANGE ||
                    !std::isfinite(number))
                    throw invalid();
                return number;
            };
            auto as_i = [&]() {
                char* end = nullptr;
                errno = 0;
                const long number = std::strtol(value.c_str(), &end, 10);
                if (end == value.c_str() || *end || errno == ERANGE ||
                    number < std::numeric_limits<int>::min() ||
                    number > std::numeric_limits<int>::max())
                    throw invalid();
                return static_cast<int>(number);
            };
            auto as_b = [&]() {
                if (value == "True" || value == "true" || value == "TRUE")
                    return true;
                if (value == "False" || value == "false" || value == "FALSE")
                    return false;
                throw invalid();
            };
            if (key == "tracker_type")
                out.tracker_type = value;
            else if (key == "track_high_thresh")
                out.track_high_thresh = as_f();
            else if (key == "track_low_thresh")
                out.track_low_thresh = as_f();
            else if (key == "new_track_thresh")
                out.new_track_thresh = as_f();
            else if (key == "track_buffer")
                out.track_buffer = as_i();
            else if (key == "match_thresh")
                out.match_thresh = as_f();
            else if (key == "fuse_score")
                out.fuse_score = as_b();
            else if (key == "delta_t")
                out.delta_t = as_i();
            else if (key == "inertia")
                out.inertia = as_f();
            else if (key == "use_byte")
                out.use_byte = as_b();
            else if (key == "gmc_method")
                out.gmc_method = value;
            else if (key == "proximity_thresh")
                out.proximity_thresh = as_f();
            else if (key == "appearance_thresh")
                out.appearance_thresh = as_f();
            else if (key == "with_reid")
                out.with_reid = as_b();
            else if (key == "model")
                out.model = value;
            else if (key == "alpha_fixed_emb")
                out.alpha_fixed_emb = as_f();
            else if (key == "reset_velocity_offset_occ")
                out.reset_velocity_offset_occ = as_i();
            else if (key == "reset_pos_offset_occ")
                out.reset_pos_offset_occ = as_i();
            else if (key == "enlarge_bbox_occ")
                out.enlarge_bbox_occ = as_f();
            else if (key == "dampen_motion_occ")
                out.dampen_motion_occ = as_f();
            else if (key == "active_occ_to_lost_thresh")
                out.active_occ_to_lost_thresh = as_i();
            else if (key == "occ_cover_thresh")
                out.occ_cover_thresh = as_f();
            else if (key == "occ_reappear_window")
                out.occ_reappear_window = as_i();
            else if (key == "init_iou_suppress")
                out.init_iou_suppress = as_f();
            else if (key == "lost_match_thr")
                out.lost_match_thr = as_f();
            else if (key == "penalty_p")
                out.penalty_p = as_f();
            else if (key == "penalty_q")
                out.penalty_q = as_f();
            else if (key == "reduce_step")
                out.reduce_step = as_f();
            else if (key == "iou_weight")
                out.iou_weight = as_f();
            else if (key == "reid_weight")
                out.reid_weight = as_f();
            else if (key == "conf_weight")
                out.conf_weight = as_f();
            else if (key == "angle_weight")
                out.angle_weight = as_f();
            else if (key == "tai_thr")
                out.tai_thr = as_f();
            else if (key == "min_track_len")
                out.min_track_len = as_i();
            // Unknown keys are ignored: the Python trackers read each knob with
            // getattr(..., default), so extra YAML keys have no effect there
            // either.
        }
    } catch (const std::exception&) {
        return false;
    }
    result = std::move(out);
    return true;
}

bool resolve_tracker_config(const std::string& spec, TrackConfig& out) {
    if (spec.size() > 4 && (spec.rfind(".yaml") == spec.size() - 5 ||
                            spec.rfind(".yml") == spec.size() - 4))
        return load_tracker_config_yaml(spec, out);
    if (!default_tracker_config(spec, out)) {
        fprintf(stderr,
                "unknown tracker '%s' (expected "
                "bytetrack|botsort|ocsort|deepocsort|fasttrack|tracktrack "
                "or a tracker YAML path)\n",
                spec.c_str());
        return false;
    }
    return true;
}

std::unique_ptr<Tracker> create_tracker(const TrackConfig& cfg) {
    // with_reid=true engages the ReID cosine term through FrameInput.feats
    // (the official model="auto" detector-feature path); trackers that
    // never consume features (bytetrack/ocsort/fasttrack) simply ignore it,
    // and a featureless stream degrades to motion-only association.
    const bool needs_gmc = cfg.tracker_type == "botsort" ||
                           cfg.tracker_type == "deepocsort" ||
                           cfg.tracker_type == "tracktrack";
    if (needs_gmc && cfg.gmc_method != "sparseOptFlow" &&
        cfg.gmc_method != "none" && cfg.gmc_method != "None" &&
        cfg.gmc_method != "orb" && cfg.gmc_method != "ecc" &&
        cfg.gmc_method != "sift" && !cfg.gmc_method.empty())
        return nullptr;
    if (cfg.tracker_type == "bytetrack")
        return std::make_unique<BYTETracker>(cfg);
    if (cfg.tracker_type == "botsort") return std::make_unique<BOTSORT>(cfg);
    if (cfg.tracker_type == "ocsort") return std::make_unique<OCSORT>(cfg);
    if (cfg.tracker_type == "deepocsort")
        return std::make_unique<DEEPOCSORT>(cfg);
    if (cfg.tracker_type == "fasttrack")
        return std::make_unique<FASTTRACKER>(cfg);
    if (cfg.tracker_type == "tracktrack")
        return std::make_unique<TRACKTRACK>(cfg);
    fprintf(stderr, "unknown tracker_type '%s'\n", cfg.tracker_type.c_str());
    return nullptr;
}

}  // namespace tracking
}  // namespace aicore
