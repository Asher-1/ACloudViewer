// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/yolo/yolo_postprocess.hpp"

#include <Parallel.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <type_traits>

namespace yolo {

namespace {

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Exclusive-boundary IoU, identical to torchvision.ops.nms / box_iou.
inline float box_iou(const Detection& a, const Detection& b) {
    const float xx1 = std::max(a.x1, b.x1), yy1 = std::max(a.y1, b.y1);
    const float xx2 = std::min(a.x2, b.x2), yy2 = std::min(a.y2, b.y2);
    const float w = std::max(0.0f, xx2 - xx1), h = std::max(0.0f, yy2 - yy1);
    const float inter = w * h;
    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    const float u = area_a + area_b - inter;
    return u > 0.0f ? inter / u : 0.0f;
}

std::array<float, 3> covariance(const OBBDetection& box) {
    const float a = box.w * box.w / 12, b = box.h * box.h / 12;
    const float c = std::cos(box.angle), s = std::sin(box.angle);
    return {a * c * c + b * s * s, a * s * s + b * c * c, (a - b) * c * s};
}

float rotated_iou(const OBBDetection& a,
                  const OBBDetection& b,
                  const std::array<float, 3>& ac,
                  const std::array<float, 3>& bc) {
    // X-AnyLabeling batch_probiou, including its class-coordinate offset.
    constexpr float eps = 1e-7f;
    const float dx =
            (a.cx + a.class_id * 7680.0f) - (b.cx + b.class_id * 7680.0f);
    const float dy =
            (a.cy + a.class_id * 7680.0f) - (b.cy + b.class_id * 7680.0f);
    const float aa = ac[0] + bc[0], bb = ac[1] + bc[1], cc = ac[2] + bc[2];
    const float det = aa * bb - cc * cc;
    const float t1 = (aa * dy * dy + bb * dx * dx) / (det + eps) * 0.25f;
    const float t2 = -cc * dx * dy / (det + eps) * 0.5f;
    const float da = std::max(ac[0] * ac[1] - ac[2] * ac[2], 0.0f);
    const float db = std::max(bc[0] * bc[1] - bc[2] * bc[2], 0.0f);
    const float t3 =
            std::log(det / (4 * std::sqrt(da * db) + eps) + eps) * 0.5f;
    const float bd = std::clamp(t1 + t2 + t3, eps, 100.0f);
    return 1 - std::sqrt(1 - std::exp(-bd) + eps);
}

float csl_overlap(const OBBDetection& a, const OBBDetection& b) {
    // The pinned YOLOv5OBB adapter passes score as RotatedRect's angle in
    // degrees. Keep that source behavior independent of the predicted angle.
    using Point = std::array<double, 2>;
    const float mx = (a.cx + b.cx) * 0.5f;
    const float my = (a.cy + b.cy) * 0.5f;
    const auto corners = [&](const OBBDetection& box) {
        const double angle = box.score * 3.14159265358979323846 / 180;
        const double c = std::cos(angle), s = std::sin(angle);
        std::array<Point, 4> points;
        for (int i = 0; i < 4; ++i) {
            const double x = (i == 0 || i == 3 ? -0.5 : 0.5) * box.w;
            const double y = (i < 2 ? -0.5 : 0.5) * box.h;
            points[i] = {float(box.cx - mx + c * x - s * y),
                         float(box.cy - my + s * x + c * y)};
        }
        return points;
    };
    const auto left = corners(a), right = corners(b);
    const double eps = 1e-6 * std::max(a.w * a.h, b.w * b.h);
    bool identical = true;
    for (int i = 0; i < 4; ++i)
        identical &= std::abs(left[i][0] - right[i][0]) <= eps &&
                     std::abs(left[i][1] - right[i][1]) <= eps;
    if (identical) return 1;
    const auto side = [](const Point& p, const Point& q, const Point& r) {
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    };
    const auto contains = [&](const auto& outer, const auto& inner) {
        for (const auto& p : inner)
            for (int i = 0; i < 4; ++i)
                if (side(outer[i], outer[(i + 1) % 4], p) <= 0) return false;
        return true;
    };
    // OpenCV NMS treats INTERSECT_FULL as overlap one, including strict
    // containment. Its score filtering and greedy order are applied below.
    if (contains(left, right) || contains(right, left)) return 1;
    std::vector<Point> polygon(left.begin(), left.end());
    for (int edge = 0; edge < 4 && !polygon.empty(); ++edge) {
        std::vector<Point> clipped;
        const auto& p = right[edge];
        const auto& q = right[(edge + 1) % 4];
        Point previous = polygon.back();
        double before = side(p, q, previous);
        for (const auto& current : polygon) {
            const double after = side(p, q, current);
            if ((before >= 0) != (after >= 0)) {
                const double fraction = before / (before - after);
                clipped.push_back(
                        {previous[0] + fraction * (current[0] - previous[0]),
                         previous[1] + fraction * (current[1] - previous[1])});
            }
            if (after >= 0) clipped.push_back(current);
            previous = current;
            before = after;
        }
        polygon = std::move(clipped);
    }
    double area = 0;
    for (size_t i = 0; i < polygon.size(); ++i) {
        const auto& p = polygon[i];
        const auto& q = polygon[(i + 1) % polygon.size()];
        area += p[0] * q[1] - p[1] * q[0];
    }
    const float intersection = float(std::abs(area) * 0.5);
    const float total = a.w * a.h + b.w * b.h - intersection;
    return total > 0 ? intersection / total : 0;
}

struct Cand {
    int a;
    float score;
    int cls;
};

struct LinearAxis {
    std::vector<int> lo;
    std::vector<int> hi;
    std::vector<float> weight;
};

LinearAxis make_linear_axis(int src_size, int dst_size, int src_offset = 0) {
    LinearAxis axis;
    axis.lo.resize(dst_size);
    axis.hi.resize(dst_size);
    axis.weight.resize(dst_size);
    const float scale = (float)src_size / dst_size;
    for (int i = 0; i < dst_size; ++i) {
        const float src = (i + 0.5f) * scale - 0.5f;
        const int base = (int)std::floor(src);
        axis.lo[i] = src_offset + std::clamp(base, 0, src_size - 1);
        axis.hi[i] = src_offset + std::clamp(base + 1, 0, src_size - 1);
        axis.weight[i] = src - base;
    }
    return axis;
}

void resize_horizontal_rows(const float* src,
                            int src_w,
                            int src_h,
                            const LinearAxis& x_axis,
                            float* dst,
                            int dst_w) {
    CV_OMP_PARALLEL_FOR(schedule(static) num_threads(8) if (src_h >= 32))
    for (int y = 0; y < src_h; ++y) {
        const float* src_row = src + (size_t)y * src_w;
        float* dst_row = dst + (size_t)y * dst_w;
        for (int x = 0; x < dst_w; ++x) {
            const int x0 = x_axis.lo[x];
            const int x1 = x_axis.hi[x];
            const float wx = x_axis.weight[x];
            dst_row[x] = src_row[x0] * (1.0f - wx) + src_row[x1] * wx;
        }
    }
}

}  // namespace

std::vector<Detection> postprocess(const std::vector<float>& raw,
                                   int no,
                                   int na,
                                   const ModelMeta& meta,
                                   const float* anchors,
                                   const float* strides,
                                   const PostprocConfig& cfg) {
    const int nc = meta.nc;
    const int rm = meta.reg_max;
    const bool anchored = meta.anchors_per_cell > 1;
    const bool csl = anchored && meta.task == "obb" && meta.ne == 180;
    const int box_ch = anchored ? 5 : 4 * rm;
    if (no < box_ch + nc) {
        YOLO_LOG_ERROR("output channels %d < 4*reg_max + nc (%d)", no,
                       box_ch + nc);
        return {};
    }

    // Per-anchor best class, confidence filtered (shared by both heads).
    const float logit_thr = -std::log(1.0f / cfg.conf_thres - 1.0f);
    const float* cls_base = raw.data() + (size_t)box_ch * na;
    std::vector<Cand> cands;
    cands.reserve(na / 8);
    if (anchored) {
        for (int a = 0; a < na; ++a) {
            const float objectness = sigmoid(raw[(size_t)4 * na + a]);
            if (objectness <= cfg.conf_thres) continue;
            int cls = 0;
            float best = csl ? sigmoid(cls_base[a]) : cls_base[a];
            for (int c = 1; c < nc; ++c) {
                const float value = cls_base[(size_t)c * na + a];
                const float probability = csl ? sigmoid(value) : value;
                if (probability > best) {
                    best = probability;
                    cls = c;
                }
            }
            const float score = objectness * (csl ? best : sigmoid(best));
            if (score > cfg.conf_thres) cands.push_back({a, score, cls});
        }
    } else if (nc > 1) {
        std::vector<float> best(na, -INFINITY);
        std::vector<int> bc(na, 0);
        for (int c = 0; c < nc; c++) {
            const float* row = cls_base + (size_t)c * na;
            for (int a = 0; a < na; a++) {
                if (row[a] > best[a]) {
                    best[a] = row[a];
                    bc[a] = c;
                }
            }
        }
        if (meta.end2end) {
            // Detect26/OBB26/Pose26 end2end postprocess (head.py
            // get_topk_index): stage 1 takes the top max_det anchors by max
            // class, stage 2 takes the top max_det (anchor, class) pairs
            // among them - one anchor can legitimately emit one row per
            // class. The confidence filter runs after the cap in the
            // predictor's end2end branch, not here.
            const int k = std::min(cfg.max_det, na);
            std::vector<int> order(na);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return best[a] > best[b]; });
            cands.reserve((size_t)k * nc);
            for (int i = 0; i < k; i++) {
                const int a = order[i];
                for (int c = 0; c < nc; c++)
                    cands.push_back(
                            {a, sigmoid(cls_base[(size_t)c * na + a]), c});
            }
        } else {
            for (int a = 0; a < na; a++) {
                if (best[a] > logit_thr)
                    cands.push_back({a, sigmoid(best[a]), bc[a]});
            }
        }
    } else {
        for (int a = 0; a < na; a++) {
            if (meta.end2end || cls_base[a] > logit_thr)
                cands.push_back({a, sigmoid(cls_base[a]), 0});
        }
    }

    const auto selected_class = [&](int cls) {
        return cfg.class_filter.empty() ||
               std::find(cfg.class_filter.begin(), cfg.class_filter.end(),
                         cls) != cfg.class_filter.end();
    };
    // Source NMS applies class selection before max_nms/max_det. End-to-end
    // exports instead own their TopK; select from those rows only.
    if (!meta.end2end && !cfg.class_filter.empty())
        cands.erase(std::remove_if(cands.begin(), cands.end(),
                                   [&](const Cand& c) {
                                       return !selected_class(c.cls);
                                   }),
                    cands.end());

    // Cap the NMS input by confidence like ultralytics max_nms.
    if ((int)cands.size() > cfg.max_nms) {
        std::partial_sort(
                cands.begin(), cands.begin() + cfg.max_nms, cands.end(),
                [](const Cand& x, const Cand& y) { return x.score > y.score; });
        cands.resize(cfg.max_nms);
    }

    // DFL softmax scratch
    std::vector<float> probs(rm > 0 ? rm : 1);

    std::vector<int> level_starts, level_cells;
    if (anchored) {
        int start = 0;
        for (int l = 0; l < meta.nl; ++l) {
            int end = start;
            while (end < na && strides[end] == meta.strides[l]) ++end;
            const int count = end - start;
            if (!count || count % meta.anchors_per_cell) return {};
            level_starts.push_back(start);
            level_cells.push_back(count / meta.anchors_per_cell);
            start = end;
        }
        if (start != na) return {};
    }
    std::vector<Detection> dets;
    dets.reserve(cands.size());
    for (const Cand& cd : cands) {
        const int a = cd.a;
        const float ax = anchors[2 * a], ay = anchors[2 * a + 1],
                    st = strides[a];
        if (anchored) {
            int level = 0;
            while (level + 1 < meta.nl && a >= level_starts[level + 1]) ++level;
            const int prior = (a - level_starts[level]) / level_cells[level];
            const int index = 2 * (level * meta.anchors_per_cell + prior);
            const float cx = (2 * sigmoid(raw[a]) + ax - 1) * st;
            const float cy = (2 * sigmoid(raw[(size_t)na + a]) + ay - 1) * st;
            const float w = 2 * sigmoid(raw[(size_t)2 * na + a]);
            const float h = 2 * sigmoid(raw[(size_t)3 * na + a]);
            const float half_w = w * w * meta.anchor_wh[index] * 0.5f;
            const float half_h = h * h * meta.anchor_wh[index + 1] * 0.5f;
            dets.push_back({cx - half_w, cy - half_h, cx + half_w, cy + half_h,
                            cd.score, cd.cls, cd.a});
            continue;
        }
        float d[4];
        if (rm > 1) {
            for (int j = 0; j < 4; j++) {
                float m = -INFINITY;
                for (int t = 0; t < rm; t++)
                    m = std::max(m, raw[(size_t)(j * rm + t) * na + a]);
                float sum = 0.0f, val = 0.0f;
                for (int t = 0; t < rm; t++) {
                    probs[t] = std::exp(raw[(size_t)(j * rm + t) * na + a] - m);
                    sum += probs[t];
                }
                for (int t = 0; t < rm; t++) val += probs[t] * t;
                d[j] = val / sum;
            }
        } else {
            for (int j = 0; j < 4; j++) d[j] = raw[(size_t)j * na + a];
        }

        if (meta.end2end) {
            dets.push_back({(ax - d[0]) * st, (ay - d[1]) * st,
                            (ax + d[2]) * st, (ay + d[3]) * st, cd.score,
                            cd.cls, cd.a});
        } else {
            const float x1 = ax - d[0], y1 = ay - d[1], x2 = ax + d[2],
                        y2 = ay + d[3];
            const float cx = (x1 + x2) * 0.5f * st, cy = (y1 + y2) * 0.5f * st;
            const float w = (x2 - x1) * st, h = (y2 - y1) * st;
            dets.push_back({cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f,
                            cy + h * 0.5f, cd.score, cd.cls, cd.a});
        }
    }

    if (meta.end2end) {
        // Detect.postprocess topk (score descending) then the confidence
        // filter of the predictor's end2end branch keeps the order; cap at
        // max_det.
        std::stable_sort(dets.begin(), dets.end(),
                         [](const Detection& x, const Detection& y) {
                             return x.score > y.score;
                         });
        if ((int)dets.size() > cfg.max_det) dets.resize(cfg.max_det);
        std::vector<Detection> kept;
        kept.reserve(dets.size());
        for (const Detection& d : dets)
            if (d.score > cfg.conf_thres && selected_class(d.class_id))
                kept.push_back(d);
        return kept;
    }

    // OBB owns rotated suppression after dist2rbox; axis-aligned NMS here
    // would irreversibly discard valid oriented boxes.
    if (meta.task == "obb") return dets;

    // Greedy class-aware NMS
    std::vector<int> order(dets.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
        return dets[x].score > dets[y].score;
    });
    std::vector<int> keep;
    keep.reserve(std::min((size_t)cfg.max_det, dets.size()));
    for (int i : order) {
        bool suppressed = false;
        for (int k : keep) {
            if (dets[k].class_id == dets[i].class_id &&
                box_iou(dets[k], dets[i]) > cfg.iou_thres) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) keep.push_back(i);
        if ((int)keep.size() == cfg.max_det) break;
    }

    std::vector<Detection> out;
    out.reserve(keep.size());
    for (int k : keep) out.push_back(dets[k]);
    return out;
}

namespace {
// Bilinear mask composition for one detection (Ultralytics process_mask with
// upsample: bilinear logits -> crop to box -> > 0). m already carries the
// canvas window (x, y, w, h) and zeroed bits. The mixed logit
// v = mc . proto is linear in the proto channels, so it is evaluated once on
// the proto-grid sub-rectangle covering the window (plus the 1-cell bilinear
// margin) and interpolated to canvas pixel centres afterwards: O(box area).
template <bool Probabilities, bool CropLogits = false>
void compose_mask_bilinear(SegMask& m,
                           const Detection& d,
                           const float* mc,
                           int nm,
                           const std::vector<float>& proto,
                           int proto_w,
                           int proto_h,
                           int canvas_w,
                           int canvas_h) {
    using Value = std::conditional_t<Probabilities, double, float>;
    // Per-axis sample table: canvas pixel centre -> two proto cells + weight.
    struct Tap {
        int i0, i1;
        Value f;
    };
    auto build = [](int start, int count, int proto_n, int canvas_n,
                    std::vector<Tap>& taps, int& lo, int& hi) {
        taps.resize(count);
        lo = proto_n;
        hi = -1;
        const Value scale = Value(proto_n) / canvas_n;
        for (int i = 0; i < count; i++) {
            // The pinned reference's IPP resize uses an affine offset in
            // double. Preserve the original float pixel-centre expression
            // for the existing logit mode.
            const Value u =
                    Probabilities ? Value(start + i) * scale + (scale - 1) * .5
                                  : (Value(start + i) + .5f) * scale - .5f;
            const Value fl = std::floor(u);
            Tap t;
            t.f = u - fl;
            t.i0 = std::clamp((int)fl, 0, proto_n - 1);
            t.i1 = std::clamp((int)fl + 1, 0, proto_n - 1);
            taps[i] = t;
            lo = std::min(lo, t.i0);
            hi = std::max(hi, t.i1);
        }
    };
    std::vector<Tap> tx, ty;
    int gx0, gx1, gy0, gy1;  // inclusive proto-grid range
    build(m.x, m.w, proto_w, canvas_w, tx, gx0, gx1);
    build(m.y, m.h, proto_h, canvas_h, ty, gy0, gy1);
    const int gw = gx1 - gx0 + 1, gh = gy1 - gy0 + 1;

    // The pinned NumPy probability path promotes the proto matrix to double.
    // Keep the legacy logit arithmetic in float, unchanged. Only the sampled
    // proto window is stored (8 bytes/cell for the probability policy).
    std::vector<Value> grid((size_t)gw * gh);
    const size_t plane = (size_t)proto_w * proto_h;
    for (int gy = 0; gy < gh; gy++) {
        for (int gx = 0; gx < gw; gx++) {
            const float* pc =
                    proto.data() + (size_t)(gy0 + gy) * proto_w + (gx0 + gx);
            Value v = 0;
            for (int c = 0; c < nm; c++)
                v += Value(mc[c]) * pc[(size_t)c * plane];
            if constexpr (Probabilities || CropLogits) {
                const int x = gx0 + gx, y = gy0 + gy;
                const float sx = float(proto_w) / canvas_w;
                const float sy = float(proto_h) / canvas_h;
                v = x >= (CropLogits ? d.x1 * sx : d.x1 * proto_w / canvas_w) &&
                                    x < (CropLogits
                                                 ? d.x2 * sx
                                                 : d.x2 * proto_w / canvas_w) &&
                                    y >= (CropLogits ? d.y1 * sy
                                                     : d.y1 * proto_h /
                                                               canvas_h) &&
                                    y < (CropLogits ? d.y2 * sy
                                                    : d.y2 * proto_h / canvas_h)
                            ? (Probabilities ? Value(1) / (1 + std::exp(-v))
                                             : v)
                            : 0.0;
            }
            grid[(size_t)gy * gw + gx] = v;
        }
    }

    // Box crop on canvas pixel indices (crop_mask: x1 <= x < x2).
    for (int j = 0; j < m.h; j++) {
        const int y = m.y + j;
        if (!Probabilities && !CropLogits &&
            ((float)y < d.y1 || (float)y >= d.y2))
            continue;
        const Tap& a = ty[j];
        const Value* r0 = &grid[(size_t)(a.i0 - gy0) * gw];
        const Value* r1 = &grid[(size_t)(a.i1 - gy0) * gw];
        for (int i = 0; i < m.w; i++) {
            const int x = m.x + i;
            if (!Probabilities && !CropLogits &&
                ((float)x < d.x1 || (float)x >= d.x2))
                continue;
            const Tap& b = tx[i];
            const int c0 = b.i0 - gx0, c1 = b.i1 - gx0;
            const Value top = (Probabilities || CropLogits)
                                      ? r0[c0] * (1 - b.f) + r0[c1] * b.f
                                      : r0[c0] + (r0[c1] - r0[c0]) * b.f;
            const Value bot = (Probabilities || CropLogits)
                                      ? r1[c0] * (1 - b.f) + r1[c1] * b.f
                                      : r1[c0] + (r1[c1] - r1[c0]) * b.f;
            const Value v = (Probabilities || CropLogits)
                                    ? top * (1 - a.f) + bot * a.f
                                    : top + (bot - top) * a.f;
            if (v > (Probabilities ? 0.5 : 0.0))
                m.bits[(size_t)j * m.w + i] = 1;
        }
    }
}

}  // namespace

std::vector<SegMask> compose_masks(const std::vector<Detection>& dets,
                                   const std::vector<float>& raw,
                                   int na,
                                   const ModelMeta& meta,
                                   const std::vector<float>& proto,
                                   int proto_w,
                                   int proto_h,
                                   int canvas_w,
                                   int canvas_h,
                                   aicore_yolo_mask_policy policy) {
    std::vector<SegMask> masks(dets.size());
    const int nm = meta.nm;
    if (nm <= 0 || (int)proto.size() != nm * proto_w * proto_h ||
        proto_w <= 0 || proto_h <= 0 || canvas_w <= 0 || canvas_h <= 0)
        return masks;

    const int mc_base =
            (meta.anchors_per_cell > 1 ? 5 : 4 * meta.reg_max) + meta.nc;
    for (size_t k = 0; k < dets.size(); k++) {
        const Detection& d = dets[k];
        if (d.anchor < 0 || d.anchor >= na) continue;

        const bool probabilities =
                policy == AICORE_YOLO_MASK_BILINEAR_PROBABILITIES;
        const bool ultralytics = policy == AICORE_YOLO_MASK_ULTRALYTICS;
        const float sx = float(proto_w) / canvas_w;
        const float sy = float(proto_h) / canvas_h;
        const int px1 = std::clamp(
                (int)std::ceil(ultralytics ? d.x1 * sx
                                           : d.x1 * proto_w / canvas_w),
                0, proto_w);
        const int px2 = std::clamp(
                (int)std::ceil(ultralytics ? d.x2 * sx
                                           : d.x2 * proto_w / canvas_w),
                0, proto_w);
        const int py1 = std::clamp(
                (int)std::ceil(ultralytics ? d.y1 * sy
                                           : d.y1 * proto_h / canvas_h),
                0, proto_h);
        const int py2 = std::clamp(
                (int)std::ceil(ultralytics ? d.y2 * sy
                                           : d.y2 * proto_h / canvas_h),
                0, proto_h);
        // Cropping precedes bilinear upsampling for these policies. The
        // window must cover the retained proto cells and their half-cell
        // interpolation support, including pixels outside the source box.
        const bool crop_proto = probabilities || ultralytics;
        const int x1 = std::clamp(
                (int)std::floor(crop_proto ? (px1 - .5) * canvas_w / proto_w
                                           : d.x1),
                0, canvas_w - 1);
        const int y1 = std::clamp(
                (int)std::floor(crop_proto ? (py1 - .5) * canvas_h / proto_h
                                           : d.y1),
                0, canvas_h - 1);
        const int x2 = std::clamp(
                (int)std::ceil(crop_proto ? (px2 + .5) * canvas_w / proto_w
                                          : d.x2),
                x1 + 1, canvas_w);
        const int y2 = std::clamp(
                (int)std::ceil(crop_proto ? (py2 + .5) * canvas_h / proto_h
                                          : d.y2),
                y1 + 1, canvas_h);
        SegMask& m = masks[k];
        m.x = x1;
        m.y = y1;
        m.w = x2 - x1;
        m.h = y2 - y1;
        m.bits.assign((size_t)m.w * m.h, 0);
        if (policy != AICORE_YOLO_MASK_BILINEAR_LOGITS && !ultralytics &&
            (px2 <= px1 || py2 <= py1))
            continue;

        float mc[64];
        if (nm > 64) {
            m.w = m.h = 0;
            continue;
        }
        // Source v5 NMS multiplies every channel after objectness, including
        // mask coefficients. Positive scaling matters before sigmoid/resize.
        const float mask_scale =
                probabilities && meta.anchors_per_cell > 1
                        ? sigmoid(raw[(size_t)4 * na + d.anchor])
                        : 1.f;
        for (int c = 0; c < nm; c++)
            mc[c] = raw[(size_t)(mc_base + c) * na + d.anchor] * mask_scale;

        if (probabilities) {
            compose_mask_bilinear<true>(m, d, mc, nm, proto, proto_w, proto_h,
                                        canvas_w, canvas_h);
            continue;
        }
        if (ultralytics) {
            compose_mask_bilinear<false, true>(m, d, mc, nm, proto, proto_w,
                                               proto_h, canvas_w, canvas_h);
            continue;
        }
        if (policy == AICORE_YOLO_MASK_BILINEAR_LOGITS) {
            compose_mask_bilinear<false>(m, d, mc, nm, proto, proto_w, proto_h,
                                         canvas_w, canvas_h);
            continue;
        }

        for (int py = py1; py < py2; py++) {
            const int by0 = std::max(
                    (int)std::ceil((float)py * canvas_h / proto_h), y1);
            const int by1 = std::min(
                    (int)std::ceil((float)(py + 1) * canvas_h / proto_h), y2);
            for (int px = px1; px < px2; px++) {
                const float* pc = proto.data() + (size_t)py * proto_w + px;
                float v = 0.0f;
                for (int c = 0; c < nm; c++)
                    v += mc[c] * pc[(size_t)c * proto_w * proto_h];
                if (sigmoid(v) <= 0.5f) continue;
                const int bx0 = std::max(
                        (int)std::ceil((float)px * canvas_w / proto_w), x1);
                const int bx1 = std::min(
                        (int)std::ceil((float)(px + 1) * canvas_w / proto_w),
                        x2);
                for (int y = by0; y < by1; y++) {
                    std::memset(&m.bits[(size_t)(y - y1) * m.w + (bx0 - x1)], 1,
                                (size_t)(bx1 - bx0));
                }
            }
        }
    }
    return masks;
}

std::vector<PoseDetection> postprocess_pose(const std::vector<float>& raw,
                                            int no,
                                            int na,
                                            const ModelMeta& meta,
                                            const float* anchors,
                                            const float* strides,
                                            const PostprocConfig& cfg) {
    // Box/class candidate selection and ordering are identical to detect; the
    // keypoint decode is a per-anchor affine transform that commutes with the
    // filter, so reuse postprocess and decode only the surviving anchors.
    std::vector<Detection> dets =
            postprocess(raw, no, na, meta, anchors, strides, cfg);
    const int nk = meta.nk;
    const int kpt_base = 4 * meta.reg_max + meta.nc;
    std::vector<PoseDetection> out;
    out.reserve(dets.size());
    for (const Detection& d : dets) {
        const int a = d.anchor;
        if (a < 0 || nk <= 0) continue;
        PoseDetection pd;
        pd.det = d;
        pd.kpts.resize(nk);
        const float ax = anchors[2 * a], ay = anchors[2 * a + 1],
                    st = strides[a];
        const float scale = (float)meta.kpt_scale;
        const float offset = (1.0f - scale) * 0.5f;
        for (int k = 0; k < nk; k += meta.kpt_ndim) {
            // Pose26: (raw + grid)*stride; Pose: (2*raw + grid-.5)*stride.
            // Visibility is independent of the coordinate encoding.
            pd.kpts[k] = (raw[(size_t)(kpt_base + k) * na + a] * scale + ax +
                          offset) *
                         st;
            pd.kpts[k + 1] = (raw[(size_t)(kpt_base + k + 1) * na + a] * scale +
                              ay + offset) *
                             st;
            if (meta.kpt_ndim == 3)
                pd.kpts[k + 2] =
                        sigmoid(raw[(size_t)(kpt_base + k + 2) * na + a]);
        }
        out.push_back(std::move(pd));
    }
    return out;
}

std::vector<OBBDetection> postprocess_obb(const std::vector<float>& raw,
                                          int no,
                                          int na,
                                          const ModelMeta& meta,
                                          const float* anchors,
                                          const float* strides,
                                          const PostprocConfig& cfg) {
    if (meta.anchors_per_cell > 1 && meta.ne == 180) {
        PostprocConfig source_cfg = cfg;
        source_cfg.max_nms = na;  // This adapter has no max_nms truncation.
        const auto candidates =
                postprocess(raw, no, na, meta, anchors, strides, source_cfg);
        std::vector<OBBDetection> boxes;
        for (const auto& d : candidates) {
            int bin = 0;
            float best = sigmoid(raw[(size_t)(5 + meta.nc) * na + d.anchor]);
            for (int i = 1; i < 180; ++i) {
                const float value =
                        sigmoid(raw[(size_t)(5 + meta.nc + i) * na + d.anchor]);
                if (value > best) {
                    best = value;
                    bin = i;
                }
            }
            boxes.push_back({(d.x1 + d.x2) * 0.5f, (d.y1 + d.y2) * 0.5f,
                             d.x2 - d.x1, d.y2 - d.y1,
                             float((90 - bin) * 3.14159265358979323846 / 180),
                             d.score, d.class_id, d.anchor});
        }
        std::stable_sort(
                boxes.begin(), boxes.end(),
                [](const auto& a, const auto& b) { return a.score > b.score; });
        std::vector<OBBDetection> kept;
        // O(k^2) matches source greedy, class-agnostic rotated NMS. Only
        // retained boxes suppress later candidates; no pair matrix is needed.
        for (const auto& box : boxes) {
            bool suppressed = false;
            for (const auto& previous : kept)
                if (csl_overlap(box, previous) > cfg.iou_thres) {
                    suppressed = true;
                    break;
                }
            if (!suppressed) kept.push_back(box);
            if ((int)kept.size() == cfg.max_det) break;
        }
        // rbox2poly's first edge follows its height axis. Preserve the source
        // polygon vertex order and direction through the existing typed OBB.
        for (auto& box : kept) {
            std::swap(box.w, box.h);
            box.angle += 1.57079632679489661923f;
        }
        std::reverse(kept.begin(), kept.end());
        return kept;
    }
    // Reuse class selection and DFL projection. Non-end-to-end OBB candidates
    // reach this owner before suppression; OBB26 retains its existing TopK.
    std::vector<Detection> dets =
            postprocess(raw, no, na, meta, anchors, strides, cfg);
    const int angle_base = 4 * meta.reg_max + meta.nc;
    std::vector<OBBDetection> out;
    out.reserve(dets.size());
    for (const Detection& d : dets) {
        const int a = d.anchor;
        if (a < 0) continue;
        const float ax = anchors[2 * a], ay = anchors[2 * a + 1],
                    st = strides[a];
        const float lt_x = meta.reg_max == 1 ? raw[a] : ax - d.x1 / st;
        const float lt_y =
                meta.reg_max == 1 ? raw[(size_t)na + a] : ay - d.y1 / st;
        const float rb_x =
                meta.reg_max == 1 ? raw[(size_t)2 * na + a] : d.x2 / st - ax;
        const float rb_y =
                meta.reg_max == 1 ? raw[(size_t)3 * na + a] : d.y2 / st - ay;
        const float angle = raw[(size_t)angle_base * na + a];
        const float ang = meta.angle_logits ? (sigmoid(angle) - 0.25f) *
                                                      3.14159265358979323846f
                                            : angle;
        const float cos_a = std::cos(ang), sin_a = std::sin(ang);
        const float xf = (rb_x - lt_x) * 0.5f, yf = (rb_y - lt_y) * 0.5f;
        const float cx = (xf * cos_a - yf * sin_a + ax) * st;
        const float cy = (xf * sin_a + yf * cos_a + ay) * st;
        const float w = (lt_x + rb_x) * st, h = (lt_y + rb_y) * st;
        out.push_back({cx, cy, w, h, ang, d.score, d.class_id, d.anchor});
    }
    if (meta.end2end) return out;

    std::stable_sort(out.begin(), out.end(),
                     [](const OBBDetection& a, const OBBDetection& b) {
                         return a.score > b.score;
                     });
    std::vector<std::array<float, 3>> covariances;
    covariances.reserve(out.size());
    for (const auto& box : out) covariances.push_back(covariance(box));
    std::vector<OBBDetection> kept;
    // O(n^2) pair comparisons reproduce numpy_nms_rotated's upper triangle:
    // even a suppressed higher-score box suppresses later overlapping boxes.
    // Stream the comparisons to avoid the upstream n*n matrix allocation.
    for (size_t i = 0; i < out.size(); ++i) {
        float maximum = 0;
        for (size_t j = 0; j < i && maximum < cfg.iou_thres; ++j)
            maximum = std::max(maximum,
                               rotated_iou(out[j], out[i], covariances[j],
                                           covariances[i]));
        if (maximum < cfg.iou_thres) kept.push_back(out[i]);
        if ((int)kept.size() == cfg.max_det) break;
    }
    return kept;
}

std::vector<uint8_t> semantic_restore_logits(const std::vector<float>& logits,
                                             int nc,
                                             int grid_w,
                                             int grid_h,
                                             int canvas_w,
                                             int canvas_h,
                                             int source_w,
                                             int source_h) {
    if (nc <= 0 || nc > 255 || grid_w <= 0 || grid_h <= 0 || canvas_w <= 0 ||
        canvas_h <= 0 || source_w <= 0 || source_h <= 0 ||
        logits.size() != (size_t)nc * grid_w * grid_h) {
        return {};
    }

    // This is ops.scale_masks' exact padding calculation. nearbyint provides
    // Python round's ties-to-even behavior under the default rounding mode.
    const float gain =
            std::min((float)canvas_h / source_h, (float)canvas_w / source_w);
    const float pad_w =
            (canvas_w - (int)std::nearbyint(source_w * gain)) / 2.0f;
    const float pad_h =
            (canvas_h - (int)std::nearbyint(source_h * gain)) / 2.0f;
    const int left = (int)std::nearbyint(pad_w - 0.1f);
    const int top = (int)std::nearbyint(pad_h - 0.1f);
    const int right = canvas_w - (int)std::nearbyint(pad_w + 0.1f);
    const int bottom = canvas_h - (int)std::nearbyint(pad_h + 0.1f);
    const int crop_w = right - left;
    const int crop_h = bottom - top;
    if (left < 0 || top < 0 || right > canvas_w || bottom > canvas_h ||
        crop_w <= 0 || crop_h <= 0) {
        return {};
    }

    const LinearAxis grid_x = make_linear_axis(grid_w, canvas_w);
    const LinearAxis grid_y = make_linear_axis(grid_h, canvas_h);
    const LinearAxis source_x = make_linear_axis(crop_w, source_w, left);
    const LinearAxis source_y = make_linear_axis(crop_h, source_h);

    // Two separable stages preserve the exact bilinear operation order while
    // avoiding four source reads for both dimensions at every output pixel.
    // The first buffer is grid-height x canvas-width; the second is the
    // cropped canvas-height x source-width. Both are reused for every class.
    std::vector<float> grid_horizontal((size_t)grid_h * canvas_w);
    std::vector<float> crop_horizontal((size_t)crop_h * source_w);
    std::vector<float> best_score((size_t)source_w * source_h, -INFINITY);
    std::vector<uint8_t> class_map((size_t)source_w * source_h, 0);
    const size_t grid_plane = (size_t)grid_w * grid_h;

    for (int c = 0; c < nc; ++c) {
        resize_horizontal_rows(logits.data() + (size_t)c * grid_plane, grid_w,
                               grid_h, grid_x, grid_horizontal.data(),
                               canvas_w);
        CV_OMP_PARALLEL_FOR(schedule(static) num_threads(8) if (crop_h >= 64))
        for (int y = 0; y < crop_h; ++y) {
            const int canvas_y = y + top;
            const int y0 = grid_y.lo[canvas_y];
            const int y1 = grid_y.hi[canvas_y];
            const float wy = grid_y.weight[canvas_y];
            float* dst = crop_horizontal.data() + (size_t)y * source_w;
            for (int x = 0; x < source_w; ++x) {
                const int x0 = source_x.lo[x];
                const int x1 = source_x.hi[x];
                const float wx = source_x.weight[x];
                const float v0 =
                        grid_horizontal[(size_t)y0 * canvas_w + x0] *
                                (1.0f - wx) +
                        grid_horizontal[(size_t)y0 * canvas_w + x1] * wx;
                const float v1 =
                        grid_horizontal[(size_t)y1 * canvas_w + x0] *
                                (1.0f - wx) +
                        grid_horizontal[(size_t)y1 * canvas_w + x1] * wx;
                dst[x] = v0 * (1.0f - wy) + v1 * wy;
            }
        }
        CV_OMP_PARALLEL_FOR(schedule(static) num_threads(8) if (source_h >= 64))
        for (int y = 0; y < source_h; ++y) {
            const int y0 = source_y.lo[y];
            const int y1 = source_y.hi[y];
            const float wy = source_y.weight[y];
            for (int x = 0; x < source_w; ++x) {
                const float score =
                        crop_horizontal[(size_t)y0 * source_w + x] *
                                (1.0f - wy) +
                        crop_horizontal[(size_t)y1 * source_w + x] * wy;
                const size_t px = (size_t)y * source_w + x;
                if (score > best_score[px]) {
                    best_score[px] = score;
                    class_map[px] = (uint8_t)c;
                }
            }
        }
    }
    return class_map;
}

std::vector<float> classify_softmax(const std::vector<float>& logits) {
    std::vector<float> p(logits.size());
    if (logits.empty()) return p;
    const float m = *std::max_element(logits.begin(), logits.end());
    float sum = 0.0f;
    for (size_t i = 0; i < logits.size(); i++) {
        p[i] = std::exp(logits[i] - m);
        sum += p[i];
    }
    for (float& v : p) v /= sum;
    return p;
}

std::vector<float> pool_obj_feats(const ObjFeatLevel* levels,
                                  int n_levels,
                                  int* out_dim) {
    *out_dim = 0;
    if (levels == nullptr || n_levels <= 0) return {};
    for (int l = 0; l < n_levels; l++) {
        const ObjFeatLevel& lv = levels[l];
        if (lv.data == nullptr || lv.c <= 0 || lv.w <= 0 || lv.h <= 0)
            return {};
        if (*out_dim == 0 || lv.c < *out_dim) *out_dim = lv.c;
    }
    const int s = *out_dim;
    size_t total = 0;
    for (int l = 0; l < n_levels; l++) {
        if (levels[l].c % s != 0) return {};  // torch reshape would throw
        total += (size_t)levels[l].w * levels[l].h;
    }
    std::vector<float> out(total * (size_t)s, 0.0f);
    size_t base = 0;
    for (int l = 0; l < n_levels; l++) {
        const ObjFeatLevel& lv = levels[l];
        const int group = lv.c / s;  // channels per averaged group
        const int hw = lv.w * lv.h;
        for (int p = 0; p < hw; p++) {
            float* dst = &out[(base + (size_t)p) * (size_t)s];
            for (int k = 0; k < s; k++) {
                // Group k averages the contiguous channels
                // [k*group, (k+1)*group) of this position.
                const float* src = lv.data + (size_t)k * group * hw + p;
                float acc = 0.0f;
                for (int j = 0; j < group; j++) acc += src[(size_t)j * hw];
                dst[k] = acc / (float)group;
            }
        }
        base += (size_t)hw;
    }
    return out;
}

}  // namespace yolo
