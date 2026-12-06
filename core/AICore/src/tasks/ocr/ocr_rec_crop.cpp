// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/ocr/ocr_rec_crop.hpp"

#include <PointProjectionTools.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <vector>

// Line-for-line ports of the OpenCV 4.10 paths cv2 takes for this crop:
// getPerspectiveTransform (8x8 LUImpl), invert (3x3 closed form),
// WarpPerspectiveInvoker (32x32 blocks, parallel_for_ stripes)
// and remapBicubic with the fixed-point INTER_CUBIC table. Mixed float /
// double expressions keep upstream's operand types; the TU is compiled
// with -ffp-contract=off (core/AICore/CMakeLists.txt) because upstream's
// baseline x86-64 build never fuses a*b+c.

namespace aicore {
namespace ocr {
namespace {

struct Pt2f {
    float x, y;
};

// OpenCV 4.10 imgwarp.cpp INTER_CUBIC fixed-point table (initInterTab2D).
constexpr int kInterBits = 5;
constexpr int kInterTabSize = 1 << kInterBits;
constexpr int kRemapCoefBits = 15;
constexpr int kRemapCoefScale = 1 << kRemapCoefBits;

struct BicubicTab {
    short w[kInterTabSize * kInterTabSize][16];
};

void interpolateCubic(float x, float* coeffs) {
    const float A = -0.75f;
    coeffs[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    coeffs[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    coeffs[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    coeffs[3] = 1.f - coeffs[0] - coeffs[1] - coeffs[2];
}

// saturate_cast<short>(float): cvRound (nearest-even) then clamp.
short saturateShort(float v) {
    const long r = std::lrint(v);
    return (short)std::clamp<long>(r, SHRT_MIN, SHRT_MAX);
}

BicubicTab makeBicubicTab() {
    BicubicTab t{};
    float tab1d[kInterTabSize * 4];
    const float scale = 1.f / kInterTabSize;
    for (int i = 0; i < kInterTabSize; i++)
        interpolateCubic(i * scale, tab1d + i * 4);
    const int ksize = 4;
    for (int i = 0; i < kInterTabSize; i++)
        for (int j = 0; j < kInterTabSize; j++) {
            short* itab = t.w[i * kInterTabSize + j];
            int isum = 0;
            for (int k1 = 0; k1 < ksize; k1++) {
                const float vy = tab1d[i * ksize + k1];
                for (int k2 = 0; k2 < ksize; k2++) {
                    const float v = vy * tab1d[j * ksize + k2];
                    isum += itab[k1 * ksize + k2] =
                            saturateShort(v * kRemapCoefScale);
                }
            }
            if (isum != kRemapCoefScale) {
                const int diff = isum - kRemapCoefScale;
                const int ksize2 = ksize / 2;
                int Mk1 = ksize2, Mk2 = ksize2, mk1 = ksize2, mk2 = ksize2;
                for (int k1 = ksize2; k1 < ksize2 + 2; k1++)
                    for (int k2 = ksize2; k2 < ksize2 + 2; k2++) {
                        if (itab[k1 * ksize + k2] < itab[mk1 * ksize + mk2])
                            mk1 = k1, mk2 = k2;
                        else if (itab[k1 * ksize + k2] >
                                 itab[Mk1 * ksize + Mk2])
                            Mk1 = k1, Mk2 = k2;
                    }
                if (diff < 0)
                    itab[Mk1 * ksize + Mk2] =
                            (short)(itab[Mk1 * ksize + Mk2] - diff);
                else
                    itab[mk1 * ksize + mk2] =
                            (short)(itab[mk1 * ksize + mk2] - diff);
            }
        }
    return t;
}

const BicubicTab& bicubicTab() {
    static const BicubicTab tab = makeBicubicTab();
    return tab;
}

// matrix_decomp.cpp LUImpl<double> (eps = DBL_EPSILON * 100), one rhs.
bool luSolve(double A[8][8], double b[8]) {
    const int m = 8;
    for (int i = 0; i < m; i++) {
        int k = i;
        for (int j = i + 1; j < m; j++)
            if (std::abs(A[j][i]) > std::abs(A[k][i])) k = j;
        if (std::abs(A[k][i]) < DBL_EPSILON * 100) return false;
        if (k != i) {
            for (int j = i; j < m; j++) std::swap(A[i][j], A[k][j]);
            std::swap(b[i], b[k]);
        }
        const double d = -1 / A[i][i];
        for (int j = i + 1; j < m; j++) {
            const double alpha = A[j][i] * d;
            for (int c = i + 1; c < m; c++) A[j][c] += alpha * A[i][c];
            b[j] += alpha * b[i];
        }
    }
    for (int i = m - 1; i >= 0; i--) {
        double s = b[i];
        for (int c = i + 1; c < m; c++) s -= A[i][c] * b[c];
        b[i] = s / A[i][i];
    }
    return true;
}

// getPerspectiveTransform(src, dst, DECOMP_LU) then invert(DECOMP_LU) of
// the 3x3 (closed form): the destination -> source map warpPerspective
// samples with.
bool inverseWarpMatrix(const Pt2f src[4], const Pt2f dst[4], double M[9]) {
    double a[8][8], b[8];
    for (int i = 0; i < 4; ++i) {
        a[i][0] = a[i + 4][3] = src[i].x;
        a[i][1] = a[i + 4][4] = src[i].y;
        a[i][2] = a[i + 4][5] = 1;
        a[i][3] = a[i][4] = a[i][5] = a[i + 4][0] = a[i + 4][1] = a[i + 4][2] =
                0;
        // float products, as upstream (Point2f operands)
        a[i][6] = -src[i].x * dst[i].x;
        a[i][7] = -src[i].y * dst[i].x;
        a[i + 4][6] = -src[i].x * dst[i].y;
        a[i + 4][7] = -src[i].y * dst[i].y;
        b[i] = dst[i].x;
        b[i + 4] = dst[i].y;
    }
    // A singular transform has a zero inverse in cv2.warpPerspective; the
    // caller preserves its top-left BORDER_REPLICATE sampling below.
    if (!luSolve(a, b)) return false;
    double S[9];
    for (int i = 0; i < 8; ++i) S[i] = b[i];
    S[8] = 1.;
    auto s = [&](int y, int x) { return S[y * 3 + x]; };
    double d =
            s(0, 0) * ((double)s(1, 1) * s(2, 2) - (double)s(1, 2) * s(2, 1)) -
            s(0, 1) * ((double)s(1, 0) * s(2, 2) - (double)s(1, 2) * s(2, 0)) +
            s(0, 2) * ((double)s(1, 0) * s(2, 1) - (double)s(1, 1) * s(2, 0));
    if (d == 0.) return false;
    d = 1. / d;
    M[0] = (s(1, 1) * s(2, 2) - s(1, 2) * s(2, 1)) * d;
    M[1] = (s(0, 2) * s(2, 1) - s(0, 1) * s(2, 2)) * d;
    M[2] = (s(0, 1) * s(1, 2) - s(0, 2) * s(1, 1)) * d;
    M[3] = (s(1, 2) * s(2, 0) - s(1, 0) * s(2, 2)) * d;
    M[4] = (s(0, 0) * s(2, 2) - s(0, 2) * s(2, 0)) * d;
    M[5] = (s(0, 2) * s(1, 0) - s(0, 0) * s(1, 2)) * d;
    M[6] = (s(1, 0) * s(2, 1) - s(1, 1) * s(2, 0)) * d;
    M[7] = (s(0, 1) * s(2, 0) - s(0, 0) * s(2, 1)) * d;
    M[8] = (s(0, 0) * s(1, 1) - s(0, 1) * s(1, 0)) * d;
    return true;
}

// saturate_cast<int>(double) after upstream's [INT_MIN, INT_MAX] clamp.
int roundToInt(double v) { return (int)std::lrint(v); }
short saturateShortInt(int v) {
    return (short)std::clamp(v, (int)SHRT_MIN, (int)SHRT_MAX);
}

}  // namespace

void minAreaRectBox(const int (*pts)[2],
                    int count,
                    float box[4][2],
                    float* minSide) {
    cloudViewer::PointProjectionTools::minimumAreaRectangle(pts, count, box,
                                                            minSide);
    Pt2f p[4];
    for (int i = 0; i < 4; ++i) p[i] = {box[i][0], box[i][1]};
    // sorted(points, key=x) (stable), then the upstream index pick.
    std::stable_sort(p, p + 4,
                     [](const Pt2f& l, const Pt2f& r) { return l.x < r.x; });
    int ia, ib, ic, id;
    if (p[1].y > p[0].y) {
        ia = 0;
        id = 1;
    } else {
        ia = 1;
        id = 0;
    }
    if (p[3].y > p[2].y) {
        ib = 2;
        ic = 3;
    } else {
        ib = 3;
        ic = 2;
    }
    const int order[4] = {ia, ib, ic, id};
    for (int i = 0; i < 4; ++i) {
        box[i][0] = p[order[i]].x;
        box[i][1] = p[order[i]].y;
    }
}

void rotateCropSize(const float box[4][2], int* width, int* height) {
    // np.linalg.norm of a float32 difference: float32 x*x + y*y (no fused
    // multiply-add), float32 sqrt.
    auto norm = [&](int i, int j) {
        const float dx = box[i][0] - box[j][0];
        const float dy = box[i][1] - box[j][1];
        const float sq = dx * dx + dy * dy;
        return std::sqrt(sq);
    };
    *width = (int)std::max(norm(0, 1), norm(2, 3));
    *height = (int)std::max(norm(0, 3), norm(1, 2));
}

bool warpPerspectiveCubicReplicate(const aicore::img::Image& src,
                                   const float box[4][2],
                                   int width,
                                   int height,
                                   std::uint8_t* dst) {
    std::memset(dst, 0, static_cast<size_t>(width) * height * 3);
    if (width <= 0 || height <= 0 || src.empty()) return false;
    const Pt2f from[4] = {{box[0][0], box[0][1]},
                          {box[1][0], box[1][1]},
                          {box[2][0], box[2][1]},
                          {box[3][0], box[3][1]}};
    const Pt2f to[4] = {{0, 0},
                        {(float)width, 0},
                        {(float)width, (float)height},
                        {0, (float)height}};
    double M[9];
    if (!inverseWarpMatrix(from, to, M)) std::fill(M, M + 9, 0.0);

    const BicubicTab& tab = bicubicTab();
    const int sw = src.width, sh = src.height, scn = src.channels;
    const int cmap[3] = {src.channel_index(0), src.channel_index(1),
                         src.channel_index(2)};
    const unsigned width1 = (unsigned)std::max(sw - 3, 0);
    const unsigned height1 = (unsigned)std::max(sh - 3, 0);
    // remapBicubic<FixedPtCast<int, uchar, 15>> for one destination pixel.
    auto sample = [&](int sxy0, int sxy1, int alpha, std::uint8_t* out) {
        const int sx = sxy0 - 1, sy = sxy1 - 1;
        const short* w = tab.w[alpha];
        int xs[4], ys[4];
        const bool inside = (unsigned)sx < width1 && (unsigned)sy < height1;
        for (int i = 0; i < 4; ++i) {
            // BORDER_REPLICATE borderInterpolate
            xs[i] = inside ? sx + i : std::clamp(sx + i, 0, sw - 1);
            ys[i] = inside ? sy + i : std::clamp(sy + i, 0, sh - 1);
        }
        for (int c = 0; c < 3; ++c) {
            int sum = 0;
            for (int i = 0; i < 4; ++i) {
                const std::uint8_t* row = src.row(ys[i]);
                for (int j = 0; j < 4; ++j)
                    sum += row[xs[j] * scn + cmap[c]] * w[i * 4 + j];
            }
            out[c] = (std::uint8_t)std::clamp(
                    (sum + (1 << (kRemapCoefBits - 1))) >> kRemapCoefBits, 0,
                    255);
        }
    };

    // WarpPerspectiveInvoker block walk. The per-row origin X0/Y0/W0 is
    // taken at each block's first column, so the floating-point result
    // depends on the block grid, which depends on the parallel_for_ stripe
    // split (nstripes = total / 65536, independent of the thread count).
    const int kBlock = 32;
    int bh0 = std::min(kBlock / 2, height);
    const int bw0 = std::min(kBlock * kBlock / bh0, width);
    bh0 = std::min(kBlock * kBlock / bw0, height);
    const double total = static_cast<double>(width) * height;
    const double nstripesD = total / (double)(1 << 16);
    const int len = height;
    int nstripes = (int)std::lrint(
            nstripesD <= 0 ? (double)len
                           : std::min(std::max(nstripesD, 1.), (double)len));
    if (len <= 1) nstripes = 1;
    for (int s = 0; s < nstripes; ++s) {
        int r0 = 0, r1 = len;
        if (nstripes > 1) {
            r0 = (int)(((uint64_t)s * len + nstripes / 2) / nstripes);
            r1 = s + 1 >= nstripes
                         ? len
                         : (int)(((uint64_t)(s + 1) * len + nstripes / 2) /
                                 nstripes);
        }
        for (int y = r0; y < r1; y += bh0) {
            for (int x = 0; x < width; x += bw0) {
                const int bw = std::min(bw0, width - x);
                const int bh = std::min(bh0, r1 - y);
                for (int y1 = 0; y1 < bh; y1++) {
                    const double X0 = M[0] * x + M[1] * (y + y1) + M[2];
                    const double Y0 = M[3] * x + M[4] * (y + y1) + M[5];
                    const double W0 = M[6] * x + M[7] * (y + y1) + M[8];
                    std::uint8_t* drow =
                            dst + (static_cast<size_t>(y + y1) * width + x) * 3;
                    for (int x1 = 0; x1 < bw; x1++) {
                        double W = W0 + M[6] * x1;
                        W = W ? kInterTabSize / W : 0;
                        const double fX =
                                std::max((double)INT_MIN,
                                         std::min((double)INT_MAX,
                                                  (X0 + M[0] * x1) * W));
                        const double fY =
                                std::max((double)INT_MIN,
                                         std::min((double)INT_MAX,
                                                  (Y0 + M[3] * x1) * W));
                        const int X = roundToInt(fX);
                        const int Y = roundToInt(fY);
                        const int alpha =
                                (Y & (kInterTabSize - 1)) * kInterTabSize +
                                (X & (kInterTabSize - 1));
                        sample(saturateShortInt(X >> kInterBits),
                               saturateShortInt(Y >> kInterBits), alpha,
                               drow + x1 * 3);
                    }
                }
            }
        }
    }
    return true;
}

}  // namespace ocr
}  // namespace aicore
