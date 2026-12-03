// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "common/image_utils.hpp"

namespace aicore {
namespace img {

// --------------------------------------------------------------------------
// separable AA resample, 8bpc fixed point
// --------------------------------------------------------------------------
namespace {

double filter_bilinear(double x) {
    x = std::fabs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}
double filter_bicubic(double x) {  // a = -0.5 (PIL and torch AA both)
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

struct Coeffs {
    int ksize = 0;               // max taps per output
    std::vector<int> xmin, xsz;  // per output
    std::vector<int32_t> k;      // out * ksize quantized taps
    int prec = 22;
};

// PIL precompute_coeffs + normalize_coeffs_8bpc, or torch's
// _compute_index_ranges_int16_weights (same double weights; int16 with the
// largest precision whose max tap fits, capped at 22 bits).
Coeffs make_coeffs(int in,
                   int out,
                   ResampleFilter f,
                   ResampleImpl impl,
                   std::vector<double>* floating = nullptr) {
    const double support0 = f == ResampleFilter::Bilinear ? 1.0 : 2.0;
    const double scale = double(in) / out;
    const double fs = std::max(scale, 1.0);
    const double support = support0 * fs;
    const double ss = 1.0 / fs;
    Coeffs c;
    c.ksize = int(std::ceil(support)) * 2 + 1;
    c.xmin.resize(out);
    c.xsz.resize(out);
    std::vector<double> w(size_t(out) * c.ksize, 0.0);
    double wmax = 0.0;
    for (int xx = 0; xx < out; ++xx) {
        const double center = (xx + 0.5) * scale;
        int xmin = int(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = int(center + support + 0.5);
        if (xmax > in) xmax = in;
        xmax -= xmin;
        double* k = &w[size_t(xx) * c.ksize];
        double ww = 0.0;
        for (int x = 0; x < xmax; ++x) {
            const double t = (x + xmin - center + 0.5) * ss;
            const double v = f == ResampleFilter::Bilinear ? filter_bilinear(t)
                                                           : filter_bicubic(t);
            k[x] = v;
            ww += v;
        }
        for (int x = 0; x < xmax; ++x) {
            if (ww != 0.0) k[x] /= ww;
            wmax = std::max(wmax, k[x]);
        }
        c.xmin[xx] = xmin;
        c.xsz[xx] = xmax;
    }
    if (floating) {
        *floating = std::move(w);
        return c;
    }
    if (impl == ResampleImpl::kTorch) {
        int p = 0;
        for (; p < 22; ++p)
            if (int(0.5 + wmax * double(1 << (p + 1))) >= (1 << 15)) break;
        c.prec = p;
    } else {
        c.prec = 22;
    }
    c.k.resize(w.size());
    const double m = double(1 << c.prec);
    for (size_t i = 0; i < w.size(); ++i)
        c.k[i] = w[i] < 0 ? int32_t(-0.5 + w[i] * m) : int32_t(0.5 + w[i] * m);
    return c;
}

inline uint8_t clip8(int64_t v, int prec) {
    v >>= prec;
    return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v);
}

Image pass_h(const Image& s, int ow, const Coeffs& c) {
    Image d;
    d.width = ow;
    d.height = s.height;
    d.rgb.resize(size_t(ow) * s.height * 3);
    const int64_t init = int64_t(1) << (c.prec - 1);
    for (int y = 0; y < s.height; ++y) {
        const uint8_t* sr = s.rgb.data() + size_t(y) * s.width * 3;
        uint8_t* dr = d.rgb.data() + size_t(y) * ow * 3;
        for (int x = 0; x < ow; ++x) {
            const int32_t* k = &c.k[size_t(x) * c.ksize];
            const int x0 = c.xmin[x], n = c.xsz[x];
            int64_t a0 = init, a1 = init, a2 = init;
            for (int j = 0; j < n; ++j) {
                const uint8_t* p = sr + size_t(x0 + j) * 3;
                a0 += int64_t(p[0]) * k[j];
                a1 += int64_t(p[1]) * k[j];
                a2 += int64_t(p[2]) * k[j];
            }
            dr[3 * x] = clip8(a0, c.prec);
            dr[3 * x + 1] = clip8(a1, c.prec);
            dr[3 * x + 2] = clip8(a2, c.prec);
        }
    }
    return d;
}

Image pass_v(const Image& s, int oh, const Coeffs& c) {
    Image d;
    d.width = s.width;
    d.height = oh;
    d.rgb.resize(size_t(s.width) * oh * 3);
    const int64_t init = int64_t(1) << (c.prec - 1);
    const size_t row = size_t(s.width) * 3;
    std::vector<int64_t> acc(row);
    for (int y = 0; y < oh; ++y) {
        const int32_t* k = &c.k[size_t(y) * c.ksize];
        std::fill(acc.begin(), acc.end(), init);
        for (int j = 0; j < c.xsz[y]; ++j) {
            const uint8_t* sr = s.rgb.data() + size_t(c.xmin[y] + j) * row;
            const int64_t kj = k[j];
            for (size_t i = 0; i < row; ++i) acc[i] += int64_t(sr[i]) * kj;
        }
        uint8_t* dr = d.rgb.data() + size_t(y) * row;
        for (size_t i = 0; i < row; ++i) dr[i] = clip8(acc[i], c.prec);
    }
    return d;
}

}  // namespace

Image resize_u8_antialias(const Image& src,
                          int out_w,
                          int out_h,
                          ResampleFilter f,
                          ResampleImpl impl) {
    if (src.empty() || out_w <= 0 || out_h <= 0 ||
        static_cast<size_t>(src.width) >
                std::numeric_limits<size_t>::max() / 3 / src.height ||
        static_cast<size_t>(out_w) >
                std::numeric_limits<size_t>::max() / 3 / out_h)
        throw std::invalid_argument("invalid antialiased resize dimensions");
    Image cur;
    cur.width = src.width;
    cur.height = src.height;
    cur.rgb.resize(static_cast<size_t>(src.width) * src.height * 3);
    for (int y = 0; y < src.height; ++y) {
        uint8_t* row = cur.rgb.data() + static_cast<size_t>(y) * src.width * 3;
        if (src.channels == 3 && !src.bgr) {
            std::memcpy(row, src.row(y), static_cast<size_t>(src.width) * 3);
        } else {
            for (int x = 0; x < src.width; ++x)
                for (int channel = 0; channel < 3; ++channel)
                    row[x * 3 + channel] = src.channel(x, y, channel);
        }
    }
    const bool vertical_first =
            impl == ResampleImpl::kPil13 && src.height > out_h &&
            int64_t(src.height) - out_h > (int64_t(src.width) - out_w) * 2;
    if (vertical_first)
        cur = pass_v(cur, out_h, make_coeffs(src.height, out_h, f, impl));
    if (out_w != src.width)
        cur = pass_h(cur, out_w, make_coeffs(src.width, out_w, f, impl));
    if (!vertical_first && out_h != src.height)
        cur = pass_v(cur, out_h, make_coeffs(src.height, out_h, f, impl));
    return cur;
}

std::vector<float> resize_f32_bilinear_pil(const float* chw,
                                           int width,
                                           int height,
                                           int channels,
                                           int out_width,
                                           int out_height) {
    if (!chw || width <= 0 || height <= 0 || channels <= 0 || out_width <= 0 ||
        out_height <= 0 ||
        size_t(std::max(width, out_width)) >
                std::numeric_limits<size_t>::max() / sizeof(float) /
                        std::max(height, out_height) / channels)
        throw std::invalid_argument("invalid float resize dimensions");
    std::vector<float> current(chw, chw + size_t(width) * height * channels);
    // Pillow 13 chooses the vertical pass first when it reduces height more
    // than twice the horizontal reduction. The float intermediate makes this
    // order observable even though each one-dimensional kernel is identical.
    const bool vertical_first =
            height > out_height &&
            int64_t(height) - out_height > (int64_t(width) - out_width) * 2;
    const int axes[] = {vertical_first ? 1 : 0, vertical_first ? 0 : 1};
    for (int axis : axes) {
        const int input_size = axis ? height : width;
        const int output_size = axis ? out_height : out_width;
        if (input_size == output_size) continue;
        std::vector<double> weights;
        const auto coeffs =
                make_coeffs(input_size, output_size, ResampleFilter::Bilinear,
                            ResampleImpl::kPil, &weights);
        const int next_width = axis ? width : out_width;
        const int next_height = axis ? out_height : height;
        std::vector<float> next(size_t(next_width) * next_height * channels);
        for (int c = 0; c < channels; ++c)
            for (int y = 0; y < next_height; ++y)
                for (int x = 0; x < next_width; ++x) {
                    const int position = axis ? y : x;
                    const double* kernel =
                            weights.data() + size_t(position) * coeffs.ksize;
                    double sum = 0.0;
                    for (int j = 0; j < coeffs.xsz[position]; ++j) {
                        const int source_x =
                                axis ? x : coeffs.xmin[position] + j;
                        const int source_y =
                                axis ? coeffs.xmin[position] + j : y;
                        sum += current[(size_t(c) * height + source_y) * width +
                                       source_x] *
                               kernel[j];
                    }
                    next[(size_t(c) * next_height + y) * next_width + x] =
                            float(sum);
                }
        current = std::move(next);
        width = next_width;
        height = next_height;
    }
    return current;
}

}  // namespace img
}  // namespace aicore
