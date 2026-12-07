// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "common/source_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace aicore::source_math {
void welford_normalize(const float* input,
                       float* output,
                       int columns,
                       float epsilon) {
    float mean = 0.f, variance = 0.f;
    for (int col = 0; col < columns; ++col) {
        const float difference = input[col] - mean;
        mean += difference / (col + 1);
        variance += difference * (input[col] - mean);
    }
    const float denominator = std::sqrt(variance / columns + epsilon);
    for (int col = 0; col < columns; ++col)
        output[col] = (input[col] - mean) / denominator;
}

void centered_normalize(const float* x, float* y, int columns, float epsilon) {
    float mean = 0.f, variance = 0.f;
    for (int col = 0; col < columns; ++col) mean += x[col];
    mean /= columns;
    for (int col = 0; col < columns; ++col) {
        y[col] = x[col] - mean;
        variance += y[col] * y[col];
    }
    const float denominator = std::sqrt(variance / columns + epsilon);
    for (int col = 0; col < columns; ++col) y[col] /= denominator;
}

void affine_normalize(const float* input,
                      float* output,
                      const float* scale,
                      const float* bias,
                      int columns,
                      float epsilon) {
    // Source fused LayerNorm: double mean, eight-lane FMA variance and
    // fused affine transform. Keep this distinct from ReduceMean/RMSNorm
    // and the older standalone Welford kernel above.
    double sum = 0.;
    for (int col = 0; col < columns; ++col) sum += input[col];
    const float mean = float(sum / columns);
    float square[8] = {};
    for (int col = 0; col < columns; ++col) {
        const float value = input[col] - mean;
        square[col % 8] = std::fma(value, value, square[col % 8]);
    }
    const float variance = ((square[0] + square[4]) + (square[2] + square[6])) +
                           ((square[1] + square[5]) + (square[3] + square[7]));
    const float inverse = 1.f / std::sqrt(variance / columns + epsilon);
    for (int col = 0; col < columns; ++col)
        output[col] =
                std::fma((input[col] - mean) * inverse, scale[col], bias[col]);
}

void residual_normalize(const float* x, float* y, int columns, float epsilon) {
    // Fused residual LayerNorm uses E[x^2] - E[x]^2, unlike the standalone
    // Welford kernel. Preserve scalar accumulation and final division.
    float mean = 0.f, square = 0.f;
    for (int col = 0; col < columns; ++col) {
        mean += x[col];
        square += x[col] * x[col];
    }
    mean /= columns;
    const float denominator =
            std::sqrt(square / columns - mean * mean + epsilon);
    for (int col = 0; col < columns; ++col)
        y[col] = (x[col] - mean) / denominator;
}

static float reduce(const float* x,
                    int n,
                    float mean = 0.f,
                    bool square = false) {
    auto value = [&](int index) {
        const float v = x[index] - mean;
        return square ? v * v : x[index];
    };
    int index = 0;
    float result = 0.f;
    if (n >= 8) {
        float a[4], b[4];
        for (int lane = 0; lane < 4; ++lane) {
            a[lane] = value(lane);
            b[lane] = value(lane + 4);
        }
        for (index = 8; index + 8 <= n; index += 8)
            for (int lane = 0; lane < 4; ++lane) {
                a[lane] += value(index + lane);
                b[lane] += value(index + lane + 4);
            }
        for (int lane = 0; lane < 4; ++lane) a[lane] += b[lane];
        if (index + 4 <= n) {
            for (int lane = 0; lane < 4; ++lane) a[lane] += value(index + lane);
            index += 4;
        }
        result = (a[0] + a[2]) + (a[1] + a[3]);
    }
    for (; index < n; ++index) result += value(index);
    return result;
}
void reduce_rows(const float* input, float* output, int rows, int n) {
    for (int row = 0; row < rows; ++row)
        output[row] = reduce(input + row * n, n);
}
void group_norm(const float* input, float* output, int groups, int n) {
    for (int group = 0; group < groups; ++group) {
        const float* x = input + group * n;
        float* y = output + group * n;
        const float mean = reduce(x, n) / n;
        const float scale =
                1.f / std::sqrt(reduce(x, n, mean, true) / n + 1e-5f);
        const float shift = 0.f - mean * scale;
        for (int i = 0; i < n; ++i) y[i] = x[i] * scale + shift;
    }
}
static float trig(float value, bool cosine) {
    float x = std::fabs(value);
    const float rounded = x * 0.636619746685028076171875f + 12582912.f;
    uint32_t quadrant;
    std::memcpy(&quadrant, &rounded, sizeof(quadrant));
    const float y = rounded - 12582912.f;
    x = y * -1.5703125f + x;
    x = y * -0.000483989715576171875f + x;
    x = y * 1.62865035235881805419921875e-7f + x;
    x = y * 5.5644315544167710640977020375430583953857421875e-11f + x;
    const float square = x * x;
    float c = 2.4372266125283204019069671630859375e-5f;
    c = c * square - 0.00138865201734006404876708984375f;
    c = c * square + 0.041666619479656219482421875f;
    c = c * square - 0.5f;
    c = c * square + 1.f;
    float s =
            -0.0001959234114083702898469196984621021329076029360294342041015625f;
    s = s * square +
        0.00833268736556168516937947998712843400426208972930908203125f;
    s = s * square - 0.166666620398229825550373561782180331647396087646484375f;
    s *= square;
    s = s * x + x;
    float result = (quadrant & 1) ? (cosine ? s : c) : (cosine ? c : s);
    uint32_t bits, original;
    std::memcpy(&bits, &result, sizeof(bits));
    std::memcpy(&original, &value, sizeof(original));
    const uint32_t sign =
            cosine ? ((quadrant + 1) << 30) : ((quadrant << 30) ^ original);
    bits ^= sign & 0x80000000u;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
void trig_rows(const float* input, float* output, int n, int cosine) {
    for (int index = 0; index < n; ++index)
        output[index] = trig(input[index], cosine);
}
void grid(const float* image,
          const float* grid,
          float* output,
          int w,
          int h,
          int c,
          int ow,
          int oh,
          int batch,
          int begin,
          int step,
          bool manual) {
    for (int index = begin; index < ow * oh * batch; index += step) {
        int b = index / (ow * oh), hw = index % (ow * oh);
        float x = ((grid[index * 2] + 1.f) * w - 1.f) / 2.f,
              y = ((grid[index * 2 + 1] + 1.f) * h - 1.f) / 2.f;
        int x1 = std::floor(x), y1 = std::floor(y), x2 = x1 + 1, y2 = y1 + 1;
        float weights[4] = {(y2 - y) * (x2 - x), (y2 - y) * (x - x1),
                            (y - y1) * (x2 - x), (y - y1) * (x - x1)};
        for (int channel = 0; channel < c; ++channel) {
            const float* plane = image + (b * c + channel) * w * h;
            auto pixel = [&](int sx, int sy) {
                return sx >= 0 && sx < w && sy >= 0 && sy < h
                               ? plane[sy * w + sx]
                               : 0.f;
            };
            output[(b * c + channel) * ow * oh + hw] =
                    manual ? weights[0] * pixel(x1, y1) +
                                     weights[2] * pixel(x1, y2) +
                                     weights[1] * pixel(x2, y1) +
                                     weights[3] * pixel(x2, y2)
                           : weights[0] * pixel(x1, y1) +
                                     weights[1] * pixel(x2, y1) +
                                     weights[2] * pixel(x1, y2) +
                                     weights[3] * pixel(x2, y2);
        }
    }
}

void logistic(const float* input, float* output, int n) {
    for (int i = 0; i < n; ++i) {
        const float x = std::clamp(input[i], -18.f, 18.f);
        const float square = x * x;
        float p = std::fma(square, 4.37031012579801e-11f, 1.15627324459942e-7f);
        for (float c :
             {6.08574864600143e-5f, 8.51377133304701e-3f, 2.48287947061529e-1f})
            p = std::fma(p, square, c);
        p *= x;
        float q = std::fma(square, 6.10247389755681e-13f, 5.76102136993427e-9f);
        for (float c : {6.29106785017040e-6f, 1.70198817374094e-3f,
                        1.16817656904453e-1f, 9.93151921023180e-1f})
            q = std::fma(q, square, c);
        output[i] = std::max(0.f, p / q + .5f);
    }
}

static void log_packet(const float* input, float* output, int n) {
    for (int i = 0; i < n; ++i) {
        const float value = input[i];
        if (value == 0.f) {
            output[i] = -std::numeric_limits<float>::infinity();
            continue;
        }
        if (!(value > 0.f) || std::isinf(value)) {
            output[i] = std::log(value);
            continue;
        }
        int exponent;
        float x = std::frexp(std::max(value, std::numeric_limits<float>::min()),
                             &exponent);
        float e = exponent;
        const bool small = x < 0.707106781186547524f;
        const float extra = small ? x : 0.f;
        x -= 1.f;
        if (small) e -= 1.f;
        x += extra;
        float numerator = 0.18256296349849254f * x + 1.0000000190281063f;
        numerator = numerator * x + 1.0000000190281136f;
        numerator *= x;
        float denominator = 0.049616247954120038f * x + 0.59923249590823520f;
        denominator = denominator * x + 1.4999999999999927f;
        denominator = denominator * x + 1.f;
        output[i] = e * 0.693147180559945309417232121458176568f +
                    numerator / denominator;
    }
}

void log_rows(const float* input, float* output, int n, int threads) {
    // Source ElementWiseKernel: Log cost 15, four bytes read and written.
    // Preserve its logical partitions even when this small O(n) initializer
    // runs serially: scalar logf at packet heads/tails rounds differently.
    constexpr double cost = 15.0 + 8.0 * 11.0 / 64.0;
    int block = n;
    if (threads > 1 && int((n * cost - 100000.0) / 100000.0 + .9) > 1) {
        block = std::min(n, std::max((n + 4 * threads - 1) / (4 * threads),
                                     int(40000.0 / cost)));
        const int maximum = std::min(n, 2 * block);
        int count = (n + block - 1) / block;
        double efficiency =
                double(count) / (((count + threads - 1) / threads) * threads);
        while (efficiency < 1.0 && count > 1) {
            const int coarser = (n + count - 2) / (count - 1);
            if (coarser > maximum) break;
            count = (n + coarser - 1) / coarser;
            const double candidate =
                    double(count) /
                    (((count + threads - 1) / threads) * threads);
            if (candidate + .01 >= efficiency) {
                block = coarser;
                efficiency = std::max(efficiency, candidate);
            }
        }
    }
    for (int first = 0; first < n; first += block) {
        const int last = std::min(n, first + block);
        const int begin = std::min(last, (first + 3) / 4 * 4);
        const int end = begin + (last - begin) / 4 * 4;
        for (int i = first; i < begin; ++i) output[i] = std::log(input[i]);
        log_packet(input + begin, output + begin, end - begin);
        for (int i = end; i < last; ++i) output[i] = std::log(input[i]);
    }
}

float exp(float x) {
    x = std::max(x, -88.3762626647949f);
    const float biased = std::fma(x, 1.44269504088896341f, 12582912.f);
    const float m = biased - 12582912.f;
    x = std::fma(m, -6.93145752e-1f, x);
    x = std::fma(m, -1.42860677e-6f, x);
    uint32_t bits;
    std::memcpy(&bits, &biased, 4);
    bits = (bits << 23) + 0x3f800000u;
    float scale;
    std::memcpy(&scale, &bits, 4);
    float p = 0x1.694000p-10f;
    p = std::fma(p, x, 0x1.125edcp-7f);
    p = std::fma(p, x, 0x1.555b5ap-5f);
    p = std::fma(p, x, 0x1.555450p-3f);
    p = std::fma(p, x, 0x1.fffff6p-2f);
    p = std::fma(p, x, 1.f);
    p = std::fma(p, x, 1.f);
    return p * scale;
}

float erf(float value) {
    const float a = std::min(std::fabs(value), 3.925f);
    float p;
    if (a <= 0.921875f) {
        const float square = a * a;
        p = -5.99104969e-4f;
        for (float c : {4.99339588e-3f, -2.67667342e-2f, 1.12818025e-1f,
                        -3.76124859e-1f, 1.28379151e-1f})
            p = std::fma(p, square, c);
        p = std::fma(p, a, a);
    } else {
        p = 1.72948930e-5f;
        for (float c : {-3.83208680e-4f, 3.88393435e-3f, -2.42545605e-2f,
                        1.06777847e-1f, 6.34846687e-1f, 1.28717512e-1f})
            p = std::fma(p, a, c);
        p = -std::fma(p, a, a);
        p = std::max(p, -88.3762626647949f);
        const float r =
                std::fma(p, 1.44269504088896341f, 12582912.f) - 12582912.f;
        float x = std::fma(r, -6.93145752e-1f, p);
        x = std::fma(r, -1.42860677e-6f, x);
        float y = 1.38319808e-3f;
        for (float c : {8.37550033e-3f, 4.16689515e-2f, 1.66664466e-1f,
                        4.99999851e-1f, 1.f, 1.f})
            y = std::fma(y, x, c);
        const uint32_t bits = uint32_t(int32_t(r) + 127) << 23;
        float scale;
        std::memcpy(&scale, &bits, 4);
        p = 1.f - y * scale;
    }
    return std::copysign(p, value);
}

void softmax_rows(const float* input, float* output, int rows, int columns) {
    for (int row = 0; row < rows; ++row) {
        const float* x = input + row * columns;
        float* y = output + row * columns;
        float maximum = x[0];
        for (int col = 1; col < columns; ++col)
            maximum = std::max(maximum, x[col]);
        float lanes[8]{};
        for (int col = 0; col < columns; ++col) {
            y[col] = exp(x[col] - maximum);
            lanes[col % 8] += y[col];
        }
        const float sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                          ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        const float inverse = 1.f / sum;
        for (int col = 0; col < columns; ++col) y[col] *= inverse;
    }
}

void gelu_rows(const float* input, float* output, int64_t count) {
    for (int64_t i = 0; i < count; ++i)
        output[i] = (0.5f * input[i]) *
                    (erf(input[i] * 0.70710678118654752440f) + 1.f);
}

}  // namespace aicore::source_math
