// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconScene.h"

#include <QFileInfo>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "MultiViewReconSceneExport.h"
#include "MultiViewReconWorker.h"

namespace MultiViewReconScene {
namespace {

bool allFinite3(const float* p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

// geometry_confidence runs inside the shared reconstruction driver on the
// camera-frame points (depth-normal edges and invalid pixels are already 0
// there); a non-finite or negative value still publishes as 0.
float displayConfidence(float c) {
    return std::isfinite(c) && c >= 0.0f ? c : 0.0f;
}

QByteArray plyHeader(qint64 count) {
    return QByteArray("ply\nformat binary_little_endian 1.0\nelement vertex ") +
           QByteArray::number(count) +
           "\nproperty float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           "end_header\n";
}

// np.pad(mask, radius) is zero-padded at the borders.
template <typename T>
QVector<T> padZeros(const QVector<T>& src, int w, int h, int radius) {
    const int pw = w + 2 * radius, ph = h + 2 * radius;
    QVector<T> dst((size_t)pw * ph, T(0));
    for (int y = 0; y < h; ++y) {
        std::memcpy(dst.data() + (size_t)(y + radius) * pw + radius,
                    src.constData() + (size_t)y * w, (size_t)w * sizeof(T));
    }
    return dst;
}

// sliding_window_view(..., size).any(): one pass over the padded mask.
QVector<quint8> windowAny(
        const QVector<quint8>& padded, int pw, int ph, int size, bool alongX) {
    const int ow = alongX ? pw - size + 1 : pw,
              oh = alongX ? ph : ph - size + 1;
    QVector<quint8> out((size_t)ow * oh, 0);
    for (int y = 0; y < oh; ++y) {
        quint8* line = out.data() + (size_t)y * ow;
        for (int x = 0; x < ow; ++x) {
            quint8 v = 0;
            for (int k = 0; k < size && !v; ++k) {
                const int sx = alongX ? x + k : x, sy = alongX ? y : y + k;
                v = padded[(size_t)sy * pw + sx];
            }
            line[x] = v;
        }
    }
    return out;
}

QVector<quint8> windowAll(
        const QVector<quint8>& padded, int pw, int ph, int size, bool alongX) {
    const int ow = alongX ? pw - size + 1 : pw,
              oh = alongX ? ph : ph - size + 1;
    QVector<quint8> out((size_t)ow * oh, 1);
    for (int y = 0; y < oh; ++y) {
        quint8* line = out.data() + (size_t)y * ow;
        for (int x = 0; x < ow; ++x) {
            quint8 v = 1;
            for (int k = 0; k < size && v; ++k) {
                const int sx = alongX ? x + k : x, sy = alongX ? y : y + k;
                v = padded[(size_t)sy * pw + sx];
            }
            line[x] = v;
        }
    }
    return out;
}

// _background_motion_mask: dilation radius 5 (11x11 any), separable.
QVector<quint8> backgroundMotionMask(const QVector<quint8>& native,
                                     int w,
                                     int h) {
    const int r = kBackgroundMaskDilationPixels, size = 2 * r + 1;
    QVector<quint8> padded = padZeros(native, w, h, r);
    QVector<quint8> horizontal =
            windowAny(padded, w + 2 * r, h + 2 * r, size, true);
    // The horizontal pass yields w x (h + 2r); the vertical pass folds the
    // rows.
    return windowAny(horizontal, w, h + 2 * r, size, false);
}

// _trajectory_motion_mask: erosion radius 2 (5x5 all), separable.
QVector<quint8> trajectoryMotionMask(const QVector<quint8>& native,
                                     int w,
                                     int h) {
    const int r = kTrajectoryMaskErosionPixels, size = 2 * r + 1;
    QVector<quint8> padded = padZeros(native, w, h, r);
    QVector<quint8> horizontal =
            windowAll(padded, w + 2 * r, h + 2 * r, size, true);
    // The horizontal pass yields w x (h + 2r); the vertical pass folds the
    // rows.
    return windowAll(horizontal, w, h + 2 * r, size, false);
}

QVector<quint8> nativeMotionMask(const float* probability, size_t plane) {
    QVector<quint8> mask(plane, 0);
    for (size_t i = 0; i < plane; ++i) {
        const float p = probability[i];
        mask[i] = (std::isfinite(p) && p >= kMotionMaskThreshold) ? 1 : 0;
    }
    return mask;
}

// colorsys.hls_to_rgb
void hlsToRgb(float h, float l, float s, float* rgb) {
    const auto hue2rgb = [](float p, float q, float t) {
        if (t < 0) t += 1;
        if (t > 1) t -= 1;
        if (t < 1.0f / 6) return p + (q - p) * 6 * t;
        if (t < 1.0f / 2) return q;
        if (t < 2.0f / 3) return p + (q - p) * (2.0f / 3 - t) * 6;
        return p;
    };
    if (s <= 0) {
        rgb[0] = rgb[1] = rgb[2] = l;
        return;
    }
    const float q = l < 0.5f ? l * (1 + s) : l + s - l * s;
    const float p = 2 * l - q;
    rgb[0] = hue2rgb(p, q, h + 1.0f / 3);
    rgb[1] = hue2rgb(p, q, h);
    rgb[2] = hue2rgb(p, q, h - 1.0f / 3);
}

// Official viewer seeded PRNG (viewer/point-sampling.js): mulberry32.
class Mulberry32 {
public:
    explicit Mulberry32(quint32 seed) : m_state(seed) {}
    double next() {
        m_state += 0x6D2B79F5u;
        quint32 t = m_state;
        t = (t ^ (t >> 15)) * (t | 1u);
        t ^= t + (t ^ (t >> 7)) * (t | 61u);
        return double((t ^ (t >> 14)) & 0xFFFFFFFFu) / 4294967296.0;
    }

private:
    quint32 m_state;
};

// 64x64 -> 128-bit product (MSVC has no __int128).
inline void mul64(quint64 a, quint64 b, quint64* high, quint64* low) {
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 p = (unsigned __int128)a * b;
    *high = quint64(p >> 64);
    *low = quint64(p);
#else
    const quint64 a0 = a & 0xffffffffULL, a1 = a >> 32;
    const quint64 b0 = b & 0xffffffffULL, b1 = b >> 32;
    const quint64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const quint64 mid =
            (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
    *low = (mid << 32) | (p00 & 0xffffffffULL);
    *high = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

}  // namespace

// ---- numpy.random.default_rng(seed) --------------------------------------

NumpyPcg64::NumpyPcg64(quint32 seed) {
    // SeedSequence(seed): pool_size 4, entropy [seed], no spawn key
    // (numpy/random/bit_generator.pyx mix_entropy / generate_state).
    quint32 pool[4];
    quint32 hashConst = 0x43b0d7e5u;  // INIT_A
    const auto hashmix = [&hashConst](quint32 value) {
        value ^= hashConst;
        hashConst *= 0x931e8875u;  // MULT_A
        value *= hashConst;
        return value ^ (value >> 16);
    };
    for (int i = 0; i < 4; ++i) pool[i] = hashmix(i == 0 ? seed : 0u);
    for (int src = 0; src < 4; ++src)
        for (int dst = 0; dst < 4; ++dst)
            if (src != dst) {
                const quint32 y = hashmix(pool[src]);
                const quint32 r = 0xca01f9ddu * pool[dst] - 0x4973f715u * y;
                pool[dst] = r ^ (r >> 16);
            }
    // generate_state(4, uint64): 8 uint32 words, little-endian pairs.
    quint64 words[4] = {0, 0, 0, 0};
    hashConst = 0x8b51f9ddu;  // INIT_B
    for (int i = 0; i < 8; ++i) {
        quint32 v = pool[i % 4];
        v ^= hashConst;
        hashConst *= 0x58f38dedu;  // MULT_B
        v *= hashConst;
        v ^= v >> 16;
        words[i / 2] |= quint64(v) << (32 * (i % 2));
    }
    // pcg64_set_seed + pcg64_srandom_r (src/pcg64): state = words[0:2],
    // increment sequence = words[2:4].
    m_high = 0;
    m_low = 0;
    m_incHigh = (words[2] << 1) | (words[3] >> 63);
    m_incLow = (words[3] << 1) | 1u;
    step();
    const quint64 sHigh = words[0], sLow = words[1];
    m_low += sLow;
    m_high += sHigh + (m_low < sLow ? 1 : 0);
    step();
}

void NumpyPcg64::step() {
    // state = state * M + inc (128-bit LCG), M = PCG_DEFAULT_MULTIPLIER_128.
    // state = A1*2^64 + A0, M = M1*2^64 + M0: low = low(A0*M0),
    // high = high(A0*M0) + low64(A1*M0 + A0*M1), then the 128-bit increment.
    const quint64 mHigh = 0x2360ED051FC65DA4ULL, mLow = 0x4385DF649FCCF645ULL;
    quint64 productHigh = 0, productLow = 0;
    mul64(m_low, mLow, &productHigh, &productLow);
    const quint64 cross = m_high * mLow + m_low * mHigh;
    const quint64 sum = productLow + m_incLow;
    m_high = productHigh + cross + m_incHigh + (sum < productLow ? 1 : 0);
    m_low = sum;
}

quint64 NumpyPcg64::nextUint64() {
    step();
    // pcg_output_xsl_rr_128_64
    const quint64 v = m_high ^ m_low;
    const unsigned rot = unsigned(m_high >> 58);  // state >> 122, 6 bits
    return (v >> rot) | (v << ((64 - rot) & 63));
}

quint32 NumpyPcg64::nextUint32() {
    if (m_hasBuffered) {
        m_hasBuffered = false;
        return m_buffered;
    }
    const quint64 next = nextUint64();
    m_hasBuffered = true;
    m_buffered = quint32(next >> 32);
    return quint32(next & 0xffffffffULL);
}

quint64 NumpyPcg64::bounded(quint64 rng) {
    // random_bounded_uint64(bitgen, 0, rng, 0, use_masked=0): Lemire.
    if (rng == 0) return 0;
    if (rng == 0xFFFFFFFFULL) return nextUint32();
    if (rng < 0xFFFFFFFFULL) {
        const quint32 excl = quint32(rng) + 1u;
        quint64 m = quint64(nextUint32()) * excl;
        quint32 leftover = quint32(m & 0xffffffffULL);
        if (leftover < excl) {
            const quint32 threshold = (0xFFFFFFFFu - quint32(rng)) % excl;
            while (leftover < threshold) {
                m = quint64(nextUint32()) * excl;
                leftover = quint32(m & 0xffffffffULL);
            }
        }
        return m >> 32;
    }
    if (rng == ~0ULL) return nextUint64();
    // Lemire on 64 bits: the 128-bit product's low half drives the rejection.
    const quint64 excl = rng + 1;
    const quint64 threshold = (~0ULL - rng) % excl;
    for (;;) {
        quint64 productHigh = 0, leftover = 0;
        mul64(nextUint64(), excl, &productHigh, &leftover);
        if (leftover >= excl || leftover >= threshold) return productHigh;
    }
}

void NumpyPcg64::shuffleTail(QVector<qint64>& data, qint64 first) {
    for (qint64 i = qint64(data.size()) - 1; i >= first && i > 0; --i) {
        const qint64 j = qint64(bounded(quint64(i)));
        std::swap(data[(size_t)i], data[(size_t)j]);
    }
}

QVector<qint64> NumpyPcg64::choice(qint64 popSize, qint64 size) {
    QVector<qint64> idx;
    if (popSize <= 0 || size <= 0) return idx;
    size = std::min(size, popSize);
    if (popSize > 10000 && size > popSize / 50) {
        // Tail shuffle: partial Fisher-Yates of the last size slots.
        idx.resize(int(popSize));
        for (qint64 i = 0; i < popSize; ++i) idx[(size_t)i] = i;
        shuffleTail(idx, std::max(popSize - size, qint64(1)));
        QVector<qint64> tail;
        tail.resize(int(size));
        for (qint64 i = 0; i < size; ++i)
            tail[(size_t)i] = idx[(size_t)(popSize - size + i)];
        idx = tail;
    } else {
        // Floyd's algorithm (the hash set only stores membership).
        idx.resize(int(size));
        std::vector<uint8_t> seen((size_t)popSize, 0);
        const qint64 first = popSize - size;
        for (qint64 j = first; j < popSize; ++j) {
            const quint64 val = bounded(quint64(j));
            if (!seen[(size_t)val]) {
                seen[(size_t)val] = 1;
                idx[(size_t)(j - first)] = qint64(val);
            } else {
                seen[(size_t)j] = 1;
                idx[(size_t)(j - first)] = j;
            }
        }
        shuffleTail(idx, 1);  // choice(shuffle=True)
    }
    return idx;
}

QVector<qint64> NumpyPcg64::choiceSorted(qint64 popSize, qint64 size) {
    QVector<qint64> idx = choice(popSize, size);
    std::sort(idx.begin(), idx.end());
    return idx;
}

QVector<int> linspaceIndices(int n, int count) {
    QVector<int> out;
    if (n <= 0) return out;
    count = std::max(1, std::min(count, n));
    out.resize(count);
    for (int i = 0; i < count; ++i) {
        // numpy: start + i * step, truncated to int64 by the dtype cast.
        const double step = count > 1 ? double(n - 1) / double(count - 1) : 0.0;
        out[i] = int(i * step);
    }
    if (n > 0) out[count - 1] = n - 1;  // numpy pins the last sample to stop
    return out;
}

QVector<int> randomQueryRanks(int queryCount) {
    QVector<int> ranks(queryCount);
    for (int i = 0; i < queryCount; ++i) ranks[i] = i;
    Mulberry32 rng(kTrackRankSeed);
    for (int i = queryCount - 1; i > 0; --i) {
        const int j = int(rng.next() * (i + 1));
        std::swap(ranks[i], ranks[j]);
    }
    return ranks;
}

QVector<int> samplePointBudget(const Scene& scene, int budget) {
    qint64 total = 0;
    for (const Frame& f : scene.frames) total += f.xyz.size() / 3;
    QVector<int> order;
    const int draw = int(std::min<qint64>(total, budget));
    if (draw <= 0) return order;
    // Official RandomPointSampler.sample(total, limit)
    // (viewer/point-sampling.js) on a fresh sampler: inside-out Fisher-Yates
    // over [0, total); the first `limit` slots are a uniform sample without
    // replacement. One uint32 per point (8 MB at the 2M-point viewer ceiling)
    // buys exact algorithm parity instead of a partial shuffle. The official
    // viewer keeps this sampler alive across progressive appends, so its final
    // sample depends on the load history; the plugin always evaluates the
    // complete scene.
    std::vector<quint32> permutation((size_t)total, 0);
    Mulberry32 rng(kPointSamplingSeed);
    for (qint64 index = 0; index < total; ++index) {
        const size_t selected = size_t(rng.next() * double(index + 1));
        permutation[(size_t)index] = permutation[selected];
        permutation[selected] = quint32(index);
    }
    std::sort(permutation.begin(), permutation.begin() + draw);
    order.resize(draw);
    for (int i = 0; i < draw; ++i) order[i] = int(permutation[(size_t)i]);
    return order;
}

QVector<quint8> queryColors(const TrackArrays& tracks, int width, int height) {
    // The official normalisation spans the query positions themselves.
    Q_UNUSED(width)
    Q_UNUSED(height)
    const int q = tracks.queryCount;
    QVector<quint8> colors((size_t)q * 3);
    if (q == 0) return colors;
    float minU = tracks.queryUv[0], minV = tracks.queryUv[1];
    float maxU = minU, maxV = minV;
    for (int i = 1; i < q; ++i) {
        const float u = tracks.queryUv[2 * i], v = tracks.queryUv[2 * i + 1];
        minU = std::min(minU, u);
        minV = std::min(minV, v);
        maxU = std::max(maxU, u);
        maxV = std::max(maxV, v);
    }
    const float spanU = maxU - minU, spanV = maxV - minV;
    for (int i = 0; i < q; ++i) {
        const float u = tracks.queryUv[2 * i], v = tracks.queryUv[2 * i + 1];
        float h = 0.5f, vert = 0.5f;
        if (spanU > 0) h = (u - minU) / spanU;
        if (spanV > 0) vert = (v - minV) / spanV;
        float rgb[3];
        hlsToRgb(0.72f * (0.7f * h + 0.3f * vert), 0.53f + 0.08f * vert, 0.82f,
                 rgb);
        for (int c = 0; c < 3; ++c) {
            float x = rgb[c];
            x = x <= 0.0031308f ? 12.92f * x
                                : 1.055f * std::pow(x, 1 / 2.4f) - 0.055f;
            x = std::min(1.0f, std::max(0.0f, x));
            // np.rint (round half to even) on x * 255.
            const float scaled = x * 255.0f;
            const float lo = std::floor(scaled);
            const float frac = scaled - lo;
            int r = int(lo);
            if (frac > 0.5f || (frac == 0.5f && (r % 2) != 0)) r += 1;
            colors[(size_t)i * 3 + c] = static_cast<quint8>(r);
        }
    }
    return colors;
}

bool build(const MultiViewReconResult& r, Scene* scene, QString* error) {
    if (scene == nullptr) return false;
    *scene = Scene();
    const int T = r.framePoints.size();
    const int H = r.denseHeight, W = r.denseWidth;
    if (T <= 0 || H <= 0 || W <= 0) {
        if (error)
            *error = QStringLiteral("no per-frame dense points in the result");
        return false;
    }
    if (r.frameConf.size() != T) {
        if (error)
            *error = QStringLiteral("per-frame dense confidence is missing");
        return false;
    }
    if (r.frameImages.size() != T) {
        if (error)
            *error = QStringLiteral(
                    "per-frame images are missing for the scene studio");
        return false;
    }
    const size_t plane = (size_t)H * W;
    for (int g = 0; g < T; ++g) {
        if (r.framePoints[g].size() != int(plane * 3) ||
            r.frameConf[g].size() != int(plane)) {
            if (error)
                *error = QStringLiteral(
                                 "dense arrays of frame %1 differ from the "
                                 "%2x%3 grid")
                                 .arg(g)
                                 .arg(W)
                                 .arg(H);
            return false;
        }
    }
    scene->width = W;
    scene->height = H;
    scene->frameCount = T;
    scene->metricScale = r.hasMetricScale ? r.metricScale : 1.0f;
    scene->sourceLabel = r.sourceLabel.isEmpty()
                                 ? QStringLiteral("uploaded images")
                                 : r.sourceLabel;
    scene->sourceFps = r.sourceFps;
    scene->sourceFrameIndices = r.sourceFrameIndices;
    scene->sourceFiles = r.frameLabels;
    scene->images = r.frameImages;
    if (!r.frameImages.isEmpty()) {
        scene->sourceImageSize = r.frameImages.first().size();
    }
    scene->timestamps.resize(T);
    for (int i = 0; i < T; ++i) {
        scene->timestamps[i] =
                r.sourceFps > 0.0
                        ? double(r.sourceFrameIndices.value(i, i)) / r.sourceFps
                        : double(i) / kImageListFps;
    }
    // Official point_limit (viewer/_save_viewer).
    qint64 pointLimit = std::min<qint64>(
            plane, kViewerMaxBytes / (qint64(T) * kBytesPerPoint));
    const qint64 padding = ((T % kViewerChunkFrames) * pointLimit) % 4 ? 4 : 0;
    if (T * pointLimit * kBytesPerPoint + padding > kViewerMaxBytes)
        pointLimit -= 1;
    scene->pointLimit = int(std::max<qint64>(1, pointLimit));
    scene->chunkCount = (T + kViewerChunkFrames - 1) / kViewerChunkFrames;

    scene->hasMotionMask = r.tracking && r.dynamicMask.size() == int(T * plane);
    scene->hasCameras = r.hasCameras && r.camPoses16.size() == 16 * T;

    // Preview bookkeeping (dense, before the viewer cap).
    scene->previewFinite.resize(T);
    scene->previewEligible.resize(T);
    std::vector<std::vector<int>> previewKeep((size_t)T);

    scene->frames.resize(T);
    QVector<int> chunkOffset(scene->chunkCount, 0);
    // One generator feeds every frame (_save_viewer); the preview has its own.
    NumpyPcg64 rng(kPointSamplingSeed);
    for (int g = 0; g < T; ++g) {
        Frame& f = scene->frames[g];
        const float* pts = r.framePoints[g].constData();
        const float* conf = r.frameConf[g].constData();
        std::vector<int> finite;
        finite.reserve(plane);
        for (size_t i = 0; i < plane; ++i) {
            if (allFinite3(pts + 3 * i)) finite.push_back(int(i));
        }
        f.finitePoints = int(finite.size());
        // np.sort(generator.choice(finite, min(point_limit, len(finite)),
        //                           replace=False))
        const QVector<qint64> selected = rng.choiceSorted(
                f.finitePoints, std::min(scene->pointLimit, f.finitePoints));
        const int n = selected.size();
        f.xyz.resize((size_t)n * 3);
        f.rgb.resize((size_t)n * 3);
        f.conf.resize(n);
        f.motion.fill(0, n);
        const QImage& img = r.frameImages[g];
        const bool sameGrid = img.width() == W && img.height() == H;
        for (int k = 0; k < n; ++k) {
            const int i = finite[(size_t)selected[(size_t)k]];
            std::memcpy(f.xyz.data() + 3 * k, pts + 3 * i, 3 * sizeof(float));
            f.conf[k] = displayConfidence(conf[i]);
            if (sameGrid) {
                std::memcpy(f.rgb.data() + 3 * k,
                            img.constScanLine(i / W) + (i % W) * 3, 3);
            } else {
                // Nearest-pixel colour when the fed frame differs from the
                // dense grid (padded inputs).
                const int x = int((double(i % W) + 0.5) * img.width() / W);
                const int y = int((double(i / W) + 0.5) * img.height() / H);
                const uchar* line =
                        img.constScanLine(std::min(y, img.height() - 1));
                std::memcpy(f.rgb.data() + 3 * k,
                            line + std::min(x, img.width() - 1) * 3, 3);
            }
        }
        f.chunk = g / kViewerChunkFrames;
        f.start = chunkOffset[f.chunk];
        chunkOffset[f.chunk] += n;
        f.image =
                QStringLiteral("frames/%1.jpg").arg(g, 6, 10, QLatin1Char('0'));
        if (scene->hasCameras) {
            std::memcpy(f.cameraToWorld,
                        r.camPoses16.constData() + (size_t)g * 16,
                        16 * sizeof(float));
        } else {
            std::memset(f.cameraToWorld, 0, 16 * sizeof(float));
            for (int k = 0; k < 16; k += 5) f.cameraToWorld[k] = 1.0f;
        }
        // Preview mask: finite & confidence >= threshold.
        std::vector<int>& keep = previewKeep[(size_t)g];
        for (int i : finite) {
            if (displayConfidence(conf[i]) >= float(kPointConfidenceThreshold))
                keep.push_back(i);
        }
        scene->previewFinite[g] = f.finitePoints;
        scene->previewEligible[g] = int(keep.size());
        // Motion flags (bit0 native, bit1 dilated background).
        if (scene->hasMotionMask) {
            const QVector<quint8> native = nativeMotionMask(
                    r.dynamicMask.constData() + (size_t)g * plane, plane);
            const QVector<quint8> background =
                    backgroundMotionMask(native, W, H);
            for (int k = 0; k < n; ++k) {
                const int i = finite[(size_t)selected[(size_t)k]];
                f.motion[k] = quint8(native[(size_t)i] |
                                     (background[(size_t)i] << 1));
            }
        }
    }
    // Preview vertices: np.sort(generator.choice(total, count,
    // replace=False)) over the concatenated eligible list (_save_preview).
    qint64 totalEligible = 0;
    for (int g = 0; g < T; ++g) totalEligible += scene->previewEligible[g];
    const qint64 previewCount = std::min<qint64>(
            totalEligible,
            (kPreviewMaxBytes - plyHeader(totalEligible).size()) / 15);
    NumpyPcg64 previewRng(kPointSamplingSeed);
    const QVector<qint64> previewIdx = previewRng.choiceSorted(
            totalEligible, std::max<qint64>(0, previewCount));
    scene->previewXyz.resize((size_t)previewIdx.size() * 3);
    scene->previewRgb.resize((size_t)previewIdx.size() * 3);
    {
        qint64 offset = 0;
        int cursor = 0;
        for (int g = 0; g < T && cursor < previewIdx.size(); ++g) {
            const std::vector<int>& keep = previewKeep[(size_t)g];
            // previewIdx is ascending: advance the shared cursor over
            // the eligible range of this frame.
            for (; cursor < previewIdx.size() &&
                   previewIdx[cursor] < offset + (qint64)keep.size();
                 ++cursor) {
                const int i = keep[(size_t)(previewIdx[cursor] - offset)];
                const float* p = r.framePoints[g].constData() + 3 * i;
                std::memcpy(scene->previewXyz.data() + 3 * cursor, p,
                            3 * sizeof(float));
                const QImage& img = r.frameImages[g];
                const int x = int((double(i % W) + 0.5) * img.width() / W);
                const int y = int((double(i / W) + 0.5) * img.height() / H);
                std::memcpy(scene->previewRgb.data() + 3 * cursor,
                            img.constScanLine(std::min(y, img.height() - 1)) +
                                    std::min(x, img.width() - 1) * 3,
                            3);
            }
            offset += (qint64)keep.size();
        }
    }

    // Tracks (official _track_data, motion_only = the viewer contract).
    scene->hasTracks = false;
    if (r.tracking && r.tracks3d.size() == int(T * plane * 3) &&
        r.tracks.size() == int(T * plane * 2) &&
        r.trackVisibility.size() == int(T * plane) &&
        r.trackConfidence.size() == int(T * plane)) {
        const int q = r.queryFrame;
        const bool motionOnly = scene->hasMotionMask;
        QVector<quint8> trajMask;
        if (motionOnly) {
            trajMask = trajectoryMotionMask(
                    nativeMotionMask(
                            r.dynamicMask.constData() + (size_t)q * plane,
                            plane),
                    W, H);
        }
        QVector<int> eligibleIdx;
        eligibleIdx.reserve(int(plane));
        for (size_t i = 0; i < plane; ++i) {
            bool ok = allFinite3(r.tracks3d.constData() +
                                 ((size_t)q * plane + i) * 3);
            if (ok && motionOnly) ok = trajMask[i] != 0;
            if (ok) eligibleIdx.append(int(i));
        }
        // Explicit int: Qt6 containers report qsizetype, Qt5 int; the
        // count is bounded by the frame plane either way.
        const int eligibleCount = static_cast<int>(eligibleIdx.size());
        const QVector<int> chosen = linspaceIndices(
                eligibleCount, std::min(kMaxTrackQueries, eligibleCount));
        TrackArrays& t = scene->tracks;
        t.queryFrame = q;
        t.queryCount = chosen.size();
        t.frameCount = T;
        t.motionMaskFilter = motionOnly;
        t.queryUv.resize((size_t)t.queryCount * 2);
        t.queryRgb.resize((size_t)t.queryCount * 3);
        t.worldXyz.resize((size_t)T * t.queryCount * 3);
        t.pixelXy.resize((size_t)T * t.queryCount * 2);
        t.visibility.resize((size_t)T * t.queryCount);
        t.confidence.resize((size_t)T * t.queryCount);
        t.valid.fill(0, (size_t)T * t.queryCount);
        if (t.queryCount > 0) {
            const QImage& qimg = r.frameImages[q];
            for (int k = 0; k < t.queryCount; ++k) {
                const int i = eligibleIdx[(size_t)chosen[k]];
                t.queryUv[2 * k] = float(i % W);
                t.queryUv[2 * k + 1] = float(i / W);
                const int x = int((double(i % W) + 0.5) * qimg.width() / W);
                const int y = int((double(i / W) + 0.5) * qimg.height() / H);
                std::memcpy(t.queryRgb.data() + 3 * k,
                            qimg.constScanLine(std::min(y, qimg.height() - 1)) +
                                    std::min(x, qimg.width() - 1) * 3,
                            3);
            }
            for (int g = 0; g < T; ++g) {
                const float* w3 =
                        r.tracks3d.constData() + (size_t)g * plane * 3;
                const float* px = r.tracks.constData() + (size_t)g * plane * 2;
                const float* vis =
                        r.trackVisibility.constData() + (size_t)g * plane;
                const float* cf =
                        r.trackConfidence.constData() + (size_t)g * plane;
                QVector<quint8> frameMask;
                if (motionOnly) {
                    frameMask = trajectoryMotionMask(
                            nativeMotionMask(r.dynamicMask.constData() +
                                                     (size_t)g * plane,
                                             plane),
                            W, H);
                }
                for (int k = 0; k < t.queryCount; ++k) {
                    const int i = eligibleIdx[(size_t)chosen[k]];
                    const size_t o = (size_t)g * t.queryCount + k;
                    std::memcpy(t.worldXyz.data() + 3 * o, w3 + 3 * i,
                                3 * sizeof(float));
                    std::memcpy(t.pixelXy.data() + 2 * o, px + 2 * i,
                                2 * sizeof(float));
                    t.visibility[o] = vis[i];
                    t.confidence[o] = cf[i];
                    const float* w = t.worldXyz.constData() + 3 * o;
                    const float* p = t.pixelXy.constData() + 2 * o;
                    bool valid = allFinite3(w) && std::isfinite(p[0]) &&
                                 std::isfinite(p[1]) &&
                                 std::isfinite(t.visibility[o]) &&
                                 t.visibility[o] >= kTrackVisibilityThreshold;
                    if (valid && motionOnly) {
                        const bool inside = p[0] >= 0 && p[0] <= W - 1 &&
                                            p[1] >= 0 && p[1] <= H - 1;
                        valid = inside &&
                                frameMask[(size_t(int(std::floor(p[1] + 0.5))) *
                                                   W +
                                           int(std::floor(p[0] + 0.5)))] != 0;
                    }
                    t.valid[o] = valid ? 1 : 0;
                }
            }
        }
        scene->hasTracks = true;
    }
    return true;
}

}  // namespace MultiViewReconScene
