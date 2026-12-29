// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconLoopFilter.h"

#include <aicore/skyseg_capi.h>

#include <QDir>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "MultiViewReconScene.h"
#include "aicore/runtime_capi.h"

namespace MultiViewReconLoopFilter {

namespace {

struct CancelScope {
    const aicore_cancel_token* token;
    explicit CancelScope(const aicore_cancel_token* t) : token(t) {
        if (token != nullptr) {
            aicore_cancel_scope_begin(const_cast<aicore_cancel_token*>(token));
        }
    }
    ~CancelScope() {
        if (token != nullptr) {
            aicore_cancel_scope_end(const_cast<aicore_cancel_token*>(token));
        }
    }
};

void setError(QString* error, const QString& message) {
    if (error != nullptr) *error = message;
}

bool finite3(const float* p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

void maxPool3x3Map(const std::vector<float>& values,
                   int height,
                   int width,
                   float pad,
                   std::vector<float>* out) {
    out->resize((size_t)height * width);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float best = pad;
            for (int dy = -1; dy <= 1; ++dy) {
                const int yy = y + dy;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = x + dx;
                    const float v =
                            (yy < 0 || yy >= height || xx < 0 || xx >= width)
                                    ? pad
                                    : values[(size_t)yy * width + xx];
                    best = std::max(best, v);
                }
            }
            (*out)[(size_t)y * width + x] = best;
        }
    }
}

void cross3(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

double norm3(const double v[3]) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

// Upstream loopmap.utils.edges._points_to_normals on one view.
void pointsToNormals(const float* world,
                     int height,
                     int width,
                     const std::vector<quint8>& valid,
                     std::vector<float>* normals,
                     std::vector<quint8>* normalMask) {
    const size_t plane = (size_t)height * width;
    normals->assign(plane * 3, 0.0f);
    normalMask->assign(plane, 0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = (size_t)y * width + x;
            if (!valid[idx]) continue;
            const float* center = world + idx * 3;
            double pc[3] = {center[0], center[1], center[2]};
            auto offset = [&](int yy, int xx, double out[3]) {
                if (yy < 0 || yy >= height || xx < 0 || xx >= width ||
                    !valid[(size_t)yy * width + xx]) {
                    // Python substitutes zeros for invalid neighbours.
                    out[0] = -pc[0];
                    out[1] = -pc[1];
                    out[2] = -pc[2];
                    return false;
                }
                const float* p = world + ((size_t)yy * width + xx) * 3;
                out[0] = p[0] - pc[0];
                out[1] = p[1] - pc[1];
                out[2] = p[2] - pc[2];
                return true;
            };
            double up[3], left[3], down[3], right[3];
            offset(y - 1, x, up);
            offset(y, x - 1, left);
            offset(y + 1, x, down);
            offset(y, x + 1, right);
            const bool vu = y > 0 && valid[(size_t)(y - 1) * width + x];
            const bool vl = x > 0 && valid[(size_t)y * width + (x - 1)];
            const bool vd =
                    y + 1 < height && valid[(size_t)(y + 1) * width + x];
            const bool vr = x + 1 < width && valid[(size_t)y * width + (x + 1)];
            auto normalize = [](double n[3]) {
                const double len = norm3(n);
                for (int i = 0; i < 3; ++i) n[i] /= (len + 1e-12);
            };
            double n0[3], n1[3], n2[3], n3[3];
            cross3(up, left, n0);
            cross3(left, down, n1);
            cross3(down, right, n2);
            cross3(right, up, n3);
            normalize(n0);
            normalize(n1);
            normalize(n2);
            normalize(n3);
            const bool pairValid[4] = {vu && vl, vl && vd, vd && vr, vr && vu};
            double sum[3] = {0.0, 0.0, 0.0};
            const double* ns[4] = {n0, n1, n2, n3};
            for (int k = 0; k < 4; ++k) {
                if (!pairValid[k]) continue;
                for (int c = 0; c < 3; ++c) sum[c] += ns[k][c];
            }
            const double len = norm3(sum);
            float* out = &(*normals)[idx * 3];
            for (int c = 0; c < 3; ++c)
                out[c] = static_cast<float>(sum[c] / (len + 1e-12));
            bool any = false;
            for (bool pv : pairValid) any = any || pv;
            (*normalMask)[idx] = any ? 1 : 0;
        }
    }
}

// Upstream loopmap.utils.edges._normals_edge: largest angle to the valid
// 3x3 neighbour normals, then a 3x3 max pool above normal_tol degrees.
void normalsEdge(const std::vector<float>& normals,
                 const std::vector<quint8>& mask,
                 float tolDeg,
                 int height,
                 int width,
                 std::vector<quint8>* edge) {
    const size_t plane = (size_t)height * width;
    const float tol = float(tolDeg * 3.14159265358979323846 / 180.0);
    std::vector<float> angle(plane, 0.0f);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = (size_t)y * width + x;
            const float* n = &normals[idx * 3];
            float best = 0.0f;
            // np.pad(mode="edge") clamps coordinates into the image.
            for (int dy = -1; dy <= 1; ++dy) {
                const int yy = std::max(0, std::min(height - 1, y + dy));
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = std::max(0, std::min(width - 1, x + dx));
                    const size_t oidx = (size_t)yy * width + xx;
                    if (!mask[oidx]) continue;
                    const float* o = &normals[oidx * 3];
                    const float cosine = std::max(
                            -1.0f, std::min(1.0f, n[0] * o[0] + n[1] * o[1] +
                                                          n[2] * o[2]));
                    best = std::max(best, std::acos(cosine));
                }
            }
            angle[idx] = best;
        }
    }
    std::vector<float> pooled;
    maxPool3x3Map(angle, height, width, -std::numeric_limits<float>::infinity(),
                  &pooled);
    edge->assign(plane, 0);
    for (size_t i = 0; i < plane; ++i) {
        (*edge)[i] = pooled[i] > tol ? 1 : 0;
    }
}

// Upstream loopmap.utils.edges._depth_edge: 3x3 depth range relative to the
// center depth exceeds rtol (False outside the valid mask).
void depthEdge(const float* depth,
               const std::vector<quint8>& mask,
               int height,
               int width,
               float rtol,
               std::vector<quint8>* edge) {
    const size_t plane = (size_t)height * width;
    const float ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> highInput(plane, ninf);
    std::vector<float> lowInput(plane, ninf);
    for (size_t i = 0; i < plane; ++i) {
        if (!mask[i]) continue;
        highInput[i] = depth[i];
        lowInput[i] = -depth[i];
    }
    std::vector<float> high;
    std::vector<float> low;
    maxPool3x3Map(highInput, height, width, ninf, &high);
    maxPool3x3Map(lowInput, height, width, ninf, &low);
    edge->assign(plane, 0);
    for (size_t i = 0; i < plane; ++i) {
        if (!mask[i]) continue;
        const float range = (high[i] + low[i]) / depth[i];
        (*edge)[i] = range > rtol ? 1 : 0;
    }
}

QImage rgb888(const QImage& image) {
    if (image.format() == QImage::Format_RGB888) return image;
    return image.convertToFormat(QImage::Format_RGB888);
}

}  // namespace

bool hasDenseGrid(const MultiViewReconResult& result,
                  const MultiViewReconLoopPass& pass) {
    const int views = result.viewCount;
    const int height = result.denseHeight;
    const int width = result.denseWidth;
    if (views <= 0 || height <= 0 || width <= 0) return false;
    const size_t plane = static_cast<size_t>(height) * width;
    if (pass.points.size() != int(static_cast<size_t>(views) * plane * 3)) {
        return false;
    }
    if (result.loopImages.size() != views) return false;
    for (const QImage& image : result.loopImages) {
        if (image.isNull() || image.width() != width ||
            image.height() != height) {
            return false;
        }
    }
    return true;
}

bool nonEdgeMasks(const MultiViewReconLoopPass& pass,
                  int views,
                  int height,
                  int width,
                  QVector<quint8>* masks,
                  QString* error) {
    if (masks == nullptr) return false;
    const size_t plane = static_cast<size_t>(height) * width;
    if (views <= 0 || height <= 0 || width <= 0) {
        setError(error, QStringLiteral("invalid dense grid"));
        return false;
    }
    if (pass.points.size() != int(static_cast<size_t>(views) * plane * 3)) {
        setError(error, QStringLiteral("dense points do not match the grid"));
        return false;
    }
    if (pass.camPoses16.size() != views * 16) {
        setError(error, QStringLiteral("camera poses do not match the views"));
        return false;
    }
    masks->resize(int(static_cast<size_t>(views) * plane));
    for (int v = 0; v < views; ++v) {
        const float* world = pass.points.constData() + (size_t)v * plane * 3;
        const float* pose = pass.camPoses16.constData() + (size_t)v * 16;
        // rotation[:, 2] of the row-major camera-to-world rotation.
        const float r2[3] = {pose[2], pose[6], pose[10]};
        const float center[3] = {pose[3], pose[7], pose[11]};
        std::vector<quint8> valid(plane, 0);
        std::vector<float> depth(plane, 0.0f);
        bool anyValid = false;
        for (size_t i = 0; i < plane; ++i) {
            const float* p = world + i * 3;
            if (!finite3(p)) continue;
            const float dx = p[0] - center[0];
            const float dy = p[1] - center[1];
            const float dz = p[2] - center[2];
            const float z = dx * r2[0] + dy * r2[1] + dz * r2[2];
            if (!std::isfinite(z) || !(z > 0.0f)) continue;
            valid[i] = 1;
            depth[i] = z;
            anyValid = true;
        }
        quint8* keep = masks->data() + (size_t)v * plane;
        if (!anyValid) {
            std::fill(keep, keep + plane, quint8(1));
            continue;
        }
        std::vector<float> normals;
        std::vector<quint8> normalMask;
        pointsToNormals(world, height, width, valid, &normals, &normalMask);
        std::vector<quint8> nEdge;
        std::vector<quint8> dEdge;
        normalsEdge(normals, normalMask, 5.0f, height, width, &nEdge);
        depthEdge(depth.data(), valid, height, width, 0.03f, &dEdge);
        for (size_t i = 0; i < plane; ++i) {
            keep[i] = (nEdge[i] && dEdge[i]) ? quint8(0) : quint8(1);
        }
    }
    return true;
}

bool selectDisplayPoints(const MultiViewReconResult& result,
                         const MultiViewReconLoopPass& pass,
                         const Filters& filters,
                         const QVector<quint8>& nonSkyMasks,
                         Selection* out,
                         QString* error) {
    if (out == nullptr) return false;
    *out = Selection();
    if (!hasDenseGrid(result, pass)) {
        setError(error, QStringLiteral("dense pass grid is incomplete"));
        return false;
    }
    const int views = result.viewCount;
    const int height = result.denseHeight;
    const int width = result.denseWidth;
    if (filters.frameIndex < -1 || filters.frameIndex >= views) {
        setError(error, QStringLiteral("frame index %1 is out of range "
                                       "(-1 for All, 0..%2)")
                                .arg(filters.frameIndex)
                                .arg(views - 1));
        return false;
    }
    const size_t plane = static_cast<size_t>(height) * width;
    QVector<QImage> images;
    images.reserve(views);
    for (const QImage& image : result.loopImages) {
        images.append(rgb888(image));
    }
    QVector<quint8> edges;
    if (filters.filterEdges &&
        !nonEdgeMasks(pass, views, height, width, &edges, error)) {
        return false;
    }
    if (filters.maskSky &&
        nonSkyMasks.size() != int(static_cast<size_t>(views) * plane)) {
        setError(error, QStringLiteral("non-sky masks of the sequence are "
                                       "missing"));
        return false;
    }
    const int maxPoints = std::max(0, filters.maxPoints);
    // Kept pixel ranks: view-major (v * H * W + y * W + x). Upstream
    // select_points walks the eligible pixels in 65,536-pixel chunks and
    // groups the sampled output by chunk, so record each chunk's cumulative
    // kept count alongside the candidate list.
    constexpr int kChunkPixels = 65536;
    std::vector<size_t> candidates;
    std::vector<qint64> chunkEnds;
    qint64 running = 0;
    const int firstView = filters.frameIndex >= 0 ? filters.frameIndex : 0;
    const int lastView =
            filters.frameIndex >= 0 ? filters.frameIndex : views - 1;
    for (int v = firstView; v <= lastView; ++v) {
        const float* world = pass.points.constData() + (size_t)v * plane * 3;
        const QImage& image = images[v];
        for (int start = 0; start < height * width; start += kChunkPixels) {
            const int stop = std::min(start + kChunkPixels, height * width);
            qint64 keptInChunk = 0;
            for (int idx = start; idx < stop; ++idx) {
                const int y = idx / width;
                const int x = idx % width;
                const float* p = world + (size_t)idx * 3;
                if (!finite3(p)) continue;
                if (filters.maskSky &&
                    nonSkyMasks[(size_t)v * plane + size_t(idx)] == 0)
                    continue;
                if (filters.filterBlack || filters.filterWhite) {
                    const uchar* line = image.constScanLine(y);
                    const int sum = int(line[x * 3 + 0]) +
                                    int(line[x * 3 + 1]) + int(line[x * 3 + 2]);
                    // Upstream brightness thresholds on RGB in [0,1]:
                    // sum > 3*16/255 (=48/255) and < 3*240/255 (=720/255).
                    if (filters.filterBlack && !(sum > 48)) continue;
                    if (filters.filterWhite && !(sum < 720)) continue;
                }
                if (filters.filterEdges &&
                    edges[(size_t)v * int(plane) + size_t(idx)] == 0)
                    continue;
                candidates.push_back((size_t)v * plane + size_t(idx));
                ++keptInChunk;
            }
            running += keptInChunk;
            chunkEnds.push_back(running);
        }
    }
    const size_t total = candidates.size();
    const size_t target = total <= static_cast<size_t>(maxPoints)
                                  ? total
                                  : static_cast<size_t>(maxPoints);
    // np.random.default_rng(seed).choice(total, max_points, replace=False),
    // then np.argsort(searchsorted(ends, chosen, side="right"), kind="stable"):
    // stable counting-sort of the draws by chunk.
    std::vector<size_t> order;
    if (total > static_cast<size_t>(maxPoints) && target > 0) {
        MultiViewReconScene::NumpyPcg64 rng(0);
        const QVector<qint64> chosen =
                rng.choice(qint64(total), qint64(target));
        const int chunkCount = int(chunkEnds.size());
        std::vector<int> chunkOf(size_t(target), 0);
        std::vector<int> counts(size_t(chunkCount), 0);
        for (size_t k = 0; k < target; ++k) {
            const int chunk =
                    int(std::upper_bound(chunkEnds.begin(), chunkEnds.end(),
                                         chosen[int(k)]) -
                        chunkEnds.begin());
            chunkOf[k] = chunk;
            ++counts[size_t(chunk)];
        }
        std::vector<int> offsets(size_t(chunkCount) + 1, 0);
        for (int c = 0; c < chunkCount; ++c) {
            offsets[size_t(c) + 1] = offsets[size_t(c)] + counts[size_t(c)];
        }
        order.resize(target);
        for (size_t k = 0; k < target; ++k) {
            const int c = chunkOf[k];
            order[size_t(offsets[size_t(c)]++)] = size_t(chosen[int(k)]);
        }
    }
    out->xyz.reserve(int(target) * 3);
    out->rgb.reserve(int(target) * 3);
    for (size_t k = 0; k < target; ++k) {
        const size_t rank = order.empty() ? k : order[k];
        const size_t globalPixel = candidates[rank];
        const int v = int(globalPixel / plane);
        const int pixel = int(globalPixel % plane);
        const float* world = pass.points.constData() + globalPixel * 3;
        out->xyz.append(world[0]);
        out->xyz.append(world[1]);
        out->xyz.append(world[2]);
        const QImage& image = images[v];
        const int y = pixel / width;
        const int x = pixel % width;
        const uchar* line = image.constScanLine(y);
        out->rgb.append(quint8(line[x * 3 + 0]));
        out->rgb.append(quint8(line[x * 3 + 1]));
        out->rgb.append(quint8(line[x * 3 + 2]));
    }
    return true;
}

void selectPreviewPoints(const MultiViewReconLoopPass& pass,
                         const Filters& filters,
                         Selection* out) {
    if (out == nullptr) return;
    *out = Selection();
    const int count = pass.previewPoints.size() / 3;
    const int maxPoints = std::max(0, filters.maxPoints);
    QVector<int> kept;
    kept.reserve(count);
    for (int i = 0; i < count; ++i) {
        const float* p = pass.previewPoints.constData() + i * 3;
        if (!finite3(p)) continue;
        if (filters.filterBlack || filters.filterWhite) {
            const int ci = i * 3;
            if (ci + 2 >= pass.previewColors.size()) continue;
            const int sum = int(pass.previewColors[ci + 0]) +
                            int(pass.previewColors[ci + 1]) +
                            int(pass.previewColors[ci + 2]);
            if (filters.filterBlack && !(sum > 48)) continue;
            if (filters.filterWhite && !(sum < 720)) continue;
        }
        kept.push_back(i);
    }
    const int total = kept.size();
    const int target = std::min(total, maxPoints);
    out->xyz.reserve(target * 3);
    out->rgb.reserve(target * 3);
    for (int k = 0; k < target; ++k) {
        const int rank =
                total <= maxPoints ? k : int((qint64)k * total / target);
        const int i = kept[rank];
        const float* p = pass.previewPoints.constData() + i * 3;
        out->xyz.append(p[0]);
        out->xyz.append(p[1]);
        out->xyz.append(p[2]);
        const int ci = i * 3;
        if (ci + 2 < pass.previewColors.size()) {
            out->rgb.append(pass.previewColors[ci + 0]);
            out->rgb.append(pass.previewColors[ci + 1]);
            out->rgb.append(pass.previewColors[ci + 2]);
        } else {
            out->rgb.append(quint8(255));
            out->rgb.append(quint8(255));
            out->rgb.append(quint8(255));
        }
    }
}

int viewerMaxPoints(int passCount, int baseMaxPoints) {
    if (baseMaxPoints < 0) baseMaxPoints = 0;
    const int passes = std::max(1, passCount);
    const int perPass = std::max(baseMaxPoints / passes, 200000);
    return std::min(baseMaxPoints, perPass);
}

bool skySegModelInfo(SkySegModelInfo* info) {
    if (info == nullptr) return false;
    *info = SkySegModelInfo();
    const char* filename = aicore_skyseg_default_filename();
    if (filename == nullptr || filename[0] == '\0') return false;
    const char* url = aicore_skyseg_model_url(filename);
    const char* sha = aicore_skyseg_model_sha256(filename);
    info->filename = QString::fromUtf8(filename);
    info->url = url != nullptr ? QString::fromUtf8(url) : QString();
    info->sha256 = sha != nullptr ? QString::fromUtf8(sha) : QString();
    info->sizeBytes =
            static_cast<qint64>(aicore_skyseg_model_size_bytes(filename));
    return true;
}

QString defaultSkySegModelPath() {
    SkySegModelInfo info;
    if (!skySegModelInfo(&info) || info.filename.isEmpty()) return QString();
    char* raw = aicore_skyseg_model_cache_dir();
    const QString dir = raw != nullptr ? QString::fromUtf8(raw) : QString();
    aicore_skyseg_free_string(raw);
    if (dir.isEmpty()) return QString();
    return QDir(dir).filePath(info.filename);
}

bool computeNonSkyMasks(const QVector<QImage>& images,
                        const QString& modelPath,
                        QVector<quint8>* masks,
                        QString* error,
                        const aicore_cancel_token* cancel) {
    if (masks == nullptr) return false;
    masks->clear();
    CancelScope cancelScope(cancel);
    const auto cancelled = [cancel]() {
        return cancel != nullptr && aicore_cancel_token_requested(cancel) != 0;
    };
    if (cancelled()) {
        setError(error, QStringLiteral("cancelled"));
        return false;
    }
    if (images.isEmpty()) {
        setError(error, QStringLiteral("no images for sky segmentation"));
        return false;
    }
    const QString path =
            modelPath.isEmpty() ? defaultSkySegModelPath() : modelPath;
    if (path.isEmpty()) {
        setError(error, QStringLiteral("no published SkySeg model"));
        return false;
    }
    const QByteArray pathUtf8 = path.toUtf8();
    aicore_skyseg_ctx* ctx = aicore_skyseg_load(pathUtf8.constData());
    if (ctx == nullptr || aicore_skyseg_is_ready(ctx) != 1) {
        const QString message =
                ctx != nullptr && aicore_skyseg_last_error(ctx) != nullptr
                        ? QString::fromUtf8(aicore_skyseg_last_error(ctx))
                        : QStringLiteral("cannot load %1").arg(path);
        aicore_skyseg_free(ctx);
        setError(error, message);
        return false;
    }
    for (int v = 0; v < images.size(); ++v) {
        if (cancelled()) {
            masks->clear();
            aicore_skyseg_free(ctx);
            setError(error, QStringLiteral("cancelled"));
            return false;
        }
        const QImage image = rgb888(images[v]);
        if (image.isNull() || image.width() <= 0 || image.height() <= 0) {
            aicore_skyseg_free(ctx);
            setError(error, QStringLiteral("image %1 is empty").arg(v + 1));
            return false;
        }
        const int count = image.width() * image.height();
        const int offset = masks->size();
        masks->resize(offset + count);
        if (aicore_skyseg_non_sky_mask(ctx, image.constBits(), image.width(),
                                       image.height(), image.bytesPerLine(),
                                       masks->data() + offset) != 0) {
            const QString message =
                    cancelled()
                            ? QStringLiteral("cancelled")
                            : (aicore_skyseg_last_error(ctx) != nullptr
                                       ? QString::fromUtf8(
                                                 aicore_skyseg_last_error(ctx))
                                       : QStringLiteral(
                                                 "skyseg inference failed"));
            masks->clear();
            aicore_skyseg_free(ctx);
            setError(error, message);
            return false;
        }
    }
    aicore_skyseg_free(ctx);
    return true;
}

}  // namespace MultiViewReconLoopFilter
