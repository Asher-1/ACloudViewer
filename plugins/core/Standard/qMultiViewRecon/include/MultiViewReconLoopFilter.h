// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// LoopMap viewer display filters and point selection, aligned with the
// upstream Gradio viewer (loopmap-ggml):
//   - loopmap/utils/edges.py non_edge_masks (depth + normal edges),
//   - loopmap/utils/sky.py SkySegmenter non_sky_masks (native SkySeg GGUF),
//   - loopmap/utils/visualization.py select_points (finite points/colors,
//     non-sky/brightness/edge filters, max_points cap).
// Pure helpers (no GUI state); the LoopStudio, the GLB export and the
// headless SLAM artifacts all consume this single implementation.

#pragma once

#include <QImage>
#include <QString>
#include <QVector>

#include "MultiViewReconWorker.h"

struct aicore_cancel_token;

namespace MultiViewReconLoopFilter {

struct Filters {
    bool maskSky = false;
    bool filterBlack = false;
    bool filterWhite = false;
    bool filterEdges = false;
    /** Upstream --max-points cap; 0 produces an empty selection. */
    int maxPoints = 4000000;
    /** >= 0 selects one view only (upstream Gradio Frames dropdown); -1 =
     *  all views. Dense-grid selection only. */
    int frameIndex = -1;
};

struct Selection {
    QVector<float> xyz;   // 3 per point, world frame
    QVector<quint8> rgb;  // 3 per point
    int pointCount() const { return xyz.size() / 3; }
};

/** True when the pass carries the dense point grid and result.loopImages
 *  matches the dense grid (needed for the full viewer filter set). */
bool hasDenseGrid(const MultiViewReconResult& result,
                  const MultiViewReconLoopPass& pass);

/** Upstream loopmap.utils.edges.non_edge_masks: views*height*width bytes,
 *  1 = keep, 0 = edge. Non-finite and non-positive-depth pixels stay kept
 *  (other filters drop them). */
bool nonEdgeMasks(const MultiViewReconLoopPass& pass,
                  int views,
                  int height,
                  int width,
                  QVector<quint8>* masks,
                  QString* error);

/** Upstream select_points on the dense pass grid. Colors come from
 *  result.loopImages; maskSky requires nonSkyMasks (views*height*width,
 *  non-zero = keep). filters.frameIndex >= 0 keeps only that view (upstream
 *  Frames dropdown). When more points survive than filters.maxPoints, a
 *  deterministic evenly spaced subset is kept (the upstream code uses a
 *  seeded RNG; the count cap and filter semantics match). */
bool selectDisplayPoints(const MultiViewReconResult& result,
                         const MultiViewReconLoopPass& pass,
                         const Filters& filters,
                         const QVector<quint8>& nonSkyMasks,
                         Selection* out,
                         QString* error);

/** Brightness-only selection over pass.previewPoints / previewColors, used
 *  when a result carries no dense grid (legacy/synthetic results). */
void selectPreviewPoints(const MultiViewReconLoopPass& pass,
                         const Filters& filters,
                         Selection* out);

/** Upstream Gradio viewer per-pass point cap:
 *  min(base, max(base / passCount, 200000)); base follows the Gradio
 *  demo's default --max-points 4,000,000. */
int viewerMaxPoints(int passCount, int baseMaxPoints = 4000000);

/** Published SkySeg GGUF metadata from the shared AICore catalog. */
struct SkySegModelInfo {
    QString filename;
    QString url;
    QString sha256;
    qint64 sizeBytes = 0;
};
bool skySegModelInfo(SkySegModelInfo* info);

/** Default published SkySeg GGUF path in the shared AICore model cache
 *  (empty when the catalog has no entry). */
QString defaultSkySegModelPath();

/** Computes views*width*height non-sky keep masks (255 = keep, 0 = sky) via
 *  the shared AICore SkySeg C API (`aicore/skyseg_capi.h`). \p modelPath
 *  empty uses the default cache path. When \p cancel is non-null it is
 *  bound as the calling thread's AICore cancel scope: the loop stops
 *  between images and an in-flight inference aborts at the next graph node
 *  (error = "cancelled"). */
bool computeNonSkyMasks(const QVector<QImage>& images,
                        const QString& modelPath,
                        QVector<quint8>* masks,
                        QString* error,
                        const aicore_cancel_token* cancel = nullptr);

}  // namespace MultiViewReconLoopFilter
