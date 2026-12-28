// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Plugin layer for multi_view_recon ground-truth evaluation: GT discovery,
// AICore evaluation C ABI calls, aligned console table formatting and
// RESULT_JSON accuracy_metrics serialization. Shared by the GUI worker and
// the headless -MULTI_VIEW_RECONSTRUCT command.

#pragma once

#include <QJsonObject>
#include <QString>
#include <QStringList>
#include <limits>
#include <vector>

#include "MultiViewReconLoopState.h"
#include "MultiViewReconReconstruction.h"

namespace MultiViewReconEvaluation {

/** Exact console line emitted when the current scene carries no benchmark GT.
 */
extern const char* const kNoGtNotice;

struct Metric {
    QString group;
    QString name;
    double value = std::numeric_limits<double>::quiet_NaN();
    bool valid = false;
};

struct PassMetrics {
    int step = 0;
    bool isKstop = false;
    double signalRmse = MultiViewReconLoopState::kNoLoopSignalRmse;
    std::vector<Metric> metrics;
};

struct Report {
    bool attempted = false;
    bool ok = false;
    QString error;
    QString gtPath;
    QString sceneName;
    QString protocol;
    QString architecture;
    int viewCount = 0;
    int width = 0;
    int height = 0;
    int matchedViews = 0;
    int gtFrames = 0;
    double gtScale = 1.0;
    double predScale = 1.0;
    std::vector<Metric> metrics;
    std::vector<PassMetrics> passes;

    /** Metric lookup by group/name; returns NaN when absent or invalid. */
    double value(const QString& group,
                 const QString& name,
                 bool* valid = nullptr) const;
};

/** Resolve the GT scene path: explicit GT_META (file or directory) wins,
 *  otherwise the WAI <scene>/images + ../scene_meta.json discovery. Empty
 *  when no benchmark GT is present. */
QString discoverGtPath(const QStringList& viewPaths,
                       const QString& explicitGtMeta);

/** Evaluate the completed result against GT through the live AICore context
 *  (primary result plus LoopMap decoded passes when evaluateLoopPasses is
 *  set). ctx must outlive the call. */
Report evaluateScene(const MultiViewReconReconstruction::Result& result,
                     const QString& architecture,
                     aicore_multi_view_recon_ctx* ctx,
                     const QStringList& viewPaths,
                     const QString& gtPath,
                     bool evaluateLoopPasses);

/** Format the console table (and LoopMap per-pass lines) for a successful
 *  report. Returns one entry per output line. */
QStringList formatConsole(const Report& report,
                          const QString& modelLabel,
                          const QString& memoryLabel,
                          const QString& resizeMode,
                          int loopStopStep,
                          int loopMaxSteps,
                          int loopPassesExecuted,
                          int chunkCount,
                          double inferenceMs);

/** Serialize the report for RESULT_JSON["accuracy_metrics"]. */
QJsonObject toJson(const Report& report);

}  // namespace MultiViewReconEvaluation
