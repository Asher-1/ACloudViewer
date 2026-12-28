// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconEvaluation.h"

#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonValue>
#include <cmath>

#include "MultiViewReconLoopState.h"
#include "MultiViewReconSceneMeta.h"
#include "aicore/multi_view_recon_capi.h"

namespace MultiViewReconEvaluation {

const char* const kNoGtNotice =
        "No benchmark GT detected for current scene; accuracy evaluation "
        "skipped.";

namespace {

constexpr int kMetricWidth = 22;
constexpr int kValueWidth = 12;
constexpr int kTableWidth = 88;

QString formatSig4(double value) {
    if (!std::isfinite(value)) return QStringLiteral("n/a");
    if (value == 0.0) return QStringLiteral("0");
    return QString::number(value, 'g', 4);
}

QString formatMetricValue(const Metric* metric) {
    if (metric == nullptr || !metric->valid || !std::isfinite(metric->value)) {
        return QStringLiteral("n/a");
    }
    return formatSig4(metric->value);
}

const Metric* findMetric(const std::vector<Metric>& metrics,
                         const QString& group,
                         const QString& name) {
    for (const Metric& m : metrics) {
        if (m.group == group && m.name == name) return &m;
    }
    return nullptr;
}

bool anyValid(const std::vector<Metric>& metrics, const QString& group) {
    for (const Metric& m : metrics) {
        if (m.group == group && m.valid && std::isfinite(m.value)) return true;
    }
    return false;
}

QString sectionLine(const QString& title) {
    const QString prefix =
            QStringLiteral("\u2500\u2500 ") + title + QStringLiteral(" ");
    const int used = prefix.size();
    const int fill = std::max(0, kTableWidth - used);
    return prefix + QString(fill, QChar(0x2500));
}

QString padRight(const QString& text, int width) {
    return text.leftJustified(width, QLatin1Char(' '));
}

QString padLeft(const QString& text, int width) {
    return text.rightJustified(width, QLatin1Char(' '));
}

struct RowDef {
    const char* group;
    const char* name;
    const char* label;
    const char* meaning;
};

const RowDef kDepthRows[] = {
        {"depth", "abs_rel", "AbsRel \u2193",
         "[unitless ratio] mean |pred-gt|/gt (lower is better)"},
        {"depth", "rmse", "RMSE \u2193",
         "[normalized scene units] sqrt(mean((pred-gt)^2))"},
        {"depth", "log10", "Log10 \u2193",
         "[log10 ratio, unitless] mean |log10(pred/gt)|"},
        {"depth", "delta1", "\u03b4<1.25 \u2191",
         "[fraction 0..1, unitless] fraction max(g/p,p/g) < 1.25"},
        {"depth", "delta2", "\u03b4<1.25\u00b2 \u2191",
         "[fraction 0..1, unitless] fraction max(g/p,p/g) < 1.5625"},
        {"depth", "delta3", "\u03b4<1.25\u00b3 \u2191",
         "[fraction 0..1, unitless] fraction max(g/p,p/g) < 1.953"},
        {"depth", "inlier_1_03", "Inlier@1.03 \u2191",
         "[fraction 0..1, unitless] fraction max(g/p,p/g) < 1.03"},
        {"depth", "inlier_1_05", "Inlier@1.05 \u2191",
         "[fraction 0..1, unitless] fraction max(g/p,p/g) < 1.05"},
};

const RowDef kPoseRows[] = {
        {"pose", "ate_rmse", "ATE-RMSE \u2193",
         "[normalized scene units] aligned camera-center RMSE"},
        {"pose", "ate_mean", "ATE-Mean \u2193",
         "[normalized scene units] aligned camera-center mean error"},
        {"pose", "ate_median", "ATE-Median \u2193",
         "[normalized scene units] aligned camera-center median error"},
        {"pose", "rpe_trans", "RPE-Trans (deg) \u2193",
         "[degrees] mean relative translation angle error"},
        {"pose", "rpe_rot", "RPE-Rot (deg) \u2193",
         "[degrees] mean relative rotation error"},
        {"pose", "auc_5", "AUC@5 (%) \u2191",
         "[percent 0..100] relative pose AUC at 5 deg"},
        {"pose", "auc_15", "AUC@15 (%) \u2191",
         "[percent 0..100] relative pose AUC at 15 deg"},
        {"pose", "auc_30", "AUC@30 (%) \u2191",
         "[percent 0..100] relative pose AUC at 30 deg"},
};

const RowDef kIntrRows[] = {
        {"intrinsics", "focal_rel_err", "focal_rel_err \u2193",
         "[unitless ratio] mean |f_pred/f_gt - 1| over fx,fy"},
        {"intrinsics", "principal_point_err", "principal_point_err \u2193",
         "[pixels] mean |(cx,cy)_pred-(cx,cy)_gt|"},
};

const RowDef kCloudRows[] = {
        {"cloud", "accuracy", "Accuracy \u2193",
         "[normalized scene units] mean GT->pred nearest distance"},
        {"cloud", "completeness", "Completeness \u2193",
         "[normalized scene units] mean pred->GT nearest distance"},
        {"cloud", "chamfer", "Chamfer \u2193",
         "[normalized scene units] 0.5*(Accuracy + Completeness)"},
        {"cloud", "fscore", "F-Score@\u03c4 \u2191",
         "[fraction 0..1, unitless] 0.5*(inlier_gt + inlier_pred), "
         "\u03c4=0.05 normalized"},
        {"cloud", "normal_consistency", "Normal Consistency \u2191",
         "[cosine 0..1, unitless] mean |cos(n_gt, n_pred)|"},
};

const RowDef kRayRows[] = {
        {"ray", "mean_err_deg", "Ray mean (deg) \u2193",
         "[degrees] mean angular error vs GT rays"},
        {"ray", "max_err_deg", "Ray max (deg) \u2193",
         "[degrees] maximum angular error"},
        {"ray", "p90_err_deg", "Ray p90 (deg) \u2193",
         "[degrees] 90th percentile angular error"},
};

const RowDef kMaskRows[] = {
        {"mask", "iou", "Mask IoU \u2191",
         "[fraction 0..1, unitless] IoU(pred mask >= 0.5, GT valid depth)"},
};

const RowDef kNormalHeadRows[] = {
        {"normal", "head_consistency", "Normal Head \u2191",
         "[cosine 0..1, unitless] mean |cos(n_head, n_GT-depth)|"},
};

const RowDef kTrackingRows[] = {
        {"tracking", "chamfer", "Track-3D Chamfer \u2193",
         "[normalized scene units] tracks_3d vs GT cloud "
         "(tau=0.05 normalized)"},
};

QString metricRow(const QString& label,
                  const QString& value,
                  const QString& meaning) {
    return QStringLiteral("  ") + padRight(label, kMetricWidth) +
           padLeft(value, kValueWidth) + QStringLiteral("  ") + meaning;
}

void appendRows(QStringList* lines,
                const std::vector<Metric>& metrics,
                const RowDef* rows,
                size_t rowCount) {
    for (size_t i = 0; i < rowCount; ++i) {
        const Metric* m =
                findMetric(metrics, QString::fromLatin1(rows[i].group),
                           QString::fromLatin1(rows[i].name));
        lines->append(metricRow(QString::fromUtf8(rows[i].label),
                                formatMetricValue(m),
                                QString::fromUtf8(rows[i].meaning)));
    }
}

QJsonValue jsonMetricValue(const Metric* metric) {
    if (metric == nullptr || !metric->valid || !std::isfinite(metric->value)) {
        return QJsonValue::Null;
    }
    return QJsonValue(metric->value);
}

QJsonObject metricsToGroupedJson(const std::vector<Metric>& metrics) {
    QJsonObject root;
    const char* groups[] = {"depth", "pose", "intrinsics", "cloud",
                            "ray",   "mask", "normal",     "tracking"};
    for (const char* group : groups) {
        QJsonObject group_obj;
        for (const Metric& m : metrics) {
            if (m.group != QLatin1String(group)) continue;
            group_obj.insert(m.name, jsonMetricValue(&m));
        }
        root.insert(QString::fromLatin1(group), group_obj);
    }
    return root;
}

QString passEvolutionLine(const PassMetrics& pass,
                          int maxSteps,
                          const QString& memoryLabel,
                          int chunkCount) {
    const auto metricText = [&](const char* group, const char* name,
                                bool trailingPad) {
        const Metric* m = findMetric(pass.metrics, QString::fromLatin1(group),
                                     QString::fromLatin1(name));
        const QString text = formatMetricValue(m);
        return trailingPad ? padRight(text, 8) : text;
    };
    const QString signal =
            MultiViewReconLoopState::formatLoopSignal(pass.signalRmse, 4);
    QString line =
            QStringLiteral(
                    "LoopMap pass %1/%2 (signal\u2193=%3): AbsRel\u2193=%4 "
                    "RMSE\u2193=%5 \u03b41\u2191=%6 ATE\u2193=%7 "
                    "Cham\u2193=%8 FS\u2191=%9")
                    .arg(pass.step)
                    .arg(maxSteps)
                    .arg(signal)
                    .arg(metricText("depth", "abs_rel", true))
                    .arg(metricText("depth", "rmse", true))
                    .arg(metricText("depth", "delta1", true))
                    .arg(metricText("pose", "ate_rmse", true))
                    .arg(metricText("cloud", "chamfer", true))
                    .arg(metricText("cloud", "fscore", false));
    if (pass.isKstop) {
        line += QStringLiteral(" [K_stop \u2713]");
        if (!memoryLabel.isEmpty() || chunkCount > 0) {
            line += QStringLiteral(" [memory=%1, chunks=%2]")
                            .arg(memoryLabel.isEmpty()
                                         ? QStringLiteral("default")
                                         : memoryLabel)
                            .arg(std::max(1, chunkCount));
        }
    }
    return line;
}

}  // namespace

double Report::value(const QString& group,
                     const QString& name,
                     bool* valid) const {
    const Metric* m = findMetric(metrics, group, name);
    if (m == nullptr || !m->valid || !std::isfinite(m->value)) {
        if (valid != nullptr) *valid = false;
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (valid != nullptr) *valid = true;
    return m->value;
}

QString discoverGtPath(const QStringList& viewPaths,
                       const QString& explicitGtMeta) {
    if (!explicitGtMeta.isEmpty()) {
        const QFileInfo info(explicitGtMeta);
        if (info.isFile() || info.isDir()) {
            return info.absoluteFilePath();
        }
        return QString();
    }
    return MultiViewReconSceneMeta::discover(viewPaths);
}

Report evaluateScene(const MultiViewReconReconstruction::Result& result,
                     const QString& architecture,
                     aicore_multi_view_recon_ctx* ctx,
                     const QStringList& viewPaths,
                     const QString& gtPath,
                     bool evaluateLoopPasses) {
    Report report;
    report.attempted = true;
    report.gtPath = gtPath;
    report.architecture = architecture;
    report.viewCount = result.views;
    report.width = result.width;
    report.height = result.height;
    {
        const QFileInfo gtInfo(gtPath);
        report.sceneName =
                gtInfo.isDir()
                        ? gtInfo.fileName()
                        : (gtInfo.fileName() ==
                                           QStringLiteral("scene_meta.json")
                                   ? gtInfo.dir().dirName()
                                   : gtInfo.completeBaseName());
    }
    if (ctx == nullptr) {
        report.error = QStringLiteral("no live AICore context for evaluation");
        return report;
    }
    aicore_multi_view_recon_eval_options options;
    aicore_multi_view_recon_eval_options_init(&options);
    const QByteArray gtUtf8 = gtPath.toUtf8();
    options.gt_path = gtUtf8.constData();
    std::vector<QByteArray> pathBytes;
    pathBytes.reserve((size_t)viewPaths.size());
    for (const QString& p : viewPaths) pathBytes.push_back(p.toUtf8());
    std::vector<const char*> pathPtrs;
    pathPtrs.reserve(pathBytes.size());
    for (const QByteArray& b : pathBytes) pathPtrs.push_back(b.constData());
    options.view_paths = pathPtrs.empty() ? nullptr : pathPtrs.data();
    options.n_view_paths = (int32_t)pathPtrs.size();
    options.evaluate_loop_passes =
            (evaluateLoopPasses && architecture == QStringLiteral("loopmap"))
                    ? 1
                    : 0;

    aicore_multi_view_recon_eval_result eval{};
    eval.struct_size = sizeof(eval);
    eval.abi_version = AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION;
    if (aicore_multi_view_recon_evaluate_against_gt(ctx, &options, &eval) !=
        0) {
        report.error = QStringLiteral("AICore GT evaluation failed");
        aicore_multi_view_recon_eval_result_free(&eval);
        return report;
    }

    const auto copyMetrics = [](aicore_multi_view_recon_metric* src,
                                int32_t count, std::vector<Metric>* dst) {
        dst->clear();
        dst->reserve((size_t)std::max(0, count));
        for (int32_t i = 0; i < count; ++i) {
            Metric m;
            m.group = QString::fromUtf8(src[i].group != nullptr ? src[i].group
                                                                : "");
            m.name = QString::fromUtf8(src[i].name != nullptr ? src[i].name
                                                              : "");
            m.value = src[i].value;
            m.valid = src[i].valid != 0 && std::isfinite(src[i].value);
            dst->push_back(std::move(m));
        }
    };
    report.protocol =
            QString::fromUtf8(eval.protocol != nullptr ? eval.protocol : "");
    report.matchedViews = eval.matched_views;
    report.gtFrames = eval.gt_frames;
    report.gtScale = eval.gt_scale_factor;
    report.predScale = eval.pred_scale_factor;
    copyMetrics(eval.metrics, eval.metric_count, &report.metrics);
    for (int32_t i = 0; i < eval.pass_count; ++i) {
        PassMetrics pass;
        pass.step = eval.passes[i].step;
        pass.isKstop = eval.passes[i].is_kstop != 0;
        pass.signalRmse = eval.passes[i].signal_rmse;
        copyMetrics(eval.passes[i].metrics, eval.passes[i].metric_count,
                    &pass.metrics);
        report.passes.push_back(std::move(pass));
    }
    aicore_multi_view_recon_eval_result_free(&eval);
    report.ok = true;
    return report;
}

QStringList formatConsole(const Report& report,
                          const QString& modelLabel,
                          const QString& memoryLabel,
                          const QString& resizeMode,
                          int loopStopStep,
                          int loopMaxSteps,
                          int loopPassesExecuted,
                          int chunkCount,
                          double inferenceMs) {
    QStringList lines;
    if (!report.ok) {
        lines.append(
                QStringLiteral("[MultiViewRecon] Accuracy evaluation could not "
                               "be completed: %1")
                        .arg(report.error));
        return lines;
    }
    QStringList subtitle;
    const int effectiveMaxSteps =
            loopMaxSteps > 0
                    ? loopMaxSteps
                    : MultiViewReconLoopState::kDefaultLoopMaxSteps;
    if (!modelLabel.isEmpty()) subtitle << modelLabel;
    if (!memoryLabel.isEmpty()) subtitle << memoryLabel;
    if (!resizeMode.isEmpty()) subtitle << resizeMode;
    lines.append(QStringLiteral("\u2550\u2550\u2550\u2550\u2550\u2550 "
                                "MultiViewRecon Evaluation \u2014 %1 (%2) "
                                "\u2550\u2550\u2550\u2550\u2550\u2550")
                         .arg(report.sceneName,
                              subtitle.join(QStringLiteral(", "))));
    lines.append(QStringLiteral("Scene %1 | Views %2/%3 matched | Grid %4x%5 | "
                                "Arch %6 | GT %7")
                         .arg(report.sceneName)
                         .arg(report.matchedViews)
                         .arg(report.gtFrames)
                         .arg(report.width)
                         .arg(report.height)
                         .arg(report.architecture)
                         .arg(QFileInfo(report.gtPath).fileName()));

    if (report.architecture == QStringLiteral("loopmap") &&
        !report.passes.empty()) {
        for (const PassMetrics& pass : report.passes) {
            lines.append(passEvolutionLine(pass, effectiveMaxSteps, memoryLabel,
                                           chunkCount));
        }
    }

    lines.append(sectionLine(
            QStringLiteral("Depth (scale-normalized by GT average distance)")));
    appendRows(&lines, report.metrics, kDepthRows,
               sizeof(kDepthRows) / sizeof(kDepthRows[0]));

    lines.append(sectionLine(QStringLiteral("Pose")));
    if (!anyValid(report.metrics, QStringLiteral("pose"))) {
        QString reason = QStringLiteral(
                "  n/a (pose metrics need >= 2 posed matched views)");
        if (report.architecture == QStringLiteral("dust3r")) {
            reason = QStringLiteral(
                    "  skipped: pair-wise architecture has no global poses");
        } else if (report.architecture == QStringLiteral("moge2") ||
                   report.architecture == QStringLiteral("moge3") ||
                   report.viewCount < 2) {
            reason = QStringLiteral("  skipped: monocular / single-view input");
        }
        lines.append(reason);
    } else {
        appendRows(&lines, report.metrics, kPoseRows,
                   sizeof(kPoseRows) / sizeof(kPoseRows[0]));
    }

    lines.append(sectionLine(QStringLiteral("Intrinsics")));
    if (!anyValid(report.metrics, QStringLiteral("intrinsics"))) {
        lines.append(QStringLiteral(
                "  n/a (no predicted pixel intrinsics for this model)"));
    } else {
        appendRows(&lines, report.metrics, kIntrRows,
                   sizeof(kIntrRows) / sizeof(kIntrRows[0]));
    }

    const bool dust3r = report.architecture == QStringLiteral("dust3r");
    lines.append(sectionLine(
            dust3r ? QStringLiteral("Cloud (view-0 common frame, tau=0.05)")
                   : QStringLiteral("Cloud (camera-frame, tau=0.05)")));
    appendRows(&lines, report.metrics, kCloudRows,
               sizeof(kCloudRows) / sizeof(kCloudRows[0]));

    if (anyValid(report.metrics, QStringLiteral("mask"))) {
        lines.append(sectionLine(QStringLiteral("Mask")));
        appendRows(&lines, report.metrics, kMaskRows,
                   sizeof(kMaskRows) / sizeof(kMaskRows[0]));
    }
    if (anyValid(report.metrics, QStringLiteral("normal"))) {
        lines.append(sectionLine(QStringLiteral("Normal Head")));
        appendRows(&lines, report.metrics, kNormalHeadRows,
                   sizeof(kNormalHeadRows) / sizeof(kNormalHeadRows[0]));
    }
    if (anyValid(report.metrics, QStringLiteral("tracking"))) {
        lines.append(sectionLine(QStringLiteral("Tracking (pi4)")));
        appendRows(&lines, report.metrics, kTrackingRows,
                   sizeof(kTrackingRows) / sizeof(kTrackingRows[0]));
    }

    if (report.architecture == QStringLiteral("mapanything") ||
        anyValid(report.metrics, QStringLiteral("ray"))) {
        lines.append(sectionLine(QStringLiteral("Ray Directions")));
        appendRows(&lines, report.metrics, kRayRows,
                   sizeof(kRayRows) / sizeof(kRayRows[0]));
    }

    lines.append(sectionLine(QStringLiteral("Notes")));
    const QString depthNote =
            report.architecture == QStringLiteral("mapanything")
                    ? QStringLiteral(
                              "Depth: ray-distance converted to z-depth; ray "
                              "metrics compare predicted rays to GT rays.")
                    : (dust3r ? QStringLiteral(
                                        "Depth: pair-wise radial distance in "
                                        "view-0 common frame.")
                              : QStringLiteral("Depth: z-depth."));
    lines.append(QStringLiteral("  %1").arg(depthNote));
    lines.append(
            QStringLiteral("  Scale: GT avg-distance=%1, pred avg-distance=%2 "
                           "(%3).")
                    .arg(formatSig4(report.gtScale),
                         formatSig4(report.predScale), report.protocol));
    if (dust3r) {
        lines.append(QStringLiteral(
                "  Cloud: view-0 common-frame pointmaps vs GT depth mapped "
                "with GT poses; normals from point gradients."));
    } else {
        lines.append(QStringLiteral(
                "  Cloud: camera-frame depth back-projection with cropped GT "
                "intrinsics; normals from depth gradients."));
    }
    lines.append(QStringLiteral(
            "  Normals / F-Score thresholds are normalized scene units."));
    lines.append(QStringLiteral(
            "  Units: normalized scene units = scene scale; px = pixels; "
            "deg = degrees; % = percent; ratios/fractions/cosines are "
            "unitless."));
    lines.append(QStringLiteral("  \u2191=higher better, \u2193=lower better"));
    if (report.architecture == QStringLiteral("loopmap")) {
        lines.append(
                QStringLiteral("  LoopMap: K_stop\u2193=%1/%2 passes, "
                               "%3 decoded pass(es), memory=%4, chunks=%5, "
                               "inference=%6 ms.")
                        .arg(loopStopStep)
                        .arg(effectiveMaxSteps)
                        .arg(std::max(1, loopPassesExecuted))
                        .arg(memoryLabel.isEmpty() ? QStringLiteral("default")
                                                   : memoryLabel)
                        .arg(std::max(1, chunkCount))
                        .arg(formatSig4(inferenceMs)));
    } else if (!memoryLabel.isEmpty()) {
        lines.append(QStringLiteral("  Memory schedule: %1.").arg(memoryLabel));
    }
    return lines;
}

QJsonObject toJson(const Report& report) {
    QJsonObject obj;
    obj.insert(QStringLiteral("protocol"), report.protocol);
    obj.insert(QStringLiteral("architecture"), report.architecture);
    obj.insert(QStringLiteral("matched_views"), report.matchedViews);
    obj.insert(QStringLiteral("gt_frames"), report.gtFrames);
    obj.insert(QStringLiteral("gt_scale_factor"), report.gtScale);
    obj.insert(QStringLiteral("pred_scale_factor"), report.predScale);
    const QJsonObject groups = metricsToGroupedJson(report.metrics);
    for (auto it = groups.begin(); it != groups.end(); ++it) {
        obj.insert(it.key(), it.value());
    }
    if (!report.passes.empty()) {
        QJsonArray passes;
        for (const PassMetrics& pass : report.passes) {
            QJsonObject p;
            p.insert(QStringLiteral("step"), pass.step);
            p.insert(QStringLiteral("is_kstop"), pass.isKstop);
            if (MultiViewReconLoopState::hasLoopSignal(pass.signalRmse)) {
                p.insert(QStringLiteral("signal_rmse"), pass.signalRmse);
            } else {
                p.insert(QStringLiteral("signal_rmse"), QJsonValue::Null);
            }
            const QJsonObject pg = metricsToGroupedJson(pass.metrics);
            for (auto it = pg.begin(); it != pg.end(); ++it) {
                p.insert(it.key(), it.value());
            }
            passes.append(p);
        }
        obj.insert(QStringLiteral("loop_passes"), passes);
    }
    return obj;
}

}  // namespace MultiViewReconEvaluation
