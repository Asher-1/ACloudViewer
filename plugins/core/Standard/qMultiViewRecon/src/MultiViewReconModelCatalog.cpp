// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconModelCatalog.h"

#include <QDir>
#include <cstdlib>

#ifdef AICore_ENABLED
#include "aicore/multi_view_recon_capi.h"
#endif

QVector<MultiViewReconModelEntry> MultiViewReconHelpers::catalogModels() {
    QVector<MultiViewReconModelEntry> models;
#ifdef AICore_ENABLED
    const int count = aicore_multi_view_recon_model_count();
    models.reserve(count);
    for (int i = 0; i < count; ++i) {
        const auto* entry = aicore_multi_view_recon_model_at(i);
        if (entry == nullptr) continue;
        MultiViewReconModelEntry m;
        m.filename = QString::fromUtf8(entry->filename);
        m.downloadUrl = QString::fromUtf8(entry->download_url);
        m.displayName = QString::fromUtf8(entry->display_name);
        m.quantNote = QString::fromUtf8(entry->quant_note);
        m.licenseNote = QString::fromUtf8(entry->license_note);
        m.variant = QString::fromUtf8(entry->variant);
        m.sizeBytes = entry->size_bytes;
        m.defaultResizeMode = QString::fromUtf8(entry->default_resize_mode);
        m.confFilter = QString::fromUtf8(entry->conf_filter);
        m.defaultMinConf = entry->default_min_conf;
        models.append(m);
    }
#endif
    return models;
}

QStringList MultiViewReconHelpers::catalogVariants() {
    QStringList variants;
    for (const auto& model : catalogModels()) {
        if (!variants.contains(model.variant)) variants.append(model.variant);
    }
    return variants;
}

bool MultiViewReconHelpers::isMonocularVariant(const QString& variant) {
    return variant == QStringLiteral("moge2") ||
           variant == QStringLiteral("moge3");
}

bool MultiViewReconHelpers::publishesCameraPoses(const QString& variant) {
    return variant != QStringLiteral("dust3r") && !isMonocularVariant(variant);
}

QVector<MultiViewReconModelEntry> MultiViewReconHelpers::modelsForVariant(
        const QString& variant) {
    QVector<MultiViewReconModelEntry> models;
    for (const auto& model : catalogModels()) {
        if (model.variant == variant) models.append(model);
    }
    return models;
}

int MultiViewReconHelpers::defaultModelIndex() {
#ifdef AICore_ENABLED
    return aicore_multi_view_recon_model_default_index();
#else
    return -1;
#endif
}

QString MultiViewReconHelpers::modelDisplayLabel(
        const MultiViewReconModelEntry& entry) {
    QString label = entry.displayName;
    if (!entry.quantNote.isEmpty() && !label.contains(entry.quantNote)) {
        label += QStringLiteral(" \u2014 ") + entry.quantNote;
    }
    return label;
}

bool MultiViewReconHelpers::findModelByFilename(const QString& filename,
                                                MultiViewReconModelEntry* out) {
    for (const auto& model : catalogModels()) {
        if (model.filename == filename) {
            if (out != nullptr) *out = model;
            return true;
        }
    }
    return false;
}

QString MultiViewReconHelpers::modelCacheDir() {
#ifdef AICore_ENABLED
    char* dir = aicore_multi_view_recon_model_cache_dir();
    const QString path = QString::fromUtf8(dir != nullptr ? dir : "");
    std::free(dir);
    if (!path.isEmpty()) {
        QDir().mkpath(path);
        return path;
    }
#endif
    return QString();
}
