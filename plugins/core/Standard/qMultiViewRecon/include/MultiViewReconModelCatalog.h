// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QString>
#include <QStringList>
#include <QVector>

/** Catalog entry mirroring aicore_multi_view_recon_model_entry. */
struct MultiViewReconModelEntry {
    QString filename;
    QString downloadUrl;
    QString displayName;
    QString quantNote;
    QString licenseNote;
    /** Model-variant grouping key shared by the quantization rows of one
     *  checkpoint family ("vggt-omega-1b-512", ...; 2-3 rows each as
     *  published). The dialog renders one page per distinct variant in
     *  catalog order. */
    QString variant;
    qint64 sizeBytes = 0;
    // Official-parity inference defaults from the AICore catalog (sources
    // documented on aicore_multi_view_recon_model_entry).
    QString defaultResizeMode;  // balanced | max_size | square
    QString confFilter;         // normalized | percentile (the gate's own
                                // scale per architecture is applied by
                                // MultiViewReconReconstruction::filter_scene)
    float defaultMinConf = 0.67f;
};

namespace MultiViewReconHelpers {

/** Enumerate the published catalog from AICore (29 rows: 11 variants, 2-3
 *  published quantizations each; first variant = vggt-omega-512, the
 *  accuracy pick). */
QVector<MultiViewReconModelEntry> catalogModels();

/** Distinct variant keys in catalog order (11 entries; index 0 is the dialog's
 *  first tab — the vggt-omega best-accuracy checkpoint family). */
QStringList catalogVariants();

/** True for the single-image (monocular) variants (moge2, moge3). */
bool isMonocularVariant(const QString& variant);

/** True when the variant publishes camera poses (every family except
 *  pair-wise dust3r and monocular MoGe-2/MoGe-3). */
bool publishesCameraPoses(const QString& variant);

/** Rows of one variant, in catalog order (2-3 published quantizations). */
QVector<MultiViewReconModelEntry> modelsForVariant(const QString& variant);

/** Index (within catalogModels()) of the catalog-declared default row
 *  (aicore_multi_view_recon_model_default_index); -1 when unavailable. */
int defaultModelIndex();

/** Combo/list display label for one catalog row: displayName plus the
 *  quantization note (same em-dash contract as qYOLO's
 *  YOLOHelpers::modelDisplayLabel). The quant note is the only row-level
 *  discriminating fact — displayName is constant across the quantization
 *  rows of one checkpoint family. */
QString modelDisplayLabel(const MultiViewReconModelEntry& entry);

/** Lookup by GGUF filename; returns false when unknown. */
bool findModelByFilename(const QString& filename,
                         MultiViewReconModelEntry* out);

/** Model cache directory for qMultiViewRecon
 *  (aicore_multi_view_recon_model_cache_dir =
 * …/extract/multi_view_recon_models). */
QString modelCacheDir();

}  // namespace MultiViewReconHelpers
