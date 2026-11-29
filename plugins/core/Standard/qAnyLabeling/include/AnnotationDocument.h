// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QImage>
#include <QJsonObject>
#include <QString>

// Default for newly created sidecars at the pinned X-AnyLabeling baseline.
// The normal editor preserves explicit version fields in existing sidecars.
inline QString annotationFormatVersion() { return QStringLiteral("4.2.1"); }

struct AnnotationDocument {
    QImage image;
    QJsonObject json;
    QString imagePath;
    QString labelPath;
    QString error;
};

// Resolve and decode everything before the caller replaces its current state.
// An image input overrides stale imagePath metadata; a JSON input resolves
// relative to that JSON, then tries the local basename. Embedded pixels win.
AnnotationDocument loadAnnotationDocument(const QString& filename,
                                          const QString& outputDirectory = {},
                                          bool autoTransform = true);

// Upstream ClassificationBatch.result commit: re-read the latest sidecar of
// \p image (OUT_DIR/<stem>.json with an output directory, otherwise beside the
// image), keep shapes and unknown metadata, and return a reviewed image to
// unchecked when a flag changed. Returns the written bytes, or empty with
// \p error set (nothing is written for a malformed existing sidecar).
QByteArray commitAnnotationFlags(const QString& image,
                                 const QString& outputDirectory,
                                 const QJsonObject& flags,
                                 QString* error,
                                 bool autoTransform = true);
