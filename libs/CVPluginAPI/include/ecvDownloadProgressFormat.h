// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Shared byte-size and download-progress formatting. Header-only and free of
// AICore includes so Qt-only consumers (ecvAICoreUiHelper.h, video_base) and
// ecvModelDownloader share one formatter.
// ----------------------------------------------------------------------------

#pragma once

#include <QObject>
#include <QString>
#include <QtGlobal>

namespace ecvDownloadFormat {

/** Human-readable size (B / KB / MB / GB). */
inline QString formatFileSize(qint64 bytes) {
    if (bytes < 0) {
        return QStringLiteral("?");
    }
    if (bytes < 1024) {
        return QStringLiteral("%1 B").arg(bytes);
    }
    if (bytes < 1024LL * 1024) {
        return QStringLiteral("%1 KB").arg(bytes / 1024.0, 0, 'f', 1);
    }
    if (bytes < 1024LL * 1024 * 1024) {
        return QStringLiteral("%1 MB").arg(bytes / (1024.0 * 1024.0), 0, 'f',
                                           1);
    }
    return QStringLiteral("%1 GB").arg(bytes / (1024.0 * 1024.0 * 1024.0), 0,
                                       'f', 2);
}

/** e.g. "12.3 MB / 45.6 MB (27%)". */
inline QString formatDownloadProgress(qint64 received, qint64 total) {
    if (total > 0) {
        const int percent = static_cast<int>(received * 100 / total);
        return QObject::tr("%1 / %2 (%3%)")
                .arg(formatFileSize(received))
                .arg(formatFileSize(total))
                .arg(percent);
    }
    return QObject::tr("%1 downloaded").arg(formatFileSize(received));
}

}  // namespace ecvDownloadFormat
