// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QByteArray>
#include <QIcon>
#include <QPainter>
#include <QString>
#include <QSvgRenderer>

#include "AnnotationChatConfig.h"

// Light/dark Qt style sheets generated from the upstream style modules
// (tests/generate_chat_styles.py -> AnnotationChatStyles.inc). Kept in its
// own translation unit so every style consumer (chat, classifier, PPOCR,
// point cloud) links the same table without pulling in AnnotationChat.cpp.
QString chatStyle(const char* name, bool dark) {
    struct StyleText {
        const char* const* chunks;
        int count;
    };
    struct Style {
        const char* name;
        StyleText light;
        StyleText dark;
    };
#include "AnnotationChatStyles.inc"
    for (const auto& style : styles)
        if (qstrcmp(style.name, name) == 0) {
            const StyleText& source = dark ? style.dark : style.light;
            QByteArray bytes;
            for (int i = 0; i < source.count; ++i)
                bytes.append(source.chunks[i]);
            return QString::fromUtf8(bytes);
        }
    return {};
}

QIcon annotationIcon(const QString& name, bool dark) {
    const QString path =
            QStringLiteral(":/CC/plugin/qAnyLabeling/images/") + name;
    QFile svg(path + QStringLiteral(".svg"));
    if (svg.open(QIODevice::ReadOnly)) {
        QByteArray data = svg.readAll();
        data.replace("currentColor",
                     chatStyle("pointcloud_theme_text", dark).toUtf8());
        QSvgRenderer renderer(data);
        if (renderer.isValid()) {
            QPixmap pixmap(96, 96);
            pixmap.fill(Qt::transparent);
            QPainter painter(&pixmap);
            renderer.render(&painter);
            painter.end();
            return QIcon(pixmap);
        }
    }
    return QIcon(path + QStringLiteral(".png"));
}
