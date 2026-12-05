// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "WeVisOneLabeling.h"

#include <QtCompat.h>

#include <QRegularExpression>
#include <QSet>

namespace WeVisOneLabeling {
namespace {
const char* kPrefix = "wevisone-";

bool isOneOf(const QString& taskId, QSet<QString> ids) {
    return ids.contains(taskId);
}
}  // namespace

QStringList taskIds() {
    return {QStringLiteral("detection"),     QStringLiteral("referring"),
            QStringLiteral("point"),         QStringLiteral("count_box"),
            QStringLiteral("count_point"),   QStringLiteral("ocr"),
            QStringLiteral("ocr_grounding"), QStringLiteral("segmentation"),
            QStringLiteral("matting"),       QStringLiteral("visual_prompt"),
            QStringLiteral("freeform")};
}

QString prefix() { return QString::fromLatin1(kPrefix); }

QString modelTask(const QString& taskId) { return prefix() + taskId; }

QString subTask(const QString& modelTask) {
    return modelTask.startsWith(prefix()) ? modelTask.mid(prefix().size())
                                          : QString();
}

QByteArray query(const QString& taskId, const QString& text) {
    if (taskId != QStringLiteral("detection")) return text.trimmed().toUtf8();
    static const QRegularExpression separators(QStringLiteral("[,.\n]"));
    QStringList categories;
    for (const QString& part : qtCompatSplit(text, separators)) {
        const QString category = part.trimmed();
        if (!category.isEmpty()) categories.append(category);
    }
    return categories.join(QLatin1Char('\n')).toUtf8();
}

bool needsText(const QString& taskId) {
    return !isOneOf(taskId, {QStringLiteral("ocr"), QStringLiteral("freeform"),
                             QStringLiteral("visual_prompt")});
}

bool usesReferenceBoxes(const QString& taskId) {
    return taskId == QStringLiteral("visual_prompt");
}

bool hasDescription(const QString& taskId) {
    return isOneOf(taskId,
                   {QStringLiteral("count_box"), QStringLiteral("count_point"),
                    QStringLiteral("freeform")});
}

const aicore_wevisone_model_entry* partner(const char* vlmFilename,
                                           aicore_wevisone_model_role role) {
    if (!vlmFilename) return nullptr;
    const QString family = [&]() {
        for (int i = 0; i < aicore_wevisone_model_count(); ++i) {
            const auto* entry = aicore_wevisone_model_at(i);
            if (entry && entry->filename &&
                qstrcmp(entry->filename, vlmFilename) == 0)
                return QString::fromUtf8(entry->family);
        }
        return QString();
    }();
    if (family.isEmpty()) return nullptr;
    for (int i = 0; i < aicore_wevisone_model_count(); ++i) {
        const auto* entry = aicore_wevisone_model_at(i);
        if (entry && entry->role == role && entry->family &&
            QString::fromUtf8(entry->family) == family)
            return entry;
    }
    return nullptr;
}

AnnotationShape shapeFor(const aicore_wevisone_result_item& item,
                         const QString& fallbackLabel) {
    AnnotationShape shape;
    const QString label =
            item.label ? QString::fromUtf8(item.label) : QString();
    shape.label = label.isEmpty() ? fallbackLabel : label;
    if (item.kind == AICORE_WEVISONE_RESULT_ITEM_POINT) {
        shape.type = QStringLiteral("point");
        shape.points = {QPointF(item.x1, item.y1)};
    } else {
        shape.type = QStringLiteral("rectangle");
        shape.points = {QPointF(item.x1, item.y1), QPointF(item.x2, item.y1),
                        QPointF(item.x2, item.y2), QPointF(item.x1, item.y2)};
    }
    return shape;
}

QString descriptionText(const QString& answer) {
    QString text = answer;
    // Coordinate blocks hold only "<n>" and "<OBJ>" tokens: no nesting.
    for (const QString& tag :
         {QStringLiteral("box"), QStringLiteral("point")}) {
        const QString open = QLatin1Char('<') + tag + QLatin1Char('>');
        const QString close = QStringLiteral("</") + tag + QLatin1Char('>');
        for (int at = text.indexOf(open); at >= 0; at = text.indexOf(open)) {
            const int end = text.indexOf(close, at);
            if (end < 0) break;
            text.remove(at, end + close.size() - at);
        }
    }
    static const QRegularExpression ref(QStringLiteral("<ref>([^<]*)</ref>"));
    text.replace(ref, QStringLiteral("\\1"));
    static const QRegularExpression token(QStringLiteral("<[^<>]*>"));
    text.remove(token);
    return text.simplified();
}

}  // namespace WeVisOneLabeling
