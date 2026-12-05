// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QSet>
#include <QStringList>

inline QString annotationClassifierPrompt(const QStringList& labels,
                                          bool singleLabel) {
    QStringList categories, flags;
    for (const auto& label : labels) {
        categories.append('"' + label + '"');
        flags.append('"' + label + QStringLiteral("\": false"));
    }
    const QString instruction =
            singleLabel
                    ? QStringLiteral(
                              "Set exactly ONE category to 'true' that best "
                              "matches the image, keep all others as 'false'.")
                    : QStringLiteral(
                              "Set ALL applicable categories to 'true', keep "
                              "non-applicable ones as 'false'.");
    return QStringLiteral(
                   "@image\nYou are an expert image classifier. Your task is "
                   "to perform %1 classification.\n\n"
                   "Task Definition: Analyze the given image and classify it "
                   "based on the provided categories.\n\n"
                   "Available Categories: [%2]\n\n"
                   "Instructions:\n"
                   "1. Carefully examine the image and identify the main "
                   "subject and their activity\n"
                   "2. Be precise - only select categories that clearly "
                   "match what you observe\n\n"
                   "Return your result in strict JSON format:\n{%3}\n\n%4")
            .arg(singleLabel ? QStringLiteral("multi-class")
                             : QStringLiteral("multi-label"),
                 categories.join(QStringLiteral(", ")),
                 flags.join(QStringLiteral(", ")), instruction);
}

// Upstream re.search(r"```json\s*(.*?)\s*```") + json.loads, object only.
inline bool classifierParseObject(const QString& answer, QJsonObject* values) {
    QString json = answer.trimmed();
    const auto fence =
            QRegularExpression(QStringLiteral("```json\\s*(.*?)\\s*```"),
                               QRegularExpression::DotMatchesEverythingOption)
                    .match(json);
    if (fence.hasMatch()) json = fence.captured(1);
    QJsonParseError parseError;
    const auto parsed = QJsonDocument::fromJson(json.toUtf8(), &parseError);
    if (parseError.error != QJsonParseError::NoError || !parsed.isObject())
        return false;
    *values = parsed.object();
    return true;
}

// Upstream ClassificationBatch.result validation: exactly the label set,
// boolean values only, and exactly one category for single-label
// classification. Shared by the GUI batch and the headless command.
inline bool classifierBatchFlags(const QString& answer,
                                 const QStringList& labels,
                                 bool singleLabel,
                                 QJsonObject* flags) {
    QJsonObject object;
    if (!classifierParseObject(answer, &object)) return false;
    QSet<QString> expected, received;
    for (const QString& label : labels) expected.insert(label);
    for (const QString& key : object.keys()) received.insert(key);
    bool valid = received == expected;
    int count = 0;
    for (auto it = object.constBegin(); it != object.constEnd(); ++it) {
        valid &= it.value().isBool();
        count += it.value().toBool();
    }
    if (singleLabel) valid &= count == 1;
    *flags = object;
    return valid;
}
