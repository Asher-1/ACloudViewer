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

/** Minimal YAML subset shared by the pose-config and label-flags template
 *  parsers. Both consume files the source application reads with
 *  yaml.safe_load, so this parser reproduces the constructs those files can
 *  legally use: block mappings/sequences with any consistent indentation
 *  (sequence items may sit at their parent key's indentation), flow
 *  mappings/sequences (single- or multi-line), single/double quoted scalars,
 *  plain scalars, comments, anchors and aliases within one document,
 *  document start/end markers, and YAML 1.1 boolean resolution. Tabs in
 *  indentation, merge keys, block scalars, tags, and multiple documents stay
 *  rejected with a line-numbered error. */
struct AnnotationYamlNode {
    enum Type { Null, Scalar, Sequence, Mapping };
    Type type = Null;
    QString scalar;
    // True when the source scalar was quoted; the writer must keep quotes
    // so strings like "no" or "1.0" do not flip to bool/number on re-parse.
    bool quoted = false;
    QVector<AnnotationYamlNode> sequence;
    // Ordered mapping entries; duplicate keys keep the first position with
    // the last value, matching dict behavior under yaml.safe_load.
    QVector<QPair<QString, AnnotationYamlNode>> mapping;
    int line = 0;

    bool isBool() const;
    bool boolValue() const;
};

struct AnnotationYamlResult {
    AnnotationYamlNode root;
    QString error;
};

AnnotationYamlResult parseAnnotationYaml(const QString& text);

/** Serializes a node back into the same YAML subset (block mappings and
 *  sequences, two-space indentation). Numeric and boolean scalars stay
 *  plain so round-tripped values keep their YAML type; every other scalar
 *  is double-quoted, and mapping keys stay plain whenever YAML resolution
 *  cannot change their type (yaml.safe_dump parity). Used for training
 *  data.yaml files that must preserve the user's original keys alongside
 *  generated path/train/val entries. */
QString writeAnnotationYaml(const AnnotationYamlNode& root);
