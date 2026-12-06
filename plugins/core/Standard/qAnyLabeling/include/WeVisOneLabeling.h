// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QString>
#include <QStringList>

#include "AnnotationCanvas.h"
#include "aicore/wevisone_capi.h"

// Mapping between the WeVisOne-VL task contract (aicore/wevisone_capi.h) and
// the annotation shapes, shared by the worker and the window.
namespace WeVisOneLabeling {

// Task selector of the upstream WeVisOne-VL panel, in its order. Each value is
// the task name aicore_wevisone_run_image takes.
QStringList taskIds();
// "<prefix><task id>" carried as AnnotationInference::task.
QString modelTask(const QString& taskId);
QString prefix();
// The aicore_wevisone_run_image task name of a "wevisone-<task>" model task.
QString subTask(const QString& modelTask);
// Detection takes comma-, period- or newline-separated categories upstream;
// the engine takes one category per line. Every other task keeps the whole
// expression (the upstream client does not strip its trailing period).
QByteArray query(const QString& taskId, const QString& text);
// False for OCR, freeform and visual prompting, which run without a prompt.
bool needsText(const QString& taskId);
// True for visual prompting: the selected rectangles are the reference boxes.
bool usesReferenceBoxes(const QString& taskId);
// True when the answer is shown as the image description (counting and
// freeform upstream).
bool hasDescription(const QString& taskId);
// Catalog entry of the same family as \p vlmFilename in role \p role, or
// nullptr when the catalog has none.
const aicore_wevisone_model_entry* partner(const char* vlmFilename,
                                           aicore_wevisone_model_role role);
// One parsed answer item as an annotation shape: a box becomes a rectangle,
// a point a single-point shape. The answer label is used when present.
AnnotationShape shapeFor(const aicore_wevisone_result_item& item,
                         const QString& fallbackLabel);
// The answer with coordinate blocks and markup removed.
QString descriptionText(const QString& answer);

}  // namespace WeVisOneLabeling
