// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QString>

#include "AnnotationChatConfig.h"

// Light/dark Qt style sheets generated from the upstream style modules
// (tests/generate_chat_styles.py -> AnnotationChatStyles.inc). Kept in its
// own translation unit so every style consumer (chat, classifier, PPOCR,
// point cloud) links the same table without pulling in AnnotationChat.cpp.
QString chatStyle(const char* name, bool dark) {
    static const struct {
        const char* name;
        const char* light;
        const char* dark;
    } styles[] = {
#include "AnnotationChatStyles.inc"
    };
    for (const auto& style : styles)
        if (qstrcmp(style.name, name) == 0)
            return QString::fromUtf8(dark ? style.dark : style.light);
    return {};
}
