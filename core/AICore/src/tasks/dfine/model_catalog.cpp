// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// D-FINE GGUF catalog. S is published in the D-FINE-GGUF release of
// Asher-1/cloudViewer_downloads; M/L/X use local deterministic conversions
// of the pinned upstream exports until publication acceptance. The strings
// are static-storage literals, so the entry pointers stay valid forever and
// need no lifetime management.

#include <cstring>

#include "aicore/dfine_capi.h"

namespace {

const char kDownloadBase[] =
        "https://github.com/Asher-1/cloudViewer_downloads/releases/download/"
        "D-FINE-GGUF/";

const aicore_dfine_model_entry kModels[] = {
        {
                "dfine_s_obj2coco.gguf",
                "https://github.com/Asher-1/cloudViewer_downloads/releases/"
                "download/D-FINE-GGUF/dfine_s_obj2coco.gguf",
                "D-FINE-S (COCO-80)",
                "(recommended) F32 — full precision reference",
                "Apache-2.0 (D-FINE)",
                0.40f,
                0,
        },
        {
                "dfine_m_obj2coco.gguf",
                nullptr,
                "D-FINE-M (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE)",
                0.40f,
                0,
        },
        {
                "dfine_l_obj2coco.gguf",
                nullptr,
                "D-FINE-L (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE)",
                0.40f,
                0,
        },
        {
                "dfine_x_obj2coco.gguf",
                nullptr,
                "D-FINE-X (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE)",
                0.40f,
                0,
        },
        {
                "dfine_seg_n_coco.gguf",
                nullptr,
                "D-FINE-Seg-N (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE-seg)",
                0.50f,
                1,
        },
};

}  // namespace

AICORE_CAPI int aicore_dfine_model_count(void) {
    return static_cast<int>(sizeof(kModels) / sizeof(kModels[0]));
}

AICORE_CAPI const aicore_dfine_model_entry* aicore_dfine_model_at(int index) {
    if (index < 0 ||
        static_cast<size_t>(index) >= sizeof(kModels) / sizeof(kModels[0])) {
        return nullptr;
    }
    return &kModels[index];
}

AICORE_CAPI int aicore_dfine_model_default_index(void) {
    return 0;  // Published D-FINE-S remains the default.
}

AICORE_CAPI const aicore_dfine_model_entry* aicore_dfine_model_by_filename(
        const char* filename) {
    if (filename == nullptr || filename[0] == '\0') return nullptr;
    for (size_t i = 0; i < sizeof(kModels) / sizeof(kModels[0]); ++i) {
        if (std::strcmp(kModels[i].filename, filename) == 0) {
            return aicore_dfine_model_at(static_cast<int>(i));
        }
    }
    return nullptr;
}

AICORE_CAPI const char* aicore_dfine_model_download_base(void) {
    return kDownloadBase;
}
