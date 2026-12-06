// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <cstring>
#include <string>
#include <vector>

#include "aicore/rmbg_capi.h"
#include "common/capi_utils.hpp"

namespace {

static constexpr const char* kDownloadBase =
        "https://github.com/Asher-1/cloudViewer_downloads/releases/download/"
        "trellis2-ggml/";

// 3 quantization suffixes. These must match the assets actually published in
// the trellis2-ggml release (verified by the test_catalog_remote_assets test);
// rmbg_q8_0.gguf / rmbg_q4_K.gguf do not exist upstream.
static constexpr const char* kQuantSuffixes[] = {"f32", "f16", "q8"};

static constexpr int kQuantCount =
        sizeof(kQuantSuffixes) / sizeof(kQuantSuffixes[0]);

// Descriptive quant notes.
static constexpr const char* kQuantNotes[] = {
        "F32 \xe2\x80\x94 full precision reference",
        "F16 \xe2\x80\x94 half precision (recommended)",
        "Q8 \xe2\x80\x94 8-bit quant, best accuracy/size trade",
};

static constexpr const char* kLicenseNote =
        "CC BY-NC 4.0 (non-commercial); commercial license from BRIA";

struct ModelRow {
    const char* filename;
    const char* download_url;
    const char* display_name;
    const char* quant_note;
    const char* license_note;
};

// Build the model list at init time.
static std::vector<ModelRow> buildModels() {
    std::vector<ModelRow> rows;
    rows.reserve(kQuantCount);
    for (int qi = 0; qi < kQuantCount; ++qi) {
        std::string filename =
                std::string("rmbg_") + kQuantSuffixes[qi] + ".gguf";
        std::string url = std::string(kDownloadBase) + filename;
        std::string display = std::string("RMBG-2.0 ") + kQuantNotes[qi];
        rows.push_back({aicore::capi::dup_cstr(filename.c_str()),
                        aicore::capi::dup_cstr(url.c_str()),
                        aicore::capi::dup_cstr(display.c_str()),
                        aicore::capi::dup_cstr(kQuantNotes[qi]),
                        aicore::capi::dup_cstr(kLicenseNote)});
    }
    rows.push_back({"bria-rmbg-1.4-source-f32.gguf", nullptr,
                    "RMBG-1.4 original-source F32", "F32 source conversion",
                    "BRIA RMBG-1.4 license; see the original model card"});
    rows.push_back({"bria-rmbg-2.0-source-f32.gguf",
                    "https://huggingface.co/Asher-1/RMBG-2.0-GGUF/resolve/"
                    "c07bef99b3df6209ad84a4af8e0e12953dac07ec/"
                    "bria-rmbg-2.0-source-f32.gguf",
                    "RMBG-2.0 original-source F32", "F32 source conversion",
                    kLicenseNote});
    rows.push_back({"bria-rmbg-2.0-source-dynamic-u8.gguf",
                    "https://huggingface.co/Asher-1/RMBG-2.0-GGUF/resolve/"
                    "c07bef99b3df6209ad84a4af8e0e12953dac07ec/"
                    "bria-rmbg-2.0-source-dynamic-u8.gguf",
                    "RMBG-2.0 original-source dynamic U8",
                    "Original dynamic U8 activation quantization",
                    kLicenseNote});
    return rows;
}

static const std::vector<ModelRow> kModels = buildModels();

static int modelCount() { return static_cast<int>(kModels.size()); }

static aicore_rmbg_model_entry toEntry(const ModelRow& row) {
    return {row.filename, row.download_url, row.display_name, row.quant_note,
            row.license_note};
}

}  // namespace

AICORE_CAPI int aicore_rmbg_model_count(void) { return modelCount(); }

AICORE_CAPI int aicore_rmbg_model_default_index(void) {
    // The catalog's own default declaration: the row whose note carries
    // the visible "(recommended)" marker. Reading the marker here (instead
    // of hard-coding an index) keeps the declaration and the user-facing
    // label from ever drifting apart.
    for (size_t i = 0; i < kModels.size(); ++i) {
        if (kModels[i].quant_note &&
            std::strstr(kModels[i].quant_note, "(recommended)")) {
            return static_cast<int>(i);
        }
    }
    return 0;
}

AICORE_CAPI const aicore_rmbg_model_entry* aicore_rmbg_model_at(int index) {
    static thread_local aicore_rmbg_model_entry entry{};
    if (index < 0 || index >= modelCount()) return nullptr;
    entry = toEntry(kModels[static_cast<size_t>(index)]);
    return &entry;
}

AICORE_CAPI const aicore_rmbg_model_entry* aicore_rmbg_model_by_filename(
        const char* filename) {
    if (filename == nullptr || filename[0] == '\0') return nullptr;
    for (size_t i = 0; i < kModels.size(); ++i) {
        if (std::strcmp(kModels[i].filename, filename) == 0) {
            return aicore_rmbg_model_at(static_cast<int>(i));
        }
    }
    return nullptr;
}

AICORE_CAPI const char* aicore_rmbg_model_download_base(void) {
    return kDownloadBase;
}
