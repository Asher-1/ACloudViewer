// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <cstdio>
#include <cstring>
#include <string>

#include "aicore/assets_capi.h"

namespace {

std::string jsonEscape(const char* text) {
    std::string result;
    for (const unsigned char ch : std::string(text ? text : "")) {
        switch (ch) {
            case '\\':
                result += "\\\\";
                break;
            case '"':
                result += "\\\"";
                break;
            case '\n':
                result += "\\n";
                break;
            case '\r':
                result += "\\r";
                break;
            case '\t':
                result += "\\t";
                break;
            default:
                if (ch < 0x20) {
                    char escaped[7]{};
                    std::snprintf(escaped, sizeof(escaped), "\\u%04x", ch);
                    result += escaped;
                } else {
                    result += static_cast<char>(ch);
                }
        }
    }
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--json") != 0)) {
        std::fprintf(stderr, "usage: %s [--json]\n", argv[0]);
        return 2;
    }
    const bool json = argc == 2;
    bool complete = true;
    for (int i = 0; i < aicore_asset_catalog_count(); ++i) {
        const auto* entry = aicore_asset_catalog_at(i);
        if (!entry) return 1;
        // Local conversion recipes stay in the SDK catalog. Only published
        // assets belong to the download and validation catalog.
        if (!entry->download_url || !entry->download_url[0]) continue;
        // The validation runner's model catalog contains GGUF files. Other
        // assets retain the aggregate SDK catalog and plain URL interfaces;
        // their validation dependencies belong to manifest input_assets.
        const std::string path = entry->relative_path;
        if (json &&
            (path.size() < 5 || path.compare(path.size() - 5, 5, ".gguf") != 0))
            continue;
        if (!json) {
            std::printf("%s\n", entry->download_url);
            continue;
        }
        if (!entry->sha256 || std::strlen(entry->sha256) != 64) {
            complete = false;
        }
        std::printf(
                "{\"task\":\"%s\",\"relative_path\":\"%s\","
                "\"url\":\"%s\",\"sha256\":\"%s\",\"size_bytes\":%llu}\n",
                jsonEscape(entry->task).c_str(),
                jsonEscape(entry->relative_path).c_str(),
                jsonEscape(entry->download_url).c_str(),
                jsonEscape(entry->sha256).c_str(),
                static_cast<unsigned long long>(entry->size_bytes));
    }
    if (!complete) {
        std::fprintf(
                stderr,
                "catalog contains assets without pinned SHA-256 digests\n");
        return 1;
    }
    return 0;
}
