// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "aicore/pipeline_timing.h"

namespace cloudViewer {
namespace benchmarks {
struct ValidationProbe {
    // Only validation probes read this variable; production options stay
    // explicit. Keep each standalone probe's prior default when no budget was
    // requested.
    static int validationThreads(int default_threads = 0) {
        const char* text = std::getenv("AICORE_TEST_THREADS");
        if (!text || !text[0]) return default_threads;
        char* end = nullptr;
        errno = 0;
        const long count = std::strtol(text, &end, 10);
        if (errno == ERANGE || end == text || *end || count < 0 ||
            count > std::numeric_limits<int>::max()) {
            std::fprintf(stderr,
                         "AICORE_TEST_THREADS must be a nonnegative integer\n");
            return -1;
        }
        return static_cast<int>(count);
    }

    static uint64_t fnv1aAppend(uint64_t hash, const void* data, size_t size) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        return hash;
    }

    static uint64_t fnv1a(const void* data, size_t size) {
        return fnv1aAppend(1469598103934665603ULL, data, size);
    }

    static void printValidationResult(const char* task,
                                      const char* device,
                                      uint64_t output_hash,
                                      const aicore_pipeline_timings* timing) {
        const aicore_pipeline_timings empty{};
        const auto& value = timing ? *timing : empty;
        std::printf(
                "{\"suite\":\"aicore-validation\",\"task\":\"%s\","
                "\"device\":\"%s\",\"valid_fields\":%u,"
                "\"preprocess_ms\":%.6f,\"inference_ms\":%.6f,"
                "\"postprocess_ms\":%.6f,\"serialization_ms\":%.6f,"
                "\"e2e_ms\":%.6f,\"output_hash\":\"%016llx\"}\n",
                task, device ? device : "", value.valid_fields,
                value.preprocess_ms, value.inference_ms, value.postprocess_ms,
                value.serialization_ms, value.e2e_ms,
                static_cast<unsigned long long>(output_hash));
    }
};
}  // namespace benchmarks
}  // namespace cloudViewer

namespace aicore::test {
inline int validationThreads(int default_threads = 0) {
    return cloudViewer::benchmarks::ValidationProbe::validationThreads(
            default_threads);
}
inline uint64_t fnv1aAppend(uint64_t hash, const void* data, size_t size) {
    return cloudViewer::benchmarks::ValidationProbe::fnv1aAppend(hash, data,
                                                                 size);
}
inline uint64_t fnv1a(const void* data, size_t size) {
    return cloudViewer::benchmarks::ValidationProbe::fnv1a(data, size);
}
inline void printValidationResult(const char* task,
                                  const char* device,
                                  uint64_t output_hash,
                                  const aicore_pipeline_timings* timing) {
    cloudViewer::benchmarks::ValidationProbe::printValidationResult(
            task, device, output_hash, timing);
}
}  // namespace aicore::test
