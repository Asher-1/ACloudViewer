// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "aicore/gaussian_capi.h"
#include "tests/common/test_macros.hpp"
#include "tests/common/validation_probe.hpp"

static int failures = 0;

int main() {
    const char* gguf = std::getenv("AICORE_TEST_GAUSSIAN_GGUF");
    if (!gguf || gguf[0] == '\0') return 77;
    const char* device = std::getenv("AICORE_TEST_DEVICE");
    if (!device || device[0] == '\0') device = "cpu";

    const int threads = aicore::test::validationThreads();
    if (threads < 0) return 1;
    aicore_gaussian_options* opts = aicore_gaussian_options_new();
    AICORE_CHECK(opts != nullptr);
    if (!opts) return 1;
    aicore_gaussian_options_set_device(opts, device);
    aicore_gaussian_options_set_threads(opts, threads);
    aicore_gaussian_ctx* ctx = aicore_gaussian_load_opts(gguf, opts);
    aicore_gaussian_options_free(opts);
    AICORE_CHECK(ctx != nullptr);
    if (!ctx) return 1;

    aicore_gaussian_geometry geo{};
    AICORE_CHECK(aicore_gaussian_geometry_of(ctx, &geo) == 0);
    AICORE_CHECK(geo.image_height > 0 && geo.gaussian_channels > 0);

    char* json = aicore_gaussian_info_json(ctx);
    AICORE_CHECK(json != nullptr &&
                 std::strstr(json, "architecture") != nullptr);
    aicore_gaussian_free_buffer(json);

    const char* image0 = std::getenv("AICORE_TEST_GAUSSIAN_IMAGE_0");
    const char* image1 = std::getenv("AICORE_TEST_GAUSSIAN_IMAGE_1");
    const char* reference = std::getenv("AICORE_TEST_GAUSSIAN_REFERENCE");
    AICORE_CHECK(!reference || (image0 && image0[0] && image1 && image1[0]));
    uint64_t output_hash = 0;
    aicore_pipeline_timings timings{};
    if (image0 && image0[0] && image1 && image1[0]) {
        const char* paths[] = {image0, image1};
        float* output = nullptr;
        size_t output_count = 0;
        AICORE_CHECK(aicore_gaussian_run_paths(ctx, paths, 2, &output,
                                               &output_count) == 0);
        AICORE_CHECK(output != nullptr && output_count > 0);
        AICORE_CHECK(output_count == size_t(2) * geo.image_height *
                                             geo.image_width *
                                             geo.gaussian_channels);
        if (output) {
            for (size_t i = 0; i < output_count; ++i) {
                AICORE_CHECK(std::isfinite(output[i]));
            }
            // Optional pinned upstream F32 output, in public NHWC order.
            // Keep the strict gates identical to the per-layer parity probe.
            if (reference && geo.gaussian_channels > 0 &&
                output_count % geo.gaussian_channels == 0) {
                std::ifstream file(reference, std::ios::binary | std::ios::ate);
                const auto bytes = output_count * sizeof(float);
                AICORE_CHECK(file && file.tellg() == std::streamoff(bytes));
                std::vector<float> expected(output_count);
                file.seekg(0);
                if (file.read(reinterpret_cast<char*>(expected.data()),
                              bytes)) {
                    double min_cosine = 1.0, max_error = 0.0;
                    for (size_t row = 0; row < output_count;
                         row += geo.gaussian_channels) {
                        double dot = 0, aa = 0, bb = 0, delta = 0, norm = 1;
                        for (int c = 0; c < geo.gaussian_channels; ++c) {
                            const double a = output[row + c];
                            const double b = expected[row + c];
                            AICORE_CHECK(std::isfinite(b));
                            dot += a * b;
                            aa += a * a;
                            bb += b * b;
                            delta = std::max(delta, std::abs(a - b));
                            norm = std::max(norm, std::abs(b));
                        }
                        min_cosine = std::min(
                                min_cosine, dot / (std::sqrt(aa * bb) + 1e-12));
                        max_error = std::max(max_error, delta / norm);
                    }
                    std::printf(
                            "{\"reference_min_row_cosine\":%.12g,"
                            "\"reference_max_row_error\":%.12g}\n",
                            min_cosine, max_error);
                    AICORE_CHECK(min_cosine >= 0.9999);
                    AICORE_CHECK(max_error <= 0.01);
                } else {
                    AICORE_CHECK(false && "Cannot read upstream reference");
                }
            }
            output_hash =
                    aicore::test::fnv1a(output, output_count * sizeof(float));
            AICORE_CHECK(aicore_gaussian_last_pipeline_timings(ctx, &timings) ==
                         0);
        }
        aicore_gaussian_free_buffer(output);
        std::fprintf(stderr,
                     "gaussian inference ok: device=%s output=%zu floats\n",
                     device, output_count);
    }

    aicore::test::printValidationResult("gaussian", device, output_hash,
                                        &timings);

    aicore_gaussian_free(ctx);
    std::fprintf(stderr, "gaussian load ok: %s\n", gguf);
    return failures == 0 ? 0 : 1;
}
