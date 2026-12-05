// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Real-image DaD gate. export_loma_detector_reference.py obtains the fixture
// from the pinned upstream ONNX graph; this executable never imports ONNX.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "aicore/loma_capi.h"
#include "tests/common/validation_probe.hpp"

namespace {

constexpr char kMagic[] = "LOMDAD1";

template <typename T>
bool Read(std::ifstream& stream, T* value) {
    return static_cast<bool>(
            stream.read(reinterpret_cast<char*>(value), sizeof(*value)));
}

struct Reference {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t count = 0;
    std::vector<uint8_t> rgb;
    std::vector<aicore_loma_keypoint> keypoints;
    std::vector<float> scores;
};

bool LoadReference(const char* path, Reference* reference) {
    std::ifstream stream(path, std::ios::binary);
    char magic[sizeof(kMagic)]{};
    uint32_t version = 0;
    uint32_t rgb_bytes = 0;
    if (!stream.read(magic, sizeof(magic)) ||
        std::memcmp(magic, kMagic, sizeof(kMagic)) != 0 ||
        !Read(stream, &version) || !Read(stream, &reference->width) ||
        !Read(stream, &reference->height) || !Read(stream, &reference->count) ||
        !Read(stream, &rgb_bytes) || version != 1 || reference->width < 8 ||
        reference->height < 8 || reference->count == 0 ||
        reference->width > 4096 || reference->height > 4096 ||
        reference->count > 2048 ||
        rgb_bytes != reference->width * reference->height * 3) {
        return false;
    }
    reference->rgb.resize(rgb_bytes);
    reference->keypoints.resize(reference->count);
    reference->scores.resize(reference->count);
    return static_cast<bool>(
                   stream.read(reinterpret_cast<char*>(reference->rgb.data()),
                               reference->rgb.size())) &&
           static_cast<bool>(stream.read(
                   reinterpret_cast<char*>(reference->keypoints.data()),
                   reference->keypoints.size() *
                           sizeof(aicore_loma_keypoint))) &&
           static_cast<bool>(stream.read(
                   reinterpret_cast<char*>(reference->scores.data()),
                   reference->scores.size() * sizeof(float))) &&
           stream.peek() == std::ifstream::traits_type::eof();
}

}  // namespace

int main() {
    const char* model = std::getenv("AICORE_TEST_LOMA_DETECTOR_GGUF");
    const char* fixture = std::getenv("AICORE_TEST_LOMA_DETECTOR_REFERENCE");
    if (model == nullptr || fixture == nullptr || model[0] == '\0' ||
        fixture[0] == '\0') {
        std::fprintf(stderr,
                     "SKIP: set AICORE_TEST_LOMA_DETECTOR_GGUF and "
                     "AICORE_TEST_LOMA_DETECTOR_REFERENCE\n");
        return 77;
    }
    const char* device = std::getenv("AICORE_TEST_DEVICE");
    if (device == nullptr || device[0] == '\0') device = "cpu";
    const char* thread_text = std::getenv("AICORE_TEST_THREADS");
    const int threads = thread_text ? std::atoi(thread_text) : 4;
    if (threads <= 0) {
        std::fprintf(stderr, "AICORE_TEST_THREADS must be positive\n");
        return 1;
    }
    Reference reference;
    if (!LoadReference(fixture, &reference)) {
        std::fprintf(stderr, "invalid DaD ONNX-reference fixture\n");
        return 1;
    }
    aicore_loma_detector_options* options = aicore_loma_detector_options_new();
    aicore_loma_detector_options_set_device(options, device);
    aicore_loma_detector_options_set_threads(options, threads);
    aicore_loma_detector_options_set_max_keypoints(
            options, static_cast<int32_t>(reference.count));
    aicore_loma_detector_ctx* detector =
            aicore_loma_detector_load(model, options);
    aicore_loma_detector_options_free(options);
    if (!aicore_loma_detector_is_ready(detector)) {
        std::fprintf(stderr, "DaD load failed: %s\n",
                     aicore_loma_detector_last_error(detector));
        aicore_loma_detector_free(detector);
        return 1;
    }
    const aicore_loma_rgb_image image = {
            reference.rgb.data(), static_cast<int32_t>(reference.width),
            static_cast<int32_t>(reference.height),
            static_cast<int32_t>(reference.width * 3)};
    aicore_loma_detected_features output{};
    const int rc = aicore_loma_detector_run(detector, &image, &output);
    if (rc != 0 || output.count != static_cast<int32_t>(reference.count) ||
        !output.keypoints || !output.scores) {
        std::fprintf(stderr, "DaD run failed: count=%d error=%s\n",
                     output.count, aicore_loma_detector_last_error(detector));
        aicore_loma_detected_features_free(&output);
        aicore_loma_detector_free(detector);
        return 1;
    }
    // Top-k detectors do not guarantee a stable ordering between two
    // implementations at near-tied probabilities: the ggml graph and the
    // onnxruntime reference agree on the probability values (score set
    // error ~1e-8) but may rank near-ties differently, so an index-by-index
    // comparison would report false mismatches. Compare as sets instead:
    // greedily pair each predicted keypoint with its nearest unused
    // reference keypoint and gate on the paired distance and score error.
    std::vector<char> paired(reference.count, 0);
    size_t true_positive = 0;
    float max_coordinate_error = 0.0f;
    float max_score_error = 0.0f;
    const float kMaxPairDistancePx = 2.0f;
    for (int32_t index = 0; index < output.count; ++index) {
        if (!std::isfinite(output.keypoints[index].x) ||
            !std::isfinite(output.keypoints[index].y) ||
            !std::isfinite(output.scores[index]) ||
            !std::isfinite(reference.keypoints[index].x) ||
            !std::isfinite(reference.keypoints[index].y) ||
            !std::isfinite(reference.scores[index])) {
            std::fprintf(stderr, "non-finite LoMa keypoint/reference\n");
            aicore_loma_detected_features_free(&output);
            aicore_loma_detector_free(detector);
            return 1;
        }
        int32_t best = -1;
        float best_distance_sq = kMaxPairDistancePx * kMaxPairDistancePx;
        for (uint32_t candidate = 0; candidate < reference.count; ++candidate) {
            if (paired[candidate]) {
                continue;
            }
            const float dx = output.keypoints[index].x -
                             reference.keypoints[candidate].x;
            const float dy = output.keypoints[index].y -
                             reference.keypoints[candidate].y;
            const float distance_sq = dx * dx + dy * dy;
            if (distance_sq < best_distance_sq) {
                best_distance_sq = distance_sq;
                best = static_cast<int32_t>(candidate);
            }
        }
        if (best < 0) {
            continue;
        }
        paired[best] = 1;
        ++true_positive;
        max_coordinate_error =
                std::max(max_coordinate_error, std::sqrt(best_distance_sq));
        max_score_error = std::max(
                max_score_error,
                std::abs(output.scores[index] - reference.scores[best]));
    }
    const double precision = static_cast<double>(true_positive) / output.count;
    const double recall = static_cast<double>(true_positive) / reference.count;
    std::printf(
            "{\"suite\":\"loma-dad-reference\",\"expected\":%u,"
            "\"predicted\":%d,\"tp\":%zu,\"precision\":%.8f,"
            "\"recall\":%.8f,\"max_coordinate_error\":%.8g,"
            "\"max_score_error\":%.8g}\n",
            reference.count, output.count, true_positive, precision, recall,
            max_coordinate_error, max_score_error);
    uint64_t hash = aicore::test::fnv1a(
            output.keypoints,
            static_cast<size_t>(output.count) * sizeof(*output.keypoints));
    hash = aicore::test::fnv1aAppend(
            hash, output.scores,
            static_cast<size_t>(output.count) * sizeof(float));
    aicore_pipeline_timings timing{};
    aicore_loma_detector_last_pipeline_timings(detector, &timing);
    aicore::test::printValidationResult("loma-detector-reference", device, hash,
                                        &timing);
    aicore_loma_detected_features_free(&output);
    aicore_loma_detector_free(detector);
    if (precision < 0.995 || recall < 0.995 || max_coordinate_error > 2.0f ||
        max_score_error > 1e-5f) {
        std::fprintf(stderr, "DaD real-image precision/recall gate failed\n");
        return 1;
    }
    return 0;
}
