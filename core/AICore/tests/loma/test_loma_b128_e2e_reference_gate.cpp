// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Full real-image DaD -> DeDoDe -> LoMa gate, for 128D and 256D. The fixture
// is produced from pinned upstream ONNX graphs; this test uses only GGUF and
// public AICore APIs at runtime.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "aicore/loma_capi.h"
#include "tests/common/validation_probe.hpp"

namespace {

constexpr char kMagic[] = "LOMB128";

template <typename T>
bool Read(std::ifstream& stream, T* value) {
    return static_cast<bool>(
            stream.read(reinterpret_cast<char*>(value), sizeof(*value)));
}

struct Reference {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t count = 0;
    uint32_t descriptor_dim = 0;
    std::vector<uint8_t> rgb0;
    std::vector<uint8_t> rgb1;
    std::vector<aicore_loma_keypoint> keypoints0;
    std::vector<aicore_loma_keypoint> keypoints1;
    std::map<std::pair<int32_t, int32_t>, float> matches;
};

bool LoadReference(const char* path, Reference* reference) {
    std::ifstream stream(path, std::ios::binary);
    char magic[sizeof(kMagic)]{};
    uint32_t version = 0;
    uint32_t rgb_bytes = 0;
    uint32_t match_count = 0;
    if (!stream.read(magic, sizeof(magic)) ||
        std::memcmp(magic, kMagic, sizeof(kMagic)) != 0 ||
        !Read(stream, &version) || !Read(stream, &reference->width) ||
        !Read(stream, &reference->height) || !Read(stream, &reference->count) ||
        !Read(stream, &reference->descriptor_dim) ||
        !Read(stream, &rgb_bytes) || !Read(stream, &match_count) ||
        version != 2 || reference->width != 784 || reference->height != 784 ||
        reference->count == 0 || reference->count > 2048 ||
        (reference->descriptor_dim != 128 &&
         reference->descriptor_dim != 256) ||
        match_count == 0 || match_count > reference->count ||
        rgb_bytes != reference->width * reference->height * 3) {
        return false;
    }
    reference->rgb0.resize(rgb_bytes);
    reference->rgb1.resize(rgb_bytes);
    reference->keypoints0.resize(reference->count);
    reference->keypoints1.resize(reference->count);
    if (!stream.read(reinterpret_cast<char*>(reference->rgb0.data()),
                     reference->rgb0.size()) ||
        !stream.read(reinterpret_cast<char*>(reference->rgb1.data()),
                     reference->rgb1.size()) ||
        !stream.read(
                reinterpret_cast<char*>(reference->keypoints0.data()),
                reference->keypoints0.size() * sizeof(aicore_loma_keypoint)) ||
        !stream.read(
                reinterpret_cast<char*>(reference->keypoints1.data()),
                reference->keypoints1.size() * sizeof(aicore_loma_keypoint))) {
        return false;
    }
    for (const auto* keypoints :
         {&reference->keypoints0, &reference->keypoints1}) {
        for (const auto& keypoint : *keypoints) {
            if (!std::isfinite(keypoint.x) || !std::isfinite(keypoint.y))
                return false;
        }
    }
    for (uint32_t index = 0; index < match_count; ++index) {
        int32_t index0 = -1;
        int32_t index1 = -1;
        float score = 0.0f;
        if (!Read(stream, &index0) || !Read(stream, &index1) ||
            !Read(stream, &score) || index0 < 0 || index1 < 0 ||
            index0 >= static_cast<int32_t>(reference->count) ||
            index1 >= static_cast<int32_t>(reference->count) ||
            !std::isfinite(score)) {
            return false;
        }
        if (!reference->matches.emplace(std::make_pair(index0, index1), score)
                     .second)
            return false;
    }
    return stream.peek() == std::ifstream::traits_type::eof();
}

// Apply the detector gate's existing two-pixel, one-to-one point criterion.
// This only aligns near-tied detector ranks; unmatched points remain errors.
// O(N^2) for at most 2048 points avoids another spatial-index dependency.
std::vector<int32_t> AlignKeypoints(
        const aicore_loma_detected_features& points,
        const std::vector<aicore_loma_keypoint>& reference,
        double* recall) {
    std::vector<int32_t> indices(points.count, -1);
    std::vector<bool> used(reference.size(), false);
    size_t paired = 0;
    for (int32_t index = 0; index < points.count; ++index) {
        if (!std::isfinite(points.keypoints[index].x) ||
            !std::isfinite(points.keypoints[index].y))
            continue;
        float distance_squared = 4.0f;
        int32_t best = -1;
        for (size_t candidate = 0; candidate < reference.size(); ++candidate) {
            if (used[candidate] || !std::isfinite(reference[candidate].x) ||
                !std::isfinite(reference[candidate].y))
                continue;
            const float dx = points.keypoints[index].x - reference[candidate].x;
            const float dy = points.keypoints[index].y - reference[candidate].y;
            const float distance = dx * dx + dy * dy;
            if (distance < distance_squared) {
                distance_squared = distance;
                best = static_cast<int32_t>(candidate);
            }
        }
        if (best >= 0) {
            indices[index] = best;
            used[best] = true;
            ++paired;
        }
    }
    *recall = static_cast<double>(paired) / reference.size();
    return indices;
}

bool Extract(aicore_loma_detector_ctx* detector,
             aicore_loma_descriptor_ctx* descriptor,
             const std::vector<uint8_t>& rgb,
             const Reference& reference,
             aicore_loma_detected_features* points,
             aicore_loma_described_features* descriptions) {
    const aicore_loma_rgb_image image = {
            rgb.data(), static_cast<int32_t>(reference.width),
            static_cast<int32_t>(reference.height),
            static_cast<int32_t>(reference.width * 3)};
    *points = {};
    *descriptions = {};
    if (aicore_loma_detector_run(detector, &image, points) != 0 ||
        points->count != static_cast<int32_t>(reference.count) ||
        !points->keypoints) {
        return false;
    }
    return aicore_loma_descriptor_run(descriptor, &image, points->keypoints,
                                      points->count, image.width, image.height,
                                      descriptions) == 0 &&
           descriptions->count == points->count &&
           descriptions->descriptor_dim ==
                   static_cast<int32_t>(reference.descriptor_dim);
}

}  // namespace

int main() {
    const char* detector_model = std::getenv("AICORE_TEST_LOMA_DETECTOR_GGUF");
    const char* descriptor_model =
            std::getenv("AICORE_TEST_LOMA_DESCRIPTOR_GGUF");
    const char* matcher_model = std::getenv("AICORE_TEST_LOMA_B128_GGUF");
    const char* fixture = std::getenv("AICORE_TEST_LOMA_B128_REFERENCE");
    if (detector_model == nullptr || descriptor_model == nullptr ||
        matcher_model == nullptr || fixture == nullptr ||
        detector_model[0] == '\0' || descriptor_model[0] == '\0' ||
        matcher_model[0] == '\0' || fixture[0] == '\0') {
        std::fprintf(
                stderr,
                "SKIP: set AICORE_TEST_LOMA_{DETECTOR,DESCRIPTOR,B128}_GGUF "
                "and AICORE_TEST_LOMA_B128_REFERENCE\n");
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
        std::fprintf(stderr,
                     "invalid real-image LoMa-B128 reference fixture\n");
        return 1;
    }
    aicore_loma_detector_options* detector_options =
            aicore_loma_detector_options_new();
    aicore_loma_detector_options_set_device(detector_options, device);
    aicore_loma_detector_options_set_threads(detector_options, threads);
    aicore_loma_detector_options_set_max_keypoints(
            detector_options, static_cast<int32_t>(reference.count));
    aicore_loma_detector_ctx* detector =
            aicore_loma_detector_load(detector_model, detector_options);
    aicore_loma_detector_options_free(detector_options);
    aicore_loma_descriptor_options* descriptor_options =
            aicore_loma_descriptor_options_new();
    aicore_loma_descriptor_options_set_device(descriptor_options, device);
    aicore_loma_descriptor_options_set_threads(descriptor_options, threads);
    aicore_loma_descriptor_ctx* descriptor =
            aicore_loma_descriptor_load(descriptor_model, descriptor_options);
    aicore_loma_descriptor_options_free(descriptor_options);
    aicore_loma_matcher_options* matcher_options =
            aicore_loma_matcher_options_new();
    aicore_loma_matcher_options_set_device(matcher_options, device);
    aicore_loma_matcher_options_set_threads(matcher_options, threads);
    aicore_loma_matcher_options_set_min_score(matcher_options, 0.1);
    aicore_loma_matcher_ctx* matcher =
            aicore_loma_matcher_load(matcher_model, matcher_options);
    aicore_loma_matcher_options_free(matcher_options);
    if (!aicore_loma_detector_is_ready(detector) ||
        !aicore_loma_descriptor_is_ready(descriptor) ||
        !aicore_loma_matcher_is_ready(matcher)) {
        std::fprintf(stderr,
                     "LoMa-B128 load failure: detector=%s descriptor=%s "
                     "matcher=%s\n",
                     aicore_loma_detector_last_error(detector),
                     aicore_loma_descriptor_last_error(descriptor),
                     aicore_loma_matcher_last_error(matcher));
        aicore_loma_matcher_free(matcher);
        aicore_loma_descriptor_free(descriptor);
        aicore_loma_detector_free(detector);
        return 1;
    }
    aicore_loma_detected_features points0{};
    aicore_loma_detected_features points1{};
    aicore_loma_described_features descriptions0{};
    aicore_loma_described_features descriptions1{};
    const auto started = std::chrono::steady_clock::now();
    const bool extracted = Extract(detector, descriptor, reference.rgb0,
                                   reference, &points0, &descriptions0) &&
                           Extract(detector, descriptor, reference.rgb1,
                                   reference, &points1, &descriptions1);
    aicore_loma_match* raw_matches = nullptr;
    int32_t match_count = 0;
    int rc = -1;
    if (extracted) {
        const aicore_loma_features image0 = {
                points0.keypoints,         points0.count,
                descriptions0.descriptors, descriptions0.descriptor_dim,
                points0.image_width,       points0.image_height};
        const aicore_loma_features image1 = {
                points1.keypoints,         points1.count,
                descriptions1.descriptors, descriptions1.descriptor_dim,
                points1.image_width,       points1.image_height};
        rc = aicore_loma_matcher_run(matcher, &image0, &image1, &raw_matches,
                                     &match_count);
    }
    aicore_pipeline_timings timing{};
    timing.abi_version = AICORE_PIPELINE_TIMINGS_ABI_VERSION;
    timing.valid_fields = AICORE_TIMING_E2E;
    timing.e2e_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - started)
                            .count();
    std::set<std::pair<int32_t, int32_t>> predicted;
    std::map<std::pair<int32_t, int32_t>, float> predicted_scores;
    double point_recall0 = 0.0;
    double point_recall1 = 0.0;
    std::vector<int32_t> indices0;
    std::vector<int32_t> indices1;
    if (extracted) {
        indices0 =
                AlignKeypoints(points0, reference.keypoints0, &point_recall0);
        indices1 =
                AlignKeypoints(points1, reference.keypoints1, &point_recall1);
    }
    bool valid_matches = extracted && rc == 0 && match_count >= 0 &&
                         (match_count == 0 || raw_matches != nullptr);
    for (int32_t index = 0; valid_matches && index < match_count; ++index) {
        const auto pair = std::make_pair(raw_matches[index].idx0,
                                         raw_matches[index].idx1);
        if (pair.first >= 0 && pair.second >= 0 &&
            pair.first < static_cast<int32_t>(reference.count) &&
            pair.second < static_cast<int32_t>(reference.count) &&
            std::isfinite(raw_matches[index].score)) {
            const auto aligned =
                    std::make_pair(indices0[pair.first], indices1[pair.second]);
            if (aligned.first < 0 || aligned.second < 0 ||
                !predicted.insert(aligned).second) {
                valid_matches = false;
            } else {
                predicted_scores[aligned] = raw_matches[index].score;
            }
        } else {
            valid_matches = false;
        }
    }
    size_t true_positive = 0;
    float max_score_error = 0.0f;
    for (const auto& pair : predicted) {
        const auto expected = reference.matches.find(pair);
        if (expected != reference.matches.end()) {
            ++true_positive;
            max_score_error = std::max(
                    max_score_error,
                    std::abs(predicted_scores[pair] - expected->second));
        }
    }
    const double precision =
            predicted.empty()
                    ? 0.0
                    : static_cast<double>(true_positive) / predicted.size();
    const double recall =
            static_cast<double>(true_positive) / reference.matches.size();
    std::printf(
            "{\"suite\":\"loma-b128-real-e2e\",\"expected\":%zu,"
            "\"predicted\":%zu,\"tp\":%zu,\"precision\":%.8f,"
            "\"recall\":%.8f,\"max_score_error\":%.8g,"
            "\"point_recall0\":%.8f,\"point_recall1\":%.8f}\n",
            reference.matches.size(), predicted.size(), true_positive,
            precision, recall, max_score_error, point_recall0, point_recall1);
    const uint64_t hash = aicore::test::fnv1a(
            raw_matches, valid_matches ? static_cast<size_t>(match_count) *
                                                 sizeof(*raw_matches)
                                       : 0);
    aicore::test::printValidationResult("loma-e2e-reference", device, hash,
                                        &timing);
    aicore_loma_free_matches(raw_matches);
    aicore_loma_described_features_free(&descriptions0);
    aicore_loma_described_features_free(&descriptions1);
    aicore_loma_detected_features_free(&points0);
    aicore_loma_detected_features_free(&points1);
    aicore_loma_matcher_free(matcher);
    aicore_loma_descriptor_free(descriptor);
    aicore_loma_detector_free(detector);
    if (!extracted || !valid_matches || rc != 0 || precision < 0.995 ||
        recall < 0.995 || max_score_error > 1e-3f || point_recall0 < 0.995 ||
        point_recall1 < 0.995) {
        std::fprintf(stderr,
                     "LoMa-B128 real-image end-to-end P/R gate failed\n");
        return 1;
    }
    return 0;
}
