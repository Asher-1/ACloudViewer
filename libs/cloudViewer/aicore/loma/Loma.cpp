// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/loma/Loma.h"

#include "aicore/loma_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct LomaDetectorSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_loma_detector_ctx, aicore_loma_detector_free> context{
            nullptr, aicore_loma_detector_free};
};

LomaDetectorSession::LomaDetectorSession(const std::string& model_path,
                                         const std::string& device,
                                         int threads,
                                         int maximum_keypoints)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_loma_detector_options, aicore_loma_detector_options_free>
            options(aicore_loma_detector_options_new(),
                    aicore_loma_detector_options_free);
    if (!options) throw std::bad_alloc();
    aicore_loma_detector_options_set_device(options.get(), device.c_str());
    aicore_loma_detector_options_set_threads(options.get(), threads);
    aicore_loma_detector_options_set_max_keypoints(options.get(),
                                                   maximum_keypoints);
    impl_->context.reset(
            aicore_loma_detector_load(model_path.c_str(), options.get()));
    if (!aicore_loma_detector_is_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(
                aicore_loma_detector_last_error(impl_->context.get())));
}

LomaDetectorSession::~LomaDetectorSession() = default;

void LomaDetectorSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

struct LomaDescriptorSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_loma_descriptor_ctx, aicore_loma_descriptor_free>
            context{nullptr, aicore_loma_descriptor_free};
};

LomaDescriptorSession::LomaDescriptorSession(const std::string& model_path,
                                             const std::string& device,
                                             int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_loma_descriptor_options,
                aicore_loma_descriptor_options_free>
            options(aicore_loma_descriptor_options_new(),
                    aicore_loma_descriptor_options_free);
    if (!options) throw std::bad_alloc();
    aicore_loma_descriptor_options_set_device(options.get(), device.c_str());
    aicore_loma_descriptor_options_set_threads(options.get(), threads);

    impl_->context.reset(
            aicore_loma_descriptor_load(model_path.c_str(), options.get()));
    if (!aicore_loma_descriptor_is_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(
                aicore_loma_descriptor_last_error(impl_->context.get())));
}

LomaDescriptorSession::~LomaDescriptorSession() = default;

void LomaDescriptorSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

struct LomaMatcherSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_loma_matcher_ctx, aicore_loma_matcher_free> context{
            nullptr, aicore_loma_matcher_free};
};

LomaMatcherSession::LomaMatcherSession(const std::string& model_path,
                                       const std::string& device,
                                       int threads,
                                       double minimum_score)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_loma_matcher_options, aicore_loma_matcher_options_free>
            options(aicore_loma_matcher_options_new(),
                    aicore_loma_matcher_options_free);
    if (!options) throw std::bad_alloc();
    aicore_loma_matcher_options_set_device(options.get(), device.c_str());
    aicore_loma_matcher_options_set_threads(options.get(), threads);
    aicore_loma_matcher_options_set_min_score(options.get(), minimum_score);
    impl_->context.reset(
            aicore_loma_matcher_load(model_path.c_str(), options.get()));
    if (!aicore_loma_matcher_is_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(
                aicore_loma_matcher_last_error(impl_->context.get())));
}

LomaMatcherSession::~LomaMatcherSession() = default;

void LomaMatcherSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

FeatureResult LomaDetectorSession::Detect(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("LomaDetectorSession is closed");
    aicore_loma_detected_features output{};
    NativeOwner<aicore_loma_detected_features,
                aicore_loma_detected_features_free>
            owner(&output, aicore_loma_detected_features_free);
    if (aicore_loma_detector_run_image_view(impl_->context.get(), &image,
                                            &output))
        throw std::runtime_error(nativeError(
                aicore_loma_detector_last_error(impl_->context.get())));
    if (output.count < 0 ||
        (output.count && (!output.keypoints || !output.scores)))
        throw std::runtime_error("invalid detected features");
    FeatureResult result;
    result.width = output.image_width;
    result.height = output.image_height;
    for (int i = 0; i < output.count; ++i)
        result.keypoints.push_back({output.keypoints[i].x,
                                    output.keypoints[i].y, output.scores[i],
                                    0});
    aicore_loma_detector_last_pipeline_timings(impl_->context.get(),
                                               &result.timings);
    return result;
}

FeatureResult LomaDescriptorSession::Describe(const aicore_image_view& image,
                                              const FeatureResult& features) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("LomaDescriptorSession is closed");
    if (features.keypoints.size() > INT32_MAX)
        throw std::invalid_argument("too many keypoints");
    std::vector<aicore_loma_keypoint> points;
    for (const auto& point : features.keypoints)
        points.push_back({point[0], point[1]});
    aicore_loma_described_features output{};
    NativeOwner<aicore_loma_described_features,
                aicore_loma_described_features_free>
            owner(&output, aicore_loma_described_features_free);
    if (aicore_loma_descriptor_describe_source_image_view(
                impl_->context.get(), &image, points.data(),
                static_cast<int32_t>(points.size()), features.width,
                features.height, &output))
        throw std::runtime_error(nativeError(
                aicore_loma_descriptor_last_error(impl_->context.get())));
    if (output.count != static_cast<int32_t>(points.size()) ||
        output.descriptor_dim <= 0 ||
        static_cast<size_t>(output.count) >
                SIZE_MAX / static_cast<size_t>(output.descriptor_dim) /
                        sizeof(float) ||
        (output.count && !output.descriptors))
        throw std::runtime_error("invalid descriptors");
    FeatureResult result;
    result.width = features.width;
    result.height = features.height;
    result.keypoints = features.keypoints;
    result.descriptor_dim = output.descriptor_dim;
    result.descriptors =
            copyTensor(output.descriptors, static_cast<size_t>(output.count) *
                                                   output.descriptor_dim);
    aicore_loma_descriptor_last_pipeline_timings(impl_->context.get(),
                                                 &result.timings);
    return result;
}

MatchResult LomaMatcherSession::Match(const FeatureResult& first,
                                      const FeatureResult& second) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("LomaMatcherSession is closed");
    std::vector<aicore_loma_keypoint> points[2];
    aicore_loma_features inputs[2]{};
    int i = 0;
    for (const FeatureResult* features : {&first, &second}) {
        if (features->keypoints.size() > INT32_MAX ||
            features->descriptor_dim <= 0 ||
            features->keypoints.size() >
                    SIZE_MAX / static_cast<size_t>(features->descriptor_dim) ||
            features->descriptors.size() !=
                    features->keypoints.size() * features->descriptor_dim)
            throw std::invalid_argument(
                    "feature descriptors do not match keypoints");
        for (const auto& point : features->keypoints)
            points[i].push_back({point[0], point[1]});
        inputs[i] = {points[i].data(),
                     static_cast<int32_t>(points[i].size()),
                     features->descriptors.data(),
                     features->descriptor_dim,
                     features->width,
                     features->height};
        ++i;
    }
    aicore_loma_match* matches = nullptr;
    int32_t count = 0;
    const int status = aicore_loma_matcher_run(impl_->context.get(), &inputs[0],
                                               &inputs[1], &matches, &count);
    NativeOwner<aicore_loma_match, aicore_loma_free_matches> owner(
            matches, aicore_loma_free_matches);
    if (status)
        throw std::runtime_error(nativeError(
                aicore_loma_matcher_last_error(impl_->context.get())));
    if (count < 0 || (count && !matches))
        throw std::runtime_error("invalid feature matches");
    MatchResult result;
    for (int m = 0; m < count; ++m) {
        result.indices.push_back({matches[m].idx0, matches[m].idx1});
        result.scores.push_back(matches[m].score);
    }
    aicore_loma_matcher_last_pipeline_timings(impl_->context.get(),
                                              &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
