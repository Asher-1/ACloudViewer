// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/lightglue/LightGlue.h"

#include <cmath>

#include "aicore/lightglue_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct LightGlueSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_lightglue_ctx, aicore_lightglue_free> context{
            nullptr, aicore_lightglue_free};
};

LightGlueSession::LightGlueSession(const std::string& model_path,
                                   const std::string& device,
                                   int threads,
                                   double min_score,
                                   int matcher_type)
    : impl_(new Impl) {
    if (!std::isfinite(min_score) || min_score < 0 || min_score > 1)
        throw std::invalid_argument("min_score must be in [0,1]");
    if (matcher_type < 0 || matcher_type > 2)
        throw std::invalid_argument("matcher_type must be 0, 1 or 2");
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_lightglue_options, aicore_lightglue_options_free>
            options(aicore_lightglue_options_new(),
                    aicore_lightglue_options_free);
    if (!options) throw std::bad_alloc();
    aicore_lightglue_options_set_device(options.get(), device.c_str());
    aicore_lightglue_options_set_threads(options.get(), threads);
    aicore_lightglue_options_set_min_score(options.get(), min_score);
    aicore_lightglue_options_set_matcher_type(options.get(), matcher_type);
    impl_->context.reset(
            aicore_lightglue_load_opts(model_path.c_str(), options.get()));
    if (!aicore_lightglue_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_lightglue_last_error(impl_->context.get())));
}

LightGlueSession::~LightGlueSession() = default;

void LightGlueSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

MatchResult LightGlueSession::Match(const FeatureResult& first,
                                    const FeatureResult& second) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("LightGlueSession is closed");
    auto convert = [](const FeatureResult& input,
                      std::vector<aicore_lightglue_keypoint>& points) {
        if (input.width <= 0 || input.height <= 0 ||
            input.descriptor_dim <= 0 || input.keypoints.size() > INT32_MAX ||
            input.descriptors.size() !=
                    input.keypoints.size() *
                            static_cast<size_t>(input.descriptor_dim))
            throw std::invalid_argument("invalid feature shape");
        for (const auto& point : input.keypoints)
            points.push_back({point[0], point[1], point[2], point[3]});
        return aicore_lightglue_features{
                points.data(),
                static_cast<int32_t>(points.size()),
                const_cast<float*>(input.descriptors.data()),
                input.descriptor_dim,
                input.width,
                input.height};
    };
    std::vector<aicore_lightglue_keypoint> points1, points2;
    auto f1 = convert(first, points1), f2 = convert(second, points2);
    aicore_lightglue_match* matches = nullptr;
    int32_t count = 0;
    const int status = aicore_lightglue_run_match(impl_->context.get(), &f1,
                                                  &f2, &matches, &count);
    NativeOwner<aicore_lightglue_match, aicore_lightglue_free_matches> owner(
            matches, aicore_lightglue_free_matches);
    if (status != 0)
        throw std::runtime_error(
                nativeError(aicore_lightglue_last_error(impl_->context.get())));
    if (count < 0 || (count && !matches))
        throw std::runtime_error("invalid match result");
    MatchResult result;
    for (int i = 0; i < count; ++i) {
        result.indices.push_back({matches[i].idx1, matches[i].idx2});
        result.scores.push_back(matches[i].score);
    }
    aicore_lightglue_last_pipeline_timings(impl_->context.get(),
                                           &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
