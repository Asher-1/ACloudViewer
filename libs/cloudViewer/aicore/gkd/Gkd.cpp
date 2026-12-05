// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/gkd/Gkd.h"

#include "aicore/gkd_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct GkdSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_gkd_ctx, aicore_gkd_free> context{nullptr,
                                                         aicore_gkd_free};
};

GkdSession::GkdSession(const std::string& model_path,
                       const std::string& device,
                       int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_gkd_options, aicore_gkd_options_free> options(
            aicore_gkd_options_new(), aicore_gkd_options_free);
    if (!options) throw std::bad_alloc();
    aicore_gkd_options_set_device(options.get(), device.c_str());
    aicore_gkd_options_set_threads(options.get(), threads);
    impl_->context.reset(
            aicore_gkd_load_opts(model_path.c_str(), options.get()));
    if (!aicore_gkd_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_gkd_last_error(impl_->context.get())));
}

GkdSession::~GkdSession() = default;

void GkdSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

GkdResult GkdSession::Detect(
        const aicore_image_view& image,
        const std::vector<std::string>& prompts,
        const std::vector<std::array<float, 4>>& boxes,
        const aicore_image_view* support,
        const std::vector<std::array<float, 2>>& support_points,
        const std::vector<uint8_t>& support_visibility) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("GkdSession is closed");
    if (prompts.size() > INT32_MAX || boxes.size() > INT32_MAX ||
        support_points.size() > INT32_MAX ||
        (!support_visibility.empty() &&
         support_visibility.size() != support_points.size()))
        throw std::invalid_argument("invalid prompt counts");
    std::vector<const char*> texts;
    for (const auto& text : prompts) texts.push_back(text.c_str());
    aicore_gkd_detect_request request{
            sizeof(request),
            nullptr,
            texts.data(),
            static_cast<int32_t>(texts.size()),
            support,
            support_points.empty() ? nullptr : support_points.front().data(),
            support_visibility.empty() ? nullptr : support_visibility.data(),
            static_cast<int32_t>(support_points.size())};
    const int status = boxes.empty()
                               ? aicore_gkd_detect_image(impl_->context.get(),
                                                         &image, &request)
                               : aicore_gkd_detect_image_multi(
                                         impl_->context.get(), &image, &request,
                                         boxes.front().data(),
                                         static_cast<int32_t>(boxes.size()));
    if (status)
        throw std::runtime_error(
                nativeError(aicore_gkd_last_error(impl_->context.get())));
    GkdResult result;
    for (int i = 0; i < aicore_gkd_result_roi_count(impl_->context.get());
         ++i) {
        KeypointRegion region;
        if (aicore_gkd_result_roi_bbox_at(impl_->context.get(), i,
                                          region.box.data()))
            throw std::runtime_error("invalid keypoint ROI");
        for (int p = 0;
             p < aicore_gkd_result_keypoint_count_at(impl_->context.get(), i);
             ++p) {
            const auto point = aicore_gkd_result_keypoint_at_roi(
                    impl_->context.get(), i, p);
            const char* text =
                    aicore_gkd_result_prompt_at_roi(impl_->context.get(), i, p);
            region.keypoints.push_back({{point.x_norm, point.y_norm},
                                        {point.x, point.y},
                                        point.score,
                                        text ? text : ""});
        }
        result.regions.push_back(std::move(region));
    }
    aicore_gkd_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
