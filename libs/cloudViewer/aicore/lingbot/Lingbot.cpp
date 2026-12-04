// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/lingbot/Lingbot.h"

#include "aicore/lingbot_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct LingbotSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_lingbot_ctx, aicore_lingbot_free> context{
            nullptr, aicore_lingbot_free};
    int image_size = 518;
};

LingbotSession::~LingbotSession() = default;

void LingbotSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

LingbotSession::LingbotSession(const std::string& model_path,
                               const std::string& device,
                               int threads,
                               int image_size,
                               int scale_frames,
                               int window_frames,
                               int keyframe_interval,
                               const std::string& skyseg_path)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_lingbot_options, aicore_lingbot_options_free> options(
            aicore_lingbot_options_new(), aicore_lingbot_options_free);
    if (!options) throw std::bad_alloc();
    aicore_lingbot_options_set_device(options.get(), device.c_str());
    aicore_lingbot_options_set_threads(options.get(), threads);
    aicore_lingbot_options_set_image_size(options.get(), image_size);
    aicore_lingbot_options_set_kv_profile(options.get(), scale_frames,
                                          window_frames);
    aicore_lingbot_options_set_keyframe_interval(options.get(),
                                                 keyframe_interval);
    impl_->image_size = image_size;
    impl_->context.reset(
            aicore_lingbot_load_opts(model_path.c_str(), options.get()));
    if (!aicore_lingbot_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_lingbot_last_error(impl_->context.get())));
    if (!skyseg_path.empty()) {
        requireLocalModel(skyseg_path);
        if (aicore_lingbot_skyseg_load(impl_->context.get(),
                                       skyseg_path.c_str()) != 0)
            throw std::runtime_error(nativeError(
                    aicore_lingbot_last_error(impl_->context.get())));
    }
}

void LingbotSession::Reset() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("LingbotSession is closed");
    if (aicore_lingbot_stream_reset(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_lingbot_last_error(impl_->context.get())));
}

std::vector<MultiViewResult> LingbotSession::Infer(
        const std::vector<aicore_image_view>& images) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("LingbotSession is closed");
    if (images.empty() || images.size() > INT32_MAX)
        throw std::invalid_argument("invalid stream length");
    std::vector<float> frames;
    int32_t width = 0, height = 0;
    for (const auto& image : images) {
        int32_t w = 0, h = 0;
        const int size = aicore_lingbot_preprocess_image(
                &image, impl_->image_size, nullptr, 0, &w, &h);
        if (size <= 0 || (!frames.empty() && (w != width || h != height)))
            throw std::invalid_argument(
                    "stream frames must share processed dimensions");
        if (static_cast<size_t>(size) > frames.max_size() - frames.size())
            throw std::length_error("stream input is too large");
        const size_t offset = frames.size();
        frames.resize(offset + size);
        if (aicore_lingbot_preprocess_image(&image, impl_->image_size,
                                            frames.data() + offset, size, &w,
                                            &h) != size)
            throw std::invalid_argument("invalid stream image");
        width = w;
        height = h;
    }
    struct CallbackState {
        std::vector<MultiViewResult> results;
        std::exception_ptr error;
    } state;
    auto callback = [](void* user, const aicore_lingbot_result* raw) -> int {
        auto& state = *static_cast<CallbackState*>(user);
        try {
            if (!raw) throw std::runtime_error("empty stream frame");
            MultiViewResult r;
            r.views = 1;
            r.width = raw->width;
            r.height = raw->height;
            r.pose_stride = 9;
            r.architecture = "lingbot";
            const size_t n = multiViewElements(1, r.height, r.width);
            r.depth = copyTensor(raw->depth, n);
            r.confidence = copyTensor(raw->depth_conf, n);
            // The native field named c2w contains a world-to-camera matrix.
            r.w2c = copyTensor(raw->c2w, 16);
            r.intrinsics = copyTensor(raw->intrinsics, 4);
            r.pose = copyTensor(raw->pose_enc, 9);
            state.results.push_back(std::move(r));
            return 0;
        } catch (...) {
            state.error = std::current_exception();
            return 1;
        }
    };
    int status = aicore_lingbot_infer_stream(
            impl_->context.get(), frames.data(),
            static_cast<int>(images.size()), width, height, callback, &state);
    if (state.error) std::rethrow_exception(state.error);
    if (status)
        throw std::runtime_error(
                nativeError(aicore_lingbot_last_error(impl_->context.get())));
    if (state.results.size() != images.size())
        throw std::runtime_error("incomplete stream results");
    return std::move(state.results);
}

}  // namespace aicore
}  // namespace cloudViewer
