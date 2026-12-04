// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/vlx_seek/VlxSeek.h"

#include "aicore/vlx_seek_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct VlxSeekSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_vlx_seek_ctx, aicore_vlx_seek_free> context{
            nullptr, aicore_vlx_seek_free};
};

VlxSeekSession::~VlxSeekSession() = default;

void VlxSeekSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

VlxSeekSession::VlxSeekSession(const std::string& detector_path,
                               const std::string& vision_path,
                               const std::string& llm_path,
                               const std::string& device,
                               int threads,
                               int maximum_tokens)
    : impl_(new Impl) {
    requireLocalModel(detector_path);
    requireLocalModel(vision_path);
    requireLocalModel(llm_path);
    requireDevice(device);
    NativeOwner<aicore_vlx_seek_options, aicore_vlx_seek_options_free> options(
            aicore_vlx_seek_options_new(), aicore_vlx_seek_options_free);
    if (!options) throw std::bad_alloc();
    aicore_vlx_seek_options_set_device(options.get(), device.c_str());
    aicore_vlx_seek_options_set_threads(options.get(), threads);
    aicore_vlx_seek_options_set_wedetect_gguf(options.get(),
                                              detector_path.c_str());
    aicore_vlx_seek_options_set_vision_gguf(options.get(), vision_path.c_str());
    aicore_vlx_seek_options_set_llm_gguf(options.get(), llm_path.c_str());
    aicore_vlx_seek_options_set_max_new_tokens(options.get(), maximum_tokens);
    impl_->context.reset(aicore_vlx_seek_load_opts(options.get()));
    if (!aicore_vlx_seek_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_vlx_seek_last_error(impl_->context.get())));
}

ReferringResult VlxSeekSession::Infer(
        const aicore_image_view& image,
        const std::string& task,
        const std::string& text,
        const std::string& language,
        const std::vector<std::array<float, 4>>& boxes,
        const std::vector<int32_t>& targets) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("VlxSeekSession is closed");
    if (boxes.size() > INT32_MAX || targets.size() > INT32_MAX)
        throw std::invalid_argument("too many proposals");
    auto* ctx = impl_->context.get();
    if (aicore_vlx_seek_run_image(
                ctx, &image, task.c_str(), text.c_str(), language.c_str(),
                boxes.empty() ? nullptr : boxes[0].data(),
                static_cast<int32_t>(boxes.size()), targets.data(),
                static_cast<int32_t>(targets.size())))
        throw std::runtime_error(nativeError(aicore_vlx_seek_last_error(ctx)));
    ReferringResult r;
    const char* answer = aicore_vlx_seek_result_answer(ctx);
    r.answer = answer ? answer : "";
    const int count = aicore_vlx_seek_result_box_count(ctx);
    if (count < 0) throw std::runtime_error("invalid result count");
    for (int i = 0; i < count; ++i) {
        ReferringItem item;
        if (aicore_vlx_seek_result_box(ctx, i, item.box.data()))
            throw std::runtime_error("invalid result box");
        const char* label = aicore_vlx_seek_result_box_label(ctx, i);
        item.label = label ? label : "";
        r.items.push_back(std::move(item));
    }
    r.prompt_tokens = aicore_vlx_seek_result_prompt_tokens(ctx);
    r.completion_tokens = aicore_vlx_seek_result_completion_tokens(ctx);
    r.proposal_count = aicore_vlx_seek_result_proposal_count(ctx);
    aicore_vlx_seek_last_pipeline_timings(ctx, &r.timings);
    return r;
}

}  // namespace aicore
}  // namespace cloudViewer
