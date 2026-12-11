// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/wevisone/WeVisOne.h"

#include "aicore/wevisone_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct WeVisOneSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_wevisone_ctx, aicore_wevisone_free> context{
            nullptr, aicore_wevisone_free};
};

WeVisOneSession::~WeVisOneSession() = default;

void WeVisOneSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

WeVisOneSession::WeVisOneSession(const std::string& vlm_path,
                                 const std::string& projector_path,
                                 const std::string& decoder_path,
                                 const std::string& device,
                                 int threads,
                                 int maximum_tokens,
                                 bool decode_masks,
                                 const std::string& mkl_log_lib)
    : impl_(new Impl) {
    requireLocalModel(vlm_path);
    requireLocalModel(projector_path);
    requireDevice(device);
    if (decode_masks || !decoder_path.empty()) requireLocalModel(decoder_path);
    NativeOwner<aicore_wevisone_options, aicore_wevisone_options_free> options(
            aicore_wevisone_options_new(), aicore_wevisone_options_free);
    if (!options) throw std::bad_alloc();
    aicore_wevisone_options_set_device(options.get(), device.c_str());
    aicore_wevisone_options_set_threads(options.get(), threads);
    aicore_wevisone_options_set_vlm_gguf(options.get(), vlm_path.c_str());
    aicore_wevisone_options_set_mmproj_gguf(options.get(),
                                            projector_path.c_str());
    if (!decoder_path.empty())
        aicore_wevisone_options_set_decoder_gguf(options.get(),
                                                 decoder_path.c_str());
    aicore_wevisone_options_set_max_new_tokens(options.get(), maximum_tokens);
    aicore_wevisone_options_set_decode_masks(options.get(), decode_masks);
    aicore_wevisone_options_set_mkl_log_lib(options.get(), mkl_log_lib.c_str());
    impl_->context.reset(aicore_wevisone_load_opts(options.get()));
    if (!aicore_wevisone_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_wevisone_last_error(impl_->context.get())));
}

std::vector<ReferringResult> WeVisOneSession::Infer(
        const std::vector<aicore_image_view>& images,
        const std::string& task,
        const std::string& query,
        const std::vector<std::array<float, 4>>& boxes) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("WeVisOneSession is closed");
    if (images.empty() || images.size() > INT32_MAX || boxes.size() > INT32_MAX)
        throw std::invalid_argument("invalid batch or proposal count");
    auto* ctx = impl_->context.get();
    if (aicore_wevisone_run_batch(ctx, images.data(),
                                  static_cast<int32_t>(images.size()),
                                  task.c_str(), query.c_str(),
                                  boxes.empty() ? nullptr : boxes[0].data(),
                                  static_cast<int32_t>(boxes.size())))
        throw std::runtime_error(nativeError(aicore_wevisone_last_error(ctx)));
    const int count = aicore_wevisone_result_count(ctx);
    if (count != static_cast<int>(images.size()))
        throw std::runtime_error("incomplete batch results");
    std::vector<ReferringResult> results;
    for (int i = 0; i < count; ++i) {
        ReferringResult r;
        const char* answer = aicore_wevisone_result_answer_at(ctx, i);
        r.answer = answer ? answer : "";
        const int items = aicore_wevisone_result_box_count_at(ctx, i);
        if (items < 0) throw std::runtime_error("invalid result item count");
        for (int j = 0; j < items; ++j) {
            aicore_wevisone_result_item raw{};
            raw.struct_size = sizeof(raw);
            if (aicore_wevisone_result_item_at(ctx, i, j, &raw))
                throw std::runtime_error("invalid result item");
            r.items.push_back({{raw.x1, raw.y1, raw.x2, raw.y2},
                               raw.label ? raw.label : "",
                               raw.kind == AICORE_WEVISONE_RESULT_ITEM_POINT,
                               raw.has_obj != 0});
        }
        r.matte_count = aicore_wevisone_result_matte_count_at(ctx, i);
        if (r.matte_count > 0) {
            if (aicore_wevisone_result_matte_size_at(ctx, i, 0, &r.width,
                                                     &r.height))
                throw std::runtime_error("invalid matte dimensions");
            for (int j = 0; j < r.matte_count; ++j) {
                int width = 0, height = 0;
                if (aicore_wevisone_result_matte_size_at(ctx, i, j, &width,
                                                         &height) ||
                    width != r.width || height != r.height)
                    throw std::runtime_error("inconsistent matte dimensions");
                r.masks.push_back(copyPlane(
                        aicore_wevisone_result_matte_data_at(ctx, i, j), width,
                        height));
            }
            r.matte = r.masks.front();
        }
        // The native timing/token counters describe the entire batch.
        if (count == 1) {
            r.prompt_tokens = aicore_wevisone_result_prompt_tokens(ctx);
            r.completion_tokens = aicore_wevisone_result_completion_tokens(ctx);
            aicore_wevisone_last_pipeline_timings(ctx, &r.timings);
        }
        results.push_back(std::move(r));
    }
    return results;
}

}  // namespace aicore
}  // namespace cloudViewer
