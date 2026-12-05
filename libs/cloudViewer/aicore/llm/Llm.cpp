// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/llm/Llm.h"

#include "aicore/llm_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct LlmSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_llm_ctx, aicore_llm_free> context{nullptr,
                                                         aicore_llm_free};
};

LlmSession::LlmSession(const std::string& model_path,
                       const std::string& device,
                       int threads,
                       const std::string& mmproj_path,
                       uint32_t context_tokens)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    if (!mmproj_path.empty()) requireLocalModel(mmproj_path);
    auto options = aicore_llm_default_options();
    options.model_path = model_path.c_str();
    options.mmproj_path = mmproj_path.c_str();
    options.device = device.c_str();
    options.threads = threads;
    options.context_tokens = context_tokens;
    impl_->context.reset(aicore_llm_create(&options));
    if (!aicore_llm_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_llm_last_error(impl_->context.get())));
}

LlmSession::~LlmSession() = default;

void LlmSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

TextResult LlmSession::Generate(
        const std::vector<std::pair<std::string, std::string>>& messages,
        const std::vector<aicore_image_view>& images,
        uint32_t max_tokens,
        float temperature,
        float top_p,
        uint32_t seed,
        const std::vector<std::string>& stop_sequences) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("LlmSession is closed");
    std::vector<aicore_llm_message> native_messages;
    for (const auto& message : messages)
        native_messages.push_back(
                {message.first.c_str(), message.second.c_str()});
    std::vector<const char*> stops;
    for (const auto& stop : stop_sequences) stops.push_back(stop.c_str());
    auto request = aicore_llm_default_request();
    request.messages = native_messages.data();
    request.message_count = native_messages.size();
    request.images = images.data();
    request.image_count = images.size();
    request.max_tokens = max_tokens;
    request.temperature = temperature;
    request.top_p = top_p;
    request.seed = seed;
    request.stop_sequences = stops.data();
    request.stop_count = stops.size();
    aicore_llm_result* output = nullptr;
    const int status =
            aicore_llm_generate(impl_->context.get(), &request, &output);
    NativeOwner<aicore_llm_result, aicore_llm_result_free> owner(
            output, aicore_llm_result_free);
    if (status < 0 || !output)
        throw std::runtime_error(
                nativeError(aicore_llm_last_error(impl_->context.get())));
    TextResult result;
    if ((output->text_bytes && !output->text) ||
        (output->generated_tokens && !output->token_ids))
        throw std::runtime_error("invalid generation output");
    if (output->text_bytes)
        result.text.assign(output->text, output->text_bytes);
    result.finish_reason = output->finish_reason;
    result.prompt_tokens = output->prompt_tokens;
    result.generated_tokens = output->generated_tokens;
    if (output->generated_tokens)
        result.token_ids.assign(output->token_ids,
                                output->token_ids + output->generated_tokens);
    result.prefill_ms = output->prefill_ms;
    result.decode_ms = output->decode_ms;
    result.timings = output->timings;
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
