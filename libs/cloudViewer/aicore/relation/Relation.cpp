// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/relation/Relation.h"

#include "aicore/relation_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct RelationSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_relation_ctx, aicore_relation_free> context{
            nullptr, aicore_relation_free};
};

RelationSession::~RelationSession() = default;

void RelationSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

RelationSession::RelationSession(const std::string& model_path,
                                 const std::string& device,
                                 int threads,
                                 const std::string& vocabulary_path,
                                 const std::string& names_path,
                                 const std::string& text_student_path,
                                 const std::string& tokenizer_path,
                                 const std::vector<std::string>& predicates,
                                 bool text_only,
                                 uint32_t top_k,
                                 bool decompose)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    for (const auto* path :
         {&vocabulary_path, &names_path, &text_student_path, &tokenizer_path})
        if (!path->empty()) requireLocalModel(*path);
    auto options = aicore_relation_default_options();
    options.model_path = model_path.c_str();
    options.device = device.c_str();
    options.threads = threads;
    options.vocabulary_path =
            vocabulary_path.empty() ? nullptr : vocabulary_path.c_str();
    options.vocabulary_names_path =
            names_path.empty() ? nullptr : names_path.c_str();
    options.text_student_path =
            text_student_path.empty() ? nullptr : text_student_path.c_str();
    options.tokenizer_path =
            tokenizer_path.empty() ? nullptr : tokenizer_path.c_str();
    std::vector<const char*> names;
    for (const auto& name : predicates) names.push_back(name.c_str());
    options.predicate_texts = names.data();
    options.predicate_text_count = names.size();
    options.text_only = text_only;
    options.topk = top_k;
    options.decompose = decompose;
    impl_->context.reset(aicore_relation_create(&options));
    if (!aicore_relation_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_relation_last_error(impl_->context.get())));
}

std::string RelationSession::GetDevice() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("RelationSession is closed");
    return aicore_relation_context_device(impl_->context.get());
}

RelationResult RelationSession::Infer(
        const aicore_image_view& image,
        const std::vector<std::array<float, 4>>& boxes,
        const std::vector<float>& scores,
        const std::vector<uint8_t>& masks) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("RelationSession is closed");
    if (!scores.empty() && scores.size() != boxes.size())
        throw std::invalid_argument("box score count mismatch");
    if (!masks.empty() &&
        (image.width <= 0 || image.height <= 0 ||
         boxes.size() > SIZE_MAX / static_cast<size_t>(image.width) /
                                static_cast<size_t>(image.height) ||
         masks.size() != boxes.size() * image.width * image.height))
        throw std::invalid_argument("mask shape must be (N,H,W)");
    auto request = aicore_relation_default_request();
    request.boxes_xyxy = boxes.empty() ? nullptr : boxes[0].data();
    request.object_count = boxes.size();
    request.box_scores = scores.empty() ? nullptr : scores.data();
    request.masks = masks.empty() ? nullptr : masks.data();
    request.mask_bytes = masks.size();
    aicore_relation_result* raw = nullptr;
    int status = aicore_relation_infer_image(impl_->context.get(), &image,
                                             &request, &raw);
    NativeOwner<aicore_relation_result, aicore_relation_result_free> owner(
            raw, aicore_relation_result_free);
    if (status || !raw)
        throw std::runtime_error(
                nativeError(aicore_relation_last_error(impl_->context.get())));
    if (raw->predicate_count &&
        raw->pair_count > SIZE_MAX / raw->predicate_count / sizeof(float))
        throw std::runtime_error("invalid relation result size");
    RelationResult result;
    if ((raw->spatial_count || raw->semantic_count) &&
        aicore_relation_calibration(impl_->context.get(), &result.calibration_a,
                                    &result.calibration_b))
        throw std::runtime_error("Relation calibration unavailable");
    if (raw->relations && raw->relation_count)
        result.relations.assign(raw->relations,
                                raw->relations + raw->relation_count);
    if (raw->spatial_relations && raw->spatial_count)
        result.spatial.assign(raw->spatial_relations,
                              raw->spatial_relations + raw->spatial_count);
    if (raw->semantic_relations && raw->semantic_count)
        result.semantic.assign(raw->semantic_relations,
                               raw->semantic_relations + raw->semantic_count);
    result.predicate_logits = copyTensor(
            raw->predicate_logits, raw->pair_count * raw->predicate_count);
    result.pair_logits = copyTensor(raw->pair_logits, raw->pair_count);
    if (raw->subject_indices)
        result.subjects.assign(raw->subject_indices,
                               raw->subject_indices + raw->pair_count);
    if (raw->object_indices)
        result.objects.assign(raw->object_indices,
                              raw->object_indices + raw->pair_count);
    if (raw->valid_mask)
        result.valid.assign(raw->valid_mask, raw->valid_mask + raw->pair_count);
    if (raw->predicate_spatial)
        result.predicate_spatial.assign(
                raw->predicate_spatial,
                raw->predicate_spatial + raw->predicate_count);
    for (size_t p = 0; p < raw->predicate_count; ++p)
        result.predicates.push_back(raw->predicate_names &&
                                                    raw->predicate_names[p]
                                            ? raw->predicate_names[p]
                                            : "");
    result.timings = raw->timings;
    return result;
}

std::vector<aicore_relation_picked_edge> RelationResult::SelectEdges(
        const aicore_relation_decode_options& options,
        const std::vector<float>& confidences) const {
    auto raw = aicore_relation_result{};
    raw.struct_size = sizeof(raw);
    raw.abi_version = AICORE_RELATION_ABI_VERSION;
    raw.relations = relations.data();
    raw.relation_count = relations.size();
    raw.spatial_relations = spatial.data();
    raw.spatial_count = spatial.size();
    raw.semantic_relations = semantic.data();
    raw.semantic_count = semantic.size();
    std::vector<const char*> names;
    for (const auto& p : predicates) names.push_back(p.c_str());
    raw.predicate_names = names.data();
    raw.predicate_count = names.size();
    const bool decomposed = !spatial.empty() || !semantic.empty();
    size_t count = 0;
    if (aicore_relation_pick_edges(&raw, &options, decomposed, calibration_a,
                                   calibration_b, confidences.data(),
                                   confidences.size(), nullptr, 0, &count))
        throw std::invalid_argument("Invalid relation decode inputs");
    std::vector<aicore_relation_picked_edge> picked(count);
    if (count && aicore_relation_pick_edges(
                         &raw, &options, decomposed, calibration_a,
                         calibration_b, confidences.data(), confidences.size(),
                         picked.data(), count, &count))
        throw std::runtime_error("Relation decode failed");
    return picked;
}

EmbeddingResult RelationSession::EncodeText(
        const std::vector<std::string>& texts) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("RelationSession is closed");
    std::vector<const char*> names;
    for (const auto& text : texts) names.push_back(text.c_str());
    aicore_relation_embeddings* raw = nullptr;
    int status = aicore_relation_encode_text(impl_->context.get(), names.data(),
                                             names.size(), &raw);
    NativeOwner<aicore_relation_embeddings, aicore_relation_embeddings_free>
            owner(raw, aicore_relation_embeddings_free);
    if (status || !raw)
        throw std::runtime_error(
                nativeError(aicore_relation_last_error(impl_->context.get())));
    if (raw->count > INT32_MAX || raw->dimension > INT32_MAX ||
        (raw->dimension &&
         raw->count > SIZE_MAX / raw->dimension / sizeof(float)))
        throw std::runtime_error("invalid embedding size");
    EmbeddingResult result;
    result.count = static_cast<int>(raw->count);
    result.dimension = static_cast<int>(raw->dimension);
    result.embeddings = copyTensor(raw->values, raw->count * raw->dimension);
    result.timings = raw->timings;
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
