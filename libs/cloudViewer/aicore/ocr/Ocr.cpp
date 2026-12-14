// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/ocr/Ocr.h"

#include "aicore/ocr_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"
#include "cloudViewer/aicore/ocr/OcrPrivate.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

OcrResult detail::copyOcr(const aicore_ocr_ctx* context,
                          const aicore_ocr_result* output) {
    OcrResult result;
    for (int i = 0; i < aicore_ocr_box_count(output); ++i) {
        const auto* box = aicore_ocr_box_at(output, i);
        if (!box) throw std::runtime_error("invalid OCR text box");
        TextBox value;
        for (int p = 0; p < 4; ++p)
            std::copy_n(box->quad[p], 2, value.quad[p].begin());
        value.text = box->text ? box->text : "";
        value.language.assign(
                box->language,
                std::find(box->language, box->language + 8, '\0'));
        value.score = box->score;
        if (const auto* orientation = aicore_ocr_orientation_at(output, i)) {
            value.orientation_degrees = orientation->angle;
            value.orientation_score = orientation->score;
        }
        result.boxes.push_back(std::move(value));
    }
    for (int i = 0; i < aicore_ocr_region_count(output); ++i) {
        const auto* region = aicore_ocr_region_at(output, i);
        if (!region) throw std::runtime_error("invalid OCR layout region");
        TextRegion value;
        for (int p = 0; p < 4; ++p)
            std::copy_n(region->quad[p], 2, value.quad[p].begin());
        value.class_id = region->class_id;
        value.reading_order = region->reading_order;
        value.score = region->score;
        result.regions.push_back(std::move(value));
    }
    for (int i = 0; i < aicore_ocr_label_count(context); ++i) {
        const char* label = aicore_ocr_label_at(context, i);
        result.labels.emplace_back(label ? label : "");
    }
    result.timings = aicore_ocr_timings(output);
    return result;
}

OcrSession::OcrSession(const std::string& detector_path,
                       const std::string& recognizer_path,
                       const std::string& device,
                       int threads,
                       const std::string& layout_path,
                       const std::string& classifier_path,
                       int maximum_side,
                       int limit_type,
                       int recognition_batch,
                       float det_box_thresh,
                       float det_unclip_ratio,
                       float det_box_score_thresh,
                       float cls_thresh,
                       int cls_max_batch,
                       int det_max_candidates)
    : impl_(new Impl) {
    requireLocalModel(detector_path);
    requireLocalModel(recognizer_path);
    requireDevice(device);
    if (!layout_path.empty()) requireLocalModel(layout_path);
    if (!classifier_path.empty()) requireLocalModel(classifier_path);
    aicore_ocr_options options{};
    options.det_box_thresh = det_box_thresh;
    options.det_unclip_ratio = det_unclip_ratio;
    options.det_box_score_thresh = det_box_score_thresh;
    options.cls_thresh = cls_thresh;
    options.cls_max_batch = cls_max_batch;
    options.det_max_candidates = det_max_candidates;
    options.struct_size = sizeof(options);
    options.abi_version = AICORE_OCR_ABI_VERSION;
    options.det_model_path = detector_path.c_str();
    options.rec_model_path = recognizer_path.c_str();
    options.layout_model_path =
            layout_path.empty() ? nullptr : layout_path.c_str();
    options.cls_model_path =
            classifier_path.empty() ? nullptr : classifier_path.c_str();
    options.device = device.c_str();
    options.n_threads = threads;
    options.det_max_side = maximum_side;
    options.det_limit_type = limit_type;
    options.rec_max_batch = recognition_batch;
    impl_->context.reset(aicore_ocr_context_create(&options));
    if (!aicore_ocr_context_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(aicore_ocr_last_error()));
}

OcrSession::~OcrSession() = default;

std::string OcrSession::GetDevice() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("OcrSession is closed");
    return aicore_ocr_context_device(impl_->context.get());
}

OcrResult OcrSession::Recognize(
        const aicore_image_view& image,
        const std::vector<std::array<std::array<float, 2>, 4>>& quads) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("OcrSession is closed");
    if (quads.size() > INT32_MAX)
        throw std::invalid_argument("too many text regions");
    NativeOwner<aicore_ocr_result, aicore_ocr_result_release> result(
            aicore_ocr_recognize(
                    impl_->context.get(), &image,
                    quads.empty() ? nullptr : quads.front().front().data(),
                    static_cast<int32_t>(quads.size())),
            aicore_ocr_result_release);
    if (!result) throw std::runtime_error(nativeError(aicore_ocr_last_error()));
    return copyOcr(impl_->context.get(), result.get());
}

OcrResult OcrSession::RecognizeRegions(
        const aicore_image_view& image,
        const std::vector<std::vector<std::array<float, 2>>>& regions) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("OcrSession is closed");
    if (regions.size() > INT32_MAX)
        throw std::invalid_argument("too many text regions");
    std::vector<aicore_ocr_text_region> native;
    for (const auto& region : regions) {
        if (region.size() > INT32_MAX)
            throw std::invalid_argument("too many polygon points");
        native.push_back({region.empty() ? nullptr : region.front().data(),
                          static_cast<int32_t>(region.size())});
    }
    NativeOwner<aicore_ocr_result, aicore_ocr_result_release> result(
            aicore_ocr_recognize_regions(impl_->context.get(), &image,
                                         native.data(),
                                         static_cast<int32_t>(regions.size())),
            aicore_ocr_result_release);
    if (!result) throw std::runtime_error(nativeError(aicore_ocr_last_error()));
    return copyOcr(impl_->context.get(), result.get());
}

void OcrSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

OcrResult OcrSession::Infer(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("OcrSession is closed");
    NativeOwner<aicore_ocr_result, aicore_ocr_result_release> result(
            aicore_ocr_run(impl_->context.get(), &image),
            aicore_ocr_result_release);
    if (!result) throw std::runtime_error(nativeError(aicore_ocr_last_error()));
    return copyOcr(impl_->context.get(), result.get());
}

}  // namespace aicore
}  // namespace cloudViewer
