// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "aicore/grounding_capi.h"
#include "aicore/runtime_capi.h"

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
using Context =
        std::unique_ptr<aicore_grounding_ctx, decltype(&aicore_grounding_free)>;
using Result = std::unique_ptr<aicore_grounding_result,
                               decltype(&aicore_grounding_result_free)>;
using SegmentResult =
        std::unique_ptr<aicore_grounding_segment_result,
                        decltype(&aicore_grounding_segment_result_free)>;

QString file_hash(const std::string& path) {
    QFile file(QString::fromStdString(path));
    require(file.open(QIODevice::ReadOnly), "cannot read pinned file: " + path);
    QCryptographicHash hash(QCryptographicHash::Sha256);
    require(hash.addData(&file), "cannot hash pinned file: " + path);
    return QString::fromLatin1(hash.result().toHex());
}

void summarize(QJsonObject& report, const QJsonArray& timings) {
    report["output_sha256"] = QString::fromLatin1(
            QCryptographicHash::hash(
                    QJsonDocument(report).toJson(QJsonDocument::Compact),
                    QCryptographicHash::Sha256)
                    .toHex());
    std::vector<double> elapsed;
    for (const auto& value : timings)
        elapsed.push_back(value.toObject()["e2e_ms"].toDouble());
    std::sort(elapsed.begin(), elapsed.end());
    for (double quantile : {0.5, 0.95}) {
        const double position = quantile * (elapsed.size() - 1);
        const size_t low = size_t(position);
        const double value =
                elapsed[low] +
                (elapsed[size_t(std::ceil(position))] - elapsed[low]) *
                        (position - low);
        report[quantile == .5 ? "e2e_p50_ms" : "e2e_p95_ms"] = value;
    }
    report["timings"] = timings;
}

void compare_detections(QJsonObject& report,
                        const QJsonArray& actual,
                        const QJsonArray& truth) {
    bool labels_equal = actual.size() == truth.size();
    double box_error = 0, score_error = 0;
    int source_scores = 0;
    for (int i = 0; i < std::min(actual.size(), truth.size()); ++i) {
        const auto a = actual[i].toObject(), b = truth[i].toObject();
        labels_equal = labels_equal && a["label"] == b["label"];
        const auto ab = a["box"].toArray(), bb = b["box"].toArray();
        require(ab.size() == 4 && bb.size() == 4,
                "reference box must contain four coordinates");
        for (int k = 0; k < 4; ++k)
            box_error = std::max(box_error,
                                 std::abs(ab[k].toDouble() - bb[k].toDouble()));
        if (b["score"].isDouble()) {
            ++source_scores;
            score_error = std::max(
                    score_error,
                    std::abs(a["score"].toDouble() - b["score"].toDouble()));
        }
    }
    report["count_delta"] = actual.size() - truth.size();
    report["ordered_labels_equal"] = int(labels_equal);
    report["max_box_error_px"] = box_error;
    report["source_score_count"] = source_scores;
    report["max_score_error"] = score_error;
}

QJsonObject prediction(const aicore_grounding_segment_result& result) {
    require(result.struct_size == sizeof(result) &&
                    result.abi_version == AICORE_GROUNDING_ABI_VERSION,
            "invalid segmentation result header");
    QJsonArray segments;
    for (size_t index = 0; index < result.segment_count; ++index) {
        const auto& item = result.segments[index];
        const auto& box = item.detection.box;
        QCryptographicHash hash(QCryptographicHash::Sha256);
        size_t foreground = 0;
        for (int row = 0; row < item.mask.height; ++row) {
            const auto* bytes = static_cast<const uint8_t*>(item.mask.data) +
                                row * item.mask.row_stride_bytes;
            hash.addData(reinterpret_cast<const char*>(bytes), item.mask.width);
            for (int x = 0; x < item.mask.width; ++x) {
                require(bytes[x] == 0 || bytes[x] == 255,
                        "segmentation mask is not binary");
                foreground += bytes[x] != 0;
            }
        }
        segments.append(QJsonObject{
                {"label", QString::fromUtf8(item.detection.label)},
                {"score", item.detection.score},
                {"box", QJsonArray{box.x1, box.y1, box.x2, box.y2}},
                {"mask_score", item.mask_score},
                {"width", item.mask.width},
                {"height", item.mask.height},
                {"foreground_pixels", double(foreground)},
                {"mask_sha256", QString::fromLatin1(hash.result().toHex())}});
    }
    return {{"segments", segments}};
}

SegmentResult infer(aicore_grounding_ctx* ctx,
                    aicore_sam3_ctx* segmenter,
                    const aicore_image_view& image,
                    const aicore_grounding_segment_request& request) {
    aicore_grounding_segment_result* raw = nullptr;
    const int status = aicore_grounding_segment_image(ctx, segmenter, &image,
                                                      &request, &raw);
    require(status == 0 && raw, std::string("segmentation failed: ") +
                                        aicore_grounding_last_error(ctx));
    SegmentResult result(raw, aicore_grounding_segment_result_free);
    const auto& timings = result->timings;
    require(timings.valid_fields ==
                            (AICORE_TIMING_PREPROCESS |
                             AICORE_TIMING_INFERENCE |
                             AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E) &&
                    timings.preprocess_ms >= 0 && timings.inference_ms >= 0 &&
                    timings.postprocess_ms >= 0 &&
                    std::abs(timings.e2e_ms - timings.preprocess_ms -
                             timings.inference_ms - timings.postprocess_ms) <
                            1e-6,
            "invalid composed stage timing boundaries");
    return result;
}

QJsonObject prediction(const aicore_grounding_result& result) {
    QJsonArray tokens, detections;
    for (size_t i = 0; i < result.token_count; ++i)
        tokens.append(result.token_ids[i]);
    for (size_t i = 0; i < result.detection_count; ++i) {
        const auto& value = result.detections[i];
        detections.append(
                QJsonObject{{"label", QString::fromUtf8(value.label)},
                            {"score", value.score},
                            {"box", QJsonArray{value.box.x1, value.box.y1,
                                               value.box.x2, value.box.y2}}});
    }
    return {{"tokens", tokens}, {"detections", detections}};
}

int execute(aicore_grounding_ctx* ctx,
            const aicore_image_view* image,
            const aicore_grounding_request* request,
            aicore_grounding_result** result) {
    return aicore_grounding_infer_image(ctx, image, request, result);
}

int execute(aicore_grounding_ctx* ctx,
            const aicore_image_view* image,
            const aicore_grounding_proposal_request* request,
            aicore_grounding_result** result) {
    return aicore_grounding_propose_image(ctx, image, request, result);
}

template <typename Request>
Result infer(aicore_grounding_ctx* ctx,
             const aicore_image_view& image,
             const Request& request) {
    constexpr bool proposal =
            std::is_same_v<Request, aicore_grounding_proposal_request>;
    aicore_grounding_result* raw = nullptr;
    const int rc = execute(ctx, &image, &request, &raw);
    require(rc == 0 && raw, std::string("inference failed: ") +
                                    aicore_grounding_last_error(ctx));
    Result result(raw, aicore_grounding_result_free);
    require(raw->struct_size == sizeof(*raw) &&
                    raw->abi_version == AICORE_GROUNDING_ABI_VERSION &&
                    raw->query_count == 900 && raw->boxes_cxcywh &&
                    raw->token_logits &&
                    (raw->detection_count == 0 || raw->detections) &&
                    (proposal ? raw->token_count == 0 && !raw->token_ids
                              : raw->token_count > 0 &&
                                        raw->token_count <= 256 &&
                                        raw->token_ids),
            "invalid grounding result header");
    for (size_t i = 0; i < raw->query_count * 4; ++i)
        require(std::isfinite(raw->boxes_cxcywh[i]) &&
                        raw->boxes_cxcywh[i] >= 0 && raw->boxes_cxcywh[i] <= 1,
                "non-finite/out-of-range normalized box");
    for (size_t i = 0; i < raw->query_count * (proposal ? 1 : raw->token_count);
         ++i)
        require(std::isfinite(raw->token_logits[i]), "non-finite logits");
    if (proposal)
        for (size_t i = 0; i < raw->detection_count; ++i) {
            const auto& detection = raw->detections[i];
            require(detection.label &&
                            std::strcmp(detection.label, "OBJECT") == 0 &&
                            std::isfinite(detection.score) &&
                            detection.score >= 0 && detection.score <= 1,
                    "invalid UPN detection");
            for (float value : {detection.box.x1, detection.box.y1,
                                detection.box.x2, detection.box.y2})
                require(std::isfinite(value) && value == std::trunc(value),
                        "UPN box is not an integer source-image coordinate");
        }
    aicore_pipeline_timings timings{};
    require(aicore_grounding_last_pipeline_timings(ctx, &timings) == 0 &&
                    timings.valid_fields ==
                            (AICORE_TIMING_PREPROCESS |
                             AICORE_TIMING_INFERENCE |
                             AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E) &&
                    timings.preprocess_ms >= 0 && timings.inference_ms > 0 &&
                    timings.postprocess_ms >= 0 &&
                    std::abs(timings.e2e_ms - timings.preprocess_ms -
                             timings.inference_ms - timings.postprocess_ms) <
                            1e-6,
            "invalid pipeline timing boundaries");
    return result;
}

template <typename Request>
void contracts(aicore_grounding_ctx* ctx,
               const aicore_grounding_options& options,
               const QImage& rgb,
               const Request& request,
               const QJsonObject& expected) {
    aicore_image_view view{rgb.constBits(), rgb.width(), rgb.height(),
                           size_t(rgb.bytesPerLine()), AICORE_IMAGE_RGB8};
    for (auto format : {AICORE_IMAGE_RGB8, AICORE_IMAGE_BGR8,
                        AICORE_IMAGE_RGBA8, AICORE_IMAGE_BGRA8}) {
        const int channels =
                format == AICORE_IMAGE_RGB8 || format == AICORE_IMAGE_BGR8 ? 3
                                                                           : 4;
        const size_t stride = size_t(rgb.width()) * channels + 17;
        std::vector<uint8_t> pixels(stride * rgb.height(), 0xa5);
        for (int y = 0; y < rgb.height(); ++y)
            for (int x = 0; x < rgb.width(); ++x) {
                const auto* source = rgb.constScanLine(y) + x * 3;
                auto* target = pixels.data() + y * stride + x * channels;
                const bool bgr = format == AICORE_IMAGE_BGR8 ||
                                 format == AICORE_IMAGE_BGRA8;
                target[0] = source[bgr ? 2 : 0];
                target[1] = source[1];
                target[2] = source[bgr ? 0 : 2];
                if (channels == 4) target[3] = uint8_t(x + y);
            }
        aicore_image_view padded{pixels.data(), rgb.width(), rgb.height(),
                                 stride, format};
        require(prediction(*infer(ctx, padded, request)) == expected,
                "padded/color-format input changed the prediction");
    }
    const size_t stride = size_t(rgb.width()) + 11;
    std::vector<uint8_t> gray(stride * rgb.height(), 0xa5);
    QImage expanded(rgb.size(), QImage::Format_RGB888);
    for (int y = 0; y < rgb.height(); ++y)
        for (int x = 0; x < rgb.width(); ++x) {
            const uint8_t value = rgb.constScanLine(y)[x * 3];
            gray[y * stride + x] = value;
            auto* pixel = expanded.scanLine(y) + x * 3;
            pixel[0] = pixel[1] = pixel[2] = value;
        }
    const aicore_image_view gray_view{gray.data(), rgb.width(), rgb.height(),
                                      stride, AICORE_IMAGE_GRAY8};
    const aicore_image_view expanded_view{
            expanded.constBits(), expanded.width(), expanded.height(),
            size_t(expanded.bytesPerLine()), AICORE_IMAGE_RGB8};
    require(prediction(*infer(ctx, gray_view, request)) ==
                    prediction(*infer(ctx, expanded_view, request)),
            "padded GRAY differs from its RGB expansion");
    for (int mode = 0; mode < 12; ++mode) {
        auto invalid = request;
        auto bad_image = view;
        aicore_grounding_rect bad_box{0, 0, -1, 1};
        if (mode == 0) invalid.struct_size -= 1;
        if (mode == 1) invalid.abi_version += 1;
        if (mode == 5) bad_image.row_stride_bytes = 1;
        if (mode == 6) bad_image.data = nullptr;
        if constexpr (std::is_same_v<Request,
                                     aicore_grounding_proposal_request>) {
            if (mode == 2) invalid.score_threshold = -1;
            if (mode == 3)
                invalid.score_threshold =
                        std::numeric_limits<float>::quiet_NaN();
            if (mode == 4) invalid.iou_threshold = 2;
            if (mode == 7)
                invalid.mode = static_cast<aicore_grounding_proposal_mode>(2);
            if (mode == 8) invalid.score_threshold = 2;
            if (mode == 9) invalid.iou_threshold = -1;
            if (mode == 10)
                invalid.iou_threshold = std::numeric_limits<float>::quiet_NaN();
            if (mode == 11)
                invalid.score_threshold =
                        std::numeric_limits<float>::infinity();
        } else {
            if (mode == 2) invalid.box_threshold = -1;
            if (mode == 3)
                invalid.box_threshold = std::numeric_limits<float>::quiet_NaN();
            if (mode == 4) invalid.text_threshold = 2;
            if (mode == 7) {
                invalid.text = "";
                invalid.exemplar_count = 0;
            }
            if (mode == 8) {
                invalid.exemplar_count = 1;
                invalid.exemplars = nullptr;
            }
            if (mode == 9) invalid.exemplar_count = 257;
            if (mode == 10) {
                invalid.exemplar_count = 1;
                invalid.exemplars = &bad_box;
            }
            if (mode == 11) invalid.keywords = "word-absent-from-caption";
        }
        auto* rejected = reinterpret_cast<aicore_grounding_result*>(1);
        require(execute(ctx, &bad_image, &invalid, &rejected) == -1 &&
                        !rejected,
                "invalid inference did not clear its result");
        aicore_pipeline_timings timings{};
        require(aicore_grounding_last_pipeline_timings(ctx, &timings) == -1,
                "failed inference retained previous timing fields");
    }
    auto* token = aicore_cancel_token_new();
    require(token != nullptr, "cannot create cancellation token");
    aicore_cancel_token_request(token);
    aicore_cancel_scope_begin(token);
    auto* cancelled = reinterpret_cast<aicore_grounding_result*>(1);
    const int rc = execute(ctx, &view, &request, &cancelled);
    aicore_cancel_scope_end(token);
    aicore_cancel_token_free(token);
    require(rc == 1 && !cancelled, "cancellation did not clear the result");
    Context peer(aicore_grounding_create(&options), aicore_grounding_free);
    require(peer && aicore_grounding_ready(peer.get()),
            "cannot create peer context");
    aicore_grounding_shutdown();
    auto retained = infer(peer.get(), view, request);
    peer.reset();
    require(prediction(*retained) == expected,
            "result did not survive context release");
    aicore_grounding_shutdown();
    require(prediction(*infer(ctx, view, request)) == expected,
            "cancellation/peer release/shutdown invalidated the live context");
}

void write(const QString& path, const char* bytes, qint64 count) {
    QFile file(path);
    require(file.open(QIODevice::WriteOnly) &&
                    file.write(bytes, count) == count,
            "cannot write probe output: " + path.toStdString());
}
}  // namespace

int main(int argc, char** argv) {
    QCoreApplication application(argc, argv);
    try {
        std::string model, image_path, device = "cpu", output, text, keywords,
                                       segmenter_path;
        std::string reference, reference_sha, model_sha, segmenter_sha;
        auto request = aicore_grounding_default_request();
        auto proposal_request = aicore_grounding_default_proposal_request();
        std::string proposal_mode;
        bool text_thresholds = false, proposal_thresholds = false;
        std::vector<aicore_grounding_rect> exemplars;
        std::vector<aicore_sam3_point> positive, negative;
        aicore_sam3_box prompt_box{};
        bool use_box = false, crop = false;
        double crop_padding = .2;
        int repeats = 2, warmups = 0, threads = 4;
        int original_sam_input_height = 684;
        bool verify_contracts = false;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--contracts") {
                verify_contracts = true;
                continue;
            }
            if (argument == "--crop") {
                crop = true;
                continue;
            }
            require(i + 1 < argc, "missing argument value: " + argument);
            const std::string value = argv[++i];
            if (argument == "--model")
                model = value;
            else if (argument == "--image")
                image_path = value;
            else if (argument == "--device")
                device = value;
            else if (argument == "--output")
                output = value;
            else if (argument == "--text")
                text = value;
            else if (argument == "--keywords")
                keywords = value;
            else if (argument == "--proposal-mode")
                proposal_mode = value;
            else if (argument == "--score-threshold") {
                proposal_request.score_threshold = std::stof(value);
                proposal_thresholds = true;
            } else if (argument == "--iou-threshold") {
                proposal_request.iou_threshold = std::stof(value);
                proposal_thresholds = true;
            } else if (argument == "--reference")
                reference = value;
            else if (argument == "--reference-sha256")
                reference_sha = value;
            else if (argument == "--model-sha256")
                model_sha = value;
            else if (argument == "--segmenter-sha256")
                segmenter_sha = value;
            else if (argument == "--segmenter")
                segmenter_path = value;
            else if (argument == "--original-sam-input-height")
                original_sam_input_height = std::stoi(value);
            else if (argument == "--crop-padding")
                crop_padding = std::stod(value);
            else if (argument == "--point" || argument == "--negative-point") {
                std::istringstream parser(value);
                aicore_sam3_point point{};
                char separator;
                require(bool(parser >> point.x >> separator) &&
                                separator == ',' && bool(parser >> point.y) &&
                                parser.eof(),
                        "point must contain x,y");
                (argument == "--point" ? positive : negative).push_back(point);
            } else if (argument == "--repeat")
                repeats = std::stoi(value);
            else if (argument == "--warmups")
                warmups = std::stoi(value);
            else if (argument == "--threads")
                threads = std::stoi(value);
            else if (argument == "--box-threshold") {
                request.box_threshold = std::stof(value);
                text_thresholds = true;
            } else if (argument == "--text-threshold") {
                request.text_threshold = std::stof(value);
                text_thresholds = true;
            } else if (argument == "--exemplar" || argument == "--box") {
                std::istringstream parser(value);
                aicore_grounding_rect box{};
                char separator;
                require(bool(parser >> box.x1 >> separator) &&
                                separator == ',' &&
                                bool(parser >> box.y1 >> separator) &&
                                separator == ',' &&
                                bool(parser >> box.x2 >> separator) &&
                                separator == ',' && bool(parser >> box.y2) &&
                                parser.eof(),
                        "box must contain x1,y1,x2,y2");
                if (argument == "--exemplar")
                    exemplars.push_back(box);
                else {
                    prompt_box = {box.x1, box.y1, box.x2, box.y2};
                    use_box = true;
                }
            } else
                throw std::runtime_error("unknown argument: " + argument);
        }
        require(!model.empty() && !image_path.empty() && !output.empty() &&
                        repeats > 0 && warmups >= 0,
                "--model, --image, --output and positive --repeat are "
                "required; warmups must be nonnegative");
        require(reference.empty() == reference_sha.empty(),
                "reference path and SHA-256 must be supplied together");
        const bool proposing = !proposal_mode.empty();
        require(!proposing || proposal_mode == "coarse" ||
                        proposal_mode == "fine",
                "--proposal-mode must be coarse or fine");
        require(!proposal_thresholds || proposing,
                "UPN score/IoU thresholds require --proposal-mode");
        require(!proposing || (text.empty() && keywords.empty() &&
                               exemplars.empty() && positive.empty() &&
                               negative.empty() && !use_box && !crop &&
                               segmenter_path.empty() && !text_thresholds),
                "UPN proposals do not accept text, exemplar or SAM options");
        proposal_request.mode = proposal_mode == "fine"
                                        ? AICORE_GROUNDING_PROPOSAL_FINE
                                        : AICORE_GROUNDING_PROPOSAL_COARSE;
        const auto model_hash = file_hash(model);
        if (!model_sha.empty())
            require(model_sha.size() == 64 &&
                            model_hash == QString::fromStdString(model_sha),
                    "model SHA-256 mismatch");
        QString segmenter_hash;
        if (!segmenter_path.empty()) segmenter_hash = file_hash(segmenter_path);
        if (!segmenter_sha.empty())
            require(segmenter_sha.size() == 64 &&
                            segmenter_hash ==
                                    QString::fromStdString(segmenter_sha),
                    "segmenter SHA-256 mismatch");
        QJsonObject expected;
        std::vector<QByteArray> source_masks;
        std::vector<float> source_boxes_raw, source_logits_raw;
        int source_logit_width = 0;
        if (!reference.empty()) {
            require(reference_sha.size() == 64 &&
                            file_hash(reference) ==
                                    QString::fromStdString(reference_sha),
                    "reference SHA-256 mismatch");
            QFile file(QString::fromStdString(reference));
            require(file.open(QIODevice::ReadOnly), "cannot read reference");
            const auto document = QJsonDocument::fromJson(file.readAll());
            require(document.isObject(), "invalid grounding reference JSON");
            expected = document.object();
            require(expected["upstream_revision"] ==
                                    "52017c623014d5c8f23bce90761d9f1df9a8a9e"
                                    "1" &&
                            expected["image_sha256"].toString() ==
                                    file_hash(image_path),
                    "reference image or upstream identity does not match");
            if (!segmenter_path.empty()) {
                require(expected.value("sam_input_height").toInt(684) ==
                                original_sam_input_height,
                        "reference SAM input canvas does not match");
                QJsonArray points, negative_points, boxes;
                for (const auto& point : positive)
                    points.append(QJsonArray{point.x, point.y});
                for (const auto& point : negative)
                    negative_points.append(QJsonArray{point.x, point.y});
                for (const auto& box : exemplars)
                    boxes.append(QJsonArray{box.x1, box.y1, box.x2, box.y2});
                const QJsonArray box =
                        use_box ? QJsonArray{prompt_box.x0, prompt_box.y0,
                                             prompt_box.x1, prompt_box.y1}
                                : QJsonArray{};
                const QJsonObject conditions{
                        {"text", QString::fromStdString(text)},
                        {"keywords", QString::fromStdString(keywords)},
                        {"positive", points},
                        {"negative", negative_points},
                        {"box", box},
                        {"exemplars", boxes},
                        {"crop", crop},
                        {"crop_padding", crop_padding}};
                require(expected["request"].toObject() == conditions &&
                                std::abs(expected["box_threshold"].toDouble() -
                                         request.box_threshold) < 1e-6 &&
                                std::abs(expected["text_threshold"].toDouble() -
                                         request.text_threshold) < 1e-6 &&
                                expected["segments"].isArray() &&
                                !expected["segments"].toArray().isEmpty(),
                        "segmentation reference request does not match");
                for (const auto& value : expected["segments"].toArray()) {
                    const auto mask = value.toObject()["mask"].toObject();
                    const auto path =
                            QFileInfo(QString::fromStdString(reference))
                                    .dir()
                                    .filePath(mask["path"].toString());
                    require(!mask["path"].toString().isEmpty() &&
                                    file_hash(path.toStdString()) ==
                                            mask["sha256"].toString(),
                            "reference mask SHA-256 mismatch");
                    QFile file(path);
                    require(file.open(QIODevice::ReadOnly),
                            "cannot read reference mask");
                    auto bytes = file.readAll();
                    require(mask["width"].toInt() > 0 &&
                                    mask["height"].toInt() > 0 &&
                                    qint64(bytes.size()) ==
                                            qint64(mask["width"].toInt()) *
                                                    mask["height"].toInt(),
                            "invalid reference mask shape");
                    for (const auto byte : bytes)
                        require(byte == 0 || byte == 1 || uint8_t(byte) == 255,
                                "reference mask is not binary");
                    source_masks.push_back(std::move(bytes));
                }
            } else {
                if (proposing) {
                    require(expected["proposal_mode"].toString() ==
                                            QString::fromStdString(
                                                    proposal_mode) &&
                                    expected["model_sha256"] == model_hash &&
                                    expected["score_threshold"].isDouble() &&
                                    std::abs(expected["score_threshold"]
                                                     .toDouble() -
                                             proposal_request.score_threshold) <
                                            1e-6 &&
                                    expected["iou_threshold"].isDouble() &&
                                    std::abs(expected["iou_threshold"]
                                                     .toDouble() -
                                             proposal_request.iou_threshold) <
                                            1e-6 &&
                                    expected["detections"].isArray() &&
                                    expected["logits_kind"] == "raw",
                            "UPN reference model, mode or thresholds do not "
                            "match");
                } else {
                    const bool counting = expected.contains("text");
                    QString caption =
                            QString::fromStdString(text).trimmed().toLower();
                    if (!caption.endsWith('.')) caption += '.';
                    QJsonArray boxes;
                    for (const auto& box : exemplars)
                        boxes.append(
                                QJsonArray{box.x1, box.y1, box.x2, box.y2});
                    QJsonArray source_boxes;
                    for (const auto& mark : expected["exemplars"].toArray())
                        source_boxes.append(mark.toObject()["data"].toArray());
                    require((counting ? expected["text"].toString() ==
                                                QString::fromStdString(text)
                                      : expected["caption"].toString() ==
                                                caption) &&
                                    expected["keywords"].toString() ==
                                            QString::fromStdString(keywords) &&
                                    source_boxes == boxes &&
                                    std::abs(expected["box_threshold"]
                                                     .toDouble() -
                                             request.box_threshold) < 1e-6 &&
                                    (counting ||
                                     std::abs(expected["text_threshold"]
                                                      .toDouble() -
                                              request.text_threshold) < 1e-6) &&
                                    expected["detections"].isArray(),
                            "reference image, request or upstream identity "
                            "does "
                            "not "
                            "match");
                }
                for (const auto* name : {"boxes", "logits"}) {
                    const auto raw =
                            expected["raw"].toObject()[name].toObject();
                    if (raw.isEmpty()) continue;
                    const auto path =
                            QFileInfo(QString::fromStdString(reference))
                                    .dir()
                                    .filePath(raw["path"].toString());
                    require(!raw["path"].toString().isEmpty() &&
                                    file_hash(path.toStdString()) ==
                                            raw["sha256"].toString(),
                            "reference raw array SHA-256 mismatch");
                    QFile file(path);
                    require(file.open(QIODevice::ReadOnly),
                            "cannot read raw reference");
                    const auto bytes = file.readAll();
                    const auto shape = raw["shape"].toArray();
                    require(shape.size() == 3 && shape[0].toInt() == 1 &&
                                    shape[1].toInt() == 900 &&
                                    shape[2].toInt() > 0 &&
                                    qint64(bytes.size()) ==
                                            900LL * shape[2].toInt() *
                                                    qint64(sizeof(float)),
                            "invalid reference raw array shape");
                    auto& values = std::strcmp(name, "boxes") == 0
                                           ? source_boxes_raw
                                           : source_logits_raw;
                    values.resize(size_t(bytes.size()) / sizeof(float));
                    std::memcpy(values.data(), bytes.constData(),
                                size_t(bytes.size()));
                    if (std::strcmp(name, "boxes") == 0)
                        require(shape[2].toInt() == 4,
                                "invalid reference box width");
                    else
                        source_logit_width = shape[2].toInt();
                }
                require(!proposing || (source_boxes_raw.size() == 900 * 4 &&
                                       source_logits_raw.size() == 900 &&
                                       source_logit_width == 1),
                        "UPN reference must contain raw boxes and one logit "
                        "per query in original source order");
            }
        }
        const QImage rgb = QImage(QString::fromStdString(image_path))
                                   .convertToFormat(QImage::Format_RGB888);
        require(!rgb.isNull(), "cannot decode image");
        const aicore_image_view view{rgb.constBits(), rgb.width(), rgb.height(),
                                     size_t(rgb.bytesPerLine()),
                                     AICORE_IMAGE_RGB8};
        auto options = aicore_grounding_default_options();
        options.model_path = model.c_str();
        options.device = device.c_str();
        options.threads = threads;
        Context context(aicore_grounding_create(&options),
                        aicore_grounding_free);
        require(context && aicore_grounding_ready(context.get()),
                context ? aicore_grounding_last_error(context.get())
                        : "allocation failed");
        require(device == "auto" ||
                        QString::fromUtf8(
                                aicore_grounding_context_device(context.get()))
                                .startsWith(QString::fromStdString(device),
                                            Qt::CaseInsensitive),
                "Grounding backend differs from the requested device");
        request.text = text.c_str();
        request.keywords = keywords.c_str();
        request.exemplars = exemplars.data();
        request.exemplar_count = exemplars.size();
        if (!segmenter_path.empty()) {
            std::unique_ptr<aicore_sam3_options,
                            decltype(&aicore_sam3_options_free)>
                    sam_options(aicore_sam3_options_new(),
                                aicore_sam3_options_free);
            require(bool(sam_options), "cannot allocate SAM options");
            aicore_sam3_options_set_device(sam_options.get(), device.c_str());
            aicore_sam3_options_set_threads(sam_options.get(), threads);
            require(aicore_sam3_options_set_original_sam_input_height(
                            sam_options.get(), original_sam_input_height) == 0,
                    "invalid original SAM input canvas height");
            require(aicore_sam3_options_set_sam2_profile(
                            sam_options.get(),
                            AICORE_SAM2_PROFILE_XANYLABELING) == 0,
                    "cannot set SAM profile");
            std::unique_ptr<aicore_sam3_ctx, decltype(&aicore_sam3_free)>
                    segmenter(aicore_sam3_load_opts(segmenter_path.c_str(),
                                                    sam_options.get()),
                              aicore_sam3_free);
            require(bool(segmenter), aicore_sam3_last_load_error());
            require(device == "auto" ||
                            QString::fromUtf8(aicore_sam3_context_backend_name(
                                                      segmenter.get()))
                                    .startsWith(QString::fromStdString(device),
                                                Qt::CaseInsensitive),
                    "SAM backend differs from the requested device");
            require(aicore_sam3_context_sam2_profile(segmenter.get()) ==
                            AICORE_SAM2_PROFILE_XANYLABELING,
                    "SAM context lost the execution profile");
            aicore_grounding_segment_request pipeline{};
            pipeline.struct_size = sizeof(pipeline);
            pipeline.abi_version = AICORE_GROUNDING_ABI_VERSION;
            pipeline.detection = request;
            pipeline.point_prompt.pos_points = positive.data();
            pipeline.point_prompt.n_pos_points = int(positive.size());
            pipeline.point_prompt.neg_points = negative.data();
            pipeline.point_prompt.n_neg_points = int(negative.size());
            pipeline.point_prompt.use_box = use_box;
            pipeline.point_prompt.box = prompt_box;
            pipeline.crop_to_box = crop;
            pipeline.crop_padding_ratio = crop_padding;
            SegmentResult first(nullptr, aicore_grounding_segment_result_free);
            QJsonArray timings;
            for (int index = 0; index < warmups + repeats; ++index) {
                auto result =
                        infer(context.get(), segmenter.get(), view, pipeline);
                const auto& t = result->timings;
                if (index >= warmups)
                    timings.append(
                            QJsonObject{{"preprocess_ms", t.preprocess_ms},
                                        {"inference_ms", t.inference_ms},
                                        {"postprocess_ms", t.postprocess_ms},
                                        {"e2e_ms", t.e2e_ms}});
                if (!first)
                    first = std::move(result);
                else
                    require(prediction(*first) == prediction(*result),
                            "repeated segmentation changed "
                            "masks/labels/scores");
            }
            const auto actual_prediction = prediction(*first);
            const QString actual_device =
                    aicore_grounding_context_device(context.get());
            const QString segmenter_backend =
                    aicore_sam3_context_backend_name(segmenter.get());
            if (verify_contracts) {
                if (repeats > 1) {
                    aicore_pipeline_timings cached{};
                    require(aicore_sam3_last_pipeline_timings(segmenter.get(),
                                                              &cached) == 0 &&
                                    cached.preprocess_ms == 0,
                            "cached SAM encode retained previous timing");
                }
                for (auto format : {AICORE_IMAGE_RGB8, AICORE_IMAGE_BGR8,
                                    AICORE_IMAGE_RGBA8, AICORE_IMAGE_BGRA8}) {
                    const int channels =
                            format == AICORE_IMAGE_RGB8 ||
                                            format == AICORE_IMAGE_BGR8
                                    ? 3
                                    : 4;
                    const size_t stride = size_t(rgb.width()) * channels + 17;
                    std::vector<uint8_t> pixels(stride * rgb.height(), 0xa5);
                    for (int y = 0; y < rgb.height(); ++y)
                        for (int x = 0; x < rgb.width(); ++x) {
                            const auto* pixel = rgb.constScanLine(y) + x * 3;
                            auto* target =
                                    pixels.data() + y * stride + x * channels;
                            const bool bgr = format == AICORE_IMAGE_BGR8 ||
                                             format == AICORE_IMAGE_BGRA8;
                            target[0] = pixel[bgr ? 2 : 0];
                            target[1] = pixel[1];
                            target[2] = pixel[bgr ? 0 : 2];
                            if (channels == 4) target[3] = uint8_t(x + y);
                        }
                    const aicore_image_view padded{pixels.data(), rgb.width(),
                                                   rgb.height(), stride,
                                                   format};
                    require(prediction(*infer(context.get(), segmenter.get(),
                                              padded, pipeline)) ==
                                    actual_prediction,
                            "padded/color-format pipeline changed the "
                            "prediction");
                }
                auto bad = pipeline;
                for (int mode = 0; mode < 17; ++mode) {
                    bad = pipeline;
                    auto invalid_image = view;
                    aicore_sam3_point nonfinite{
                            std::numeric_limits<float>::quiet_NaN(), 0};
                    if (mode == 0) --bad.struct_size;
                    if (mode == 1) ++bad.abi_version;
                    if (mode == 2) --bad.detection.struct_size;
                    if (mode == 3) invalid_image.row_stride_bytes = 1;
                    if (mode == 4) invalid_image.data = nullptr;
                    if (mode == 5)
                        invalid_image.format =
                                static_cast<aicore_image_format>(99);
                    if (mode >= 6) {
                        bad.detection.text = "";
                        bad.detection.exemplar_count = 0;
                        bad.point_prompt = {};
                        if (mode == 7) bad.point_prompt.n_pos_points = -1;
                        if (mode == 8) bad.point_prompt.n_pos_points = 1;
                        if (mode == 9) {
                            bad.point_prompt.pos_points = &nonfinite;
                            bad.point_prompt.n_pos_points = 1;
                        }
                        if (mode >= 10) {
                            bad.point_prompt.use_box = 1;
                            bad.point_prompt.box = {0, 0, 1, 1};
                            if (mode == 10) bad.point_prompt.box.x1 = 0;
                            if (mode == 11)
                                bad.point_prompt.box.y0 =
                                        std::numeric_limits<float>::infinity();
                            if (mode == 12) bad.point_prompt.n_neg_points = 1;
                        }
                    }
                    if (mode == 13) bad.crop_to_box = 2;
                    if (mode == 14) bad.crop_padding_ratio = -1;
                    if (mode == 15)
                        bad.crop_padding_ratio =
                                std::numeric_limits<double>::quiet_NaN();
                    if (mode == 16) {
                        bad.crop_to_box = 1;
                        bad.crop_padding_ratio = .2;
                        bad.point_prompt.box = {float(rgb.width() + 100), 0,
                                                float(rgb.width() + 101), 1};
                    }
                    auto* raw =
                            reinterpret_cast<aicore_grounding_segment_result*>(
                                    1);
                    require(aicore_grounding_segment_image(
                                    context.get(), segmenter.get(),
                                    &invalid_image, &bad, &raw) == -1 &&
                                    !raw,
                            "malformed pipeline request was accepted");
                }
                auto* token = aicore_cancel_token_new();
                require(token != nullptr, "cannot allocate cancel token");
                aicore_cancel_token_request(token);
                aicore_cancel_scope_begin(token);
                aicore_grounding_segment_result* cancelled = nullptr;
                const int status = aicore_grounding_segment_image(
                        context.get(), segmenter.get(), &view, &pipeline,
                        &cancelled);
                aicore_cancel_scope_end(token);
                aicore_cancel_token_free(token);
                require(status == 1 && !cancelled,
                        "pipeline cancellation was not propagated");
                segmenter.reset();
                context.reset();
                aicore_grounding_shutdown();
                require(prediction(*first) == actual_prediction,
                        "pipeline result did not survive both context "
                        "releases");
            }
            auto report = actual_prediction;
            summarize(report, timings);
            report["model_sha256"] = model_hash;
            report["segmenter_sha256"] = segmenter_hash;
            report["device"] = actual_device;
            report["segmenter_backend"] = segmenter_backend;
            report["sam_input_height"] = original_sam_input_height;
            report["contracts"] = verify_contracts;
            if (!expected.isEmpty()) {
                const auto truth = expected["segments"].toArray();
                const auto actual = report["segments"].toArray();
                compare_detections(report, actual, truth);
                double minimum_iou = 1, maximum_score_error = 0;
                for (int i = 0; i < std::min(actual.size(), truth.size());
                     ++i) {
                    const auto source = truth[i].toObject();
                    const auto mask_info = source["mask"].toObject();
                    const auto& mask = first->segments[i].mask;
                    require(mask.width == mask_info["width"].toInt() &&
                                    mask.height == mask_info["height"].toInt(),
                            "reference mask dimensions differ from the result");
                    size_t intersection = 0, union_pixels = 0;
                    for (int y = 0; y < mask.height; ++y) {
                        const auto* row =
                                static_cast<const uint8_t*>(mask.data) +
                                y * mask.row_stride_bytes;
                        for (int x = 0; x < mask.width; ++x) {
                            const bool a = row[x] != 0;
                            const bool b =
                                    source_masks[i].at(y * mask.width + x) != 0;
                            intersection += a && b;
                            union_pixels += a || b;
                        }
                    }
                    minimum_iou = std::min(
                            minimum_iou,
                            union_pixels ? double(intersection) / union_pixels
                                         : 1.);
                    require(source["mask_score"].isDouble(),
                            "reference mask score is missing");
                    maximum_score_error =
                            std::max(maximum_score_error,
                                     std::abs(actual[i]
                                                      .toObject()["mask_score"]
                                                      .toDouble() -
                                              source["mask_score"].toDouble()));
                }
                report["min_mask_iou"] = minimum_iou;
                report["max_mask_score_error"] = maximum_score_error;
                report["reference_sha256"] =
                        QString::fromStdString(reference_sha);
            }
            const QString path = QString::fromStdString(output);
            for (size_t index = 0; index < first->segment_count; ++index) {
                const auto& mask = first->segments[index].mask;
                QByteArray packed;
                for (int y = 0; y < mask.height; ++y)
                    packed.append(static_cast<const char*>(mask.data) +
                                          y * mask.row_stride_bytes,
                                  mask.width);
                write(path + QStringLiteral(".mask_%1.u8").arg(index),
                      packed.constData(), packed.size());
            }
            const auto json =
                    QJsonDocument(report).toJson(QJsonDocument::Indented);
            write(path, json.constData(), json.size());
            std::cout << json.constData();
            return 0;
        }
        const auto run = [&](const auto& active_request) {
            constexpr bool proposal =
                    std::is_same_v<std::decay_t<decltype(active_request)>,
                                   aicore_grounding_proposal_request>;
            Result first(nullptr, aicore_grounding_result_free);
            QJsonArray timings;
            for (int i = 0; i < warmups + repeats; ++i) {
                auto result = infer(context.get(), view, active_request);
                if (i >= warmups)
                    timings.append(QJsonObject{
                            {"preprocess_ms", result->timings.preprocess_ms},
                            {"inference_ms", result->timings.inference_ms},
                            {"postprocess_ms", result->timings.postprocess_ms},
                            {"e2e_ms", result->timings.e2e_ms}});
                if (!first)
                    first = std::move(result);
                else
                    require(prediction(*first) == prediction(*result) &&
                                    std::memcmp(first->boxes_cxcywh,
                                                result->boxes_cxcywh,
                                                900 * 4 * sizeof(float)) == 0 &&
                                    std::memcmp(
                                            first->token_logits,
                                            result->token_logits,
                                            900 *
                                                    (proposal
                                                             ? 1
                                                             : first->token_count) *
                                                    sizeof(float)) == 0,
                            "repeated inference changed the raw or typed "
                            "result");
            }
            if (verify_contracts)
                contracts(context.get(), options, rgb, active_request,
                          prediction(*first));
            auto report = prediction(*first);
            const size_t logit_width = proposal ? 1 : first->token_count;
            report["query_count"] = double(first->query_count);
            report["logit_width"] = double(logit_width);
            if constexpr (proposal) {
                report["proposal_mode"] = QString::fromStdString(proposal_mode);
                report["score_threshold"] = proposal_request.score_threshold;
                report["iou_threshold"] = proposal_request.iou_threshold;
            }
            summarize(report, timings);
            if (!expected.isEmpty()) {
                const auto truth = expected["detections"].toArray();
                const auto actual = report["detections"].toArray();
                compare_detections(report, actual, truth);
                report["reference_sha256"] =
                        QString::fromStdString(reference_sha);
                if (!source_boxes_raw.empty()) {
                    double maximum = 0;
                    for (size_t i = 0; i < source_boxes_raw.size(); ++i) {
                        require(std::isfinite(source_boxes_raw[i]),
                                "non-finite reference box");
                        maximum = std::max(
                                maximum,
                                double(std::abs(first->boxes_cxcywh[i] -
                                                source_boxes_raw[i])));
                    }
                    report["raw_box_max_abs"] = maximum;
                }
                if (!source_logits_raw.empty()) {
                    require(source_logit_width >= int(logit_width),
                            "reference has fewer token logits than the native "
                            "result");
                    double maximum = 0;
                    const bool probabilities =
                            expected["logits_kind"] == "probabilities";
                    for (size_t row = 0; row < first->query_count; ++row)
                        for (size_t token = 0; token < logit_width; ++token) {
                            double value =
                                    first->token_logits[row * logit_width +
                                                        token];
                            if (probabilities)
                                value = 1. / (1. + std::exp(-value));
                            const float truth_value =
                                    source_logits_raw[row * source_logit_width +
                                                      token];
                            require(std::isfinite(truth_value),
                                    "non-finite active reference logit");
                            maximum = std::max(maximum,
                                               std::abs(value - truth_value));
                        }
                    report["raw_logit_max_abs"] = maximum;
                }
            }
            report["model_sha256"] = model_hash;
            report["family"] = aicore_grounding_context_family(context.get());
            report["device"] = aicore_grounding_context_device(context.get());
            report["image_width"] = rgb.width();
            report["image_height"] = rgb.height();
            report["contracts"] = verify_contracts;
            const QString path = QString::fromStdString(output);
            write(path + ".boxes.f32",
                  reinterpret_cast<const char*>(first->boxes_cxcywh),
                  900 * 4 * sizeof(float));
            write(path + ".logits.f32",
                  reinterpret_cast<const char*>(first->token_logits),
                  900 * logit_width * sizeof(float));
            const auto json =
                    QJsonDocument(report).toJson(QJsonDocument::Indented);
            write(path, json.constData(), json.size());
            std::cout << json.constData();
        };
        if (proposing)
            run(proposal_request);
        else
            run(request);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
