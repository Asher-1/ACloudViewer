// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QCoreApplication>
#include <QCryptographicHash>
#include <QFile>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "aicore/runtime_capi.h"
#include "aicore/vision_language_capi.h"

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
using Context = std::unique_ptr<aicore_vision_language_ctx,
                                decltype(&aicore_vision_language_free)>;
using Result = std::unique_ptr<aicore_vision_language_result,
                               decltype(&aicore_vision_language_result_free)>;

QString file_hash(const std::string& path) {
    QFile file(QString::fromStdString(path));
    require(file.open(QIODevice::ReadOnly), "cannot read pinned file: " + path);
    QCryptographicHash hash(QCryptographicHash::Sha256);
    require(hash.addData(&file), "cannot hash pinned file: " + path);
    return QString::fromLatin1(hash.result().toHex());
}

QJsonObject prediction(const aicore_vision_language_result& result) {
    QJsonObject value;
    value["text"] = QString::fromUtf8(result.text);
    value["raw_text"] = QString::fromUtf8(result.raw_text);
    QJsonArray tokens, regions;
    for (size_t index = 0; index < result.token_count; ++index)
        tokens.append(result.token_ids[index]);
    for (size_t index = 0; index < result.region_count; ++index) {
        const auto& region = result.regions[index];
        QJsonObject item;
        item["geometry"] = int(region.geometry);
        item["group"] = int(region.group_index);
        item["label"] = QString::fromUtf8(region.label);
        QJsonArray points;
        for (size_t p = 0; p < region.point_count; ++p) {
            require(std::isfinite(region.points[p].x) &&
                            std::isfinite(region.points[p].y),
                    "non-finite region coordinate");
            QJsonArray pair;
            pair.append(region.points[p].x);
            pair.append(region.points[p].y);
            points.append(pair);
        }
        item["points"] = points;
        regions.append(item);
    }
    value["tokens"] = tokens;
    value["regions"] = regions;
    return value;
}

Result infer(aicore_vision_language_ctx* ctx,
             const aicore_image_view& image,
             const aicore_vision_language_request& request) {
    aicore_vision_language_result* raw = nullptr;
    const int rc =
            aicore_vision_language_infer_image(ctx, &image, &request, &raw);
    require(rc == 0 && raw, std::string("inference failed: ") +
                                    aicore_vision_language_last_error(ctx));
    Result result(raw, aicore_vision_language_result_free);
    require(raw->struct_size == sizeof(*raw) &&
                    raw->abi_version == AICORE_VISION_LANGUAGE_ABI_VERSION,
            "invalid result header");
    aicore_pipeline_timings timings{};
    require(aicore_vision_language_last_pipeline_timings(ctx, &timings) == 0,
            "successful inference has no timings");
    require(timings.valid_fields ==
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

void contracts(aicore_vision_language_ctx* ctx,
               const aicore_vision_language_options& options,
               const QImage& rgb,
               const aicore_vision_language_request& request,
               const QJsonObject& expected) {
    aicore_image_view view{rgb.constBits(), rgb.width(), rgb.height(),
                           size_t(rgb.bytesPerLine()), AICORE_IMAGE_RGB8};
    // Retain the exact source pixels while exercising a deliberately padded
    // row.
    const size_t stride = size_t(rgb.width()) * 3 + 17;
    std::vector<uint8_t> padded(stride * rgb.height(), 0xa5);
    for (int row = 0; row < rgb.height(); ++row)
        std::memcpy(padded.data() + row * stride, rgb.constScanLine(row),
                    size_t(rgb.width()) * 3);
    view.data = padded.data();
    view.row_stride_bytes = stride;
    require(prediction(*infer(ctx, view, request)) == expected,
            "padded RGB input changed the prediction");
    for (auto format :
         {AICORE_IMAGE_BGR8, AICORE_IMAGE_RGBA8, AICORE_IMAGE_BGRA8}) {
        const int channels = format == AICORE_IMAGE_BGR8 ? 3 : 4;
        const size_t row_bytes = size_t(rgb.width()) * channels + 13;
        std::vector<uint8_t> pixels(row_bytes * rgb.height(), 0xd3);
        for (int y = 0; y < rgb.height(); ++y)
            for (int x = 0; x < rgb.width(); ++x) {
                const auto* source = rgb.constScanLine(y) + x * 3;
                auto* target = pixels.data() + y * row_bytes + x * channels;
                const bool bgr = format != AICORE_IMAGE_RGBA8;
                target[0] = source[bgr ? 2 : 0];
                target[1] = source[1];
                target[2] = source[bgr ? 0 : 2];
                if (channels == 4) target[3] = uint8_t(x + y);
            }
        aicore_image_view color{pixels.data(), rgb.width(), rgb.height(),
                                row_bytes, format};
        require(prediction(*infer(ctx, color, request)) == expected,
                "BGR/RGBA/BGRA input changed the prediction");
    }
    const size_t gray_stride = size_t(rgb.width()) + 11;
    std::vector<uint8_t> gray(gray_stride * rgb.height(), 0xa5);
    QImage expanded(rgb.size(), QImage::Format_RGB888);
    for (int y = 0; y < rgb.height(); ++y)
        for (int x = 0; x < rgb.width(); ++x) {
            const uint8_t value = rgb.constScanLine(y)[x * 3];
            gray[y * gray_stride + x] = value;
            auto* pixel = expanded.scanLine(y) + x * 3;
            pixel[0] = pixel[1] = pixel[2] = value;
        }
    const aicore_image_view gray_view{gray.data(), rgb.width(), rgb.height(),
                                      gray_stride, AICORE_IMAGE_GRAY8};
    const aicore_image_view expanded_view{
            expanded.constBits(), expanded.width(), expanded.height(),
            size_t(expanded.bytesPerLine()), AICORE_IMAGE_RGB8};
    require(prediction(*infer(ctx, gray_view, request)) ==
                    prediction(*infer(ctx, expanded_view, request)),
            "padded GRAY input differs from its RGB expansion");
    for (int mode = 0; mode < 9; ++mode) {
        auto invalid = request;
        auto bad_image = view;
        if (mode == 0) invalid.struct_size -= 1;
        if (mode == 1) invalid.abi_version += 1;
        if (mode == 2) invalid.num_beams = 0;
        if (mode == 3) invalid.max_new_tokens = 0;
        if (mode == 4) invalid.task = "<UNKNOWN>";
        if (mode == 5) bad_image.row_stride_bytes = 1;
        if (mode == 6) bad_image.data = nullptr;
        if (mode == 7) {
            invalid.task = "<OPEN_VOCABULARY_DETECTION>";
            invalid.text_input = "";
            invalid.has_region = 0;
        }
        if (mode == 8) {
            invalid.task = "<REGION_TO_CATEGORY>";
            invalid.has_region = 0;
        }
        auto* rejected = reinterpret_cast<aicore_vision_language_result*>(1);
        require(aicore_vision_language_infer_image(ctx, &bad_image, &invalid,
                                                   &rejected) == -1 &&
                        !rejected,
                "invalid inference did not clear its result");
        aicore_pipeline_timings timings{};
        require(aicore_vision_language_last_pipeline_timings(ctx, &timings) ==
                        -1,
                "failed inference retained previous timing fields");
    }
    auto* token = aicore_cancel_token_new();
    require(token != nullptr, "cannot create cancellation token");
    aicore_cancel_token_request(token);
    aicore_cancel_scope_begin(token);
    auto* cancelled = reinterpret_cast<aicore_vision_language_result*>(1);
    const int rc = aicore_vision_language_infer_image(ctx, &view, &request,
                                                      &cancelled);
    aicore_cancel_scope_end(token);
    aicore_cancel_token_free(token);
    require(rc == 1 && !cancelled,
            "cooperative cancellation did not clear the result");
    Context peer(aicore_vision_language_create(&options),
                 aicore_vision_language_free);
    require(peer && aicore_vision_language_ready(peer.get()),
            "cannot create peer context");
    aicore_vision_language_shutdown();
    auto retained = infer(peer.get(), view, request);
    peer.reset();
    require(prediction(*retained) == expected,
            "result did not survive context release");
    aicore_vision_language_shutdown();
    require(prediction(*infer(ctx, view, request)) == expected,
            "cancellation/peer release/shutdown invalidated the live context");
}
}  // namespace

int main(int argc, char** argv) {
    QCoreApplication application(argc, argv);
    try {
        std::string model, image_path, device = "cpu", output, text;
        std::string reference, reference_case, reference_sha, model_sha;
        auto request = aicore_vision_language_default_request();
        std::string task = request.task;
        int repeats = 2, warmups = 0, threads = 4;
        bool verify_contracts = false;
        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument == "--contracts") {
                verify_contracts = true;
                continue;
            }
            require(index + 1 < argc, "missing argument value: " + argument);
            const std::string value = argv[++index];
            if (argument == "--model")
                model = value;
            else if (argument == "--image")
                image_path = value;
            else if (argument == "--device")
                device = value;
            else if (argument == "--output")
                output = value;
            else if (argument == "--task")
                task = value;
            else if (argument == "--text")
                text = value;
            else if (argument == "--reference")
                reference = value;
            else if (argument == "--reference-case")
                reference_case = value;
            else if (argument == "--reference-sha256")
                reference_sha = value;
            else if (argument == "--model-sha256")
                model_sha = value;
            else if (argument == "--max-new-tokens")
                request.max_new_tokens = std::stoi(value);
            else if (argument == "--beams")
                request.num_beams = std::stoi(value);
            else if (argument == "--repeat")
                repeats = std::stoi(value);
            else if (argument == "--warmups")
                warmups = std::stoi(value);
            else if (argument == "--threads")
                threads = std::stoi(value);
            else if (argument == "--region") {
                request.has_region = 1;
                request.region[0] = std::stof(value);
                require(index + 3 < argc, "expected four region coordinates");
                for (int coordinate = 1; coordinate < 4; ++coordinate)
                    request.region[coordinate] = std::stof(argv[++index]);
            } else
                throw std::runtime_error("unknown argument: " + argument);
        }
        require(!model.empty() && !image_path.empty() && !output.empty() &&
                        repeats > 0 && warmups >= 0,
                "expected --model --image --output and valid sampling options");
        request.task = task.c_str();
        request.text_input = text.c_str();
        const auto image_hash = file_hash(image_path);
        QJsonObject expected;
        require(reference.empty() == reference_case.empty() &&
                        reference.empty() == reference_sha.empty(),
                "reference path, case and SHA-256 must be supplied together");
        if (!reference.empty()) {
            require(reference_sha.size() == 64 &&
                            file_hash(reference) ==
                                    QString::fromStdString(reference_sha),
                    "reference SHA-256 mismatch");
            QFile source(QString::fromStdString(reference));
            require(source.open(QIODevice::ReadOnly), "cannot read reference");
            const auto fixture = QJsonDocument::fromJson(source.readAll());
            require(fixture.isObject() &&
                            fixture.object()["schema"].toInt() == 1,
                    "invalid Florence reference schema");
            const auto item =
                    fixture.object()["cases"]
                            .toObject()[QString::fromStdString(reference_case)]
                            .toObject();
            const auto conditions = item["request"].toObject();
            expected = item["reference"].toObject();
            QJsonArray region;
            if (request.has_region)
                for (float coordinate : request.region)
                    region.append(coordinate);
            require(!expected.isEmpty() &&
                            expected["image_sha256"].toString() == image_hash &&
                            conditions["task"].toString() ==
                                    QString::fromStdString(task) &&
                            conditions["text"].toString() ==
                                    QString::fromStdString(text) &&
                            conditions["region"].toArray() == region &&
                            expected["max_new_tokens"].toInt() ==
                                    request.max_new_tokens &&
                            expected["num_beams"].toInt() == request.num_beams,
                    "reference case, image or request does not match");
        }
        const auto model_hash = file_hash(model);
        if (!model_sha.empty())
            require(model_sha.size() == 64 &&
                            model_hash == QString::fromStdString(model_sha),
                    "model SHA-256 mismatch");
        QImage rgb = QImage(QString::fromStdString(image_path))
                             .convertToFormat(QImage::Format_RGB888);
        require(!rgb.isNull(), "cannot decode the probe image");
        auto options = aicore_vision_language_default_options();
        options.model_path = model.c_str();
        options.device = device.c_str();
        options.threads = threads;
        Context ctx(aicore_vision_language_create(&options),
                    aicore_vision_language_free);
        require(ctx && aicore_vision_language_ready(ctx.get()),
                aicore_vision_language_last_error(ctx.get()));
        aicore_image_view view{rgb.constBits(), rgb.width(), rgb.height(),
                               size_t(rgb.bytesPerLine()), AICORE_IMAGE_RGB8};
        QJsonObject first;
        QJsonArray timings;
        std::vector<double> elapsed;
        for (int index = 0; index < warmups + repeats; ++index) {
            auto result = infer(ctx.get(), view, request);
            auto current = prediction(*result);
            if (!index) first = current;
            require(first == current, "repeated inference is unstable");
            if (index < warmups) continue;
            QJsonObject timing;
            timing["preprocess_ms"] = result->timings.preprocess_ms;
            timing["inference_ms"] = result->timings.inference_ms;
            timing["postprocess_ms"] = result->timings.postprocess_ms;
            timing["e2e_ms"] = result->timings.e2e_ms;
            timings.append(timing);
            elapsed.push_back(result->timings.e2e_ms);
        }
        if (verify_contracts)
            contracts(ctx.get(), options, rgb, request, first);
        first["output_sha256"] = QString::fromLatin1(
                QCryptographicHash::hash(
                        QJsonDocument(first).toJson(QJsonDocument::Compact),
                        QCryptographicHash::Sha256)
                        .toHex());
        bool source_equal = true;
        if (!expected.isEmpty()) {
            for (const auto* key : {"tokens", "raw_text", "text", "regions"}) {
                const bool equal = first[key] == expected[key];
                first[QString::fromLatin1(key) + "_equal"] = int(equal);
                source_equal = source_equal && equal;
            }
            first["reference_sha256"] = QString::fromStdString(reference_sha);
            first["reference_case"] = QString::fromStdString(reference_case);
        }
        std::sort(elapsed.begin(), elapsed.end());
        for (double quantile : {0.5, 0.95}) {
            const double position = quantile * (elapsed.size() - 1);
            const auto lower = size_t(std::floor(position));
            const auto upper = size_t(std::ceil(position));
            first[quantile == 0.5 ? "e2e_p50_ms" : "e2e_p95_ms"] =
                    elapsed[lower] +
                    (elapsed[upper] - elapsed[lower]) * (position - lower);
        }
        first["model_sha256"] = model_hash;
        first["image_sha256"] = image_hash;
        first["device"] = QString::fromUtf8(
                aicore_vision_language_context_device(ctx.get()));
        first["task"] = QString::fromStdString(task);
        first["timings"] = timings;
        first["contracts_checked"] = verify_contracts;
        QFile file(QString::fromStdString(output));
        require(file.open(QIODevice::WriteOnly), "cannot open probe output");
        const auto json = QJsonDocument(first).toJson();
        require(file.write(json) == json.size(), "cannot write probe output");
        std::cout << json.constData();
        require(source_equal, "prediction differs from the pinned upstream");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
