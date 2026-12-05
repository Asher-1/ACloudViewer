// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Generic convolution lowering must not silently quantize YOLO F32 models to
// F16.
#include <gtest/gtest.h>

#include <QTemporaryDir>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include "tasks/yolo/yolo_graph.hpp"

namespace {

const char* device = "cpu";

void run(bool depthwise, const char* device, int size) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const auto path = temp.filePath("f32-conv.gguf").toStdString();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weight_owner(
            ggml_init({1024 * 1024, nullptr, false}), &ggml_free);
    auto* weights = weight_owner.get();
    ASSERT_TRUE(weights);
    const int output_channels = depthwise ? 3 : size == 1 ? 1 : 16;
    ggml_tensor* kernel =
            ggml_new_tensor_4d(weights, GGML_TYPE_F32, size, size,
                               depthwise ? 1 : 3, output_channels);
    ggml_set_name(kernel, "op.0.w");
    std::vector<float> coefficients(ggml_nelements(kernel));
    for (size_t i = 0; i < coefficients.size(); ++i)
        coefficients[i] = float((int(i * 29 % 127) - 63) / 97.0);
    std::copy(coefficients.begin(), coefficients.end(),
              static_cast<float*>(kernel->data));
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file_owner(
            gguf_init_empty(), &gguf_free);
    auto* file = file_owner.get();
    ASSERT_TRUE(file);
    gguf_set_val_str(file, "yolo.task", "classify");
    gguf_set_val_str(file, "yolo.dtype", "f32");
    gguf_set_val_u32(file, "yolo.nc", 1);
    gguf_set_val_u32(file, "yolo.imgsz", 32);
    gguf_set_val_u32(file, "yolo.op_graph_version", 1);
    gguf_set_val_u32(file, "yolo.op.count", 2);
    gguf_set_val_str(file, "op.0.type", depthwise ? "dwconv" : "conv");
    gguf_set_val_str(file, "op.1.type", "classify");
    const int32_t input = -1, tail = 0;
    gguf_set_arr_data(file, "op.0.inputs", GGUF_TYPE_INT32, &input, 1);
    gguf_set_arr_data(file, "op.1.inputs", GGUF_TYPE_INT32, &tail, 1);
    const uint32_t one[] = {1, 1};
    const uint32_t sizes[] = {uint32_t(size), uint32_t(size)};
    const uint32_t padding[] = {uint32_t(size / 2), uint32_t(size / 2)};
    for (const char* key : {"op.0.s", "op.0.d"})
        gguf_set_arr_data(file, key, GGUF_TYPE_UINT32, one, 2);
    gguf_set_arr_data(file, "op.0.k", GGUF_TYPE_UINT32, sizes, 2);
    gguf_set_arr_data(file, "op.0.p", GGUF_TYPE_UINT32, padding, 2);
    gguf_add_tensor(file, kernel);
    ASSERT_TRUE(gguf_write_to_file(file, path.c_str(), false));
    file_owner.reset();
    weight_owner.reset();

    yolo::SessionOptions options;
    options.threads = 1;
    std::unique_ptr<yolo::Session, decltype(&yolo::free_session)> session(
            yolo::create_session(path, device, options), &yolo::free_session);
    ASSERT_TRUE(session);
    // Rebuild the canvas with the same weights and inputs not representable in
    // F16.
    for (int width : {32, 16, 32}) {
        SCOPED_TRACE(testing::Message() << "Canvas " << width << "x32");
        ASSERT_TRUE(yolo::session_ensure_canvas(session.get(), width, 32));
        const int plane = width * 32;
        std::vector<float> pixels(plane * 3);
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = float((int(i * 37 % 991) - 495) / 997.0);
        ASSERT_TRUE(yolo::session_run(session.get(), pixels.data()));
        ASSERT_TRUE(session->output->type == GGML_TYPE_F32);
        std::vector<float> actual(plane * output_channels);
        ggml_backend_tensor_get(session->output, actual.data(), 0,
                                actual.size() * sizeof(float));
        float error = 0;
        for (int i = 0; i < int(actual.size()); ++i) {
            // Independent analytical NCHW convolution; no ggml or production
            // helper.
            const int oc = i / plane, x = i % width, y = (i % plane) / width;
            double sum = 0;
            const int channels = depthwise ? 1 : 3;
            for (int ic = 0; ic < channels; ++ic) {
                for (int ky = 0; ky < size; ++ky) {
                    for (int kx = 0; kx < size; ++kx) {
                        const int sx = x + kx - size / 2;
                        const int sy = y + ky - size / 2;
                        if (sx < 0 || sx >= width || sy < 0 || sy >= 32)
                            continue;
                        const int channel = depthwise ? oc : ic;
                        const size_t wi =
                                ((oc * channels + ic) * size + ky) * size + kx;
                        sum += double(pixels[channel * plane + sy * width +
                                             sx]) *
                               coefficients[wi];
                    }
                }
            }
            const float expected = float(sum);
            error = std::max(error, std::abs(actual[i] - expected));
        }
        std::printf("F32 %s k=%d canvas=%dx32 max_error=%.9g\n",
                    depthwise ? "depthwise" : "convolution", size, width,
                    error);
        EXPECT_LT(error, 2e-6f);
    }
}

// F16 convolution must consume the GGUF's original F32 bias without narrowing
// before ADD. Rounding ±2048.25 to ±2048 in production lowering changes this
// analytical result from ±0.25 to 0.
void run_f16_bias(const char* device) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const auto path = temp.filePath("f16-bias.gguf").toStdString();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weight_owner(
            ggml_init({1024 * 1024, nullptr, false}), &ggml_free);
    auto* weights = weight_owner.get();
    ASSERT_TRUE(weights);
    constexpr int channels = 16;
    auto* kernel =
            ggml_new_tensor_4d(weights, GGML_TYPE_F16, 1, 1, 3, channels);
    auto* bias = ggml_new_tensor_1d(weights, GGML_TYPE_F32, channels);
    ggml_set_name(kernel, "op.0.w");
    ggml_set_name(bias, "op.0.b");
    for (int oc = 0; oc < channels; ++oc) {
        auto* values = static_cast<ggml_fp16_t*>(kernel->data) + oc * 3;
        values[0] = ggml_fp32_to_fp16(oc % 2 ? 1.0f : -1.0f);
        values[1] = values[2] = ggml_fp32_to_fp16(0.0f);
        static_cast<float*>(bias->data)[oc] = oc % 2 ? -2048.25f : 2048.25f;
    }
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file_owner(
            gguf_init_empty(), &gguf_free);
    auto* file = file_owner.get();
    ASSERT_TRUE(file);
    gguf_set_val_str(file, "yolo.task", "classify");
    gguf_set_val_str(file, "yolo.dtype", "f16");
    gguf_set_val_u32(file, "yolo.nc", channels);
    gguf_set_val_u32(file, "yolo.imgsz", 32);
    gguf_set_val_u32(file, "yolo.op_graph_version", 1);
    gguf_set_val_u32(file, "yolo.op.count", 2);
    gguf_set_val_str(file, "op.0.type", "conv");
    gguf_set_val_str(file, "op.0.act", "none");
    gguf_set_val_str(file, "op.1.type", "classify");
    const int32_t input = -1, tail = 0;
    gguf_set_arr_data(file, "op.0.inputs", GGUF_TYPE_INT32, &input, 1);
    gguf_set_arr_data(file, "op.1.inputs", GGUF_TYPE_INT32, &tail, 1);
    const uint32_t one[] = {1, 1}, zero[] = {0, 0};
    for (const char* key : {"op.0.k", "op.0.s", "op.0.d"})
        gguf_set_arr_data(file, key, GGUF_TYPE_UINT32, one, 2);
    gguf_set_arr_data(file, "op.0.p", GGUF_TYPE_UINT32, zero, 2);
    gguf_add_tensor(file, kernel);
    gguf_add_tensor(file, bias);
    ASSERT_TRUE(gguf_write_to_file(file, path.c_str(), false));
    file_owner.reset();
    weight_owner.reset();
    yolo::SessionOptions options;
    options.threads = 1;
    std::unique_ptr<yolo::Session, decltype(&yolo::free_session)> session(
            yolo::create_session(path, device, options), &yolo::free_session);
    ASSERT_TRUE(session);
    for (int width : {32, 16, 32}) {
        SCOPED_TRACE(testing::Message() << "Canvas " << width << "x32");
        ASSERT_TRUE(yolo::session_ensure_canvas(session.get(), width, 32));
        const size_t plane = width * 32;
        std::vector<float> pixels(plane * 3, 0.0f);
        std::fill_n(pixels.begin(), plane, 2048.0f);
        ASSERT_TRUE(yolo::session_run(session.get(), pixels.data()));
        std::vector<float> actual(plane * channels);
        ASSERT_TRUE(session->output->type == GGML_TYPE_F32);
        ggml_backend_tensor_get(session->output, actual.data(), 0,
                                actual.size() * sizeof(float));
        for (size_t i = 0; i < actual.size(); ++i) {
            const float expected = (i / plane) % 2 ? -0.25f : 0.25f;
            ASSERT_EQ(actual[i], expected) << "Device " << device << ", canvas "
                                           << width << "x32, index " << i;
        }
    }
}

// Fixed tensor addresses/shapes simulate reuse by a new model after context
// destruction; different owners must restage weights. This proves CUDA cache
// identity only, not real-checkpoint accuracy or performance qualification.
void run_f16_plan_owner(const char* device) {
    auto backend = yolo::init_backend_ctx(1, device);
    auto release_backend = [](yolo::BackendCtx* value) {
        yolo::free_backend_ctx(*value);
    };
    std::unique_ptr<yolo::BackendCtx, decltype(release_backend)> backend_owner(
            &backend, release_backend);
    if (!backend.is_cuda) {
        GTEST_SKIP() << "CUDA plan-owner scenario requires a CUDA backend";
    }
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
            ggml_init({1024 * 1024, nullptr, true}), &ggml_free);
    ASSERT_TRUE(context);
    constexpr int width = 16, channels = 16;
    auto* weights =
            ggml_new_tensor_4d(context.get(), GGML_TYPE_F16, 1, 1, 3, channels);
    auto* input = ggml_new_tensor_4d(context.get(), GGML_TYPE_F16, width, width,
                                     3, 1);
    auto* output = ggml_conv_2d_direct(context.get(), weights, input, 1, 1, 0,
                                       0, 1, 1);
    ASSERT_TRUE(output && output->type == GGML_TYPE_F16);
    auto* graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, output);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>
            buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend.gpu),
                   &ggml_backend_buffer_free);
    ASSERT_TRUE(buffer);
    std::vector<ggml_fp16_t> pixels(width * width * 3, ggml_fp32_to_fp16(1.0f));
    ggml_backend_tensor_set(input, pixels.data(), 0,
                            pixels.size() * sizeof(ggml_fp16_t));
    std::vector<ggml_fp16_t> coefficients(channels * 3),
            actual(width * width * channels);
    for (uint64_t owner : {uint64_t(101), uint64_t(102), uint64_t(103)}) {
        const float weight = owner == 101 ? 1.0f : owner == 102 ? 2.0f : -1.0f;
        std::fill(coefficients.begin(), coefficients.end(),
                  ggml_fp32_to_fp16(weight));
        ggml_backend_tensor_set(weights, coefficients.data(), 0,
                                coefficients.size() * sizeof(ggml_fp16_t));
        std::memcpy(&output->op_params[8], &owner, sizeof(owner));
        ASSERT_EQ(ggml_backend_graph_compute(backend.gpu, graph),
                  GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend.gpu);
        ggml_backend_tensor_get(output, actual.data(), 0,
                                actual.size() * sizeof(ggml_fp16_t));
        for (const auto value : actual) {
            const float expected = 3.0f * weight;
            ASSERT_EQ(ggml_fp16_to_fp32(value), expected)
                    << "Plan owner " << owner;
        }
    }
    buffer.reset();
    context.reset();
}

TEST(YoloConvolution, PreservesShuffledChannelAttention) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const auto path = temp.filePath("channel-attention.gguf").toStdString();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(
            ggml_init({1024 * 1024, nullptr, false}), &ggml_free);
    ASSERT_TRUE(weights);
    auto* kernel = ggml_new_tensor_4d(weights.get(), GGML_TYPE_F32, 1, 1, 3, 6);
    ggml_set_name(kernel, "op.0.w");
    auto* coefficients = static_cast<float*>(kernel->data);
    std::fill_n(coefficients, 18, 0.f);
    for (int oc = 0; oc < 6; ++oc) coefficients[oc * 3 + oc % 3] = 1.f;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(),
                                                             &gguf_free);
    ASSERT_TRUE(file);
    gguf_set_val_str(file.get(), "yolo.task", "classify");
    gguf_set_val_str(file.get(), "yolo.dtype", "f32");
    gguf_set_val_u32(file.get(), "yolo.nc", 6);
    gguf_set_val_u32(file.get(), "yolo.imgsz", 32);
    gguf_set_val_u32(file.get(), "yolo.op_graph_version", 1);
    gguf_set_val_u32(file.get(), "yolo.op.count", 6);
    const char* types[] = {"conv", "channel_shuffle", "hard_sigmoid", "avgpool",
                           "mul",  "classify"};
    const int32_t inputs[] = {-1, 0, 1, 2, 1, 4};
    for (int i = 0; i < 6; ++i) {
        const auto prefix = "op." + std::to_string(i);
        gguf_set_val_str(file.get(), (prefix + ".type").c_str(), types[i]);
        gguf_set_arr_data(file.get(), (prefix + ".inputs").c_str(),
                          GGUF_TYPE_INT32, &inputs[i], 1);
    }
    const int32_t attention_inputs[] = {1, 3};
    gguf_set_arr_data(file.get(), "op.4.inputs", GGUF_TYPE_INT32,
                      attention_inputs, 2);
    const uint32_t one[] = {1, 1}, zero[] = {0, 0};
    for (const char* key : {"op.0.s", "op.0.d", "op.0.k"})
        gguf_set_arr_data(file.get(), key, GGUF_TYPE_UINT32, one, 2);
    gguf_set_arr_data(file.get(), "op.0.p", GGUF_TYPE_UINT32, zero, 2);
    gguf_set_val_u32(file.get(), "op.1.groups", 2);
    gguf_set_val_f32(file.get(), "op.2.alpha", 1.f / 6.f);
    gguf_set_val_f32(file.get(), "op.2.beta", .5f);
    gguf_add_tensor(file.get(), kernel);
    ASSERT_TRUE(gguf_write_to_file(file.get(), path.c_str(), false));
    file.reset();
    weights.reset();
    yolo::SessionOptions options;
    options.threads = 1;
    std::unique_ptr<yolo::Session, decltype(&yolo::free_session)> session(
            yolo::create_session(path, device, options), &yolo::free_session);
    ASSERT_TRUE(session);
    for (int width : {32, 16, 32}) {
        SCOPED_TRACE(testing::Message() << "Canvas " << width << "x32");
        ASSERT_TRUE(yolo::session_ensure_canvas(session.get(), width, 32));
        const int plane = width * 32;
        std::vector<float> pixels(plane * 3);
        for (int c = 0; c < 3; ++c)
            for (int p = 0; p < plane; ++p)
                pixels[c * plane + p] = ((p * 13 + c * 17) % 9 - 4) * 1.5f;
        ASSERT_TRUE(yolo::session_run(session.get(), pixels.data()));
        std::vector<float> actual(plane * 6);
        ASSERT_EQ(ggml_nelements(session->output), actual.size());
        ggml_backend_tensor_get(session->output, actual.data(), 0,
                                actual.size() * sizeof(float));
        // RGBRGB shuffled in two groups becomes RRGGBB. The independent
        // expression also checks both saturation limits and spatial broadcast.
        for (int c = 0; c < 6; ++c) {
            double gain = 0;
            for (int p = 0; p < plane; ++p)
                gain += std::clamp(double(pixels[(c / 2) * plane + p]) / 6 + .5,
                                   0., 1.);
            gain /= plane;
            for (int p = 0; p < plane; ++p)
                ASSERT_NEAR(actual[c * plane + p],
                            pixels[(c / 2) * plane + p] * gain, 2e-6);
        }
    }
}

TEST(YoloOperators, RetainsFrozenWorldGuidesAcrossCanvasRebuilds) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const auto path = temp.filePath("frozen-world.gguf").toStdString();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(
            ggml_init({1024 * 1024, nullptr, false}), &ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(),
                                                             &gguf_free);
    ASSERT_TRUE(weights && file);
    auto* guide = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 3, 2);
    ggml_set_name(guide, "op.1.guide");
    const float vocabulary[] = {1.f, 2.f, 3.f, -1.f, -2.f, -3.f};
    std::copy_n(vocabulary, 6, static_cast<float*>(guide->data));
    gguf_add_tensor(file.get(), guide);
    auto* bias = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 3);
    ggml_set_name(bias, "op.1.bias");
    const float biases[] = {.1f, -.2f, .3f};
    std::copy_n(biases, 3, static_cast<float*>(bias->data));
    gguf_add_tensor(file.get(), bias);
    gguf_set_val_str(file.get(), "yolo.task", "classify");
    gguf_set_val_str(file.get(), "yolo.dtype", "f32");
    gguf_set_val_u32(file.get(), "yolo.nc", 3);
    gguf_set_val_u32(file.get(), "yolo.imgsz", 32);
    gguf_set_val_u32(file.get(), "yolo.op_graph_version", 1);
    gguf_set_val_u32(file.get(), "yolo.op.count", 3);
    gguf_set_val_str(file.get(), "op.0.type", "scale_bias");
    gguf_set_val_f32(file.get(), "op.0.gain", 1.f);
    gguf_set_val_f32(file.get(), "op.0.bias", 0.f);
    gguf_set_val_str(file.get(), "op.1.type", "max_sigmoid_attn");
    gguf_set_val_u32(file.get(), "op.1.nh", 3);
    gguf_set_val_u32(file.get(), "op.1.hc", 1);
    gguf_set_val_f32(file.get(), "op.1.guide_divisor", 2.f);
    gguf_set_val_str(file.get(), "op.2.type", "classify");
    const int32_t input = -1, sources[] = {0, 0}, tail = 1;
    gguf_set_arr_data(file.get(), "op.0.inputs", GGUF_TYPE_INT32, &input, 1);
    gguf_set_arr_data(file.get(), "op.1.inputs", GGUF_TYPE_INT32, sources, 2);
    gguf_set_arr_data(file.get(), "op.2.inputs", GGUF_TYPE_INT32, &tail, 1);
    ASSERT_TRUE(gguf_write_to_file(file.get(), path.c_str(), false));
    file.reset();
    weights.reset();
    yolo::SessionOptions options;
    options.threads = 1;
    std::unique_ptr<yolo::Session, decltype(&yolo::free_session)> session(
            yolo::create_session(path, device, options), &yolo::free_session);
    ASSERT_TRUE(session);
    ASSERT_FALSE(session->model.has_text_input);
    ASSERT_EQ(session->text_input, nullptr);
    ASSERT_FALSE(yolo::session_set_text(session.get(), vocabulary));
    for (int width : {7, 11, 7}) {
        SCOPED_TRACE(testing::Message() << device << ", width=" << width);
        constexpr int height = 3;
        const int count = width * height;
        std::vector<float> pixels(count * 3);
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = float(int(i * 13 % 43) - 21) / 11.f;
        ASSERT_TRUE(yolo::session_ensure_canvas(session.get(), width, height));
        ASSERT_TRUE(yolo::session_run(session.get(), pixels.data()));
        std::vector<float> actual(pixels.size());
        ASSERT_EQ(ggml_nelements(session->output), actual.size());
        ggml_backend_tensor_get(session->output, actual.data(), 0,
                                actual.size() * sizeof(float));
        // Independent scalar attention equations: maximum over two class
        // guides, the source divisor, per-head bias, sigmoid and projection.
        for (int c = 0; c < 3; ++c) {
            for (int i = 0; i < count; ++i) {
                const float value = pixels[c * count + i];
                const float logit =
                        std::abs(value * float(c + 1)) / 2.f + biases[c];
                const float expected = value / (1.f + std::exp(-logit));
                ASSERT_NEAR(actual[c * count + i], expected, 2e-6f);
            }
        }
        ASSERT_TRUE(yolo::session_release_host_weights(session.get()));
    }
}

TEST(YoloOperators, PreservesHypergraphDistanceBoundaryAndEmptyDegrees) {
    constexpr float power = .4999997615814209f;
    ASSERT_LT(std::pow(64.f, power), 8.f);
    ASSERT_EQ(std::sqrt(64.f), 8.f);
    for (float threshold : {8.f, 0.f}) {
        QTemporaryDir temp;
        ASSERT_TRUE(temp.isValid());
        const auto path = temp.filePath("hypergraph.gguf").toStdString();
        std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(
                ggml_init({1024 * 1024, nullptr, false}), &ggml_free);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
                gguf_init_empty(), &gguf_free);
        ASSERT_TRUE(weights && file);
        const float matrix[] = {1.f, 0.f, 0.f, .5f, 1.f, 0.f, 0.f, 0.f, 1.f};
        auto* fc = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 3, 3);
        ggml_set_name(fc, "op.0.fc_w");
        std::copy_n(matrix, 9, static_cast<float*>(fc->data));
        gguf_add_tensor(file.get(), fc);
        for (const char* suffix :
             {"fc_b", "bn_w", "bn_b", "bn_mean", "bn_var"}) {
            auto* tensor = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 3);
            const std::string name = std::string("op.0.") + suffix;
            ggml_set_name(tensor, name.c_str());
            const float value = std::strcmp(suffix, "bn_w") == 0 ? 1.f : 0.f;
            std::fill_n(static_cast<float*>(tensor->data), 3, value);
            gguf_add_tensor(file.get(), tensor);
        }
        gguf_set_val_str(file.get(), "yolo.task", "classify");
        gguf_set_val_str(file.get(), "yolo.dtype", "f32");
        gguf_set_val_u32(file.get(), "yolo.nc", 3);
        gguf_set_val_u32(file.get(), "yolo.imgsz", 32);
        gguf_set_val_u32(file.get(), "yolo.op_graph_version", 1);
        gguf_set_val_u32(file.get(), "yolo.op.count", 2);
        gguf_set_val_str(file.get(), "op.0.type", "hypergraph");
        gguf_set_val_str(file.get(), "op.1.type", "classify");
        gguf_set_val_f32(file.get(), "op.0.distance_power", power);
        gguf_set_val_f32(file.get(), "op.0.threshold", threshold);
        gguf_set_val_f32(file.get(), "op.0.epsilon", 1.f);
        const int32_t input = -1, tail = 0;
        gguf_set_arr_data(file.get(), "op.0.inputs", GGUF_TYPE_INT32, &input,
                          1);
        gguf_set_arr_data(file.get(), "op.1.inputs", GGUF_TYPE_INT32, &tail, 1);
        ASSERT_TRUE(gguf_write_to_file(file.get(), path.c_str(), false));
        file.reset();
        weights.reset();
        yolo::SessionOptions options;
        options.threads = 1;
        std::unique_ptr<yolo::Session, decltype(&yolo::free_session)> session(
                yolo::create_session(path, device, options),
                &yolo::free_session);
        ASSERT_TRUE(session);
        for (int width : {17, 32, 17}) {
            SCOPED_TRACE(testing::Message() << device << ", width=" << width
                                            << ", threshold=" << threshold);
            constexpr int height = 3;
            const int count = width * height;
            std::vector<float> pixels(count * 3, 0.f);
            pixels[0] = 8.f;
            pixels[1] = 16.f;
            ASSERT_TRUE(
                    yolo::session_ensure_canvas(session.get(), width, height));
            ASSERT_TRUE(yolo::session_run(session.get(), pixels.data()));
            // Independent scalar source equations. O(N^2 C) is deliberate:
            // this small fixture checks both normalized message passes,
            // the source's strict distance boundary, and a partial block.
            std::vector<float> incidence(count * count), degree(count, 0.f);
            for (int i = 0; i < count; ++i) {
                for (int j = 0; j < count; ++j) {
                    float squared = 0;
                    for (int c = 0; c < 3; ++c) {
                        const float d =
                                pixels[c * count + i] - pixels[c * count + j];
                        squared += d * d;
                    }
                    const float edge = std::pow(squared, power) < threshold;
                    incidence[i * count + j] = edge;
                    degree[i] += edge;
                }
            }
            std::vector<float> features(count * 3, 0.f);
            for (int c = 0; c < 3; ++c)
                for (int i = 0; i < count; ++i)
                    for (int k = 0; k < 3; ++k)
                        features[c * count + i] +=
                                matrix[c * 3 + k] * pixels[k * count + i];
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<float> next(count * 3, 0.f);
                for (int c = 0; c < 3; ++c) {
                    for (int i = 0; i < count; ++i) {
                        double sum = 0;
                        for (int j = 0; j < count; ++j)
                            sum += incidence[i * count + j] *
                                   features[c * count + j];
                        next[c * count + i] =
                                float(sum) *
                                (degree[i] ? 1.f / degree[i] : 0.f);
                    }
                }
                features.swap(next);
            }
            std::vector<float> actual(count * 3);
            ASSERT_EQ(ggml_nelements(session->output), actual.size());
            ggml_backend_tensor_get(session->output, actual.data(), 0,
                                    actual.size() * sizeof(float));
            for (size_t i = 0; i < actual.size(); ++i) {
                const float residual = features[i] + pixels[i];
                const float expected = residual / (1.f + std::exp(-residual));
                ASSERT_NEAR(actual[i], expected, 2e-5f) << "Index " << i;
            }
        }
    }
}

TEST(YoloConvolution, PreservesF32BiasWithF16Weights) {
    ASSERT_NO_FATAL_FAILURE(run_f16_bias(device));
}

TEST(YoloConvolution, RestagesCudaPlansForDistinctModelOwners) {
    ASSERT_NO_FATAL_FAILURE(run_f16_plan_owner(device));
}

TEST(YoloConvolution, PreservesF32PointwiseConvolution) {
    ASSERT_NO_FATAL_FAILURE(run(false, device, 1));
}

TEST(YoloConvolution, PreservesF32SpatialConvolution) {
    ASSERT_NO_FATAL_FAILURE(run(false, device, 3));
}

TEST(YoloConvolution, PreservesF32PointwiseDepthwiseConvolution) {
    ASSERT_NO_FATAL_FAILURE(run(true, device, 1));
}

TEST(YoloConvolution, PreservesF32SpatialDepthwiseConvolution) {
    ASSERT_NO_FATAL_FAILURE(run(true, device, 3));
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    if (argc > 1) device = argv[1];
    return RUN_ALL_TESTS();
}
