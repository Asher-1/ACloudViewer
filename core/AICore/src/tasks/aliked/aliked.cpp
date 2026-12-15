// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/aliked/include/lightglue/aliked.h"

#include <ggml-backend.h>
#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>

#include "common/gguf_file_io.hpp"
#include "tasks/aliked/aliked_common.hpp"
#include "tasks/aliked/aliked_gpu_ops.hpp"
#include "tasks/aliked/aliked_stage_bench.hpp"
#include "tasks/aliked/backend.h"
#include "tasks/aliked/deform_conv.hpp"
#include "tasks/aliked/ggml_cnn.hpp"
#include "tasks/aliked/ggml_gpu_ops.hpp"
#include "tasks/aliked/gpu_pipeline.hpp"
#include "tasks/aliked/gpu_pipeline_cache.hpp"
#include "tasks/aliked/gpu_postprocess.hpp"
#include "tasks/aliked/gpu_sync.hpp"
#include "tasks/aliked/gpu_tensor.hpp"
#include "tasks/aliked/model_weights.hpp"
#include "tasks/aliked/score_debug.hpp"

#if defined(AICORE_VULKAN_ALIKED)
#include "tasks/aliked/vulkan/vulkan_aliked_dispatch.hpp"

#endif
#include "tasks/aliked/postprocess.hpp"
#include "tasks/aliked/tensor_ops.hpp"

namespace lightglue {
namespace {

using namespace aliked_internal;

struct InputPadder {
    int32_t pad_left = 0;
    int32_t pad_right = 0;
    int32_t pad_top = 0;
    int32_t pad_bottom = 0;
    int32_t padded_h = 0;
    int32_t padded_w = 0;

    explicit InputPadder(int32_t h, int32_t w, int32_t divisor) {
        const int32_t pad_h = ((h + divisor - 1) / divisor) * divisor - h;
        const int32_t pad_w = ((w + divisor - 1) / divisor) * divisor - w;
        pad_left = pad_w / 2;
        pad_right = pad_w - pad_left;
        pad_top = pad_h / 2;
        pad_bottom = pad_h - pad_top;
        padded_h = h + pad_h;
        padded_w = w + pad_w;
    }

    std::vector<float> Pad(const std::vector<float> &input,
                           int32_t c,
                           int32_t h,
                           int32_t w) const {
        std::vector<float> output(static_cast<size_t>(c) * padded_h * padded_w,
                                  0.0f);
        for (int32_t ch = 0; ch < c; ++ch) {
            for (int32_t y = 0; y < padded_h; ++y) {
                const int32_t src_y = std::min(std::max(y - pad_top, 0), h - 1);
                for (int32_t x = 0; x < padded_w; ++x) {
                    const int32_t src_x =
                            std::min(std::max(x - pad_left, 0), w - 1);
                    output[static_cast<size_t>(ch) * padded_h * padded_w +
                           y * padded_w + x] =
                            input[static_cast<size_t>(ch) * h * w + src_y * w +
                                  src_x];
                }
            }
        }
        return output;
    }

    void Unpad(std::vector<float> *tensor,
               int32_t c,
               int32_t orig_h,
               int32_t orig_w) const {
        std::vector<float> cropped(static_cast<size_t>(c) * orig_h * orig_w,
                                   0.0f);
        for (int32_t ch = 0; ch < c; ++ch) {
            for (int32_t y = 0; y < orig_h; ++y) {
                for (int32_t x = 0; x < orig_w; ++x) {
                    cropped[static_cast<size_t>(ch) * orig_h * orig_w +
                            y * orig_w + x] =
                            (*tensor)[static_cast<size_t>(ch) * padded_h *
                                              padded_w +
                                      (y + pad_top) * padded_w +
                                      (x + pad_left)];
                }
            }
        }
        *tensor = std::move(cropped);
    }
};

void ResizeLongEdge(const uint8_t *rgb,
                    int32_t width,
                    int32_t height,
                    int32_t row_stride,
                    int32_t long_edge,
                    std::vector<float> *image,
                    int32_t *out_w,
                    int32_t *out_h) {
    const float scale =
            long_edge > 0 ? static_cast<float>(long_edge) /
                                    static_cast<float>(std::max(width, height))
                          : 1.0f;
    *out_w = std::max(1, static_cast<int32_t>(std::lround(width * scale)));
    *out_h = std::max(1, static_cast<int32_t>(std::lround(height * scale)));
    image->assign(static_cast<size_t>(*out_w) * *out_h * 3, 0.0f);
    for (int32_t y = 0; y < *out_h; ++y) {
        const float src_y = (*out_h > 1)
                                    ? y * static_cast<float>(height - 1) /
                                              static_cast<float>(*out_h - 1)
                                    : 0.0f;
        for (int32_t x = 0; x < *out_w; ++x) {
            const float src_x = (*out_w > 1)
                                        ? x * static_cast<float>(width - 1) /
                                                  static_cast<float>(*out_w - 1)
                                        : 0.0f;
            const int32_t x0 = static_cast<int32_t>(std::floor(src_x));
            const int32_t y0 = static_cast<int32_t>(std::floor(src_y));
            const int32_t x1 = std::min(x0 + 1, width - 1);
            const int32_t y1 = std::min(y0 + 1, height - 1);
            const float lx = src_x - static_cast<float>(x0);
            const float ly = src_y - static_cast<float>(y0);
            for (int32_t c = 0; c < 3; ++c) {
                const float v00 = rgb[y0 * row_stride + 3 * x0 + c] / 255.0f;
                const float v01 = rgb[y0 * row_stride + 3 * x1 + c] / 255.0f;
                const float v10 = rgb[y1 * row_stride + 3 * x0 + c] / 255.0f;
                const float v11 = rgb[y1 * row_stride + 3 * x1 + c] / 255.0f;
                (*image)[static_cast<size_t>(c) * (*out_h) * (*out_w) +
                         y * (*out_w) + x] = (1.0f - ly) * (1.0f - lx) * v00 +
                                             (1.0f - ly) * lx * v01 +
                                             ly * (1.0f - lx) * v10 +
                                             ly * lx * v11;
            }
        }
    }
}

void ConvBn(const std::vector<float> &input,
            int32_t ic,
            int32_t ih,
            int32_t iw,
            const std::vector<float> &weight,
            int32_t oc,
            int32_t kh,
            int32_t kw,
            const std::vector<float> &gamma,
            const std::vector<float> &beta,
            const std::vector<float> &mean,
            const std::vector<float> &var,
            std::vector<float> *output,
            int32_t *oh,
            int32_t *ow) {
    std::vector<float> conv;
    Conv2d(input, ic, ih, iw, weight, oc, kh, kw, nullptr, 1, 1, &conv, oh, ow);
    BatchNorm2d(conv, oc, *oh, *ow, gamma, beta, mean, var, output);
}

void ConvBnSelu(const std::vector<float> &input,
                int32_t ic,
                int32_t ih,
                int32_t iw,
                const std::vector<float> &weight,
                int32_t oc,
                int32_t kh,
                int32_t kw,
                const std::vector<float> &gamma,
                const std::vector<float> &beta,
                const std::vector<float> &mean,
                const std::vector<float> &var,
                std::vector<float> *output,
                int32_t *oh,
                int32_t *ow) {
    ConvBn(input, ic, ih, iw, weight, oc, kh, kw, gamma, beta, mean, var,
           output, oh, ow);
    ApplySelu(output);
}

void DcnConvBn(const std::vector<float> &input,
               int32_t ic,
               int32_t ih,
               int32_t iw,
               const std::vector<float> &offset_w,
               const std::vector<float> &offset_b,
               const std::vector<float> &regular_w,
               int32_t oc,
               const std::vector<float> &gamma,
               const std::vector<float> &beta,
               const std::vector<float> &mean,
               const std::vector<float> &var,
               std::vector<float> *output,
               int32_t *oh,
               int32_t *ow,
               const char *debug_prefix = nullptr) {
    std::vector<float> offset;
    int32_t offset_h = 0;
    int32_t offset_wd = 0;
    Conv2d(input, ic, ih, iw, offset_w, 18, 3, 3, &offset_b, 1, 1, &offset,
           &offset_h, &offset_wd);
    if (debug_prefix != nullptr && DkdDebugCaptureActive()) {
        CaptureBackboneStage(DkdDebugCaptureTarget(),
                             (std::string(debug_prefix) + ".offset").c_str(),
                             offset, 18, ih, iw);
    }
    const float max_offset = std::max(ih, iw) / 4.0f;
    for (float &value : offset) {
        value = std::max(-max_offset, std::min(max_offset, value));
    }
    if (debug_prefix != nullptr && DkdDebugCaptureActive()) {
        CaptureBackboneStage(
                DkdDebugCaptureTarget(),
                (std::string(debug_prefix) + ".offset_clamp").c_str(), offset,
                18, ih, iw);
    }
    std::vector<float> conv;
    DeformConv2d(input, ic, ih, iw, offset, 1, regular_w, oc, 3, 3, nullptr, 1,
                 &conv, oh, ow);
    BatchNorm2d(conv, oc, *oh, *ow, gamma, beta, mean, var, output);
    if (debug_prefix != nullptr && DkdDebugCaptureActive()) {
        CaptureBackboneStage(
                DkdDebugCaptureTarget(),
                (std::string(debug_prefix) + ".deform_out").c_str(), *output,
                oc, *oh, *ow);
    }
}

void ConvBnGgml(GgmlConvRunner *runner,
                const std::vector<float> &input,
                int32_t ic,
                int32_t ih,
                int32_t iw,
                const std::vector<float> &weight,
                int32_t oc,
                int32_t kh,
                int32_t kw,
                const std::vector<float> &gamma,
                const std::vector<float> &beta,
                const std::vector<float> &mean,
                const std::vector<float> &var,
                int32_t pad,
                int32_t stride,
                std::vector<float> *output,
                int32_t *oh,
                int32_t *ow,
                std::string *error,
                const char *cache_key = nullptr) {
    const FusedConv2d fused =
            FuseConvBn(weight, oc, ic, kh, kw, nullptr, gamma, beta, mean, var);
    runner->Run(fused, input, ih, iw, pad, stride, output, oh, ow, error,
                cache_key);
}

void ConvBnSeluGgml(GgmlConvRunner *runner,
                    const std::vector<float> &input,
                    int32_t ic,
                    int32_t ih,
                    int32_t iw,
                    const std::vector<float> &weight,
                    int32_t oc,
                    int32_t kh,
                    int32_t kw,
                    const std::vector<float> &gamma,
                    const std::vector<float> &beta,
                    const std::vector<float> &mean,
                    const std::vector<float> &var,
                    int32_t pad,
                    int32_t stride,
                    std::vector<float> *output,
                    int32_t *oh,
                    int32_t *ow,
                    std::string *error,
                    const char *cache_key = nullptr) {
    ConvBnGgml(runner, input, ic, ih, iw, weight, oc, kh, kw, gamma, beta, mean,
               var, pad, stride, output, oh, ow, error, cache_key);
    if (error != nullptr && !error->empty()) {
        return;
    }
    ApplySelu(output);
}

void ConvGgml(GgmlConvRunner *runner,
              const std::vector<float> &input,
              int32_t ic,
              int32_t ih,
              int32_t iw,
              const std::vector<float> &weight,
              int32_t oc,
              int32_t kh,
              int32_t kw,
              const std::vector<float> *bias,
              int32_t pad,
              int32_t stride,
              std::vector<float> *output,
              int32_t *oh,
              int32_t *ow,
              std::string *error,
              const char *cache_key = nullptr) {
    std::vector<float> ones(static_cast<size_t>(oc), 1.0f);
    std::vector<float> zeros(static_cast<size_t>(oc), 0.0f);
    const FusedConv2d fused =
            FuseConvBn(weight, oc, ic, kh, kw, bias, ones, zeros, zeros, ones);
    runner->Run(fused, input, ih, iw, pad, stride, output, oh, ow, error,
                cache_key);
}

void ConvSeluGgml(GgmlConvRunner *runner,
                  const std::vector<float> &input,
                  int32_t ic,
                  int32_t ih,
                  int32_t iw,
                  const std::vector<float> &weight,
                  int32_t oc,
                  int32_t kh,
                  int32_t kw,
                  const std::vector<float> *bias,
                  int32_t pad,
                  int32_t stride,
                  std::vector<float> *output,
                  int32_t *oh,
                  int32_t *ow,
                  std::string *error,
                  const char *cache_key = nullptr) {
    ConvGgml(runner, input, ic, ih, iw, weight, oc, kh, kw, bias, pad, stride,
             output, oh, ow, error, cache_key);
    if (error != nullptr && !error->empty()) {
        return;
    }
    ApplySelu(output);
}

void ResBlockForward(const std::vector<float> &input,
                     int32_t ic,
                     int32_t oc,
                     int32_t ih,
                     int32_t iw,
                     const TensorMap &tensors,
                     const std::string &prefix,
                     bool dcn,
                     GgmlConvRunner *ggml,
                     std::vector<float> *output,
                     int32_t *oh,
                     int32_t *ow,
                     std::string *error) {
    std::vector<float> conv1;
    int32_t h1 = 0;
    int32_t w1 = 0;
    if (dcn) {
        const std::string dcn1_prefix = prefix + ".dcn1";
        DcnConvBn(input, ic, ih, iw,
                  RequireTensor(tensors, prefix + "_conv1_offset_conv_weight",
                                error),
                  RequireTensor(tensors, prefix + "_conv1_offset_conv_bias",
                                error),
                  RequireTensor(tensors, prefix + "_conv1_regular_conv_weight",
                                error),
                  oc, RequireTensor(tensors, prefix + "_bn1_weight", error),
                  RequireTensor(tensors, prefix + "_bn1_bias", error),
                  RequireTensor(tensors, prefix + "_bn1_running_mean", error),
                  RequireTensor(tensors, prefix + "_bn1_running_var", error),
                  &conv1, &h1, &w1, dcn1_prefix.c_str());
    } else if (ggml != nullptr) {
        ConvBnGgml(ggml, input, ic, ih, iw,
                   RequireTensor(tensors, prefix + "_conv1_weight", error), oc,
                   3, 3, RequireTensor(tensors, prefix + "_bn1_weight", error),
                   RequireTensor(tensors, prefix + "_bn1_bias", error),
                   RequireTensor(tensors, prefix + "_bn1_running_mean", error),
                   RequireTensor(tensors, prefix + "_bn1_running_var", error),
                   1, 1, &conv1, &h1, &w1, error, (prefix + ".conv1").c_str());
    } else {
        ConvBn(input, ic, ih, iw,
               RequireTensor(tensors, prefix + "_conv1_weight", error), oc, 3,
               3, RequireTensor(tensors, prefix + "_bn1_weight", error),
               RequireTensor(tensors, prefix + "_bn1_bias", error),
               RequireTensor(tensors, prefix + "_bn1_running_mean", error),
               RequireTensor(tensors, prefix + "_bn1_running_var", error),
               &conv1, &h1, &w1);
    }
    ApplySelu(&conv1);

    std::vector<float> conv2;
    int32_t h2 = 0;
    int32_t w2 = 0;
    if (dcn) {
        const std::string dcn2_prefix = prefix + ".dcn2";
        DcnConvBn(conv1, oc, h1, w1,
                  RequireTensor(tensors, prefix + "_conv2_offset_conv_weight",
                                error),
                  RequireTensor(tensors, prefix + "_conv2_offset_conv_bias",
                                error),
                  RequireTensor(tensors, prefix + "_conv2_regular_conv_weight",
                                error),
                  oc, RequireTensor(tensors, prefix + "_bn2_weight", error),
                  RequireTensor(tensors, prefix + "_bn2_bias", error),
                  RequireTensor(tensors, prefix + "_bn2_running_mean", error),
                  RequireTensor(tensors, prefix + "_bn2_running_var", error),
                  &conv2, &h2, &w2, dcn2_prefix.c_str());
    } else if (ggml != nullptr) {
        ConvBnGgml(ggml, conv1, oc, h1, w1,
                   RequireTensor(tensors, prefix + "_conv2_weight", error), oc,
                   3, 3, RequireTensor(tensors, prefix + "_bn2_weight", error),
                   RequireTensor(tensors, prefix + "_bn2_bias", error),
                   RequireTensor(tensors, prefix + "_bn2_running_mean", error),
                   RequireTensor(tensors, prefix + "_bn2_running_var", error),
                   1, 1, &conv2, &h2, &w2, error, (prefix + ".conv2").c_str());
    } else {
        ConvBn(conv1, oc, h1, w1,
               RequireTensor(tensors, prefix + "_conv2_weight", error), oc, 3,
               3, RequireTensor(tensors, prefix + "_bn2_weight", error),
               RequireTensor(tensors, prefix + "_bn2_bias", error),
               RequireTensor(tensors, prefix + "_bn2_running_mean", error),
               RequireTensor(tensors, prefix + "_bn2_running_var", error),
               &conv2, &h2, &w2);
    }
    if (dcn && DkdDebugCaptureActive()) {
        CaptureBackboneStage(DkdDebugCaptureTarget(),
                             (prefix + ".selu1").c_str(), conv1, oc, h1, w1);
        CaptureBackboneStage(DkdDebugCaptureTarget(),
                             (prefix + ".dcn2_out").c_str(), conv2, oc, h2, w2);
    }

    std::vector<float> identity = input;
    int32_t identity_h = ih;
    int32_t identity_w = iw;
    if (tensors.count(prefix + "_downsample_weight") > 0) {
        const std::vector<float> &down_w =
                RequireTensor(tensors, prefix + "_downsample_weight", error);
        const std::vector<float> &down_b =
                RequireTensor(tensors, prefix + "_downsample_bias", error);
        if (ggml != nullptr) {
            std::vector<float> ones(static_cast<size_t>(oc), 1.0f);
            std::vector<float> zeros(static_cast<size_t>(oc), 0.0f);
            const FusedConv2d fused = FuseConvBn(down_w, oc, ic, 1, 1, &down_b,
                                                 ones, zeros, zeros, ones);
            if (!ggml->Run(fused, input, ih, iw, 0, 1, &identity, &identity_h,
                           &identity_w, error,
                           (prefix + ".downsample").c_str())) {
                return;
            }
        } else {
            Conv2d(input, ic, ih, iw, down_w, oc, 1, 1, &down_b, 0, 1,
                   &identity, &identity_h, &identity_w);
        }
    } else if (ic != oc) {
        error->assign("residual channel mismatch without downsample for " +
                      prefix);
        return;
    }

    if (dcn && DkdDebugCaptureActive()) {
        std::vector<float> added(conv2.size());
        for (size_t i = 0; i < conv2.size(); ++i) {
            added[i] = conv2[i] + identity[i];
        }
        CaptureBackboneStage(DkdDebugCaptureTarget(),
                             (prefix + ".add_out").c_str(), added, oc, h2, w2);
    }

    output->resize(conv2.size());
    for (size_t i = 0; i < conv2.size(); ++i) {
        (*output)[i] = Selu(conv2[i] + identity[i]);
    }
    *oh = h2;
    *ow = w2;
    if (dcn && DkdDebugCaptureActive()) {
        CaptureBackboneStage(DkdDebugCaptureTarget(),
                             (prefix + ".selu2").c_str(), *output, oc, h2, w2);
    }
}

bool ExtractDenseMap(const TensorMap &tensors,
                     const std::vector<float> &image,
                     int32_t width,
                     int32_t height,
                     int32_t orig_h,
                     int32_t orig_w,
                     std::vector<float> *feature_map,
                     std::vector<float> *score_map,
                     std::string *error,
                     internal::Backend *ggml_backend,
                     bool use_ggml_cnn,
                     DkdDebugCpuRefs *debug_refs) {
    struct DkdDebugCaptureScope {
        explicit DkdDebugCaptureScope(DkdDebugCpuRefs *refs) {
            if (refs != nullptr) {
                BeginDkdDebugCapture(refs);
            }
        }
        ~DkdDebugCaptureScope() { EndDkdDebugCapture(); }
    } debug_scope(debug_refs);

    GgmlConvRunner ggml_runner(ggml_backend);
    const bool ggml_on_device =
            use_ggml_cnn && ggml_backend != nullptr &&
            (ggml_backend->IsCpu() || ggml_backend->IsVulkan());
    GgmlConvRunner *ggml = ggml_on_device ? &ggml_runner : nullptr;

    // Full VRAM pipeline: CUDA (custom kernels) or Vulkan (GGML + DCN CPU
    // bridge).
    if (use_ggml_cnn && ggml_backend != nullptr && ggml_backend->IsGpu()) {
        return ExtractDenseMapGpu(tensors, image, width, height, orig_h, orig_w,
                                  feature_map, score_map, error, ggml_backend);
    }

    InputPadder padder(height, width, 32);
    std::vector<float> padded = padder.Pad(image, 3, height, width);

    std::vector<float> x1;
    int32_t h1 = 0;
    int32_t w1 = 0;
    if (ggml != nullptr) {
        ConvBnSeluGgml(ggml, padded, 3, padder.padded_h, padder.padded_w,
                       RequireTensor(tensors, "block1_conv1_weight", error), 16,
                       3, 3, RequireTensor(tensors, "block1_bn1_weight", error),
                       RequireTensor(tensors, "block1_bn1_bias", error),
                       RequireTensor(tensors, "block1_bn1_running_mean", error),
                       RequireTensor(tensors, "block1_bn1_running_var", error),
                       1, 1, &x1, &h1, &w1, error, "block1.conv1");
        if (!error->empty()) {
            return false;
        }
        ConvBnSeluGgml(ggml, x1, 16, h1, w1,
                       RequireTensor(tensors, "block1_conv2_weight", error), 16,
                       3, 3, RequireTensor(tensors, "block1_bn2_weight", error),
                       RequireTensor(tensors, "block1_bn2_bias", error),
                       RequireTensor(tensors, "block1_bn2_running_mean", error),
                       RequireTensor(tensors, "block1_bn2_running_var", error),
                       1, 1, &x1, &h1, &w1, error, "block1.conv2");
        if (!error->empty()) {
            return false;
        }
    } else {
        ConvBnSelu(padded, 3, padder.padded_h, padder.padded_w,
                   RequireTensor(tensors, "block1_conv1_weight", error), 16, 3,
                   3, RequireTensor(tensors, "block1_bn1_weight", error),
                   RequireTensor(tensors, "block1_bn1_bias", error),
                   RequireTensor(tensors, "block1_bn1_running_mean", error),
                   RequireTensor(tensors, "block1_bn1_running_var", error), &x1,
                   &h1, &w1);
        ConvBnSelu(x1, 16, h1, w1,
                   RequireTensor(tensors, "block1_conv2_weight", error), 16, 3,
                   3, RequireTensor(tensors, "block1_bn2_weight", error),
                   RequireTensor(tensors, "block1_bn2_bias", error),
                   RequireTensor(tensors, "block1_bn2_running_mean", error),
                   RequireTensor(tensors, "block1_bn2_running_var", error), &x1,
                   &h1, &w1);
    }

    std::vector<float> x2;
    int32_t h2 = 0;
    int32_t w2 = 0;
    AvgPool2d(x1, 16, h1, w1, 2, 2, 2, &x2, &h2, &w2);
    ResBlockForward(x2, 16, 32, h2, w2, tensors, "block2", false, ggml, &x2,
                    &h2, &w2, error);
    if (!error->empty()) {
        return false;
    }
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "block2_out", x2, 32, h2, w2);
    }

    std::vector<float> x3;
    int32_t h3 = 0;
    int32_t w3 = 0;
    AvgPool2d(x2, 32, h2, w2, 4, 4, 4, &x3, &h3, &w3);
    ResBlockForward(x3, 32, 64, h3, w3, tensors, "block3", true, nullptr, &x3,
                    &h3, &w3, error);
    if (!error->empty()) {
        return false;
    }
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "block3_out", x3, 64, h3, w3);
    }

    std::vector<float> x4;
    int32_t h4 = 0;
    int32_t w4 = 0;
    AvgPool2d(x3, 64, h3, w3, 4, 4, 4, &x4, &h4, &w4);
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "block4.in", x4, 64, h4, w4);
    }
    ResBlockForward(x4, 64, 128, h4, w4, tensors, "block4", true, nullptr, &x4,
                    &h4, &w4, error);
    if (!error->empty()) {
        return false;
    }
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "block4_out", x4, 128, h4, w4);
    }

    auto project = [&](const std::vector<float> &src, int32_t ic, int32_t ih,
                       int32_t iw, const char *weight_name,
                       std::vector<float> *dst) {
        int32_t oh = 0;
        int32_t ow = 0;
        if (ggml != nullptr) {
            ConvSeluGgml(ggml, src, ic, ih, iw,
                         RequireTensor(tensors, weight_name, error), 32, 1, 1,
                         nullptr, 0, 1, dst, &oh, &ow, error, weight_name);
        } else {
            Conv2d(src, ic, ih, iw, RequireTensor(tensors, weight_name, error),
                   32, 1, 1, nullptr, 0, 1, dst, &oh, &ow);
            ApplySelu(dst);
        }
        return std::make_tuple(oh, ow);
    };

    int32_t fh = 0;
    int32_t fw = 0;
    std::vector<float> f1;
    project(x1, 16, h1, w1, "conv1_weight", &f1);
    fh = h1;
    fw = w1;
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "proj_f1", f1, 32, fh, fw);
    }
    std::vector<float> f2;
    auto [h2p, w2p] = project(x2, 32, h2, w2, "conv2_weight", &f2);
    (void)h2p;
    (void)w2p;
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "proj_f2", f2, 32, h2, w2);
    }
    UpsampleBilinear(f2, 32, h2, w2, fh, fw, &f2);
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "upsample_f2", f2, 32, fh, fw);
    }
    std::vector<float> f3;
    project(x3, 64, h3, w3, "conv3_weight", &f3);
    UpsampleBilinear(f3, 32, h3, w3, fh, fw, &f3);
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "upsample_f3", f3, 32, fh, fw);
    }
    std::vector<float> f4;
    project(x4, 128, h4, w4, "conv4_weight", &f4);
    UpsampleBilinear(f4, 32, h4, w4, fh, fw, &f4);
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "upsample_f4", f4, 32, fh, fw);
    }

    std::vector<float> fused;
    ConcatChannel(f1, 32, f2, 32, fh, fw, &fused);
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "concat_f1_f2", fused, 64, fh, fw);
    }
    std::vector<float> fused2;
    ConcatChannel(fused, 64, f3, 32, fh, fw, &fused2);
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "concat_96", fused2, 96, fh, fw);
    }
    ConcatChannel(fused2, 96, f4, 32, fh, fw, feature_map);
    if (debug_refs != nullptr) {
        CaptureBackboneStage(debug_refs, "concat_out", *feature_map, 128, fh,
                             fw);
    }

    std::vector<float> score;
    if (ggml != nullptr) {
        ConvSeluGgml(ggml, *feature_map, 128, fh, fw,
                     RequireTensor(tensors, "score_head_0_weight", error), 8, 1,
                     1, nullptr, 0, 1, &score, &fh, &fw, error, "score_head_0");
        if (!error->empty()) {
            return false;
        }
        ConvSeluGgml(ggml, score, 8, fh, fw,
                     RequireTensor(tensors, "score_head_2_weight", error), 4, 3,
                     3, nullptr, 1, 1, &score, &fh, &fw, error, "score_head_2");
        if (!error->empty()) {
            return false;
        }
        ConvSeluGgml(ggml, score, 4, fh, fw,
                     RequireTensor(tensors, "score_head_4_weight", error), 4, 3,
                     3, nullptr, 1, 1, &score, &fh, &fw, error, "score_head_4");
        if (!error->empty()) {
            return false;
        }
        ConvGgml(ggml, score, 4, fh, fw,
                 RequireTensor(tensors, "score_head_6_weight", error), 1, 3, 3,
                 nullptr, 1, 1, score_map, &fh, &fw, error, "score_head_6");
        if (!error->empty()) {
            return false;
        }
    } else {
        Conv2d(*feature_map, 128, fh, fw,
               RequireTensor(tensors, "score_head_0_weight", error), 8, 1, 1,
               nullptr, 0, 1, &score, &fh, &fw);
        ApplySelu(&score);
        Conv2d(score, 8, fh, fw,
               RequireTensor(tensors, "score_head_2_weight", error), 4, 3, 3,
               nullptr, 1, 1, &score, &fh, &fw);
        ApplySelu(&score);
        Conv2d(score, 4, fh, fw,
               RequireTensor(tensors, "score_head_4_weight", error), 4, 3, 3,
               nullptr, 1, 1, &score, &fh, &fw);
        ApplySelu(&score);
        Conv2d(score, 4, fh, fw,
               RequireTensor(tensors, "score_head_6_weight", error), 1, 3, 3,
               nullptr, 1, 1, score_map, &fh, &fw);
    }
    Sigmoid(score_map);
    if (debug_refs != nullptr) {
        debug_refs->score_padded = *score_map;
        debug_refs->feature_padded = *feature_map;
        debug_refs->padded_h = fh;
        debug_refs->padded_w = fw;
    }
    L2NormalizeChannels(feature_map, 128, fh, fw);

    padder.Unpad(feature_map, 128, orig_h, orig_w);
    padder.Unpad(score_map, 1, orig_h, orig_w);
    if (debug_refs != nullptr) {
        debug_refs->score_cropped = *score_map;
        debug_refs->crop_h = orig_h;
        debug_refs->crop_w = orig_w;
    }
    return error->empty();
}

#if defined(AICORE_VULKAN_ALIKED)
// Ensures VkAliked + ggml queues drain on every extract exit (success or
// error).
struct VulkanExtractScope {
    internal::Backend *backend = nullptr;
    GpuPipelineCache *cache = nullptr;
    bool active = false;

    void Begin(internal::Backend *b, GpuPipelineCache *c) {
        backend = b;
        cache = c;
        if (backend != nullptr && backend->IsVulkan()) {
            BeginVulkanExtract(backend);
            active = true;
        }
    }

    ~VulkanExtractScope() {
        if (active && backend != nullptr) {
            EndVulkanExtract(backend, cache);
        }
    }
};
#endif

class AlikedFeatureExtractorImpl final : public AlikedFeatureExtractor {
public:
    AlikedFeatureExtractorImpl(AlikedExtractionOptions options,
                               TensorMap tensors,
                               int32_t descriptor_dim)
        : options_(std::move(options)),
          tensors_(std::move(tensors)),
          descriptor_dim_(descriptor_dim) {
        if (options_.use_ggml_cnn) {
            if (!backend_.Init(options_.device, options_.num_threads)) {
                init_error_ = backend_.error;
            } else {
                device_ = backend_.device;
                if (backend_.IsGpu()) {
                    const auto backend_lock = backend_.Lock();
                    gpu_cache_ = std::make_unique<GpuPipelineCache>(&backend_);
#if defined(AICORE_VULKAN_ALIKED)
                    if (backend_.IsVulkan()) {
                        ClearCachedGpuOpGraphs(&backend_);
                    }
#endif
                    if (!gpu_cache_->Warmup(tensors_, &init_error_)) {
                        gpu_cache_.reset();
                    }
                }
            }
        } else {
            device_ = "cpu-ref";
        }
    }

    ~AlikedFeatureExtractorImpl() override {
        const auto backend_lock = backend_.Lock();
#if defined(AICORE_VULKAN_ALIKED)
        if (backend_.IsVulkan()) {
            try {
                EndVulkanExtract(&backend_, gpu_cache_.get());
            } catch (const std::exception &e) {
                ALIKED_LOG_ERR("~dtor EndVulkanExtract: %s", e.what());
            } catch (...) {
                ALIKED_LOG_ERR("~dtor EndVulkanExtract unknown exception");
            }
            gpu_cache_.reset();
            try {
                VkAlikedQueueIdle(backend_.handle);
                ggml_backend_synchronize(backend_.handle);
            } catch (const std::exception &e) {
                // A lost device cannot be recovered.  Swallow the exception
                // so the destructor completes and releases host resources.
                ALIKED_LOG_ERR("~dtor synchronize: %s", e.what());
            } catch (...) {
                ALIKED_LOG_ERR(
                        "~dtor synchronize failed with unknown "
                        "exception");
            }
        }
#endif
        if (backend_.IsGpu() && !backend_.IsVulkan()) {
            FlushGpuPipeline(&backend_);
            ClearCachedGpuOpGraphs(&backend_);
            // Extra synchronize before freeing Metal resources.
            // gpu_cache_.reset() calls ggml_backend_buffer_free on Metal
            // buffers that may still be referenced by completed command
            // buffers.  While Metal uses reference counting (so this is
            // usually safe), an extra synchronize ensures the Metal queue
            // is fully drained before any buffer deallocation.
            if (backend_.handle) {
                ggml_backend_synchronize(backend_.handle);
            }
        }
        gpu_cache_.reset();
    }

    bool RewarmVulkanBackendIfRequested() {
#if defined(AICORE_VULKAN_ALIKED)
        if (!backend_.IsVulkan()) {
            return true;
        }
        if (!backend_.vulkan_config.fresh_extract ||
            vulkan_extract_count_++ == 0) {
            return true;
        }
        return DoRewarm();
#else
        return true;
#endif
    }

    // Force a full backend re-initialization after DeviceLost detection.
    bool ForceRewarmOnDeviceLost() {
#if defined(AICORE_VULKAN_ALIKED)
        if (!backend_.IsVulkan()) return true;
        ALIKED_LOG_WARN("device-lost detected; forcing full backend re-init");
        if (!DoRewarm()) {
            // Re-init failed; keep the flag armed so the next call retries
            // the full recovery instead of silently falling back to CPU.
            device_lost_ = true;
            return false;
        }
        device_lost_ = false;
        return true;
#else
        return true;
#endif
    }

private:
#if defined(AICORE_VULKAN_ALIKED)
    bool DoRewarm() {
        FlushGpuPipeline(&backend_);
        gpu_cache_.reset();
        backend_.Release();
        if (!backend_.Init(options_.device, options_.num_threads)) {
            error_ = backend_.error;
            return false;
        }
        gpu_cache_ = std::make_unique<GpuPipelineCache>(&backend_);
        return gpu_cache_->Warmup(tensors_, &error_);
    }
#endif

public:
    bool ExtractFromRgb(const uint8_t *rgb,
                        int32_t width,
                        int32_t height,
                        int32_t row_stride,
                        Features *features) override {
        error_.clear();
        if (!init_error_.empty()) {
            error_ = init_error_;
            return false;
        }
        if (features == nullptr) {
            error_ = "null features output";
            return false;
        }
        // ALIKED's cached Vulkan graphs and custom kernels are session-private,
        // but their ggml queue is shared process-wide. Serialize the complete
        // extraction instead of only individual graph submits.
        const auto backend_lock = backend_.Lock();

        // Recover from a prior DeviceLost: the Vulkan device is dead, so
        // force a full backend re-init before attempting extraction.
#if defined(AICORE_VULKAN_ALIKED)
        if (device_lost_) {
            if (!ForceRewarmOnDeviceLost()) {
                return false;
            }
        }
#endif

        std::vector<float> resized;
        int32_t resized_w = 0;
        int32_t resized_h = 0;
        ResizeLongEdge(rgb, width, height, row_stride,
                       options_.resize_long_edge, &resized, &resized_w,
                       &resized_h);

        std::vector<float> feature_map;
        std::vector<float> score_map;
        GpuDenseMaps gpu_maps;
        GpuKeypointResult gpu_kpts;
        GpuTensor gpu_desc;

        // Vulkan enters the full GPU pipeline path with VulkanExtractScope
        // RAII guarding queue drain, RewarmVulkanBackendIfRequested for
        // per-extract backend re-init, and BarrierGpuPipeline/VkAlikedQueueIdle
        // sync points throughout ExtractDenseMapGpuVram, DKD, and SDDH.
        const bool gpu_path = options_.use_ggml_cnn && backend_.IsGpu() &&
                              init_error_.empty() && gpu_cache_ != nullptr;

        DkdOutput dkd_out;
        std::vector<float> descriptors;

        if (gpu_path) {
            if (!RewarmVulkanBackendIfRequested()) {
                return false;
            }
#if defined(AICORE_VULKAN_ALIKED)
            if (backend_.IsVulkan() && DkdDebugEnabled()) {
                ClearDkdDebugCpuRefs();
                DkdDebugCpuRefs cpu_refs;
                std::vector<float> cpu_feat;
                std::vector<float> cpu_score;
                if (!ExtractDenseMap(tensors_, resized, resized_w, resized_h,
                                     resized_h, resized_w, &cpu_feat,
                                     &cpu_score, &error_, nullptr, false,
                                     &cpu_refs)) {
                    return false;
                }
                SetDkdDebugCpuRefs(cpu_refs);
            }
#endif
            // Keep graph and transient allocator state scoped to one
            // extraction.  The persistent cache owns warm weights, but its
            // cached compute graphs retain tensor/allocator bindings from the
            // previous invocation. Reusing those graphs makes the second
            // extraction produce an empty score map on CUDA and Vulkan.
            GpuPipelineCache stack_cache(&backend_);
            if (!stack_cache.ShareWarmStateFrom(*gpu_cache_, &error_)) {
                return false;
            }
            GpuPipelineCache *extract_cache = &stack_cache;
#if defined(AICORE_VULKAN_ALIKED)
            // Declared after stack_cache so the Vulkan queue is drained before
            // any temporary graph tensors and buffers are destroyed.
            VulkanExtractScope vk_scope;
            vk_scope.Begin(&backend_, extract_cache);
#endif
            // Cached ggml graphs re-bind via ggml_gallocr_alloc_graph
            // immediately before each graph_compute (shared allocator holds one
            // graph only).
            if (!ExtractDenseMapGpuVram(tensors_, resized, resized_w, resized_h,
                                        resized_h, resized_w, &gpu_maps,
                                        &error_, &backend_, extract_cache)) {
                return false;
            }
            GpuPipelineCache *post_cache =
                    gpu_cache_ != nullptr ? gpu_cache_.get() : extract_cache;
            if (!PrepareScoreMapForDkd(&backend_, &gpu_maps.score,
                                       gpu_maps.height, gpu_maps.width,
                                       post_cache, &error_) ||
                !EnsureDenseWhcnGpu(&backend_, &gpu_maps.feature, &error_)) {
                return false;
            }
#if defined(AICORE_VULKAN_ALIKED)
            if (backend_.IsVulkan() && DkdDebugEnabled()) {
                if (!LogScoreMapStage(&backend_, gpu_maps.score,
                                      gpu_maps.height, gpu_maps.width,
                                      "dkd_pre", &error_)) {
                    return false;
                }
            }
#endif
            FlushGpuPipeline(&backend_);
            BarrierGpuPipeline(&backend_);

            DkdOptions dkd;
            dkd.radius = options_.nms_radius;
            dkd.top_k = options_.max_keypoints;
            dkd.scores_th = options_.detection_threshold;
            dkd.n_limit =
                    options_.max_keypoints > 0 ? options_.max_keypoints : 20000;

            {
                StageBench bench("dkd");
                if (!RunDkdDispatch(gpu_maps.score, gpu_maps.height,
                                    gpu_maps.width, dkd, &backend_, &gpu_kpts,
                                    &error_, post_cache)) {
                    return false;
                }
            }

            std::vector<float> kpts_host(static_cast<size_t>(gpu_kpts.count) *
                                         2);
            std::vector<float> scores_host(static_cast<size_t>(gpu_kpts.count));
            if (gpu_kpts.count > 0) {
                BarrierGpuPipeline(&backend_);
                ggml_backend_tensor_get(gpu_kpts.keypoints_norm.tensor,
                                        kpts_host.data(), 0,
                                        kpts_host.size() * sizeof(float));
                ggml_backend_tensor_get(gpu_kpts.scores.tensor,
                                        scores_host.data(), 0,
                                        scores_host.size() * sizeof(float));
            }

            if (gpu_kpts.count > 0) {
                StageBench bench("sddh");
                if (!RunSddhDispatch(
                            gpu_maps.feature, descriptor_dim_,
                            gpu_maps.feature.h, gpu_maps.feature.w, kpts_host,
                            gpu_kpts.count, 3, 16,
                            RequireTensor(tensors_,
                                          "desc_head_offset_conv_0_weight",
                                          &error_),
                            RequireTensor(tensors_,
                                          "desc_head_offset_conv_0_bias",
                                          &error_),
                            RequireTensor(tensors_,
                                          "desc_head_offset_conv_2_weight",
                                          &error_),
                            RequireTensor(tensors_,
                                          "desc_head_offset_conv_2_bias",
                                          &error_),
                            RequireTensor(tensors_, "desc_head_sf_conv_weight",
                                          &error_),
                            RequireTensor(tensors_, "desc_head_agg_weights",
                                          &error_),
                            &backend_, &gpu_desc, &error_, post_cache)) {
                    return false;
                }
            }

            const int32_t count = gpu_kpts.count;
            dkd_out.scores = scores_host;
            dkd_out.keypoints_norm = kpts_host;
            descriptors.resize(static_cast<size_t>(count) * descriptor_dim_);
#if defined(AICORE_VULKAN_ALIKED)
            if (backend_.IsVulkan()) {
                BarrierGpuPipeline(&backend_);
            }
#endif
            if (count > 0) {
                ggml_backend_tensor_get(gpu_desc.tensor, descriptors.data(), 0,
                                        static_cast<size_t>(count) *
                                                descriptor_dim_ *
                                                sizeof(float));
            }
        } else if (!ExtractDenseMap(tensors_, resized, resized_w, resized_h,
                                    resized_h, resized_w, &feature_map,
                                    &score_map, &error_,
                                    options_.use_ggml_cnn ? &backend_ : nullptr,
                                    options_.use_ggml_cnn, nullptr)) {
            return false;
        } else {
            DkdOptions dkd;
            dkd.radius = options_.nms_radius;
            dkd.top_k = options_.max_keypoints;
            dkd.scores_th = options_.detection_threshold;
            dkd.n_limit =
                    options_.max_keypoints > 0 ? options_.max_keypoints : 20000;

            dkd_out = RunDkd(score_map, resized_h, resized_w, dkd, resized_w,
                             resized_h);

            descriptors = RunSddh(
                    feature_map, descriptor_dim_, resized_h, resized_w,
                    dkd_out.keypoints_norm, 3, 16,
                    RequireTensor(tensors_, "desc_head_offset_conv_0_weight",
                                  &error_),
                    RequireTensor(tensors_, "desc_head_offset_conv_0_bias",
                                  &error_),
                    RequireTensor(tensors_, "desc_head_offset_conv_2_weight",
                                  &error_),
                    RequireTensor(tensors_, "desc_head_offset_conv_2_bias",
                                  &error_),
                    RequireTensor(tensors_, "desc_head_sf_conv_weight",
                                  &error_),
                    RequireTensor(tensors_, "desc_head_agg_weights", &error_));
        }
        if (!error_.empty()) {
            return false;
        }

        const int32_t count = static_cast<int32_t>(dkd_out.scores.size());
        features->keypoints.resize(count);
        features->descriptors.resize(static_cast<size_t>(count) *
                                     descriptor_dim_);
        features->descriptor_dim = descriptor_dim_;
        features->image_width = width;
        features->image_height = height;

        const float wh_x = static_cast<float>(resized_w - 1);
        const float wh_y = static_cast<float>(resized_h - 1);
        const float scale_x =
                static_cast<float>(resized_w) / static_cast<float>(width);
        const float scale_y =
                static_cast<float>(resized_h) / static_cast<float>(height);

        for (int32_t i = 0; i < count; ++i) {
            const float x_norm =
                    dkd_out.keypoints_norm[static_cast<size_t>(i) * 2 + 0];
            const float y_norm =
                    dkd_out.keypoints_norm[static_cast<size_t>(i) * 2 + 1];
            const float x_resized = (x_norm + 1.0f) * 0.5f * wh_x;
            const float y_resized = (y_norm + 1.0f) * 0.5f * wh_y;
            features->keypoints[static_cast<size_t>(i)] = {
                    x_resized / scale_x, y_resized / scale_y, 1.0f, 0.0f};
            for (int32_t d = 0; d < descriptor_dim_; ++d) {
                features->descriptors[static_cast<size_t>(i) * descriptor_dim_ +
                                      d] =
                        descriptors[static_cast<size_t>(i) * descriptor_dim_ +
                                    d];
            }
        }
        return true;
    }

    const std::string &Error() const override { return error_; }
    const std::string &Device() const override { return device_; }
    void MarkDeviceLost() override { device_lost_ = true; }

private:
    AlikedExtractionOptions options_;
    TensorMap tensors_;
    int32_t descriptor_dim_ = 128;
    internal::Backend backend_;
    std::unique_ptr<GpuPipelineCache> gpu_cache_;
    uint64_t vulkan_extract_count_ = 0;
    bool device_lost_ = false;
    std::string device_ = "cpu-ref";
    std::string init_error_;
    std::string error_;
};

}  // namespace

std::unique_ptr<AlikedFeatureExtractor> CreateAlikedFeatureExtractor(
        const AlikedExtractionOptions &options, std::string *error) {
    std::string local_error;
    if (options.model_path.empty()) {
        local_error = "model_path is required";
        if (error != nullptr) {
            *error = local_error;
        }
        return nullptr;
    }

    TensorMap tensors;
    int32_t descriptor_dim = 128;
    if (!aliked_internal::LoadAlikedTensors(options.model_path, &tensors,
                                            &descriptor_dim, &local_error)) {
        if (error != nullptr) {
            *error = local_error;
        }
        return nullptr;
    }

    return std::make_unique<AlikedFeatureExtractorImpl>(
            options, std::move(tensors), descriptor_dim);
}

bool QuantizeAlikedModel(const std::string &input_gguf,
                         const std::string &output_gguf,
                         const std::string &type,
                         std::string *error) {
    const auto SetError = [](std::string *target, const std::string &message) {
        if (target) *target = message;
    };
    ggml_type requested;
    if (type == "f16") {
        requested = GGML_TYPE_F16;
    } else if (type == "q8_0") {
        requested = GGML_TYPE_Q8_0;
    } else {
        SetError(error, "expected f16 or q8_0");
        return false;
    }

    ggml_context *input_context = nullptr;
    std::string open_error;
    gguf_context *input = ggml_common::open_gguf_file(
            input_gguf, /*no_alloc=*/false, &input_context, "aliked_quantize",
            &open_error);
    if (input == nullptr || input_context == nullptr) {
        SetError(error, open_error);
        if (input != nullptr) gguf_free(input);
        if (input_context != nullptr) ggml_free(input_context);
        return false;
    }

    gguf_context *output = gguf_init_empty();
    gguf_set_kv(output, input);
    const int64_t tensor_count = gguf_get_n_tensors(input);
    ggml_init_params output_params{
            ggml_tensor_overhead() * static_cast<size_t>(tensor_count + 8),
            nullptr,
            /*no_alloc=*/true};
    ggml_context *output_context = ggml_init(output_params);
    if (output_context == nullptr) {
        SetError(error, "failed to initialize quantization context");
        gguf_free(output);
        gguf_free(input);
        ggml_free(input_context);
        return false;
    }

    ggml_quantize_init(requested);

    std::vector<std::vector<uint8_t>> storage;
    storage.reserve(static_cast<size_t>(tensor_count));
    std::vector<float> floats;
    bool success = true;
    int quantized = 0;
    int retained = 0;

    for (int64_t i = 0; i < tensor_count && success; ++i) {
        const char *name = gguf_get_tensor_name(input, i);
        ggml_tensor *source = ggml_get_tensor(input_context, name);
        if (source == nullptr || source->data == nullptr) {
            SetError(error, std::string("tensor has no data: ") + name);
            success = false;
            break;
        }

        const std::string tensor_name(name);
        ggml_type destination_type = GGML_TYPE_F32;
        if (ggml_n_dims(source) >= 2) {
            if (requested == GGML_TYPE_F16) {
                destination_type = GGML_TYPE_F16;
            } else if (tensor_name.rfind("desc_head", 0) == 0) {
                destination_type = ggml_nelements(source) % 32 == 0 &&
                                                   source->ne[0] % 32 == 0
                                           ? GGML_TYPE_Q8_0
                                           : GGML_TYPE_F16;
            } else if (tensor_name.rfind("block", 0) == 0) {
                destination_type = GGML_TYPE_F16;
            }
        }
        const bool rewrite = destination_type != source->type;

        const int64_t dimensions[GGML_MAX_DIMS] = {
                source->ne[0], source->ne[1], source->ne[2], source->ne[3]};
        ggml_tensor *destination = nullptr;
        std::vector<uint8_t> bytes;
        if (rewrite) {
            const int64_t count = ggml_nelements(source);
            floats.resize(static_cast<size_t>(count));
            if (source->type == GGML_TYPE_F32) {
                std::memcpy(floats.data(), source->data, count * sizeof(float));
            } else if (source->type == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row(
                        static_cast<const ggml_fp16_t *>(source->data),
                        floats.data(), count);
            } else {
                const auto *traits = ggml_get_type_traits(source->type);
                if (traits == nullptr || traits->to_float == nullptr) {
                    if (error)
                        *error = "cannot dequantize tensor: " + tensor_name;
                    success = false;
                    break;
                }
                traits->to_float(source->data, floats.data(), count);
            }
            const int64_t row_size = source->ne[0];
            const int64_t rows = ggml_nelements(source) / row_size;
            const size_t expected = ggml_row_size(destination_type, row_size) *
                                    static_cast<size_t>(rows);
            bytes.resize(expected);
            size_t written = 0;
            if (destination_type == GGML_TYPE_F32) {
                std::memcpy(bytes.data(), floats.data(), expected);
                written = expected;
            } else if (destination_type == GGML_TYPE_F16) {
                for (int64_t row = 0; row < rows; ++row) {
                    ggml_fp32_to_fp16_row(
                            floats.data() + row * row_size,
                            reinterpret_cast<ggml_fp16_t *>(bytes.data()) +
                                    row * row_size,
                            row_size);
                }
                written = expected;
            } else {
                written = ggml_quantize_chunk(destination_type, floats.data(),
                                              bytes.data(), 0, rows, row_size,
                                              nullptr);
            }
            if (written != expected) {
                SetError(error,
                         std::string("quantized byte count mismatch for: ") +
                                 name);
                success = false;
                break;
            }
            destination = ggml_new_tensor(output_context, destination_type,
                                          ggml_n_dims(source), dimensions);
            ++quantized;
        } else {
            bytes.assign(static_cast<const uint8_t *>(source->data),
                         static_cast<const uint8_t *>(source->data) +
                                 ggml_nbytes(source));
            destination = ggml_new_tensor(output_context, source->type,
                                          ggml_n_dims(source), dimensions);
            ++retained;
        }
        ggml_set_name(destination, name);
        storage.emplace_back(std::move(bytes));
        destination->data = storage.back().data();
        gguf_add_tensor(output, destination);
    }

    if (success &&
        !gguf_write_to_file(output, output_gguf.c_str(), /*only_meta=*/false)) {
        SetError(error, "failed to write output GGUF: " + output_gguf);
        success = false;
    }
    if (success) {
        std::fprintf(stderr, "quantize: %d weights -> %s, %d retained",
                     quantized, ggml_type_name(requested), retained);
        std::fprintf(stderr, "\n");
        if (error != nullptr) error->clear();
    }

    ggml_free(output_context);
    gguf_free(output);
    gguf_free(input);
    ggml_free(input_context);
    return success;
}

bool DumpAlikedDcnParity(const AlikedExtractionOptions &options,
                         const uint8_t *rgb,
                         int32_t width,
                         int32_t height,
                         int32_t row_stride,
                         const std::string &output_dump,
                         std::string *error) {
    ClearAlikedDcnParityEntries();
    AlikedExtractionOptions opts = options;
    opts.use_ggml_cnn = true;
    if (opts.device.empty()) {
        opts.device = "vulkan";
    }

    TensorMap tensors;
    int32_t descriptor_dim = 128;
    if (!LoadAlikedTensors(opts.model_path, &tensors, &descriptor_dim, error)) {
        return false;
    }

    internal::Backend backend;
    if (!backend.Init(opts.device, opts.num_threads)) {
        if (error != nullptr) {
            *error = backend.error;
        }
        return false;
    }
    if (!backend.IsGpu()) {
        if (error != nullptr) {
            *error = "DumpAlikedDcnParity requires a GPU backend (vulkan)";
        }
        return false;
    }

    const auto backend_lock = backend.Lock();
    GpuPipelineCache cache(&backend);
    if (!cache.Warmup(tensors, error)) {
        return false;
    }

    std::vector<float> resized;
    int32_t resized_w = 0;
    int32_t resized_h = 0;
    ResizeLongEdge(rgb, width, height, row_stride, opts.resize_long_edge,
                   &resized, &resized_w, &resized_h);

    GpuDenseMaps maps;
    if (!ExtractDenseMapGpuVram(tensors, resized, resized_w, resized_h,
                                resized_h, resized_w, &maps, error, &backend,
                                &cache)) {
        return false;
    }

    return WriteAlikedDcnParityDump(output_dump, error);
}

}  // namespace lightglue
