// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "common/image_utils.hpp"
#include "tasks/rmbg/rmbg_preprocess.hpp"

// Qt-based image decode/encode (matching the gaussian task pattern).
// QImage/QBuffer-based image decoding and encoding.
#include <QBuffer>
#include <QIODevice>
#include <QImage>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace rmbg {
namespace {

float cubic(float x) {
    x = std::fabs(x);
    if (x < 1.f) return ((1.5f * x - 2.5f) * x) * x + 1.f;
    if (x < 2.f) return ((-0.5f * x + 2.5f) * x - 4.f) * x + 2.f;
    return 0.f;
}

template <typename Sample>
float resize_bicubic(
        Sample sample, int sw, int sh, int dw, int dh, int x, int y) {
    const float sx = ((float)x + 0.5f) * sw / dw - 0.5f;
    const float sy = ((float)y + 0.5f) * sh / dh - 0.5f;
    const int ix = (int)std::floor(sx), iy = (int)std::floor(sy);
    float sum = 0.f, norm = 0.f;
    for (int ky = -1; ky <= 2; ++ky) {
        const float wy = cubic(sy - (iy + ky));
        const int py = std::clamp(iy + ky, 0, sh - 1);
        for (int kx = -1; kx <= 2; ++kx) {
            const float w = wy * cubic(sx - (ix + kx));
            const int px = std::clamp(ix + kx, 0, sw - 1);
            sum += sample(px, py) * w;
            norm += w;
        }
    }
    return norm != 0.f ? sum / norm : 0.f;
}

template <typename Sample>
float resize_bilinear(
        Sample sample, int sw, int sh, int dw, int dh, int x, int y) {
    const float sx = ((float)x + 0.5f) * sw / dw - 0.5f;
    const float sy = ((float)y + 0.5f) * sh / dh - 0.5f;
    const int x0 = std::clamp((int)std::floor(sx), 0, sw - 1);
    const int y0 = std::clamp((int)std::floor(sy), 0, sh - 1);
    const int x1 = std::min(x0 + 1, sw - 1);
    const int y1 = std::min(y0 + 1, sh - 1);
    const float dx = std::clamp(sx, 0.f, (float)sw - 1.f) - x0;
    const float dy = std::clamp(sy, 0.f, (float)sh - 1.f) - y0;
    return (1.f - dy) * ((1.f - dx) * sample(x0, y0) + dx * sample(x1, y0)) +
           dy * ((1.f - dx) * sample(x0, y1) + dx * sample(x1, y1));
}

}  // namespace

bool decode_preprocess(const void *bytes,
                       int length,
                       int size,
                       const float mean[3],
                       const float std[3],
                       std::vector<uint8_t> &original_rgba,
                       int &width,
                       int &height,
                       std::vector<float> &input_nchw,
                       std::string &err,
                       bool birefnet) {
    if (!bytes || length <= 0 || size <= 0) {
        err = "invalid image input";
        return false;
    }
    QImage img = QImage::fromData(static_cast<const uchar *>(bytes), length);
    if (img.isNull()) {
        err = "image decode failed";
        return false;
    }
    img = img.convertToFormat(QImage::Format_RGBA8888);
    const aicore_image_view image{img.constBits(), img.width(), img.height(),
                                  static_cast<size_t>(img.bytesPerLine()),
                                  AICORE_IMAGE_RGBA8};
    return decode_preprocess_view(image, size, mean, std, original_rgba, width,
                                  height, input_nchw, err, birefnet);
}

bool decode_preprocess_rgb(const uint8_t *rgb,
                           int rgb_w,
                           int rgb_h,
                           int size,
                           const float mean[3],
                           const float std[3],
                           std::vector<uint8_t> &original_rgba,
                           int &width,
                           int &height,
                           std::vector<float> &input_nchw,
                           std::string &err,
                           bool birefnet) {
    const aicore_image_view image{
            rgb, rgb_w, rgb_h, rgb_w > 0 ? static_cast<size_t>(rgb_w) * 3 : 0,
            AICORE_IMAGE_RGB8};
    return decode_preprocess_view(image, size, mean, std, original_rgba, width,
                                  height, input_nchw, err, birefnet);
}

bool decode_preprocess_view(const aicore_image_view &image,
                            int size,
                            const float mean[3],
                            const float std[3],
                            std::vector<uint8_t> &original_rgba,
                            int &width,
                            int &height,
                            std::vector<float> &input_nchw,
                            std::string &err,
                            bool birefnet) {
    int channels = 0;
    switch (image.format) {
        case AICORE_IMAGE_RGB8:
        case AICORE_IMAGE_BGR8:
            channels = 3;
            break;
        case AICORE_IMAGE_RGBA8:
        case AICORE_IMAGE_BGRA8:
            channels = 4;
            break;
        case AICORE_IMAGE_GRAY8:
            channels = 1;
            break;
        default:
            err = "unsupported image format";
            return false;
    }
    if (!image.data || image.width <= 0 || image.height <= 0 || size <= 0 ||
        image.row_stride_bytes < static_cast<size_t>(image.width) * channels) {
        err = "invalid image view";
        return false;
    }
    width = image.width;
    height = image.height;
    const bool bgr = image.format == AICORE_IMAGE_BGR8 ||
                     image.format == AICORE_IMAGE_BGRA8;
    auto channel = [&](int x, int y, int c) -> uint8_t {
        const uint8_t *pixel = image.data +
                               static_cast<size_t>(y) * image.row_stride_bytes +
                               static_cast<size_t>(x) * channels;
        if (channels == 1) return pixel[0];
        return pixel[bgr && c != 1 ? 2 - c : c];
    };
    original_rgba.resize(static_cast<size_t>(width) * height * 4);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t dst = (static_cast<size_t>(y) * width + x) * 4;
            original_rgba[dst + 0] = channel(x, y, 0);
            original_rgba[dst + 1] = channel(x, y, 1);
            original_rgba[dst + 2] = channel(x, y, 2);
            original_rgba[dst + 3] =
                    channels == 4
                            ? image.data[static_cast<size_t>(y) *
                                                 image.row_stride_bytes +
                                         static_cast<size_t>(x) * channels + 3]
                            : 255;
        }
    }
    aicore::img::Image source;
    if (!aicore::img::image_from_view(image, source)) {
        err = "invalid image view";
        return false;
    }
    std::vector<uint8_t> resized;
    if (birefnet) {
        resized = aicore::img::resize_u8_antialias(
                          source, size, size,
                          aicore::img::ResampleFilter::Bilinear,
                          aicore::img::ResampleImpl::kPil13)
                          .rgb;
    } else {
        resized.resize(static_cast<size_t>(size) * size * 3);
        aicore::img::cv_resize_linear_u8(source, resized.data(), size, size, 3);
    }
    input_nchw.resize(static_cast<size_t>(3) * size * size);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            for (int c = 0; c < 3; ++c) {
                const float value =
                        resized[(static_cast<size_t>(y) * size + x) * 3 + c] /
                        255.f;
                input_nchw[(static_cast<size_t>(c) * size + y) * size + x] =
                        (value - mean[c]) / std[c];
            }
        }
    }
    return true;
}

bool upsample_alpha(const std::vector<float> &alpha,
                    int alpha_width,
                    int alpha_height,
                    int width,
                    int height,
                    std::vector<uint8_t> &out_alpha8,
                    std::string &err,
                    bool normalized_linear,
                    bool birefnet) {
    if (alpha_width <= 0 || alpha_height <= 0 || width <= 0 || height <= 0 ||
        alpha.size() != (size_t)alpha_width * alpha_height) {
        err = "invalid alpha matte shape";
        return false;
    }
    if (normalized_linear) {
        std::vector<float> resized(static_cast<size_t>(width) * height);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                resized[static_cast<size_t>(y) * width + x] = resize_bilinear(
                        [&](int px, int py) {
                            return alpha[static_cast<size_t>(py) * alpha_width +
                                         px];
                        },
                        alpha_width, alpha_height, width, height, x, y);
            }
        }
        const auto extrema =
                std::minmax_element(resized.begin(), resized.end());
        const float minimum = *extrema.first;
        const float range = *extrema.second - minimum;
        out_alpha8.resize(resized.size());
        for (size_t i = 0; i < resized.size(); ++i) {
            // A constant source matte normalizes to NaN, which NumPy casts
            // to zero. Define the same empty alpha without undefined casts.
            out_alpha8[i] =
                    range > 0.f
                            ? static_cast<uint8_t>(std::clamp(
                                      (resized[i] - minimum) / range * 255.f,
                                      0.f, 255.f))
                            : 0;
        }
        return true;
    }
    if (birefnet) {
        // Upstream ToPILImage quantizes the sigmoid output BEFORE the PIL
        // default bicubic resize. Resizing float alpha first changes edges.
        std::vector<uint8_t> quantized(alpha.size());
        for (size_t i = 0; i < alpha.size(); ++i)
            quantized[i] = static_cast<uint8_t>(std::clamp(alpha[i], 0.f, 1.f) *
                                                255.f);
        const aicore_image_view matte{
                quantized.data(), alpha_width, alpha_height,
                static_cast<size_t>(alpha_width), AICORE_IMAGE_GRAY8};
        aicore::img::Image source;
        if (!aicore::img::image_from_view(matte, source)) {
            err = "invalid alpha matte view";
            return false;
        }
        const auto resized = aicore::img::resize_u8_antialias(
                source, width, height, aicore::img::ResampleFilter::Bicubic,
                aicore::img::ResampleImpl::kPil13);
        out_alpha8.resize(static_cast<size_t>(width) * height);
        for (size_t i = 0; i < out_alpha8.size(); ++i)
            out_alpha8[i] = resized.rgb[i * 3];
        return true;
    }
    out_alpha8.resize((size_t)width * height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float value = resize_bicubic(
                    [&](int px, int py) {
                        return alpha[(size_t)py * alpha_width + px];
                    },
                    alpha_width, alpha_height, width, height, x, y);
            out_alpha8[(size_t)y * width + x] =
                    (uint8_t)std::lround(std::clamp(value, 0.f, 1.f) * 255.f);
        }
    }
    return true;
}

bool compose_alpha(std::vector<uint8_t> &rgba,
                   int width,
                   int height,
                   const std::vector<float> &alpha,
                   int alpha_width,
                   int alpha_height,
                   std::string &err,
                   bool normalized_linear,
                   bool birefnet) {
    if (width <= 0 || height <= 0 || alpha_width <= 0 || alpha_height <= 0 ||
        rgba.size() != (size_t)width * height * 4 ||
        alpha.size() != (size_t)alpha_width * alpha_height) {
        err = "invalid result image shape";
        return false;
    }
    std::vector<uint8_t> alpha8;
    if (!upsample_alpha(alpha, alpha_width, alpha_height, width, height, alpha8,
                        err, normalized_linear, birefnet))
        return false;
    for (size_t i = 0; i < alpha8.size(); ++i) {
        if (normalized_linear) {
            // Pillow paste onto transparent RGBA uses rounded division by
            // 255 for every source channel, including its original alpha.
            for (int c = 0; c < 4; ++c) {
                const unsigned value = rgba[i * 4 + c] * alpha8[i] + 128;
                rgba[i * 4 + c] = (value + (value >> 8)) >> 8;
            }
        } else {
            rgba[i * 4 + 3] = alpha8[i];
        }
    }
    return true;
}

bool encode_result_png(std::vector<uint8_t> &rgba,
                       int width,
                       int height,
                       const std::vector<float> &alpha,
                       int alpha_width,
                       int alpha_height,
                       std::vector<uint8_t> &png,
                       std::string &err,
                       bool normalized_linear,
                       bool birefnet) {
    /* Composite in-place: `rgba` is exclusively owned by the caller after the
     * request, so no defensive copy is needed (was a full-frame memcpy). */
    if (!compose_alpha(rgba, width, height, alpha, alpha_width, alpha_height,
                       err, normalized_linear, birefnet)) {
        return false;
    }
    png.clear();
    QImage qimg(rgba.data(), width, height, width * 4, QImage::Format_RGBA8888);
    QByteArray ba;
    QBuffer buf(&ba);
    if (!qimg.save(&buf, "PNG")) {
        err = "PNG encode failed";
        return false;
    }
    png.assign(reinterpret_cast<const uint8_t *>(ba.constData()),
               reinterpret_cast<const uint8_t *>(ba.constData()) + ba.size());
    return true;
}

}  // namespace rmbg
