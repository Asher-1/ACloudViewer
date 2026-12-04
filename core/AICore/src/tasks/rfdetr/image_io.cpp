// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/rfdetr/image_io.hpp"

#include "common/capi_utils.hpp"
#include "common/image_utils.hpp"
#include "tasks/rfdetr/common.hpp"
#include "tasks/rfdetr/visualize.hpp"

// Qt-based image I/O (matching the gaussian task pattern).
// Qt-based image loading, writing, and resizing.
#include <QBuffer>
#include <QIODevice>
#include <QImage>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <vector>

namespace {

uint8_t image_channel(const rfdetr_image* img, int x, int y, int c) {
    const uint8_t* row = rfdetr_image_rgb_data(img) +
                         static_cast<size_t>(y) * img->row_stride_bytes;
    const uint8_t* pixel = row + static_cast<size_t>(x) * img->channels;
    if (img->channels == 1) return pixel[0];
    return pixel[img->bgr ? 2 - c : c];
}

/// Convert a decoded QImage (any format) to an rfdetr_image (RGB888, HWC).
rfdetr_image* qimage_to_rfdetr(const QImage& img, rfdetr_status* out_status) {
    auto set = [&](rfdetr_status s) {
        if (out_status) *out_status = s;
    };
    if (img.isNull()) {
        set(RFDETR_ERR_DECODE);
        return nullptr;
    }
    aicore::capi::PackedRgb packed = aicore::capi::qimage_to_packed_rgb(img);
    if (packed.data == nullptr) {
        set(RFDETR_ERR_OUT_OF_MEMORY);
        return nullptr;
    }

    rfdetr_image* out = new (std::nothrow) rfdetr_image();
    if (!out) {
        std::free(packed.data);
        set(RFDETR_ERR_OUT_OF_MEMORY);
        return nullptr;
    }
    try {
        out->width = packed.width;
        out->height = packed.height;
        out->channels = 3;
        out->row_stride_bytes = static_cast<size_t>(out->width) * 3;
        out->rgb.assign(packed.data,
                        packed.data + (size_t)packed.width * packed.height * 3);
        std::free(packed.data);
    } catch (const std::bad_alloc&) {
        std::free(packed.data);
        delete out;
        set(RFDETR_ERR_OUT_OF_MEMORY);
        return nullptr;
    }
    set(RFDETR_OK);
    return out;
}

}  // anonymous namespace

extern "C" rfdetr_image* rfdetr_image_load_buffer(const uint8_t* bytes,
                                                  size_t len,
                                                  rfdetr_status* out_status) {
    auto set = [&](rfdetr_status s) {
        if (out_status) *out_status = s;
    };
    if (!bytes || len == 0) {
        set(RFDETR_ERR_INVALID_ARG);
        return nullptr;
    }

    QImage img;
    if (!img.loadFromData(bytes, (int)len)) {
        rfdetr_logf(RFDETR_LOG_ERROR, "QImage::loadFromData failed");
        set(RFDETR_ERR_DECODE);
        return nullptr;
    }
    return qimage_to_rfdetr(img, out_status);
}

extern "C" rfdetr_image* rfdetr_image_from_rgb_buffer(
        const uint8_t* rgb, int width, int height, rfdetr_status* out_status) {
    auto set = [&](rfdetr_status s) {
        if (out_status) *out_status = s;
    };
    if (!rgb || width <= 0 || height <= 0) {
        set(RFDETR_ERR_INVALID_ARG);
        return nullptr;
    }

    /* Guard against overflow on (w * h * 3). On a 64-bit host this is mainly
     * theoretical, but it's free to check and lets callers feeding untrusted
     * stream metadata fail cleanly. */
    const size_t w = (size_t)width;
    const size_t h = (size_t)height;
    if (w > (size_t)-1 / 3 / (h ? h : 1)) {
        set(RFDETR_ERR_INVALID_ARG);
        return nullptr;
    }
    const size_t nbytes = w * h * 3;

    auto* img = new (std::nothrow) rfdetr_image();
    if (!img) {
        set(RFDETR_ERR_OUT_OF_MEMORY);
        return nullptr;
    }
    try {
        img->width = width;
        img->height = height;
        img->channels = 3;
        img->row_stride_bytes = static_cast<size_t>(width) * 3;
        img->rgb.assign(rgb, rgb + nbytes);
    } catch (const std::bad_alloc&) {
        delete img;
        set(RFDETR_ERR_OUT_OF_MEMORY);
        return nullptr;
    }
    set(RFDETR_OK);
    return img;
}

rfdetr_image* rfdetr_image_borrow_rgb(const uint8_t* rgb,
                                      int width,
                                      int height,
                                      rfdetr_status* out_status) {
    return rfdetr_image_borrow_view(rgb, width, height, 3, false,
                                    static_cast<size_t>(width) * 3, out_status);
}

rfdetr_image* rfdetr_image_borrow_view(const uint8_t* data,
                                       int width,
                                       int height,
                                       int channels,
                                       bool bgr,
                                       size_t row_stride_bytes,
                                       rfdetr_status* out_status) {
    auto set = [&](rfdetr_status s) {
        if (out_status) *out_status = s;
    };
    if (!data || width <= 0 || height <= 0 ||
        (channels != 1 && channels != 3 && channels != 4) ||
        row_stride_bytes < static_cast<size_t>(width) * channels) {
        set(RFDETR_ERR_INVALID_ARG);
        return nullptr;
    }
    auto* img = new (std::nothrow) rfdetr_image();
    if (!img) {
        set(RFDETR_ERR_OUT_OF_MEMORY);
        return nullptr;
    }
    img->width = width;
    img->height = height;
    img->channels = channels;
    img->bgr = bgr;
    img->row_stride_bytes = row_stride_bytes;
    img->borrowed_rgb = data; /* no pixel copy: caller keeps buffer alive */
    set(RFDETR_OK);
    return img;
}

extern "C" rfdetr_image* rfdetr_image_load_file(const char* path,
                                                rfdetr_status* out_status) {
    auto set = [&](rfdetr_status s) {
        if (out_status) *out_status = s;
    };
    if (!path) {
        set(RFDETR_ERR_INVALID_ARG);
        return nullptr;
    }

    QImage img(QString::fromUtf8(path));
    if (img.isNull()) {
        rfdetr_logf(RFDETR_LOG_ERROR, "image_load_file: cannot decode '%s'",
                    path);
        set(RFDETR_ERR_FILE_NOT_FOUND);
        return nullptr;
    }
    return qimage_to_rfdetr(img, out_status);
}

extern "C" void rfdetr_image_free(rfdetr_image* img) { delete img; }

extern "C" int rfdetr_image_width(const rfdetr_image* img) {
    return img ? img->width : 0;
}

extern "C" int rfdetr_image_height(const rfdetr_image* img) {
    return img ? img->height : 0;
}

extern "C" const uint8_t* rfdetr_image_rgb_data(const rfdetr_image* img) {
    if (!img) return nullptr;
    return img->borrowed_rgb != nullptr ? img->borrowed_rgb : img->rgb.data();
}

extern "C" rfdetr_status rfdetr_render(const rfdetr_image* img,
                                       const rfdetr_detection* detections,
                                       size_t n,
                                       const char* out_path) {
    if (!img || !out_path) return RFDETR_ERR_INVALID_ARG;

    /* Copy so we don't mutate the caller's image. */
    rfdetr_image copy;
    try {
        copy = *img; /* deep copy of pixel buffer */
    } catch (const std::bad_alloc&) {
        return RFDETR_ERR_OUT_OF_MEMORY;
    }
    /* A borrowed image only carries a pointer (borrowed_rgb) with an empty
     * rgb vector; the struct copy above copied the pointer, not the pixels.
     * Materialize the pixels here because the in-place overlay passes below
     * address img->rgb directly. */
    if (img->borrowed_rgb != nullptr) {
        try {
            const size_t nbytes = (size_t)img->width * (size_t)img->height * 3;
            copy.rgb.resize(nbytes);
            for (int y = 0; y < img->height; ++y)
                for (int x = 0; x < img->width; ++x)
                    for (int c = 0; c < 3; ++c)
                        copy.rgb[(static_cast<size_t>(y) * img->width + x) * 3 +
                                 c] = image_channel(img, x, y, c);
            copy.borrowed_rgb = nullptr;
            copy.channels = 3;
            copy.bgr = false;
            copy.row_stride_bytes = static_cast<size_t>(copy.width) * 3;
        } catch (const std::bad_alloc&) {
            return RFDETR_ERR_OUT_OF_MEMORY;
        }
    }
    /* First pass: tint each masked region with the detection's class color
     * (segmentation models only — no-op for detection-only models). Doing
     * this in a separate pass before the boxes ensures bbox strokes and
     * label backgrounds always sit on top of the mask shading. */
    for (size_t i = 0; i < n; ++i) {
        rfdetr_visualize_overlay_mask(&copy, detections[i], /*alpha*/ 0.4f);
    }
    /* Second pass: draw the box outline and label for each detection. */
    for (size_t i = 0; i < n; ++i) {
        rfdetr_visualize_draw_box(&copy, detections[i], /*thickness*/ 3);
    }

    QImage qimg(copy.rgb.data(), copy.width, copy.height, copy.width * 3,
                QImage::Format_RGB888);
    if (!qimg.save(QString::fromUtf8(out_path), "PNG")) {
        rfdetr_logf(RFDETR_LOG_ERROR, "QImage::save failed for '%s'", out_path);
        return RFDETR_ERR_IO;
    }
    return RFDETR_OK;
}

extern "C" rfdetr_status rfdetr_write_gray_png(const char* path,
                                               const uint8_t* data,
                                               int width,
                                               int height) {
    if (!path || !data || width <= 0 || height <= 0)
        return RFDETR_ERR_INVALID_ARG;
    QImage qimg(data, width, height, width, QImage::Format_Grayscale8);
    if (!qimg.save(QString::fromUtf8(path), "PNG")) {
        rfdetr_logf(RFDETR_LOG_ERROR, "QImage::save (gray) failed for '%s'",
                    path);
        return RFDETR_ERR_IO;
    }
    return RFDETR_OK;
}

bool rfdetr_encode_gray_png(const uint8_t* data,
                            int width,
                            int height,
                            std::vector<uint8_t>& out) {
    out.clear();
    if (!data || width <= 0 || height <= 0) return false;
    QImage qimg(data, width, height, width, QImage::Format_Grayscale8);
    QByteArray ba;
    QBuffer buf(&ba);
    if (!qimg.save(&buf, "PNG")) return false;
    out.assign(reinterpret_cast<const uint8_t*>(ba.constData()),
               reinterpret_cast<const uint8_t*>(ba.constData()) + ba.size());
    return !out.empty();
}

extern "C" rfdetr_status rfdetr_preprocess(const rfdetr_image* img,
                                           int target_w,
                                           int target_h,
                                           const float mean[3],
                                           const float std_[3],
                                           RfDetrResizeMode resize_mode,
                                           float** out_data,
                                           int* out_w,
                                           int* out_h) {
    if (!img || !out_data || !out_w || !out_h || !mean || !std_) {
        return RFDETR_ERR_INVALID_ARG;
    }
    if (target_w <= 0 || target_h <= 0) return RFDETR_ERR_INVALID_ARG;
    if (img->width <= 0 || img->height <= 0 ||
        rfdetr_image_rgb_data(img) == nullptr) {
        return RFDETR_ERR_INVALID_ARG;
    }

    /* Allocate the normalized F32 NCHW output first, then fill it via the
     * resize path selected by GGUF metadata.
     *
     * ggml ne = (W, H, 3, 1): ne[0]=W fastest-varying. Memory order:
     *   offset(c, h, w) = c*H*W + h*W + w
     * That's NCHW row-major where w is fastest. */
    const size_t n_elems = (size_t)target_w * (size_t)target_h * 3;
    float* buf = (float*)std::malloc(n_elems * sizeof(float));
    if (!buf) return RFDETR_ERR_OUT_OF_MEMORY;

    if (resize_mode == RfDetrResizeMode::PilBilinear) {
        aicore::img::Image source;
        source.width = img->width;
        source.height = img->height;
        source.channels = img->channels;
        source.bgr = img->bgr;
        source.row_stride_bytes = img->row_stride_bytes;
        source.borrowed_data = rfdetr_image_rgb_data(img);
        const auto resized = aicore::img::resize_u8_antialias(
                source, target_w, target_h,
                aicore::img::ResampleFilter::Bilinear,
                aicore::img::ResampleImpl::kPil13);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < target_h; ++y)
                for (int x = 0; x < target_w; ++x) {
                    const float v =
                            resized.data()[(static_cast<size_t>(y) * target_w +
                                            x) * 3 +
                                           c] /
                            255.0f;
                    buf[(static_cast<size_t>(c) * target_h + y) * target_w +
                        x] = (v - mean[c]) / std_[c];
                }
    } else if (resize_mode == RfDetrResizeMode::BilinearNoAntialias) {
        /* RF-DETR 1.9 uses torchvision F.resize(..., antialias=False) at
         * inference to match its cv2.INTER_LINEAR training pipeline: plain
         * bilinear with align_corners=false (half-pixel source centers), no
         * prefilter, and no round-trip through uint8. A generic smooth
         * resampler instead applies a wide antialias filter and rounds back
         * to uint8, which materially shifts borderline detection scores.
         *
         * Source coordinates and interpolation weights are computed in
         * double. In float they drift: ((float)w + 0.5f) * scale_x - 0.5f
         * loses enough of the fraction on wide sources (~1.5e-4 of a weight
         * at width 2471) to move a normalized output value by ~5e-5, and the
         * error grows with the source width. The sampled pixels and the
         * output stay float. */
        const double scale_x = (double)img->width / (double)target_w;
        const double scale_y = (double)img->height / (double)target_h;
        for (int h = 0; h < target_h; ++h) {
            const double src_y = ((double)h + 0.5) * scale_y - 0.5;
            const int y0_raw = (int)std::floor(src_y);
            const int y0 = std::clamp(y0_raw, 0, img->height - 1);
            const int y1 = std::clamp(y0_raw + 1, 0, img->height - 1);
            const float wy = (float)(src_y - (double)y0_raw);

            for (int w = 0; w < target_w; ++w) {
                const double src_x = ((double)w + 0.5) * scale_x - 0.5;
                const int x0_raw = (int)std::floor(src_x);
                const int x0 = std::clamp(x0_raw, 0, img->width - 1);
                const int x1 = std::clamp(x0_raw + 1, 0, img->width - 1);
                const float wx = (float)(src_x - (double)x0_raw);

                for (int c = 0; c < 3; ++c) {
                    const float p00 = (float)image_channel(img, x0, y0, c);
                    const float p01 = (float)image_channel(img, x1, y0, c);
                    const float p10 = (float)image_channel(img, x0, y1, c);
                    const float p11 = (float)image_channel(img, x1, y1, c);
                    const float top = p00 + (p01 - p00) * wx;
                    const float bottom = p10 + (p11 - p10) * wx;
                    float v = (top + (bottom - top) * wy) / 255.0f;
                    v = (v - mean[c]) / std_[c];
                    buf[(size_t)c * target_h * target_w + (size_t)h * target_w +
                        w] = v;
                }
            }
        }
    } else {
        /* Legacy path, preserved so GGUFs converted before
         * rfdetr.preprocess.resize_mode existed keep their exact outputs.
         * Input is uint8 RGB packed HWC. */
        std::vector<uint8_t> packed;
        QImage src;
        if (img->bgr) {
            packed.resize(static_cast<size_t>(img->width) * img->height * 3);
            for (int y = 0; y < img->height; ++y)
                for (int x = 0; x < img->width; ++x)
                    for (int c = 0; c < 3; ++c)
                        packed[(static_cast<size_t>(y) * img->width + x) * 3 +
                               c] = image_channel(img, x, y, c);
            src = QImage(packed.data(), img->width, img->height, img->width * 3,
                         QImage::Format_RGB888);
        } else {
            const QImage::Format format =
                    img->channels == 1   ? QImage::Format_Grayscale8
                    : img->channels == 4 ? QImage::Format_RGBA8888
                                         : QImage::Format_RGB888;
            src = QImage(rfdetr_image_rgb_data(img), img->width, img->height,
                         static_cast<int>(img->row_stride_bytes), format);
        }
        QImage resized = src.scaled(target_w, target_h, Qt::IgnoreAspectRatio,
                                    Qt::SmoothTransformation);
        resized = resized.convertToFormat(QImage::Format_RGB888);

        for (int c = 0; c < 3; ++c) {
            for (int h = 0; h < target_h; ++h) {
                const uchar* line = resized.constScanLine(h);
                for (int w = 0; w < target_w; ++w) {
                    float v = line[w * 3 + c] / 255.0f;
                    v = (v - mean[c]) / std_[c];
                    buf[(size_t)c * target_h * target_w + (size_t)h * target_w +
                        w] = v;
                }
            }
        }
    }

    *out_data = buf;
    *out_w = target_w;
    *out_h = target_h;
    return RFDETR_OK;
}
