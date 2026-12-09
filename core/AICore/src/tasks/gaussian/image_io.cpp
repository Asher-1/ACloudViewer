// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Qt-based image I/O implementation for FreeSplatter.
// QImage-based loading, center-cropping, and resizing.
#include "tasks/gaussian/image_io.hpp"

#include <QImage>
#include <QImageReader>
#include <QPainter>
#include <algorithm>
#include <cstring>

namespace aicore {
namespace gaussian {

bool append_qimage_chw(const QImage& image_in,
                       int size,
                       std::vector<float>& out,
                       std::string& err) {
    QImage img = image_in.convertToFormat(QImage::Format_RGB888);
    if (image_in.hasAlphaChannel()) {
        // Match the object model's upstream white-background compositing.
        img.fill(Qt::white);
        QPainter painter(&img);
        painter.drawImage(0, 0, image_in);
    }

    // Center-crop to square
    const int w = img.width();
    const int h = img.height();
    const int s = std::min(w, h);
    QImage cropped = img.copy((w - s) / 2, (h - s) / 2, s, s);

    // Resize to model resolution
    QImage resized = cropped.scaled(size, size, Qt::KeepAspectRatioByExpanding,
                                    Qt::SmoothTransformation);
    // scaled with KeepAspectRatioByExpanding should give exactly size x size
    // since the input is already square, but ensure it:
    if (resized.width() != size || resized.height() != size) {
        resized = resized.scaled(size, size, Qt::IgnoreAspectRatio,
                                 Qt::SmoothTransformation);
    }
    resized = resized.convertToFormat(QImage::Format_RGB888);

    // Extract to CHW float[0,1]
    const size_t base = out.size();
    out.resize(base + (size_t)3 * size * size);
    const int stride = resized.bytesPerLine();
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < size; y++) {
            const uchar* line = resized.constScanLine(y);
            for (int x = 0; x < size; x++) {
                out[base + (size_t)c * size * size + y * size + x] =
                        line[x * 3 + c] / 255.0f;
            }
        }
    }
    return true;
}

bool load_image_chw(const std::string& path,
                    int size,
                    std::vector<float>& out,
                    std::string& err) {
    QImageReader reader(QString::fromStdString(path));
    reader.setAutoTransform(true);
    QImage img = reader.read();
    if (img.isNull()) {
        err = "failed to decode image: " + path + " (" +
              reader.errorString().toStdString() + ")";
        return false;
    }

    return append_qimage_chw(img, size, out, err);
}

bool append_image_view_chw(const aicore_image_view& view,
                           int size,
                           std::vector<float>& out,
                           std::string& err) {
    if (view.format != AICORE_IMAGE_RGB8 || view.width <= 0 ||
        view.height <= 0) {
        err = "gaussian image_view must be non-empty AICORE_IMAGE_RGB8";
        return false;
    }
    /* Borrowed-pixel QImage: no copy; the view outlives this call. */
    QImage img(view.data, view.width, view.height, (int)view.row_stride_bytes,
               QImage::Format_RGB888);
    if (img.isNull()) {
        err = "invalid image_view buffer";
        return false;
    }
    return append_qimage_chw(img, size, out, err);
}

bool append_image_views_chw(const aicore_image_view* views,
                            int32_t n_views,
                            int size,
                            std::vector<float>& out,
                            std::string& err) {
    out.clear();
    out.reserve((size_t)n_views * 3 * size * size);
    for (int32_t i = 0; i < n_views; i++) {
        if (!append_image_view_chw(views[i], size, out, err)) {
            return false;
        }
    }
    return true;
}

bool load_images_chw(const std::vector<std::string>& paths,
                     int size,
                     std::vector<float>& out,
                     std::string& err) {
    out.clear();
    out.reserve((size_t)paths.size() * 3 * size * size);
    for (size_t i = 0; i < paths.size(); i++) {
        if (!load_image_chw(paths[i], size, out, err)) {
            return false;
        }
    }
    return true;
}

}  // namespace gaussian
}  // namespace aicore
