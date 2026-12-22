// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/multi_view_recon/multi_view_recon_metrics.hpp"

#include "aicore/runtime_capi.h"

#include <json/json.h>
#include <zlib.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace multi_view_recon {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// ---------------------------------------------------------------- utilities

bool readFileBytes(const std::string& path,
                   std::vector<uint8_t>* out,
                   std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        *error = "cannot open " + path;
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size <= 0) {
        *error = "empty file " + path;
        return false;
    }
    in.seekg(0, std::ios::beg);
    out->resize((size_t)size);
    if (!in.read(reinterpret_cast<char*>(out->data()), size)) {
        *error = "cannot read " + path;
        return false;
    }
    return true;
}

inline uint16_t le16(const uint8_t* p) {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

inline uint32_t le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

inline uint64_t le64(const uint8_t* p) {
    return (uint64_t)le32(p) | ((uint64_t)le32(p + 4) << 32);
}

inline float halfToFloat(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 113;  // 127 - 14
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline float leFloat(const uint8_t* p) {
    const uint32_t bits = le32(p);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

int roundHalfEven(double v) {
    const double f = std::floor(v);
    const double diff = v - f;
    if (diff > 0.5) return (int)f + 1;
    if (diff < 0.5) return (int)f;
    return ((int)f % 2 == 0) ? (int)f : (int)f + 1;
}

std::string lowerExt(const std::filesystem::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return ext;
}

std::string fileStem(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    std::string base =
            slash == std::string::npos ? path : path.substr(slash + 1);
    const size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && dot > 0) base.resize(dot);
    return base;
}

std::string fileBaseName(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// ---------------------------------------------------------------- EXR reader

struct ExrImage {
    int w = 0;
    int h = 0;
    std::vector<float> data;
};

bool readCStr(const std::vector<uint8_t>& buf,
              size_t* off,
              std::string* out,
              bool* is_empty = nullptr) {
    const size_t start = *off;
    while (*off < buf.size() && buf[*off] != 0) ++(*off);
    if (*off >= buf.size()) return false;
    if (out != nullptr) {
        out->assign(reinterpret_cast<const char*>(buf.data() + start),
                    *off - start);
    }
    if (is_empty != nullptr) *is_empty = (*off == start);
    ++(*off);
    return true;
}

// Minimal OpenEXR single-channel scanline reader covering the ETH3D/IPC GT
// format: single part, scanline, HALF/FLOAT/UINT channel, NONE/ZIPS/ZIP
// compression (ZIP uses the OpenEXR predictor + even/odd byte split).
bool loadExrDepth(const std::string& path, ExrImage* out, std::string* error) {
    std::vector<uint8_t> buf;
    if (!readFileBytes(path, &buf, error)) return false;
    if (buf.size() < 16 || le32(buf.data()) != 0x01312f76u) {
        *error = "not an OpenEXR file: " + path;
        return false;
    }
    const uint32_t version = le32(buf.data() + 4);
    if ((version & 0xffu) != 2u) {
        *error = "unsupported OpenEXR version in " + path;
        return false;
    }
    if ((version & 0x200u) != 0) {
        *error = "tiled OpenEXR is not supported: " + path;
        return false;
    }
    size_t off = 8;
    int compression = -1;
    int width = 0, height = 0;
    bool have_window = false;
    int channel_count = 0;
    int pixel_type = -1;
    std::string channel_name;
    while (true) {
        std::string name;
        bool empty = false;
        if (!readCStr(buf, &off, &name, &empty)) {
            *error = "truncated OpenEXR header: " + path;
            return false;
        }
        if (empty) break;
        std::string type;
        if (!readCStr(buf, &off, &type) || off + 4 > buf.size()) {
            *error = "truncated OpenEXR attribute: " + path;
            return false;
        }
        const uint32_t size = le32(buf.data() + off);
        off += 4;
        if (size > buf.size() - off) {
            *error = "corrupt OpenEXR attribute size: " + path;
            return false;
        }
        const uint8_t* value = buf.data() + off;
        if (name == "channels") {
            size_t p = 0;
            while (p < size && value[p] != 0) {
                const size_t start = p;
                while (p < size && value[p] != 0) ++p;
                if (p + 1 + 16 > size) {
                    *error = "corrupt OpenEXR channel list: " + path;
                    return false;
                }
                std::string ch(reinterpret_cast<const char*>(value + start),
                               p - start);
                ++p;  // NUL
                const int ptype = (int)le32(value + p);
                ++channel_count;
                if (channel_count == 1 || ch == "Y") {
                    channel_name = ch;
                    pixel_type = ptype;
                }
                p += 16;
            }
        } else if (name == "compression") {
            if (size < 1) {
                *error = "corrupt OpenEXR compression attribute: " + path;
                return false;
            }
            compression = value[0];
        } else if (name == "dataWindow") {
            if (size < 16) {
                *error = "corrupt OpenEXR dataWindow attribute: " + path;
                return false;
            }
            const int xmin = (int)le32(value + 0);
            const int ymin = (int)le32(value + 4);
            const int xmax = (int)le32(value + 8);
            const int ymax = (int)le32(value + 12);
            width = xmax - xmin + 1;
            height = ymax - ymin + 1;
            have_window = true;
        }
        off += size;
    }
    if (!have_window || width <= 0 || height <= 0) {
        *error = "OpenEXR without dataWindow: " + path;
        return false;
    }
    if (channel_count != 1 || pixel_type < 0 || pixel_type > 2) {
        *error = "unsupported OpenEXR channel layout in " + path;
        return false;
    }
    int lines_per_chunk = 1;
    if (compression == 0) {
        lines_per_chunk = 1;
    } else if (compression == 2) {
        lines_per_chunk = 1;
    } else if (compression == 3) {
        lines_per_chunk = 16;
    } else {
        *error = "unsupported OpenEXR compression (" +
                 std::to_string(compression) + ") in " + path;
        return false;
    }
    const int bpp = pixel_type == 1 ? 2 : 4;
    const size_t row_bytes = (size_t)width * (size_t)bpp;
    const size_t num_chunks =
            (size_t)((height + lines_per_chunk - 1) / lines_per_chunk);
    if (num_chunks > (buf.size() - off) / 8) {
        *error = "truncated OpenEXR offset table: " + path;
        return false;
    }
    out->w = width;
    out->h = height;
    out->data.assign((size_t)width * (size_t)height, 0.0f);
    std::vector<uint8_t> tmp;
    std::vector<uint8_t> reordered;
    // Re-read yMin for row placement from the dataWindow attribute.
    // Data window origin is normally (0,0); parse it above as ymin is local.
    // We stored only width/height, so recover yMin from the header value by
    // scanning the parsed header once more is avoided: keep yMin by re-reading.
    int y_min = 0;
    {
        size_t p = 8;
        while (p < buf.size()) {
            std::string name;
            bool empty = false;
            if (!readCStr(buf, &p, &name, &empty) || empty) break;
            std::string type;
            if (!readCStr(buf, &p, &type) || p + 4 > buf.size()) break;
            const uint32_t sz = le32(buf.data() + p);
            p += 4;
            if (sz > buf.size() - p) break;
            if (name == "dataWindow" && sz >= 16) {
                y_min = (int)le32(buf.data() + p + 4);
                break;
            }
            p += sz;
        }
    }
    for (size_t chunk = 0; chunk < num_chunks; ++chunk) {
        const uint64_t chunk_off = le64(buf.data() + off + chunk * 8);
        if (chunk_off + 8 > buf.size()) {
            *error = "corrupt OpenEXR chunk offset: " + path;
            return false;
        }
        const int y = (int)le32(buf.data() + chunk_off);
        const int data_size = (int)le32(buf.data() + chunk_off + 4);
        if (data_size < 0 ||
            (size_t)data_size > buf.size() - (size_t)chunk_off - 8) {
            *error = "corrupt OpenEXR chunk size: " + path;
            return false;
        }
        const int row0 = y - y_min;
        const int chunk_h = std::min(lines_per_chunk, height - row0);
        if (row0 < 0 || chunk_h <= 0) continue;
        const size_t raw_size = (size_t)chunk_h * row_bytes;
        const uint8_t* payload = buf.data() + chunk_off + 8;
        if (compression != 0) {
            tmp.assign(raw_size, 0);
            uLongf dest_len = (uLongf)raw_size;
            const int zr = ::uncompress(tmp.data(), &dest_len, payload,
                                        (uLong)data_size);
            if (zr != Z_OK || dest_len < (uLongf)raw_size) {
                *error = "OpenEXR ZIP decompression failed: " + path;
                return false;
            }
            for (size_t k = 1; k < raw_size; ++k) {
                tmp[k] = (uint8_t)((int)tmp[k - 1] + (int)tmp[k] - 128);
            }
            reordered.assign(raw_size, 0);
            const size_t half = (raw_size + 1) / 2;
            size_t p1 = 0, p2 = half;
            for (size_t k = 0; k + 1 < raw_size; k += 2) {
                reordered[k] = tmp[p1++];
                reordered[k + 1] = tmp[p2++];
            }
            if (raw_size & 1u) reordered[raw_size - 1] = tmp[p1++];
            payload = reordered.data();
        }
        for (int row = 0; row < chunk_h; ++row) {
            const uint8_t* src = payload + (size_t)row * row_bytes;
            float* dst =
                    out->data.data() + (size_t)(row0 + row) * (size_t)width;
            for (int x = 0; x < width; ++x) {
                if (pixel_type == 1) {
                    dst[x] = halfToFloat(le16(src + (size_t)x * 2));
                } else if (pixel_type == 2) {
                    dst[x] = leFloat(src + (size_t)x * 4);
                } else {
                    dst[x] = (float)le32(src + (size_t)x * 4);
                }
            }
        }
    }
    return true;
}

// --------------------------------------------------------------- scene meta

struct GtFrameInfo {
    std::string frame_name;
    std::string image_rel;
    std::string depth_rel;
    bool has_pose = false;
    double c2w[16] = {0};
    bool has_intrinsics = false;
    double K[4] = {0, 0, 0, 0};  // fx, fy, cx, cy
    int w = 0;
    int h = 0;
};

struct GtScene {
    std::string root;
    std::string meta_path;
    std::vector<GtFrameInfo> frames;
};

bool loadGtScene(const std::string& gt_path,
                 GtScene* scene,
                 std::string* error) {
    std::filesystem::path p(gt_path);
    std::error_code ec;
    if (std::filesystem::is_directory(p, ec)) {
        scene->root = p.string();
        scene->meta_path = (p / "scene_meta.json").string();
    } else {
        scene->meta_path = p.string();
        scene->root = p.parent_path().string();
    }
    std::vector<uint8_t> bytes;
    if (!readFileBytes(scene->meta_path, &bytes, error)) return false;
    Json::CharReaderBuilder builder;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Json::Value root;
    std::string errors;
    const char* begin = reinterpret_cast<const char*>(bytes.data());
    if (!reader->parse(begin, begin + bytes.size(), &root, &errors)) {
        *error = "invalid scene_meta.json " + scene->meta_path + ": " + errors;
        return false;
    }
    const Json::Value frames = root["frames"];
    if (!frames.isArray()) {
        *error = "scene_meta.json has no frames array: " + scene->meta_path;
        return false;
    }
    scene->frames.clear();
    scene->frames.reserve(frames.size());
    for (const Json::Value& f : frames) {
        if (!f.isObject()) continue;
        GtFrameInfo info;
        if (f["frame_name"].isString()) {
            info.frame_name = f["frame_name"].asString();
        }
        if (f["image"].isString()) info.image_rel = f["image"].asString();
        if (info.image_rel.empty() && f["file_path"].isString()) {
            info.image_rel = f["file_path"].asString();
        }
        if (info.frame_name.empty()) info.frame_name = fileStem(info.image_rel);
        if (f["depth"].isString()) info.depth_rel = f["depth"].asString();
        if (info.depth_rel.empty() && f["depth_path"].isString()) {
            info.depth_rel = f["depth_path"].asString();
        }
        if (f["w"].isNumeric()) info.w = f["w"].asInt();
        if (f["h"].isNumeric()) info.h = f["h"].asInt();
        const Json::Value tm = f["transform_matrix"];
        if (tm.isArray() && tm.size() >= 3) {
            bool ok = true;
            double m[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
            for (int r = 0; r < 3 && ok; ++r) {
                const Json::Value row = tm[(Json::ArrayIndex)r];
                if (!row.isArray() || row.size() < 4) {
                    ok = false;
                    break;
                }
                for (int c = 0; c < 4; ++c) {
                    if (!row[(Json::ArrayIndex)c].isNumeric()) {
                        ok = false;
                        break;
                    }
                    m[r * 4 + c] = row[(Json::ArrayIndex)c].asDouble();
                }
            }
            if (ok && tm.size() >= 4 && tm[3].isArray() && tm[3].size() >= 4) {
                for (int c = 0; c < 4; ++c) {
                    if (tm[3][(Json::ArrayIndex)c].isNumeric()) {
                        m[12 + c] = tm[3][(Json::ArrayIndex)c].asDouble();
                    }
                }
            }
            if (ok) {
                info.has_pose = true;
                std::memcpy(info.c2w, m, sizeof(m));
            }
        }
        double fl_x = 0, fl_y = 0, cx = 0, cy = 0;
        if (f["fl_x"].isNumeric() && f["fl_y"].isNumeric() &&
            f["cx"].isNumeric() && f["cy"].isNumeric()) {
            fl_x = f["fl_x"].asDouble();
            fl_y = f["fl_y"].asDouble();
            cx = f["cx"].asDouble();
            cy = f["cy"].asDouble();
            if (fl_x > 0 && fl_y > 0) {
                info.has_intrinsics = true;
                info.K[0] = fl_x;
                info.K[1] = fl_y;
                info.K[2] = cx;
                info.K[3] = cy;
            }
        } else if (f["fx"].isNumeric() && f["fy"].isNumeric() &&
                   f["cx"].isNumeric() && f["cy"].isNumeric()) {
            fl_x = f["fx"].asDouble();
            fl_y = f["fy"].asDouble();
            cx = f["cx"].asDouble();
            cy = f["cy"].asDouble();
            if (fl_x > 0 && fl_y > 0) {
                info.has_intrinsics = true;
                info.K[0] = fl_x;
                info.K[1] = fl_y;
                info.K[2] = cx;
                info.K[3] = cy;
            }
        } else if (f["intrinsics"].isArray()) {
            const Json::Value intr = f["intrinsics"];
            if (intr.size() == 3 && intr[0].isArray() && intr[0].size() >= 3 &&
                intr[1].isArray() && intr[1].size() >= 3 &&
                intr[0][0].isNumeric() && intr[1][1].isNumeric() &&
                intr[0][2].isNumeric() && intr[1][2].isNumeric()) {
                info.has_intrinsics = true;
                info.K[0] = intr[0][0].asDouble();
                info.K[1] = intr[1][1].asDouble();
                info.K[2] = intr[0][2].asDouble();
                info.K[3] = intr[1][2].asDouble();
            } else if (intr.size() == 4) {
                bool ok = true;
                for (int k = 0; k < 4; ++k) {
                    if (!intr[(Json::ArrayIndex)k].isNumeric()) ok = false;
                }
                if (ok) {
                    info.has_intrinsics = true;
                    for (int k = 0; k < 4; ++k) {
                        info.K[k] = intr[(Json::ArrayIndex)k].asDouble();
                    }
                }
            }
        }
        if (info.frame_name.empty() && info.image_rel.empty()) continue;
        scene->frames.push_back(std::move(info));
    }
    if (scene->frames.empty()) {
        *error = "scene_meta.json contains no usable frames: " +
                 scene->meta_path;
        return false;
    }
    return true;
}

// ----------------------------------------------------------- GT alignment

struct AlignedGt {
    int w = 0;
    int h = 0;
    std::vector<float> depth;
    std::vector<uint8_t> content;
    double K[4] = {0, 0, 0, 0};
    bool has_depth = false;
    bool has_K = false;
};

struct CropRect {
    int x = 0, y = 0, w = 0, h = 0;
};

CropRect cropToSupportedAspect(int w, int h) {
    const double aspect = (double)h / (double)std::max(w, 1);
    if (aspect < 0.5) {
        const int crop_w = std::min(w, std::max(1, roundHalfEven(h / 0.5)));
        const int left = std::max((w - crop_w) / 2, 0);
        return CropRect{left, 0, crop_w, h};
    }
    if (aspect > 2.0) {
        const int crop_h = std::min(h, std::max(1, roundHalfEven(w * 2.0)));
        const int top = std::max((h - crop_h) / 2, 0);
        return CropRect{0, top, w, crop_h};
    }
    return CropRect{0, 0, w, h};
}

// Nearest-neighbour resample. cv2_mapping reproduces cv2.resize(...,
// INTER_NEAREST) (x -> floor(x * src / dst)); otherwise half-pixel centered
// mapping is used (matching the AICore/PIL resize geometry).
void resizeNearest(const float* src,
                   int sw,
                   int sh,
                   float* dst,
                   int dw,
                   int dh,
                   bool cv2_mapping) {
    if (sw == dw && sh == dh) {
        std::memcpy(dst, src, (size_t)sw * (size_t)sh * sizeof(float));
        return;
    }
    for (int y = 0; y < dh; ++y) {
        int sy;
        if (cv2_mapping) {
            sy = std::min(sh - 1, (int)((double)y * sh / dh));
        } else {
            sy = std::min(sh - 1, (int)std::floor((y + 0.5) * (double)sh / dh));
        }
        sy = std::max(0, sy);
        const float* srow = src + (size_t)sy * sw;
        float* drow = dst + (size_t)y * dw;
        for (int x = 0; x < dw; ++x) {
            int sx;
            if (cv2_mapping) {
                sx = std::min(sw - 1, (int)((double)x * sw / dw));
            } else {
                sx = std::min(sw - 1,
                              (int)std::floor((x + 0.5) * (double)sw / dw));
            }
            sx = std::max(0, sx);
            drow[x] = srow[sx];
        }
    }
}

// Official MapAnything camera_matrix_of_crop (principal point centered):
// opencv -> colmap (+0.5), scale rows, subtract crop offset, colmap -> opencv
// (-0.5). Margin offset is written when off_* is non-null.
void cameraMatrixOfCrop(const double K[4],
                        double in_w,
                        double in_h,
                        double out_w,
                        double out_h,
                        double scaling,
                        double outK[4],
                        double* off_x = nullptr,
                        double* off_y = nullptr) {
    const double ox = 0.5 * (in_w * scaling - out_w);
    const double oy = 0.5 * (in_h * scaling - out_h);
    outK[0] = K[0] * scaling;
    outK[1] = K[1] * scaling;
    outK[2] = (K[2] + 0.5) * scaling - ox - 0.5;
    outK[3] = (K[3] + 0.5) * scaling - oy - 0.5;
    if (off_x != nullptr) *off_x = ox;
    if (off_y != nullptr) *off_y = oy;
}

bool alignGt(const GtFrameInfo& frame,
             const ExrImage& exr,
             int Wr,
             int Hr,
             int vw,
             int vh,
             const std::string& resize_mode,
             AlignedGt* out,
             std::string* error) {
    const int W0 = exr.w;
    const int H0 = exr.h;
    if (W0 <= 0 || H0 <= 0 || Wr <= 0 || Hr <= 0) {
        *error = "invalid GT/result grid dimensions";
        return false;
    }
    const std::string mode =
            (resize_mode == "crop_resize" || resize_mode == "strict" ||
             resize_mode == "stretch" || resize_mode == "balanced" ||
             resize_mode == "max_size" || resize_mode == "max_size_nocrop" ||
             resize_mode == "square")
                    ? resize_mode
                    : std::string("strict");
    out->w = Wr;
    out->h = Hr;
    out->depth.assign((size_t)Wr * (size_t)Hr, 0.0f);
    out->content.assign((size_t)Wr * (size_t)Hr, 0);
    out->has_depth = true;
    out->has_K = false;

    if (mode == "crop_resize") {
        const int Wt = Wr;
        const int Ht = Hr;
        const double s =
                std::max((double)Wt / (double)W0, (double)Ht / (double)H0) +
                1e-8;
        const int rw = std::max(Wt, (int)std::floor((double)W0 * s));
        const int rh = std::max(Ht, (int)std::floor((double)H0 * s));
        std::vector<float> resized((size_t)rw * (size_t)rh);
        resizeNearest(exr.data.data(), W0, H0, resized.data(), rw, rh, true);
        int left = 0, top = 0;
        if (frame.has_intrinsics) {
            double K1[4], K2[4], ox1 = 0, oy1 = 0, ox2 = 0, oy2 = 0;
            cameraMatrixOfCrop(frame.K, W0, H0, rw, rh, s, K1, &ox1, &oy1);
            cameraMatrixOfCrop(K1, rw, rh, Wt, Ht, 1.0, K2, &ox2, &oy2);
            left = roundHalfEven(ox2);
            top = roundHalfEven(oy2);
            left = std::max(0, std::min(rw - Wt, left));
            top = std::max(0, std::min(rh - Ht, top));
            for (int k = 0; k < 4; ++k) out->K[k] = K2[k];
            out->has_K = true;
        } else {
            left = std::max(0, (rw - Wt) / 2);
            top = std::max(0, (rh - Ht) / 2);
        }
        for (int y = 0; y < Ht; ++y) {
            const float* srow = resized.data() + (size_t)(top + y) * rw + left;
            float* drow = out->depth.data() + (size_t)y * Wt;
            std::memcpy(drow, srow, (size_t)Wt * sizeof(float));
            std::memset(out->content.data() + (size_t)y * Wt, 1, (size_t)Wt);
        }
    } else if (mode == "strict" || mode == "stretch") {
        resizeNearest(exr.data.data(), W0, H0, out->depth.data(), Wr, Hr,
                      false);
        std::fill(out->content.begin(), out->content.end(), (uint8_t)1);
        if (frame.has_intrinsics) {
            const double sx = (double)Wr / (double)W0;
            const double sy = (double)Hr / (double)H0;
            out->K[0] = frame.K[0] * sx;
            out->K[1] = frame.K[1] * sy;
            out->K[2] = (frame.K[2] + 0.5) * sx - 0.5;
            out->K[3] = (frame.K[3] + 0.5) * sy - 0.5;
            out->has_K = true;
        }
    } else {
        int cvw = vw > 0 && vw <= Wr ? vw : Wr;
        int cvh = vh > 0 && vh <= Hr ? vh : Hr;
        const int ox = (Wr - cvw) / 2;
        const int oy = (Hr - cvh) / 2;
        CropRect crop{0, 0, W0, H0};
        if (mode == "balanced" || mode == "max_size") {
            crop = cropToSupportedAspect(W0, H0);
        }
        std::vector<float> cropped((size_t)crop.w * (size_t)crop.h);
        for (int y = 0; y < crop.h; ++y) {
            const float* srow =
                    exr.data.data() + (size_t)(crop.y + y) * W0 + crop.x;
            std::memcpy(cropped.data() + (size_t)y * crop.w, srow,
                        (size_t)crop.w * sizeof(float));
        }
        std::vector<float> resized((size_t)cvw * (size_t)cvh);
        resizeNearest(cropped.data(), crop.w, crop.h, resized.data(), cvw, cvh,
                      false);
        for (int y = 0; y < cvh; ++y) {
            float* drow = out->depth.data() + (size_t)(oy + y) * Wr + ox;
            std::memcpy(drow, resized.data() + (size_t)y * cvw,
                        (size_t)cvw * sizeof(float));
            std::memset(out->content.data() + (size_t)(oy + y) * Wr + ox, 1,
                        (size_t)cvw);
        }
        if (frame.has_intrinsics) {
            const double sx = (double)cvw / (double)crop.w;
            const double sy = (double)cvh / (double)crop.h;
            out->K[0] = frame.K[0] * sx;
            out->K[1] = frame.K[1] * sy;
            out->K[2] = (frame.K[2] - crop.x + 0.5) * sx - 0.5 + ox;
            out->K[3] = (frame.K[3] - crop.y + 0.5) * sy - 0.5 + oy;
            out->has_K = true;
        }
    }
    return true;
}

// ------------------------------------------------------------- GT evaluator

struct GtView {
    bool matched = false;
    bool has_depth = false;
    bool has_K = false;
    bool has_pose = false;
    int32_t valid_w = 0;
    int32_t valid_h = 0;
    std::vector<float> depth;
    std::vector<uint8_t> content;
    double K[4] = {0, 0, 0, 0};
    double c2w[16] = {0};
};

class GtEvaluator {
public:
    bool load(const std::string& gt_path,
              const EvalSnapshot& snap,
              const std::vector<std::string>& view_paths,
              std::string* error) {
        if (snap.n_views <= 0 || snap.height <= 0 || snap.width <= 0) {
            *error = "invalid result geometry for GT evaluation";
            return false;
        }
        if (!loadGtScene(gt_path, &scene_, error)) return false;
        w_ = snap.width;
        h_ = snap.height;
        n_ = snap.n_views;
        views_.assign((size_t)n_, GtView());
        matched_views_ = 0;
        std::map<std::string, int> by_name;
        for (size_t i = 0; i < scene_.frames.size(); ++i) {
            const GtFrameInfo& f = scene_.frames[i];
            if (!f.frame_name.empty()) by_name[f.frame_name] = (int)i;
            if (!f.image_rel.empty()) {
                by_name[fileStem(f.image_rel)] = (int)i;
                by_name[fileBaseName(f.image_rel)] = (int)i;
            }
        }
        std::vector<std::string> viewErrors((size_t)n_);
        std::vector<char> viewMatched((size_t)n_, 0);
        const auto loadView = [&](int i, std::string* err) -> bool {
            int frame_idx = -1;
            if ((int)view_paths.size() == n_) {
                const std::string& path = view_paths[(size_t)i];
                auto it = by_name.find(fileStem(path));
                if (it == by_name.end()) {
                    it = by_name.find(fileBaseName(path));
                }
                if (it != by_name.end()) frame_idx = it->second;
            } else if (i < (int)scene_.frames.size()) {
                frame_idx = i;
            }
            if (frame_idx < 0) return true;
            const GtFrameInfo& f = scene_.frames[(size_t)frame_idx];
            GtView& v = views_[(size_t)i];
            v.matched = true;
            viewMatched[(size_t)i] = 1;
            int vw = snap.valid_sizes != nullptr
                             ? snap.valid_sizes[(size_t)i * 2 + 0]
                             : w_;
            int vh = snap.valid_sizes != nullptr
                             ? snap.valid_sizes[(size_t)i * 2 + 1]
                             : h_;
            if (vw <= 0 || vw > w_) vw = w_;
            if (vh <= 0 || vh > h_) vh = h_;
            v.valid_w = vw;
            v.valid_h = vh;
            if (f.has_pose) {
                v.has_pose = true;
                std::memcpy(v.c2w, f.c2w, sizeof(v.c2w));
            }
            // Resolve depth file: explicit field wins; otherwise the WAI
            // convention <scene>/depth/<frame_name>.exr.
            const std::filesystem::path root(scene_.root);
            std::filesystem::path depth_path;
            bool depth_required = false;
            if (!f.depth_rel.empty()) {
                depth_path = std::filesystem::path(f.depth_rel);
                if (!depth_path.is_absolute()) depth_path = root / depth_path;
                depth_required = true;
            } else if (!f.frame_name.empty()) {
                depth_path = root / "depth" / (f.frame_name + ".exr");
            }
            std::error_code ec;
            const bool depth_exists =
                    !depth_path.empty() &&
                    std::filesystem::is_regular_file(depth_path, ec);
            if (depth_exists) {
                ExrImage exr;
                std::string exr_error;
                if (!loadExrDepth(depth_path.string(), &exr, &exr_error)) {
                    *err = "GT frame '" + f.frame_name + "': " + exr_error;
                    return false;
                }
                AlignedGt aligned;
                std::string align_error;
                if (!alignGt(f, exr, w_, h_, vw, vh, snap.resize_mode, &aligned,
                             &align_error)) {
                    *err = "GT frame '" + f.frame_name + "': " + align_error;
                    return false;
                }
                v.depth = std::move(aligned.depth);
                v.content = std::move(aligned.content);
                v.has_depth = aligned.has_depth;
                if (aligned.has_K) {
                    v.has_K = true;
                    std::memcpy(v.K, aligned.K, sizeof(v.K));
                }
            } else if (depth_required) {
                *err = "missing GT depth file: " + depth_path.string();
                return false;
            }
            // Pose-only GT scenes still yield intrinsics when the frame size
            // lets us transform the pinhole K to the result grid.
            if (!v.has_depth && f.has_intrinsics && f.w > 0 && f.h > 0) {
                // Transform K using the same crop/pad rules against a dummy
                // constant depth map is avoided: run the geometry on a scratch
                // buffer only when needed (poses are evaluated independently).
                ExrImage scratch;
                scratch.w = f.w;
                scratch.h = f.h;
                scratch.data.assign((size_t)f.w * (size_t)f.h, 0.0f);
                AlignedGt aligned;
                std::string align_error;
                if (alignGt(f, scratch, w_, h_, vw, vh, snap.resize_mode,
                            &aligned, &align_error) &&
                    aligned.has_K) {
                    v.has_K = true;
                    std::memcpy(v.K, aligned.K, sizeof(v.K));
                }
            }
            return true;
        };
        // Loading + aligning the 38 full-resolution GT EXR depth maps is
        // ~40 s single-threaded; the per-view work is independent.
        std::atomic<int> nextView{0};
        const auto loadWorker = [&]() {
            for (;;) {
                if (aicore_cancel_requested()) return;
                const int i = nextView.fetch_add(1);
                if (i >= n_) return;
                if (!loadView(i, &viewErrors[(size_t)i])) return;
            }
        };
        int loadThreads = (int)std::thread::hardware_concurrency();
        if (loadThreads < 1) loadThreads = 1;
        loadThreads = std::min(loadThreads, n_);
        if (loadThreads > 8) loadThreads = 8;
        std::vector<std::thread> loadPool;
        for (int t = 1; t < loadThreads; ++t) loadPool.emplace_back(loadWorker);
        loadWorker();
        for (std::thread& th : loadPool) th.join();
        if (aicore_cancel_requested()) {
            *error = "cancelled";
            return false;
        }
        for (int i = 0; i < n_; ++i) {
            if (!viewErrors[(size_t)i].empty()) {
                *error = viewErrors[(size_t)i];
                return false;
            }
            if (viewMatched[(size_t)i]) ++matched_views_;
        }
        if (matched_views_ == 0) {
            *error = "no result view matches a GT frame in scene_meta.json";
            return false;
        }
        return true;
    }

    int n() const { return n_; }
    int w() const { return w_; }
    int h() const { return h_; }
    int matchedViews() const { return matched_views_; }
    int gtFrames() const { return (int)scene_.frames.size(); }
    const GtView& view(int i) const { return views_[(size_t)i]; }

private:
    GtScene scene_;
    std::vector<GtView> views_;
    int n_ = 0;
    int w_ = 0;
    int h_ = 0;
    int matched_views_ = 0;
};

}  // namespace

namespace {

struct Vec3d {
    double x = 0, y = 0, z = 0;
};

inline double norm3(const Vec3d& v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

inline Vec3d cross3(const Vec3d& a, const Vec3d& b) {
    return Vec3d{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                 a.x * b.y - a.y * b.x};
}

inline double dot3(const Vec3d& a, const Vec3d& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

void unprojectZ(const double K[4], int u, int v, double z, Vec3d* out) {
    const double x = ((double)u - K[2]) * z / K[0];
    const double y = ((double)v - K[3]) * z / K[1];
    out->x = x;
    out->y = y;
    out->z = z;
}

// ------------------------------------------------------------------- kd-tree

class KdTree3 {
public:
    void build(const std::vector<Vec3d>& pts) {
        nodes_.clear();
        root_ = -1;
        if (pts.empty()) return;
        std::vector<int> idx(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) idx[i] = (int)i;
        nodes_.reserve(pts.size());
        root_ = buildRec(idx, pts, 0, (int)pts.size(), 0);
    }

    double nearest(const Vec3d& q) const {
        double best = std::numeric_limits<double>::infinity();
        queryRec(root_, q, best);
        return best;
    }

private:
    struct Node {
        Vec3d p;
        int left = -1;
        int right = -1;
        int axis = 0;
    };
    std::vector<Node> nodes_;
    int root_ = -1;

    static double coord(const Vec3d& p, int axis) {
        return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
    }

    int buildRec(std::vector<int>& idx,
                 const std::vector<Vec3d>& pts,
                 int l,
                 int r,
                 int depth) {
        if (l >= r) return -1;
        const int axis = depth % 3;
        const int mid = (l + r) / 2;
        std::nth_element(idx.begin() + l, idx.begin() + mid, idx.begin() + r,
                         [&](int a, int b) {
                             return coord(pts[(size_t)a], axis) <
                                    coord(pts[(size_t)b], axis);
                         });
        const int node_index = (int)nodes_.size();
        Node node;
        node.p = pts[(size_t)idx[(size_t)mid]];
        node.axis = axis;
        nodes_.push_back(node);
        const int left = buildRec(idx, pts, l, mid, depth + 1);
        const int right = buildRec(idx, pts, mid + 1, r, depth + 1);
        nodes_[(size_t)node_index].left = left;
        nodes_[(size_t)node_index].right = right;
        return node_index;
    }

    void queryRec(int node_index, const Vec3d& q, double& best) const {
        if (node_index < 0) return;
        const Node& node = nodes_[(size_t)node_index];
        const double dx = node.p.x - q.x;
        const double dy = node.p.y - q.y;
        const double dz = node.p.z - q.z;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best) best = d2;
        const double diff = q_axis_diff(node, q);
        const int near = diff < 0 ? node.left : node.right;
        const int far = diff < 0 ? node.right : node.left;
        queryRec(near, q, best);
        if (diff * diff < best) queryRec(far, q, best);
    }

    static double q_axis_diff(const Node& node, const Vec3d& q) {
        return coord(q, node.axis) - coord(node.p, node.axis);
    }
};

// ------------------------------------------------------------- depth normals

void computeNormals(const std::vector<float>& depth,
                    const std::vector<uint8_t>& content,
                    int H,
                    int W,
                    const double K[4],
                    std::vector<float>* normals) {
    normals->assign((size_t)H * (size_t)W * 3, 0.0f);
    const auto valid_pixel = [&](int x, int y) {
        if (x < 0 || x >= W || y < 0 || y >= H) return false;
        const size_t idx = (size_t)y * W + x;
        if (content[idx] == 0) return false;
        const float d = depth[idx];
        return std::isfinite(d) && d > 1e-6f;
    };
    const auto point_at = [&](int x, int y) {
        Vec3d p;
        unprojectZ(K, x, y, (double)depth[(size_t)y * W + x], &p);
        return p;
    };
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (!valid_pixel(x, y)) continue;
            Vec3d du, dv;
            if (valid_pixel(x - 1, y) && valid_pixel(x + 1, y)) {
                const Vec3d pl = point_at(x - 1, y);
                const Vec3d pr = point_at(x + 1, y);
                du = Vec3d{pr.x - pl.x, pr.y - pl.y, pr.z - pl.z};
            } else if (valid_pixel(x + 1, y)) {
                const Vec3d p0 = point_at(x, y);
                const Vec3d pr = point_at(x + 1, y);
                du = Vec3d{pr.x - p0.x, pr.y - p0.y, pr.z - p0.z};
            } else if (valid_pixel(x - 1, y)) {
                const Vec3d p0 = point_at(x, y);
                const Vec3d pl = point_at(x - 1, y);
                du = Vec3d{p0.x - pl.x, p0.y - pl.y, p0.z - pl.z};
            } else {
                continue;
            }
            if (valid_pixel(x, y - 1) && valid_pixel(x, y + 1)) {
                const Vec3d pt = point_at(x, y - 1);
                const Vec3d pb = point_at(x, y + 1);
                dv = Vec3d{pb.x - pt.x, pb.y - pt.y, pb.z - pt.z};
            } else if (valid_pixel(x, y + 1)) {
                const Vec3d p0 = point_at(x, y);
                const Vec3d pb = point_at(x, y + 1);
                dv = Vec3d{pb.x - p0.x, pb.y - p0.y, pb.z - p0.z};
            } else if (valid_pixel(x, y - 1)) {
                const Vec3d p0 = point_at(x, y);
                const Vec3d pt = point_at(x, y - 1);
                dv = Vec3d{p0.x - pt.x, p0.y - pt.y, p0.z - pt.z};
            } else {
                continue;
            }
            Vec3d n = cross3(du, dv);
            const double nlen = norm3(n);
            if (!(nlen > 1e-12) || !std::isfinite(nlen)) continue;
            n.x /= nlen;
            n.y /= nlen;
            n.z /= nlen;
            float* out = &(*normals)[((size_t)y * W + x) * 3];
            out[0] = (float)n.x;
            out[1] = (float)n.y;
            out[2] = (float)n.z;
        }
    }
}

// Point-grid normals for common-frame pointmaps (dust3r): same centered /
// one-sided finite-difference cross product as computeNormals, but applied
// directly to 3D point coordinates when no per-view depth/K exists.
void computePointmapNormals(const float* points,
                            const uint8_t* valid,
                            int H,
                            int W,
                            std::vector<float>* normals) {
    normals->assign((size_t)H * (size_t)W * 3, 0.0f);
    const auto valid_pixel = [&](int x, int y) {
        if (x < 0 || x >= W || y < 0 || y >= H) return false;
        const size_t idx = (size_t)y * W + x;
        if (valid != nullptr && valid[idx] == 0) return false;
        const float* p = points + idx * 3;
        return std::isfinite(p[0]) && std::isfinite(p[1]) &&
               std::isfinite(p[2]);
    };
    const auto point_at = [&](int x, int y) {
        const float* p = points + ((size_t)y * W + x) * 3;
        return Vec3d{(double)p[0], (double)p[1], (double)p[2]};
    };
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (!valid_pixel(x, y)) continue;
            Vec3d du, dv;
            if (valid_pixel(x - 1, y) && valid_pixel(x + 1, y)) {
                const Vec3d pl = point_at(x - 1, y);
                const Vec3d pr = point_at(x + 1, y);
                du = Vec3d{pr.x - pl.x, pr.y - pl.y, pr.z - pl.z};
            } else if (valid_pixel(x + 1, y)) {
                const Vec3d p0 = point_at(x, y);
                const Vec3d pr = point_at(x + 1, y);
                du = Vec3d{pr.x - p0.x, pr.y - p0.y, pr.z - p0.z};
            } else if (valid_pixel(x - 1, y)) {
                const Vec3d p0 = point_at(x, y);
                const Vec3d pl = point_at(x - 1, y);
                du = Vec3d{p0.x - pl.x, p0.y - pl.y, p0.z - pl.z};
            } else {
                continue;
            }
            if (valid_pixel(x, y - 1) && valid_pixel(x, y + 1)) {
                const Vec3d pt = point_at(x, y - 1);
                const Vec3d pb = point_at(x, y + 1);
                dv = Vec3d{pb.x - pt.x, pb.y - pt.y, pb.z - pt.z};
            } else if (valid_pixel(x, y + 1)) {
                const Vec3d p0 = point_at(x, y);
                const Vec3d pb = point_at(x, y + 1);
                dv = Vec3d{pb.x - p0.x, pb.y - p0.y, pb.z - p0.z};
            } else if (valid_pixel(x, y - 1)) {
                const Vec3d p0 = point_at(x, y);
                const Vec3d pt = point_at(x, y - 1);
                dv = Vec3d{p0.x - pt.x, p0.y - pt.y, p0.z - pt.z};
            } else {
                continue;
            }
            Vec3d n = cross3(du, dv);
            const double nlen = norm3(n);
            if (!(nlen > 1e-12) || !std::isfinite(nlen)) continue;
            n.x /= nlen;
            n.y /= nlen;
            n.z /= nlen;
            float* out = &(*normals)[((size_t)y * W + x) * 3];
            out[0] = (float)n.x;
            out[1] = (float)n.y;
            out[2] = (float)n.z;
        }
    }
}

// ---------------------------------------------------------------- accumulators

struct Accum {
    double sum = 0.0;
    int count = 0;
    void add(double v) {
        if (std::isfinite(v)) {
            sum += v;
            ++count;
        }
    }
    bool ok() const { return count > 0; }
    double mean() const { return count > 0 ? sum / (double)count : kNaN; }
};

struct MetricDef {
    const char* group;
    const char* name;
};

constexpr int kMetricCount = 29;
const MetricDef kMetricDefs[kMetricCount] = {
        {"depth", "abs_rel"},
        {"depth", "rmse"},
        {"depth", "log10"},
        {"depth", "delta1"},
        {"depth", "delta2"},
        {"depth", "delta3"},
        {"depth", "inlier_1_03"},
        {"depth", "inlier_1_05"},
        {"pose", "ate_rmse"},
        {"pose", "ate_mean"},
        {"pose", "ate_median"},
        {"pose", "rpe_trans"},
        {"pose", "rpe_rot"},
        {"pose", "auc_5"},
        {"pose", "auc_15"},
        {"pose", "auc_30"},
        {"intrinsics", "focal_rel_err"},
        {"intrinsics", "principal_point_err"},
        {"cloud", "accuracy"},
        {"cloud", "completeness"},
        {"cloud", "chamfer"},
        {"cloud", "fscore"},
        {"cloud", "normal_consistency"},
        {"ray", "mean_err_deg"},
        {"ray", "max_err_deg"},
        {"ray", "p90_err_deg"},
        {"mask", "iou"},
        {"normal", "head_consistency"},
        {"tracking", "chamfer"},
};

struct MetricValues {
    double values[kMetricCount];
    bool valid[kMetricCount];
    MetricValues() {
        for (int i = 0; i < kMetricCount; ++i) {
            values[i] = kNaN;
            valid[i] = false;
        }
    }
    void set(int index, double value, bool ok) {
        if (index < 0 || index >= kMetricCount) return;
        if (ok && std::isfinite(value)) {
            values[index] = value;
            valid[index] = true;
        } else {
            values[index] = kNaN;
            valid[index] = false;
        }
    }
    void fill(std::vector<MetricEntry>* out) const {
        out->clear();
        out->reserve(kMetricCount);
        for (int i = 0; i < kMetricCount; ++i) {
            MetricEntry e;
            e.group = kMetricDefs[i].group;
            e.name = kMetricDefs[i].name;
            e.value = values[i];
            e.valid = valid[i];
            out->push_back(e);
        }
    }
};

enum MetricIndex {
    kDepthAbsRel = 0,
    kDepthRmse,
    kDepthLog10,
    kDepthDelta1,
    kDepthDelta2,
    kDepthDelta3,
    kDepthInlier103,
    kDepthInlier105,
    kPoseAteRmse,
    kPoseAteMean,
    kPoseAteMedian,
    kPoseRpeTrans,
    kPoseRpeRot,
    kPoseAuc5,
    kPoseAuc15,
    kPoseAuc30,
    kIntrFocal,
    kIntrPrincipal,
    kCloudAccuracy,
    kCloudCompleteness,
    kCloudChamfer,
    kCloudFscore,
    kCloudNormal,
    kRayMean,
    kRayMax,
    kRayP90,
    kMaskIou,
    kNormalHead,
    kTrackingChamfer,
};

// ---------------------------------------------------------- intrinsics helper

void deriveIntrinsicsFromRays(const float* rays,
                              int W,
                              int H,
                              int x0,
                              int y0,
                              int vw,
                              int vh,
                              double K[4]) {
    double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    double tx = 0, ty = 0, txx = 0, tyy = 0, txy = 0;
    int count = 0;
    for (int y = y0; y < y0 + vh; ++y) {
        for (int x = x0; x < x0 + vw; ++x) {
            const size_t idx = ((size_t)y * W + x) * 3;
            const double rx = rays[idx];
            const double ry = rays[idx + 1];
            const double rz = rays[idx + 2];
            if (!std::isfinite(rx) || !std::isfinite(ry) ||
                !std::isfinite(rz) || std::fabs(rz) < 1e-6) {
                continue;
            }
            const double ax = rx / rz;
            const double ay = ry / rz;
            const double u = (double)x;
            const double v = (double)y;
            sx += ax;
            sy += u;
            sxx += ax * ax;
            syy += u * u;
            sxy += ax * u;
            tx += ay;
            ty += v;
            txx += ay * ay;
            tyy += v * v;
            txy += ay * v;
            ++count;
        }
    }
    if (count < 8) return;
    const double n = (double)count;
    const double denx = n * sxx - sx * sx;
    const double deny = n * txx - tx * tx;
    if (std::fabs(denx) < 1e-12 || std::fabs(deny) < 1e-12) return;
    const double fx = (n * sxy - sx * sy) / denx;
    const double cx = (sy - fx * sx) / n;
    const double fy = (n * txy - tx * ty) / deny;
    const double cy = (ty - fy * tx) / n;
    if (!(fx > 1e-6) || !(fy > 1e-6) || !std::isfinite(fx) ||
        !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy)) {
        return;
    }
    K[0] = fx;
    K[1] = fy;
    K[2] = cx;
    K[3] = cy;
}

// ---------------------------------------------------------------- pose math

struct Mat4 {
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t[3] = {0, 0, 0};
};

Mat4 matFromC2w(const double* m) {
    Mat4 out;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) out.R[r * 3 + c] = m[r * 4 + c];
        out.t[r] = m[r * 4 + 3];
    }
    return out;
}

Mat4 matFromC2w(const float* m) {
    Mat4 out;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) out.R[r * 3 + c] = (double)m[r * 4 + c];
        out.t[r] = (double)m[r * 4 + 3];
    }
    return out;
}

Mat4 matInverse(const Mat4& m) {
    Mat4 out;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) out.R[r * 3 + c] = m.R[c * 3 + r];
    }
    for (int r = 0; r < 3; ++r) {
        out.t[r] = -(out.R[r * 3 + 0] * m.t[0] + out.R[r * 3 + 1] * m.t[1] +
                     out.R[r * 3 + 2] * m.t[2]);
    }
    return out;
}

Mat4 matMultiply(const Mat4& a, const Mat4& b) {
    Mat4 out;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double v = 0;
            for (int k = 0; k < 3; ++k) v += a.R[r * 3 + k] * b.R[k * 3 + c];
            out.R[r * 3 + c] = v;
        }
        double tv = 0;
        for (int k = 0; k < 3; ++k) tv += a.R[r * 3 + k] * b.t[k];
        out.t[r] = tv + a.t[r];
    }
    return out;
}

Vec3d matApply(const Mat4& m, const Vec3d& p) {
    return Vec3d{m.R[0] * p.x + m.R[1] * p.y + m.R[2] * p.z + m.t[0],
                 m.R[3] * p.x + m.R[4] * p.y + m.R[5] * p.z + m.t[1],
                 m.R[6] * p.x + m.R[7] * p.y + m.R[8] * p.z + m.t[2]};
}

double aucPercent(const std::vector<double>& rot_errors,
                  const std::vector<double>& trans_errors,
                  int max_threshold) {
    const size_t n = rot_errors.size();
    if (n == 0 || trans_errors.size() != n) return kNaN;
    std::vector<int> bins((size_t)max_threshold, 0);
    for (size_t i = 0; i < n; ++i) {
        const double e = std::max(rot_errors[i], trans_errors[i]);
        if (!std::isfinite(e) || e < 0.0) continue;
        int bin = (int)std::floor(e);
        if (bin < 0) bin = 0;
        if (bin >= max_threshold) {
            if (e > (double)max_threshold) continue;
            bin = max_threshold - 1;
        }
        ++bins[(size_t)bin];
    }
    double cum = 0.0, total = 0.0;
    for (int k = 0; k < max_threshold; ++k) {
        cum += (double)bins[(size_t)k] / (double)n;
        total += cum;
    }
    return 100.0 * total / (double)max_threshold;
}

struct PoseResult {
    bool valid = false;
    double ate_rmse = kNaN;
    double ate_mean = kNaN;
    double ate_median = kNaN;
    double rpe_trans = kNaN;
    double rpe_rot = kNaN;
    double auc_5 = kNaN;
    double auc_15 = kNaN;
    double auc_30 = kNaN;
};

PoseResult computePoseMetrics(const GtEvaluator& gt,
                              const EvalSnapshot& snap,
                              const std::string& arch,
                              const std::vector<float>& pred_z,
                              const std::vector<std::array<double, 4>>& predK,
                              const std::vector<uint8_t>& predKvalid,
                              const std::vector<Mat4>& pred_pose,
                              const std::vector<uint8_t>& pred_pose_valid) {
    PoseResult result;
    const int n = gt.n();
    const int H = gt.h();
    const int W = gt.w();
    const size_t plane = (size_t)H * (size_t)W;
    std::vector<int> pose_views;
    for (int i = 0; i < n; ++i) {
        const GtView& gv = gt.view(i);
        if (gv.matched && gv.has_pose && gv.has_depth && gv.has_K &&
            pred_pose_valid[(size_t)i] && snap.depth != nullptr) {
            pose_views.push_back(i);
        }
    }
    if (pose_views.size() < 2) return result;
    const int ref_idx = pose_views.front();
    const Mat4 gt_ref = matFromC2w(gt.view(ref_idx).c2w);
    const Mat4 gt_ref_inv = matInverse(gt_ref);
    const Mat4 pred_ref_inv = matInverse(pred_pose[(size_t)ref_idx]);

    struct RelView {
        int view = 0;
        Mat4 gt_rel;
        Mat4 pred_rel;
    };
    std::vector<RelView> rels;
    rels.reserve(pose_views.size());

    double sum_norm_gt = 0.0;
    double sum_norm_pred = 0.0;
    size_t valid_count = 0;
    for (int i : pose_views) {
        const GtView& gv = gt.view(i);
        const Mat4 gt_rel = matMultiply(gt_ref_inv, matFromC2w(gv.c2w));
        const Mat4 pred_rel = matMultiply(pred_ref_inv, pred_pose[(size_t)i]);
        rels.push_back(RelView{i, gt_rel, pred_rel});

        const float* pred_depth = snap.depth + (size_t)i * plane;
        const float* rays =
                (arch == "mapanything" && snap.local_points != nullptr)
                        ? snap.local_points + (size_t)i * plane * 3
                        : nullptr;
        const float* world = snap.points != nullptr
                                     ? snap.points + (size_t)i * plane * 3
                                     : nullptr;
        const bool use_predK = predKvalid[(size_t)i] != 0;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = (size_t)y * W + x;
                if (gv.content[idx] == 0) continue;
                const double gd = (double)gv.depth[idx];
                if (!(gd > 1e-3) || !std::isfinite(gd)) continue;
                Vec3d gcam;
                unprojectZ(gv.K, x, y, gd, &gcam);
                const Vec3d gw = matApply(gt_rel, gcam);
                sum_norm_gt += norm3(gw);

                bool pred_ok = false;
                Vec3d pw;
                if (world != nullptr) {
                    const double px = world[idx * 3 + 0];
                    const double py = world[idx * 3 + 1];
                    const double pz = world[idx * 3 + 2];
                    if (std::isfinite(px) && std::isfinite(py) &&
                        std::isfinite(pz)) {
                        // Common-frame world points map straight into the
                        // reference camera frame; pred_rel only applies to
                        // camera-local points below.
                        pw = matApply(pred_ref_inv, Vec3d{px, py, pz});
                        pred_ok = true;
                    }
                }
                if (!pred_ok) {
                    // Optional world-point snapshots may drop depth-edge or
                    // masked pixels (NaN); fall back to unprojecting the
                    // predicted depth so the joint avg-dis normalizer keeps a
                    // consistent pixel population across every evaluation
                    // entry point (result snapshot vs live context pass).
                    const double pd = (double)pred_depth[idx];
                    if (std::isfinite(pd) && pd > 0.0) {
                        Vec3d pcam;
                        if (rays != nullptr) {
                            const double rx = rays[idx * 3 + 0];
                            const double ry = rays[idx * 3 + 1];
                            const double rz = rays[idx * 3 + 2];
                            if (std::isfinite(rx) && std::isfinite(ry) &&
                                std::isfinite(rz)) {
                                // mapanything: depth is depth-along-ray and
                                // local_points are unit rays.
                                pcam = Vec3d{rx * pd, ry * pd, rz * pd};
                                pw = matApply(pred_rel, pcam);
                                pred_ok = true;
                            }
                        } else if (use_predK) {
                            unprojectZ(predK[(size_t)i].data(), x, y, pd,
                                       &pcam);
                            pw = matApply(pred_rel, pcam);
                            pred_ok = true;
                        } else {
                            unprojectZ(gv.K, x, y, pd, &pcam);
                            pw = matApply(pred_rel, pcam);
                            pred_ok = true;
                        }
                    }
                }
                ++valid_count;
                if (pred_ok) sum_norm_pred += norm3(pw);
            }
        }
    }
    if (valid_count == 0) return result;
    const double gt_norm =
            std::max(sum_norm_gt / ((double)valid_count + 1e-8), 1e-8);
    const double pred_norm =
            std::max(sum_norm_pred / ((double)valid_count + 1e-8), 1e-8);

    const int m = (int)rels.size();
    std::vector<Eigen::Vector3d> gt_centers((size_t)m);
    std::vector<Eigen::Vector3d> est_centers((size_t)m);
    std::vector<Mat4> gt_norm_mats((size_t)m);
    std::vector<Mat4> pred_norm_mats((size_t)m);
    for (int k = 0; k < m; ++k) {
        const Mat4& gr = rels[(size_t)k].gt_rel;
        const Mat4& pr = rels[(size_t)k].pred_rel;
        gt_norm_mats[(size_t)k] = gr;
        pred_norm_mats[(size_t)k] = pr;
        for (int r = 0; r < 3; ++r) {
            gt_norm_mats[(size_t)k].t[r] = gr.t[r] / gt_norm;
            pred_norm_mats[(size_t)k].t[r] = pr.t[r] / pred_norm;
        }
        gt_centers[(size_t)k] = Eigen::Vector3d(gt_norm_mats[(size_t)k].t[0],
                                                gt_norm_mats[(size_t)k].t[1],
                                                gt_norm_mats[(size_t)k].t[2]);
        est_centers[(size_t)k] = Eigen::Vector3d(
                pred_norm_mats[(size_t)k].t[0], pred_norm_mats[(size_t)k].t[1],
                pred_norm_mats[(size_t)k].t[2]);
    }
    // Kabsch/Horn rigid alignment (no scale) of predicted to GT centers.
    Eigen::Vector3d gt_mean = Eigen::Vector3d::Zero();
    Eigen::Vector3d est_mean = Eigen::Vector3d::Zero();
    for (int k = 0; k < m; ++k) {
        gt_mean += gt_centers[(size_t)k];
        est_mean += est_centers[(size_t)k];
    }
    gt_mean /= (double)m;
    est_mean /= (double)m;
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (int k = 0; k < m; ++k) {
        const Eigen::Vector3d e = est_centers[(size_t)k] - est_mean;
        const Eigen::Vector3d g = gt_centers[(size_t)k] - gt_mean;
        cov += e * g.transpose();
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
            cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();
    Eigen::Matrix3d R = V * U.transpose();
    if (R.determinant() < 0) {
        Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
        D(2, 2) = -1;
        R = V * D * U.transpose();
    }
    const Eigen::Vector3d t = gt_mean - R * est_mean;
    std::vector<double> ate_errors((size_t)m);
    double sum_sq = 0.0, sum = 0.0;
    for (int k = 0; k < m; ++k) {
        const Eigen::Vector3d err =
                R * est_centers[(size_t)k] + t - gt_centers[(size_t)k];
        ate_errors[(size_t)k] = err.norm();
        sum += ate_errors[(size_t)k];
        sum_sq += ate_errors[(size_t)k] * ate_errors[(size_t)k];
    }
    std::vector<double> sorted = ate_errors;
    std::sort(sorted.begin(), sorted.end());
    const double median = (m % 2 == 1) ? sorted[(size_t)(m / 2)]
                                       : 0.5 * (sorted[(size_t)(m / 2 - 1)] +
                                                sorted[(size_t)(m / 2)]);
    result.ate_rmse = std::sqrt(sum_sq / (double)m);
    result.ate_mean = sum / (double)m;
    result.ate_median = median;

    // Pairwise relative pose errors (normalized translations).
    std::vector<double> rot_errors, trans_errors;
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            const Mat4 rel_gt = matMultiply(matInverse(gt_norm_mats[(size_t)i]),
                                            gt_norm_mats[(size_t)j]);
            const Mat4 rel_pr =
                    matMultiply(matInverse(pred_norm_mats[(size_t)i]),
                                pred_norm_mats[(size_t)j]);
            double tr = 0.0;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    tr += rel_gt.R[r * 3 + c] * rel_pr.R[r * 3 + c];
                }
            }
            const double cosv = std::max(-1.0, std::min(1.0, (tr - 1.0) / 2.0));
            rot_errors.push_back(std::acos(cosv) * 180.0 / kPi);
            Vec3d tg{rel_gt.t[0], rel_gt.t[1], rel_gt.t[2]};
            Vec3d tp{rel_pr.t[0], rel_pr.t[1], rel_pr.t[2]};
            const double ng = norm3(tg), np = norm3(tp);
            if (!(ng > 1e-12) || !(np > 1e-12)) {
                trans_errors.push_back(1e6);
            } else {
                const double d = std::fabs(
                        (tg.x * tp.x + tg.y * tp.y + tg.z * tp.z) / (ng * np));
                trans_errors.push_back(std::acos(std::min(1.0, d)) * 180.0 /
                                       kPi);
            }
        }
    }
    if (!rot_errors.empty()) {
        Accum rot_acc, trans_acc;
        for (size_t i = 0; i < rot_errors.size(); ++i) {
            rot_acc.add(rot_errors[i]);
            trans_acc.add(trans_errors[i]);
        }
        result.rpe_rot = rot_acc.mean();
        result.rpe_trans = trans_acc.mean();
        result.auc_5 = aucPercent(rot_errors, trans_errors, 5);
        result.auc_15 = aucPercent(rot_errors, trans_errors, 15);
        result.auc_30 = aucPercent(rot_errors, trans_errors, 30);
    }
    result.valid = true;
    return result;
}

}  // namespace

namespace {

void computeCloudViewMetrics(const std::vector<Vec3d>& gt,
                             const std::vector<Vec3d>& pred,
                             double tau,
                             Accum* accuracy,
                             Accum* completeness,
                             Accum* chamfer,
                             Accum* fscore) {
    if (gt.empty() || pred.empty()) return;
    const auto subsample = [](const std::vector<Vec3d>& pts) {
        constexpr size_t kMax = 65536;
        if (pts.size() <= kMax) return pts;
        std::vector<int> idx(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) idx[i] = (int)i;
        std::mt19937 rng(0);
        std::shuffle(idx.begin(), idx.end(), rng);
        std::vector<Vec3d> out(kMax);
        for (size_t i = 0; i < kMax; ++i) {
            out[i] = pts[(size_t)idx[i]];
        }
        return out;
    };
    const std::vector<Vec3d> g = subsample(gt);
    const std::vector<Vec3d> p = subsample(pred);
    KdTree3 tree_p;
    tree_p.build(p);
    double sum_gp = 0.0;
    size_t inliers_gp = 0;
    for (const Vec3d& q : g) {
        const double d = std::sqrt(std::max(0.0, tree_p.nearest(q)));
        sum_gp += d;
        if (d < tau) ++inliers_gp;
    }
    KdTree3 tree_g;
    tree_g.build(g);
    double sum_pg = 0.0;
    size_t inliers_pg = 0;
    for (const Vec3d& q : p) {
        const double d = std::sqrt(std::max(0.0, tree_g.nearest(q)));
        sum_pg += d;
        if (d < tau) ++inliers_pg;
    }
    const double acc = sum_gp / (double)g.size();
    const double comp = sum_pg / (double)p.size();
    if (accuracy != nullptr) accuracy->add(acc);
    if (completeness != nullptr) completeness->add(comp);
    if (chamfer != nullptr) chamfer->add(0.5 * (acc + comp));
    if (fscore != nullptr) {
        fscore->add(0.5 * ((double)inliers_gp / (double)g.size() +
                           (double)inliers_pg / (double)p.size()));
    }
}

// Pair-wise dust3r publishes every view's pointmap in the view-0 camera
// frame and has no global pose head. Score relative geometry in that common
// frame: GT depth maps are transformed into view 0 with the GT camera poses,
// depth metrics compare the radial distance to the view-0 camera center
// (per-scene avg-distance normalized), and cloud metrics compare the
// common-frame pointmaps (with point-grid normals for normal consistency).
bool evaluateDust3rCommonFrame(const GtEvaluator& gt,
                               const EvalSnapshot& snap,
                               Accum depth_acc[8],
                               Accum cloud_acc[5],
                               double* out_gt_factor,
                               double* out_pred_factor) {
    const int n = gt.n();
    const int H = gt.h();
    const int W = gt.w();
    const size_t plane = (size_t)H * (size_t)W;
    const float* pred_points =
            snap.local_points != nullptr ? snap.local_points : snap.points;
    if (pred_points == nullptr || n < 2) return false;
    const GtView& ref = gt.view(0);
    if (!ref.matched || !ref.has_pose || !ref.has_depth || !ref.has_K) {
        return false;
    }
    const Mat4 ref_inv = matInverse(matFromC2w(ref.c2w));
    std::vector<Mat4> rel((size_t)n);
    std::vector<uint8_t> usable((size_t)n, 0);
    int usable_count = 0;
    for (int i = 0; i < n; ++i) {
        const GtView& gv = gt.view(i);
        if (!gv.matched || !gv.has_pose || !gv.has_depth || !gv.has_K) {
            continue;
        }
        rel[(size_t)i] = matMultiply(ref_inv, matFromC2w(gv.c2w));
        usable[(size_t)i] = 1;
        ++usable_count;
    }
    if (usable_count < 2) return false;
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    std::vector<std::vector<float>> gt_grid((size_t)n);
    std::vector<std::vector<uint8_t>> gt_mask((size_t)n);
    Accum view_gt_means, view_pred_means;
    for (int i = 0; i < n; ++i) {
        if (usable[(size_t)i] == 0) continue;
        const GtView& gv = gt.view(i);
        gt_grid[(size_t)i].assign(plane * 3, nan_f);
        gt_mask[(size_t)i].assign(plane, 0);
        const float* pp = pred_points + (size_t)i * plane * 3;
        double sum_g = 0.0, sum_p = 0.0;
        size_t count = 0;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = (size_t)y * W + x;
                if (gv.content[idx] == 0) continue;
                const double gd = (double)gv.depth[idx];
                if (!(gd > 1e-3) || !std::isfinite(gd)) continue;
                Vec3d gcam;
                unprojectZ(gv.K, x, y, gd, &gcam);
                const Vec3d g0 = matApply(rel[(size_t)i], gcam);
                float* g = &gt_grid[(size_t)i][idx * 3];
                g[0] = (float)g0.x;
                g[1] = (float)g0.y;
                g[2] = (float)g0.z;
                gt_mask[(size_t)i][idx] = 1;
                const float px = pp[idx * 3 + 0];
                const float py = pp[idx * 3 + 1];
                const float pz = pp[idx * 3 + 2];
                if (std::isfinite(px) && std::isfinite(py) &&
                    std::isfinite(pz)) {
                    sum_g += norm3(g0);
                    sum_p += std::sqrt((double)px * px + (double)py * py +
                                       (double)pz * pz);
                    ++count;
                }
            }
        }
        if (count > 0) {
            view_gt_means.add(sum_g / (double)count);
            view_pred_means.add(sum_p / (double)count);
        }
    }
    if (!view_gt_means.ok() || !view_pred_means.ok()) return false;
    const double gt_factor = view_gt_means.mean();
    const double pred_factor = view_pred_means.mean();
    if (!(gt_factor > 0.0) || !(pred_factor > 0.0) ||
        !std::isfinite(gt_factor) || !std::isfinite(pred_factor)) {
        return false;
    }
    if (out_gt_factor != nullptr) *out_gt_factor = gt_factor;
    if (out_pred_factor != nullptr) *out_pred_factor = pred_factor;
    for (int i = 0; i < n; ++i) {
        if (usable[(size_t)i] == 0) continue;
        const GtView& gv = gt.view(i);
        const float* pp = pred_points + (size_t)i * plane * 3;
        const float* gg = gt_grid[(size_t)i].data();
        const uint8_t* gm = gt_mask[(size_t)i].data();
        double sum_absrel = 0.0, sum_sq = 0.0, sum_log10 = 0.0;
        size_t count = 0;
        size_t d1 = 0, d2 = 0, d3 = 0, in103 = 0, in105 = 0;
        std::vector<uint8_t> pred_mask(plane, 0);
        std::vector<Vec3d> gt_pts, pred_pts;
        gt_pts.reserve(plane);
        pred_pts.reserve(plane);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = (size_t)y * W + x;
                if (gv.content[idx] == 0) continue;
                const float px = pp[idx * 3 + 0];
                const float py = pp[idx * 3 + 1];
                const float pz = pp[idx * 3 + 2];
                const bool pred_ok = std::isfinite(px) && std::isfinite(py) &&
                                     std::isfinite(pz);
                if (pred_ok) {
                    pred_mask[idx] = 1;
                    pred_pts.push_back(Vec3d{(double)px / pred_factor,
                                             (double)py / pred_factor,
                                             (double)pz / pred_factor});
                }
                if (gm[idx] == 0 || !pred_ok) continue;
                const double gx = (double)gg[idx * 3 + 0];
                const double gy = (double)gg[idx * 3 + 1];
                const double gz = (double)gg[idx * 3 + 2];
                const double g =
                        std::sqrt(gx * gx + gy * gy + gz * gz) / gt_factor;
                const double p = std::sqrt((double)px * px + (double)py * py +
                                           (double)pz * pz) /
                                 pred_factor;
                if (!(g > 1e-3) || !(p > 1e-3)) continue;
                const double diff = p - g;
                sum_absrel += std::fabs(diff) / g;
                sum_sq += diff * diff;
                sum_log10 += std::fabs(std::log10(p) - std::log10(g));
                const double ratio = std::max(g / p, p / g);
                if (ratio < 1.25) ++d1;
                if (ratio < 1.25 * 1.25) ++d2;
                if (ratio < 1.25 * 1.25 * 1.25) ++d3;
                if (ratio < 1.03) ++in103;
                if (ratio < 1.05) ++in105;
                ++count;
                gt_pts.push_back(
                        Vec3d{gx / gt_factor, gy / gt_factor, gz / gt_factor});
            }
        }
        if (count > 0) {
            const double inv = 1.0 / (double)count;
            depth_acc[kDepthAbsRel].add(sum_absrel * inv);
            depth_acc[kDepthRmse].add(std::sqrt(sum_sq * inv));
            depth_acc[kDepthLog10].add(sum_log10 * inv);
            depth_acc[kDepthDelta1].add((double)d1 * inv);
            depth_acc[kDepthDelta2].add((double)d2 * inv);
            depth_acc[kDepthDelta3].add((double)d3 * inv);
            depth_acc[kDepthInlier103].add((double)in103 * inv);
            depth_acc[kDepthInlier105].add((double)in105 * inv);
        }
        computeCloudViewMetrics(gt_pts, pred_pts, 0.05, &cloud_acc[0],
                                &cloud_acc[1], &cloud_acc[2], &cloud_acc[3]);
        std::vector<float> gt_normals, pred_normals;
        computePointmapNormals(gg, gm, H, W, &gt_normals);
        computePointmapNormals(pp, pred_mask.data(), H, W, &pred_normals);
        double sum_dot = 0.0;
        size_t dot_count = 0;
        for (size_t idx = 0; idx < plane; ++idx) {
            if (gm[idx] == 0) continue;
            const float* gn = &gt_normals[idx * 3];
            const float* pn = &pred_normals[idx * 3];
            const double gl =
                    std::sqrt((double)gn[0] * gn[0] + (double)gn[1] * gn[1] +
                              (double)gn[2] * gn[2]);
            const double pl =
                    std::sqrt((double)pn[0] * pn[0] + (double)pn[1] * pn[1] +
                              (double)pn[2] * pn[2]);
            if (!(gl > 0.5) || !(pl > 0.5)) continue;
            const double d =
                    std::fabs(((double)gn[0] * pn[0] + (double)gn[1] * pn[1] +
                               (double)gn[2] * pn[2]) /
                              (gl * pl));
            sum_dot += std::min(1.0, d);
            ++dot_count;
        }
        if (dot_count > 0) cloud_acc[4].add(sum_dot / (double)dot_count);
    }
    return true;
}

void evaluateSnapshot(const GtEvaluator& gt,
                      const EvalSnapshot& snap,
                      MetricValues* out,
                      double* out_gt_factor = nullptr,
                      double* out_pred_factor = nullptr) {
    const int n = gt.n();
    const int H = gt.h();
    const int W = gt.w();
    const size_t plane = (size_t)H * (size_t)W;
    const std::string arch =
            snap.architecture != nullptr ? std::string(snap.architecture) : "";
    const float nan_f = std::numeric_limits<float>::quiet_NaN();

    // Predicted z-depth (mapanything publishes ray distance + unit rays).
    std::vector<float> pred_z((size_t)n * plane, nan_f);
    bool have_pred_depth = false;
    if (snap.depth != nullptr) {
        have_pred_depth = true;
        for (int i = 0; i < n; ++i) {
            const float* d = snap.depth + (size_t)i * plane;
            for (size_t idx = 0; idx < plane; ++idx) {
                float value = d[idx];
                if (arch == "mapanything" && snap.local_points != nullptr) {
                    const double rz =
                            (double)snap.local_points[((size_t)i * plane +
                                                       idx) * 3 +
                                                      2];
                    value = (float)((double)d[idx] * rz);
                }
                pred_z[(size_t)i * plane + idx] = value;
            }
        }
    }

    // Predicted pixel intrinsics (or derived from mapanything rays).
    std::vector<std::array<double, 4>> predK((size_t)n);
    std::vector<uint8_t> predKvalid((size_t)n, 0);
    for (int i = 0; i < n; ++i) {
        bool ok = false;
        if (snap.intrinsics != nullptr) {
            const float* k = snap.intrinsics + (size_t)i * 4;
            if (std::isfinite(k[0]) && std::isfinite(k[1]) &&
                std::isfinite(k[2]) && std::isfinite(k[3]) && k[0] > 1e-6f &&
                k[1] > 1e-6f) {
                predK[(size_t)i] = {(double)k[0], (double)k[1], (double)k[2],
                                    (double)k[3]};
                ok = true;
            }
        }
        if (!ok && arch == "mapanything" && snap.local_points != nullptr) {
            int vw = W, vh = H;
            if (snap.valid_sizes != nullptr) {
                const int sw = snap.valid_sizes[(size_t)i * 2 + 0];
                const int sh = snap.valid_sizes[(size_t)i * 2 + 1];
                if (sw > 0 && sw <= W) vw = sw;
                if (sh > 0 && sh <= H) vh = sh;
            }
            const int x0 = (W - vw) / 2;
            const int y0 = (H - vh) / 2;
            double K[4] = {0, 0, 0, 0};
            deriveIntrinsicsFromRays(snap.local_points + (size_t)i * plane * 3,
                                     W, H, x0, y0, vw, vh, K);
            if (K[0] > 1e-6 && K[1] > 1e-6) {
                predK[(size_t)i] = {K[0], K[1], K[2], K[3]};
                ok = true;
            }
        }
        predKvalid[(size_t)i] = ok ? 1 : 0;
    }
    // Predicted camera-to-world poses.
    std::vector<Mat4> pred_pose((size_t)n);
    std::vector<uint8_t> pred_pose_valid((size_t)n, 0);
    if (snap.camera_to_world != nullptr) {
        for (int i = 0; i < n; ++i) {
            const float* m = snap.camera_to_world + (size_t)i * 16;
            bool finite = true;
            for (int k = 0; k < 12; ++k) {
                if (!std::isfinite(m[k])) {
                    finite = false;
                    break;
                }
            }
            if (!finite) continue;
            pred_pose[(size_t)i] = matFromC2w(m);
            pred_pose_valid[(size_t)i] = 1;
        }
    }
    // Depth + cloud metrics using the recon-alignment scale-normalized
    // protocol (camera-frame points unprojected with cropped GT intrinsics).
    Accum depth_acc[8];
    Accum cloud_acc[5];
    Accum mask_acc;
    Accum normal_head_acc;
    Accum tracking_acc;
    double gt_factor = kNaN, pred_factor = kNaN;
    bool have_depth_metrics = false;
    const bool dust3r_common =
            arch == "dust3r" && n >= 2 &&
            (snap.local_points != nullptr || snap.points != nullptr);
    if (dust3r_common) {
        have_depth_metrics = evaluateDust3rCommonFrame(
                gt, snap, depth_acc, cloud_acc, &gt_factor, &pred_factor);
    } else if (have_pred_depth) {
        Accum view_gt_means, view_pred_means;
        for (int i = 0; i < n; ++i) {
            const GtView& gv = gt.view(i);
            if (!gv.matched || !gv.has_depth || !gv.has_K) continue;
            const float* pd = pred_z.data() + (size_t)i * plane;
            double sum_g = 0.0, sum_p = 0.0;
            size_t count = 0;
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = (size_t)y * W + x;
                    if (gv.content[idx] == 0) continue;
                    const double gd = (double)gv.depth[idx];
                    const double pz = (double)pd[idx];
                    if (!(gd > 1e-3) || !std::isfinite(gd) || !(pz > 0.0) ||
                        !std::isfinite(pz)) {
                        continue;
                    }
                    Vec3d gcam, pcam;
                    unprojectZ(gv.K, x, y, gd, &gcam);
                    unprojectZ(gv.K, x, y, pz, &pcam);
                    sum_g += norm3(gcam);
                    sum_p += norm3(pcam);
                    ++count;
                }
            }
            if (count > 0) {
                view_gt_means.add(sum_g / (double)count);
                view_pred_means.add(sum_p / (double)count);
            }
        }
        if (view_gt_means.ok() && view_pred_means.ok()) {
            gt_factor = view_gt_means.mean();
            pred_factor = view_pred_means.mean();
            have_depth_metrics = std::isfinite(gt_factor) && gt_factor > 0.0 &&
                                 std::isfinite(pred_factor) &&
                                 pred_factor > 0.0;
        }
    }
    if (have_depth_metrics && !dust3r_common) {
        for (int i = 0; i < n; ++i) {
            if (aicore_cancel_requested()) return;
            const GtView& gv = gt.view(i);
            if (!gv.matched || !gv.has_depth || !gv.has_K) continue;
            const float* pd = pred_z.data() + (size_t)i * plane;
            double sum_absrel = 0.0, sum_sq = 0.0, sum_log10 = 0.0;
            size_t count = 0;
            size_t d1 = 0, d2 = 0, d3 = 0, in103 = 0, in105 = 0;
            std::vector<Vec3d> gt_pts, pred_pts;
            gt_pts.reserve(plane);
            pred_pts.reserve(plane);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = (size_t)y * W + x;
                    if (gv.content[idx] == 0) continue;
                    const double raw_p = (double)pd[idx];
                    if (std::isfinite(raw_p)) {
                        Vec3d pcam;
                        unprojectZ(gv.K, x, y, raw_p, &pcam);
                        pred_pts.push_back(Vec3d{pcam.x / pred_factor,
                                                 pcam.y / pred_factor,
                                                 pcam.z / pred_factor});
                    }
                    const double raw_g = (double)gv.depth[idx];
                    if (!(raw_g > 1e-3) || !std::isfinite(raw_g) ||
                        !(raw_p > 0.0) || !std::isfinite(raw_p)) {
                        continue;
                    }
                    const double g = raw_g / gt_factor;
                    const double p = raw_p / pred_factor;
                    const double diff = p - g;
                    sum_absrel += std::fabs(diff) / g;
                    sum_sq += diff * diff;
                    sum_log10 += std::fabs(std::log10(p) - std::log10(g));
                    const double ratio = std::max(g / p, p / g);
                    if (ratio < 1.25) ++d1;
                    if (ratio < 1.25 * 1.25) ++d2;
                    if (ratio < 1.25 * 1.25 * 1.25) ++d3;
                    if (ratio < 1.03) ++in103;
                    if (ratio < 1.05) ++in105;
                    ++count;
                    Vec3d gcam;
                    unprojectZ(gv.K, x, y, raw_g, &gcam);
                    gt_pts.push_back(Vec3d{gcam.x / gt_factor,
                                           gcam.y / gt_factor,
                                           gcam.z / gt_factor});
                }
            }
            if (count > 0) {
                const double inv = 1.0 / (double)count;
                depth_acc[kDepthAbsRel].add(sum_absrel * inv);
                depth_acc[kDepthRmse].add(std::sqrt(sum_sq * inv));
                depth_acc[kDepthLog10].add(sum_log10 * inv);
                depth_acc[kDepthDelta1].add((double)d1 * inv);
                depth_acc[kDepthDelta2].add((double)d2 * inv);
                depth_acc[kDepthDelta3].add((double)d3 * inv);
                depth_acc[kDepthInlier103].add((double)in103 * inv);
                depth_acc[kDepthInlier105].add((double)in105 * inv);
            }
            computeCloudViewMetrics(gt_pts, pred_pts, 0.05, &cloud_acc[0],
                                    &cloud_acc[1], &cloud_acc[2],
                                    &cloud_acc[3]);
            // Normal consistency on depth-derived camera-frame surfaces.
            std::vector<float> gt_normals, pred_normals;
            computeNormals(gv.depth, gv.content, H, W, gv.K, &gt_normals);
            std::vector<float> pred_depth_view(pd, pd + plane);
            computeNormals(pred_depth_view, gv.content, H, W, gv.K,
                           &pred_normals);
            double sum_dot = 0.0;
            size_t dot_count = 0;
            for (size_t idx = 0; idx < plane; ++idx) {
                if (gv.content[idx] == 0) continue;
                const float* gn = &gt_normals[idx * 3];
                const float* pn = &pred_normals[idx * 3];
                const double gl = std::sqrt((double)gn[0] * gn[0] +
                                            (double)gn[1] * gn[1] +
                                            (double)gn[2] * gn[2]);
                const double pl = std::sqrt((double)pn[0] * pn[0] +
                                            (double)pn[1] * pn[1] +
                                            (double)pn[2] * pn[2]);
                if (!(gl > 0.5) || !(pl > 0.5)) continue;
                const double d = std::fabs(((double)gn[0] * pn[0] +
                                            (double)gn[1] * pn[1] +
                                            (double)gn[2] * pn[2]) /
                                           (gl * pl));
                sum_dot += std::min(1.0, d);
                ++dot_count;
            }
            if (dot_count > 0) {
                cloud_acc[4].add(sum_dot / (double)dot_count);
            }
            // MoGe-3 normal head vs GT depth-derived normals.
            if (snap.normal != nullptr) {
                const float* pn_head = snap.normal + (size_t)i * plane * 3;
                double sum_head = 0.0;
                size_t head_count = 0;
                for (size_t idx = 0; idx < plane; ++idx) {
                    if (gv.content[idx] == 0) continue;
                    const float* gn = &gt_normals[idx * 3];
                    const float* pn = &pn_head[idx * 3];
                    const double gl = std::sqrt((double)gn[0] * gn[0] +
                                                (double)gn[1] * gn[1] +
                                                (double)gn[2] * gn[2]);
                    const double pl = std::sqrt((double)pn[0] * pn[0] +
                                                (double)pn[1] * pn[1] +
                                                (double)pn[2] * pn[2]);
                    if (!(gl > 0.5) || !(pl > 0.5) || !std::isfinite(pl)) {
                        continue;
                    }
                    const double d = std::fabs(((double)gn[0] * pn[0] +
                                                (double)gn[1] * pn[1] +
                                                (double)gn[2] * pn[2]) /
                                               (gl * pl));
                    sum_head += std::min(1.0, d);
                    ++head_count;
                }
                if (head_count > 0) {
                    normal_head_acc.add(sum_head / (double)head_count);
                }
            }
            // Pi4 tracking: tracks_3d world points in view i's camera frame
            // vs the GT camera-frame cloud (same scale-normalized protocol).
            if (arch == "pi4" && snap.tracks_3d != nullptr &&
                pred_pose_valid[(size_t)i] != 0 && !gt_pts.empty()) {
                const float* tr = snap.tracks_3d + (size_t)i * plane * 3;
                const Mat4 w2c = matInverse(pred_pose[(size_t)i]);
                std::vector<Vec3d> track_pts;
                track_pts.reserve(plane);
                for (int y = 0; y < H; ++y) {
                    for (int x = 0; x < W; ++x) {
                        const size_t idx = (size_t)y * W + x;
                        if (gv.content[idx] == 0) continue;
                        const float* p = &tr[idx * 3];
                        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
                            !std::isfinite(p[2])) {
                            continue;
                        }
                        const Vec3d cam =
                                matApply(w2c, Vec3d{(double)p[0], (double)p[1],
                                                    (double)p[2]});
                        track_pts.push_back(Vec3d{cam.x / pred_factor,
                                                  cam.y / pred_factor,
                                                  cam.z / pred_factor});
                    }
                }
                if (!track_pts.empty()) {
                    computeCloudViewMetrics(gt_pts, track_pts, 0.05, nullptr,
                                            nullptr, &tracking_acc, nullptr);
                }
            }
        }
    }
    for (int k = 0; k < 8; ++k) {
        out->set(kDepthAbsRel + k, depth_acc[k].mean(), depth_acc[k].ok());
    }
    for (int k = 0; k < 5; ++k) {
        out->set(kCloudAccuracy + k, cloud_acc[k].mean(), cloud_acc[k].ok());
    }
    out->set(kNormalHead, normal_head_acc.mean(), normal_head_acc.ok());
    out->set(kTrackingChamfer, tracking_acc.mean(), tracking_acc.ok());
    // Predicted validity mask (MoGe binary mask, MapAnything sigmoid > 0.5)
    // against the GT valid-depth mask inside the content rect.
    if (snap.mask != nullptr) {
        for (int i = 0; i < n; ++i) {
            const GtView& gv = gt.view(i);
            if (!gv.matched || !gv.has_depth) continue;
            const float* pm = snap.mask + (size_t)i * plane;
            unsigned long long inter = 0, uni = 0;
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = (size_t)y * W + x;
                    if (gv.content[idx] == 0) continue;
                    const float gd = gv.depth[idx];
                    const bool gt_valid = std::isfinite(gd) && gd > 1e-3f;
                    const float mv = pm[idx];
                    const bool pred_valid = std::isfinite(mv) && mv >= 0.5f;
                    if (gt_valid && pred_valid) ++inter;
                    if (gt_valid || pred_valid) ++uni;
                }
            }
            if (uni > 0) {
                mask_acc.add((double)inter / (double)uni);
            }
        }
    }
    out->set(kMaskIou, mask_acc.mean(), mask_acc.ok());
    // Intrinsics metrics.
    Accum focal_acc, pp_acc;
    for (int i = 0; i < n; ++i) {
        const GtView& gv = gt.view(i);
        if (!gv.matched || !gv.has_K || predKvalid[(size_t)i] == 0) continue;
        const auto& kp = predK[(size_t)i];
        focal_acc.add(0.5 * (std::fabs(kp[0] / gv.K[0] - 1.0) +
                             std::fabs(kp[1] / gv.K[1] - 1.0)));
        pp_acc.add(std::hypot(kp[2] - gv.K[2], kp[3] - gv.K[3]));
    }
    out->set(kIntrFocal, focal_acc.mean(), focal_acc.ok());
    out->set(kIntrPrincipal, pp_acc.mean(), pp_acc.ok());
    // Ray direction metrics (mapanything only).
    if (arch == "mapanything" && snap.local_points != nullptr) {
        Accum ray_view_means;
        std::vector<double> angles;
        for (int i = 0; i < n; ++i) {
            const GtView& gv = gt.view(i);
            if (!gv.matched || !gv.has_K) continue;
            const float* rays = snap.local_points + (size_t)i * plane * 3;
            const double fx = gv.K[0], fy = gv.K[1];
            const double cx = gv.K[2], cy = gv.K[3];
            int vw = W, vh = H;
            if (snap.valid_sizes != nullptr) {
                const int sw = snap.valid_sizes[(size_t)i * 2 + 0];
                const int sh = snap.valid_sizes[(size_t)i * 2 + 1];
                if (sw > 0 && sw <= W) vw = sw;
                if (sh > 0 && sh <= H) vh = sh;
            }
            const int x0 = (W - vw) / 2;
            const int y0 = (H - vh) / 2;
            double view_sum = 0.0;
            size_t view_count = 0;
            for (int y = y0; y < y0 + vh; ++y) {
                for (int x = x0; x < x0 + vw; ++x) {
                    const size_t idx = (size_t)y * W + x;
                    const size_t off = idx * 3;
                    double rx = rays[off], ry = rays[off + 1],
                           rz = rays[off + 2];
                    if (!std::isfinite(rx) || !std::isfinite(ry) ||
                        !std::isfinite(rz)) {
                        continue;
                    }
                    const double rn = std::sqrt(rx * rx + ry * ry + rz * rz);
                    if (!(rn > 1e-12)) continue;
                    rx /= rn;
                    ry /= rn;
                    rz /= rn;
                    double gx = ((double)x - cx) / fx;
                    double gy = ((double)y - cy) / fy;
                    double gz = 1.0;
                    const double gn = std::sqrt(gx * gx + gy * gy + gz * gz);
                    gx /= gn;
                    gy /= gn;
                    gz /= gn;
                    const double dot = std::max(
                            -1.0, std::min(1.0, rx * gx + ry * gy + rz * gz));
                    const double angle = std::acos(dot) * 180.0 / kPi;
                    view_sum += angle;
                    ++view_count;
                    angles.push_back(angle);
                }
            }
            if (view_count > 0) {
                ray_view_means.add(view_sum / (double)view_count);
            }
        }
        if (!angles.empty() && ray_view_means.ok()) {
            double max_angle = 0.0;
            for (double a : angles) max_angle = std::max(max_angle, a);
            std::vector<double> sorted = angles;
            const size_t pos =
                    std::min(sorted.size() - 1,
                             (size_t)std::floor(
                                     0.9 * (double)(sorted.size() - 1) + 0.5));
            std::nth_element(sorted.begin(), sorted.begin() + pos,
                             sorted.end());
            out->set(kRayMean, ray_view_means.mean(), true);
            out->set(kRayMax, max_angle, true);
            out->set(kRayP90, sorted[pos], true);
        }
    }
    // Pose metrics.
    const PoseResult pose =
            computePoseMetrics(gt, snap, arch, pred_z, predK, predKvalid,
                               pred_pose, pred_pose_valid);
    if (pose.valid) {
        out->set(kPoseAteRmse, pose.ate_rmse, true);
        out->set(kPoseAteMean, pose.ate_mean, true);
        out->set(kPoseAteMedian, pose.ate_median, true);
        out->set(kPoseRpeTrans, pose.rpe_trans, std::isfinite(pose.rpe_trans));
        out->set(kPoseRpeRot, pose.rpe_rot, std::isfinite(pose.rpe_rot));
        out->set(kPoseAuc5, pose.auc_5, std::isfinite(pose.auc_5));
        out->set(kPoseAuc15, pose.auc_15, std::isfinite(pose.auc_15));
        out->set(kPoseAuc30, pose.auc_30, std::isfinite(pose.auc_30));
    }
    // Expose the primary scene-normalization factors for the report JSON.
    if (out_gt_factor != nullptr) {
        *out_gt_factor = have_depth_metrics && std::isfinite(gt_factor)
                                 ? gt_factor
                                 : 1.0;
    }
    if (out_pred_factor != nullptr) {
        *out_pred_factor = have_depth_metrics && std::isfinite(pred_factor)
                                   ? pred_factor
                                   : 1.0;
    }
}

}  // namespace

bool evaluate_against_gt_scene(const std::string& gt_path,
                               const EvalSnapshot& primary,
                               const std::vector<PassInput>& passes,
                               const std::vector<std::string>& view_paths,
                               EvalOutcome* out,
                               std::string* error) {
    if (out == nullptr) {
        if (error != nullptr) *error = "null evaluation output";
        return false;
    }
    *out = EvalOutcome();
    GtEvaluator evaluator;
    if (!evaluator.load(gt_path, primary, view_paths, error)) {
        return false;
    }
    out->matched_views = evaluator.matchedViews();
    out->gt_frames = evaluator.gtFrames();
    out->architecture =
            primary.architecture != nullptr ? primary.architecture : "";
    MetricValues values;
    double primary_gt_factor = 1.0, primary_pred_factor = 1.0;
    const int nPasses = (int)passes.size();
    for (const PassInput& pass : passes) {
        if (pass.snapshot.n_views != primary.n_views ||
            pass.snapshot.height != primary.height ||
            pass.snapshot.width != primary.width) {
            if (error != nullptr) {
                *error = "loop pass snapshot geometry differs from primary";
            }
            return false;
        }
    }
    // Every snapshot only reads the immutable GT evaluator, so the primary and
    // each decoded pass can be scored concurrently: a 38-view 5-pass looped
    // run drops from six serial dense evaluations to one snapshot's wall
    // time. The cancel token is honoured between views.
    std::vector<MetricValues> passValues((size_t)nPasses);
    std::atomic<int> nextTask{0};
    const int totalTasks = 1 + nPasses;
    int nThreads = (int)std::thread::hardware_concurrency();
    if (nThreads < 1) nThreads = 1;
    nThreads = std::min(nThreads, totalTasks);
    const auto worker = [&]() {
        for (;;) {
            if (aicore_cancel_requested()) return;
            const int t = nextTask.fetch_add(1);
            if (t >= totalTasks) return;
            if (t == 0) {
                evaluateSnapshot(evaluator, primary, &values,
                                 &primary_gt_factor, &primary_pred_factor);
            } else {
                evaluateSnapshot(evaluator, passes[(size_t)(t - 1)].snapshot,
                                 &passValues[(size_t)(t - 1)]);
            }
        }
    };
    std::vector<std::thread> threads;
    for (int i = 1; i < nThreads; ++i) threads.emplace_back(worker);
    worker();
    for (std::thread& th : threads) th.join();
    if (aicore_cancel_requested()) {
        if (error != nullptr) *error = "cancelled";
        return false;
    }
    out->gt_scale_factor = primary_gt_factor;
    out->pred_scale_factor = primary_pred_factor;
    values.fill(&out->metrics);
    for (int pi = 0; pi < nPasses; ++pi) {
        const PassInput& pass = passes[(size_t)pi];
        PassOutcome po;
        po.step = pass.step;
        po.is_kstop = pass.is_kstop;
        po.signal_rmse = pass.signal_rmse;
        passValues[(size_t)pi].fill(&po.metrics);
        out->passes.push_back(std::move(po));
    }
    return true;
}

}  // namespace multi_view_recon
