// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Hermetic ground-truth evaluation tests: synthetic WAI scene (scene_meta +
// uncompressed EXR depths) scored through the public C ABI snapshot entry
// point. Verifies exact GT -> metric zero points for loopmap and mapanything
// (ray distance + unit rays + derived intrinsics).

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "aicore/multi_view_recon_capi.h"

namespace {

namespace fs = std::filesystem;

uint16_t floatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

void appendU16(std::vector<uint8_t>* out, uint16_t v) {
    out->push_back((uint8_t)(v & 0xff));
    out->push_back((uint8_t)(v >> 8));
}

void appendU32(std::vector<uint8_t>* out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out->push_back((uint8_t)(v >> (8 * i)));
}

void appendU64(std::vector<uint8_t>* out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out->push_back((uint8_t)(v >> (8 * i)));
}

void appendStr(std::vector<uint8_t>* out, const std::string& s) {
    out->insert(out->end(), s.begin(), s.end());
    out->push_back(0);
}

void appendAttr(std::vector<uint8_t>* out,
                const std::string& name,
                const std::string& type,
                const std::vector<uint8_t>& value) {
    appendStr(out, name);
    appendStr(out, type);
    appendU32(out, (uint32_t)value.size());
    out->insert(out->end(), value.begin(), value.end());
}

bool writeUncompressedExr(const fs::path& path,
                          int width,
                          int height,
                          const std::vector<float>& depth,
                          std::string* error) {
    if ((int)depth.size() != width * height) {
        *error = "depth size mismatch";
        return false;
    }
    std::vector<uint8_t> file;
    appendU32(&file, 0x01312f76u);
    appendU32(&file, 2u);
    {
        // chlist: Y HALF, pLinear=0, reserved=0, x/y sampling=1.
        std::vector<uint8_t> ch;
        appendStr(&ch, "Y");
        appendU32(&ch, 1u);
        ch.push_back(0);
        ch.push_back(0);
        ch.push_back(0);
        ch.push_back(0);
        appendU32(&ch, 1u);
        appendU32(&ch, 1u);
        ch.push_back(0);
        appendAttr(&file, "channels", "chlist", ch);
    }
    appendAttr(&file, "compression", "compression", {0});
    {
        std::vector<uint8_t> box;
        appendU32(&box, 0u);
        appendU32(&box, 0u);
        appendU32(&box, (uint32_t)(width - 1));
        appendU32(&box, (uint32_t)(height - 1));
        appendAttr(&file, "dataWindow", "box2i", box);
    }
    file.push_back(0);  // header terminator
    const uint64_t first_chunk = file.size() + (uint64_t)height * 8;
    for (int y = 0; y < height; ++y) {
        appendU64(&file, first_chunk + (uint64_t)y * (8 + (uint64_t)width * 2));
    }
    for (int y = 0; y < height; ++y) {
        appendU32(&file, (uint32_t)y);
        appendU32(&file, (uint32_t)(width * 2));
        for (int x = 0; x < width; ++x) {
            appendU16(&file, floatToHalf(depth[(size_t)y * width + x]));
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        *error = "cannot write " + path.string();
        return false;
    }
    out.write(reinterpret_cast<const char*>(file.data()),
              (std::streamsize)file.size());
    return out.good();
}

struct MetricLookup {
    const aicore_multi_view_recon_metric* metrics = nullptr;
    int32_t count = 0;
    const aicore_multi_view_recon_metric* find(const char* group,
                                               const char* name) const {
        for (int32_t i = 0; i < count; ++i) {
            if (std::strcmp(metrics[i].group, group) == 0 &&
                std::strcmp(metrics[i].name, name) == 0) {
                return &metrics[i];
            }
        }
        return nullptr;
    }
    double value(const char* group, const char* name) const {
        const auto* m = find(group, name);
        return m != nullptr && m->valid != 0 ? m->value : NAN;
    }
};

struct SyntheticScene {
    fs::path root;
    int width = 8;
    int height = 6;
    std::vector<float> depth;
    float K[2][4] = {{6.0f, 6.0f, 4.0f, 3.0f}, {6.0f, 6.0f, 4.0f, 3.0f}};
    float c2w[2][16] = {};
    std::string error;
};

bool buildScene(SyntheticScene* scene) {
    fs::path root =
            fs::temp_directory_path() /
            ("aicore_mv_eval_" +
             std::to_string((unsigned long long)std::chrono::steady_clock::now()
                                    .time_since_epoch()
                                    .count()));
    std::error_code ec;
    fs::remove_all(root, ec);
    if (!fs::create_directories(root / "images", ec) ||
        !fs::create_directories(root / "depth", ec)) {
        scene->error = "cannot create temp scene dirs";
        return false;
    }
    scene->root = root;
    const int W = scene->width;
    const int H = scene->height;
    if (scene->depth.size() != (size_t)W * (size_t)H) {
        scene->depth.resize((size_t)W * (size_t)H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                scene->depth[(size_t)y * W + x] =
                        1.0f + 0.5f * (float)x + 0.25f * (float)y;
            }
        }
    }
    // frame0 identity; frame1 translated + rotated 90 deg about Y.
    const float id[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::memcpy(scene->c2w[0], id, sizeof(id));
    const float f1[16] = {0,  0, 1, 1.0f, 0, 1, 0, 0.0f,
                          -1, 0, 0, 0.0f, 0, 0, 0, 1.0f};
    std::memcpy(scene->c2w[1], f1, sizeof(f1));
    for (int i = 0; i < 2; ++i) {
        if (!writeUncompressedExr(
                    root / "depth" / ("frame" + std::to_string(i) + ".exr"), W,
                    H, scene->depth, &scene->error)) {
            return false;
        }
    }
    std::ofstream meta(root / "scene_meta.json", std::ios::trunc);
    meta << "{\"scene_name\":\"synthetic\",\"frames\":[\n";
    for (int i = 0; i < 2; ++i) {
        meta << "  {\"frame_name\":\"frame" << i << "\","
             << "\"image\":\"images/frame" << i << ".png\","
             << "\"depth\":\"depth/frame" << i << ".exr\","
             << "\"w\":" << W << ",\"h\":" << H << ","
             << "\"fl_x\":" << scene->K[i][0] << ","
             << "\"fl_y\":" << scene->K[i][1] << ","
             << "\"cx\":" << scene->K[i][2] << ","
             << "\"cy\":" << scene->K[i][3] << ","
             << "\"transform_matrix\":[";
        for (int r = 0; r < 4; ++r) {
            meta << "[";
            for (int c = 0; c < 4; ++c) {
                meta << scene->c2w[i][r * 4 + c];
                if (c < 3) meta << ",";
            }
            meta << "]";
            if (r < 3) meta << ",";
        }
        meta << "]}" << (i == 0 ? "," : "") << "\n";
    }
    meta << "]}\n";
    meta.close();
    return meta.good();
}

bool runEvaluation(const SyntheticScene& scene,
                   const char* architecture,
                   const float* depth,
                   const float* local_points,
                   const float* intrinsics,
                   const float* c2w,
                   aicore_multi_view_recon_eval_result* out,
                   const float* points = nullptr,
                   const float* mask = nullptr,
                   const float* normal = nullptr,
                   const float* tracks_3d = nullptr) {
    const int W = scene.width;
    const int H = scene.height;
    const int32_t valid[4] = {W, H, W, H};
    aicore_multi_view_recon_eval_input input{};
    input.struct_size = sizeof(input);
    input.abi_version = AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION;
    input.architecture = architecture;
    input.n_views = 2;
    input.height = H;
    input.width = W;
    input.depth = depth;
    input.local_points = local_points;
    input.points = points;
    input.mask = mask;
    input.normal = normal;
    input.tracks_3d = tracks_3d;
    input.intrinsics = intrinsics;
    input.camera_to_world = c2w;
    input.valid_sizes = valid;
    input.resize_mode = "strict";
    input.image_size = 512;
    input.patch_size = 16;

    aicore_multi_view_recon_eval_options options;
    aicore_multi_view_recon_eval_options_init(&options);
    const std::string meta = (scene.root / "scene_meta.json").string();
    options.gt_path = meta.c_str();
    std::vector<std::string> paths = {
            (scene.root / "images" / "frame0.png").string(),
            (scene.root / "images" / "frame1.png").string()};
    std::vector<const char*> ptrs = {paths[0].c_str(), paths[1].c_str()};
    options.view_paths = ptrs.data();
    options.n_view_paths = 2;
    out->struct_size = sizeof(*out);
    out->abi_version = AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION;
    return aicore_multi_view_recon_evaluate_input_against_gt(&input, &options,
                                                             out) == 0;
}

void buildScaledLoopMapInputs(const SyntheticScene& scene,
                              std::vector<float>* depth,
                              std::vector<float>* intr,
                              std::vector<float>* c2w) {
    const size_t plane = (size_t)scene.width * scene.height;
    depth->resize(plane * 2);
    intr->resize(8);
    c2w->resize(32);
    for (int i = 0; i < 2; ++i) {
        for (size_t k = 0; k < plane; ++k) {
            (*depth)[(size_t)i * plane + k] = scene.depth[k] * 2.0f;
        }
        for (int k = 0; k < 4; ++k) {
            (*intr)[(size_t)i * 4 + k] = scene.K[i][k];
        }
        float m[16];
        std::memcpy(m, scene.c2w[i], sizeof(m));
        m[3] *= 2.0f;
        m[7] *= 2.0f;
        m[11] *= 2.0f;
        std::memcpy(&(*c2w)[(size_t)i * 16], m, sizeof(m));
    }
}

TEST(MultiViewReconMetrics, HermeticLoopMapZeroError) {
    SyntheticScene scene;
    ASSERT_TRUE(buildScene(&scene)) << scene.error;
    std::vector<float> depth, intr, c2w;
    buildScaledLoopMapInputs(scene, &depth, &intr, &c2w);
    aicore_multi_view_recon_eval_result result{};
    ASSERT_TRUE(runEvaluation(scene, "loopmap", depth.data(), nullptr,
                              intr.data(), c2w.data(), &result));
    EXPECT_EQ(result.matched_views, 2);
    EXPECT_EQ(result.gt_frames, 2);
    EXPECT_GT(result.metric_count, 20);
    const MetricLookup m{result.metrics, result.metric_count};
    EXPECT_TRUE(m.find("depth", "abs_rel")->valid);
    EXPECT_LT(m.value("depth", "abs_rel"), 1e-6);
    EXPECT_LT(m.value("depth", "rmse"), 1e-6);
    EXPECT_NEAR(m.value("depth", "delta1"), 1.0, 1e-6);
    EXPECT_NEAR(m.value("depth", "inlier_1_03"), 1.0, 1e-6);
    EXPECT_LT(m.value("depth", "log10"), 1e-6);
    EXPECT_LT(m.value("pose", "ate_rmse"), 1e-5);
    EXPECT_LT(m.value("pose", "rpe_rot"), 1e-4);
    EXPECT_LT(m.value("pose", "rpe_trans"), 1e-4);
    EXPECT_NEAR(m.value("pose", "auc_5"), 100.0, 1e-6);
    EXPECT_LT(m.value("intrinsics", "focal_rel_err"), 1e-6);
    EXPECT_LT(m.value("intrinsics", "principal_point_err"), 1e-6);
    EXPECT_LT(m.value("cloud", "chamfer"), 1e-5);
    EXPECT_NEAR(m.value("cloud", "fscore"), 1.0, 1e-6);
    EXPECT_GT(m.value("cloud", "normal_consistency"), 0.999);
    EXPECT_EQ(m.find("ray", "mean_err_deg")->valid, 0);
    aicore_multi_view_recon_eval_result_free(&result);
    std::error_code ec;
    fs::remove_all(scene.root, ec);
}

TEST(MultiViewReconMetrics, NaNWorldPointsFallBackToDepth) {
    SyntheticScene scene;
    ASSERT_TRUE(buildScene(&scene)) << scene.error;
    std::vector<float> depth, intr, c2w;
    buildScaledLoopMapInputs(scene, &depth, &intr, &c2w);
    const size_t plane = (size_t)scene.width * scene.height;
    std::vector<float> nanPoints(plane * 2 * 3, NAN);
    aicore_multi_view_recon_eval_result result{};
    ASSERT_TRUE(runEvaluation(scene, "loopmap", depth.data(), nullptr,
                              intr.data(), c2w.data(), &result,
                              nanPoints.data()));
    const MetricLookup m{result.metrics, result.metric_count};
    EXPECT_LT(m.value("depth", "abs_rel"), 1e-6);
    EXPECT_LT(m.value("pose", "ate_rmse"), 1e-5);
    EXPECT_LT(m.value("pose", "rpe_trans"), 1e-4);
    EXPECT_NEAR(m.value("pose", "auc_5"), 100.0, 1e-6);
    aicore_multi_view_recon_eval_result_free(&result);
    std::error_code ec;
    fs::remove_all(scene.root, ec);
}

TEST(MultiViewReconMetrics, CommonFrameWorldPointsPoseNormalization) {
    SyntheticScene scene;
    ASSERT_TRUE(buildScene(&scene)) << scene.error;
    std::vector<float> depth, intr, c2w;
    buildScaledLoopMapInputs(scene, &depth, &intr, &c2w);
    const int W = scene.width;
    const int H = scene.height;
    const size_t plane = (size_t)W * H;
    std::vector<float> worldPoints(plane * 2 * 3);
    for (int i = 0; i < 2; ++i) {
        const double fx = intr[(size_t)i * 4 + 0];
        const double fy = intr[(size_t)i * 4 + 1];
        const double cx = intr[(size_t)i * 4 + 2];
        const double cy = intr[(size_t)i * 4 + 3];
        const float* m = &c2w[(size_t)i * 16];
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = (size_t)y * W + x;
                const double d = depth[(size_t)i * plane + idx];
                const double cam[3] = {(x - cx) * d / fx, (y - cy) * d / fy, d};
                float* out = &worldPoints[((size_t)i * plane + idx) * 3];
                for (int r = 0; r < 3; ++r) {
                    out[r] = (float)(m[r * 4 + 0] * cam[0] +
                                     m[r * 4 + 1] * cam[1] +
                                     m[r * 4 + 2] * cam[2] + m[r * 4 + 3]);
                }
            }
        }
    }
    aicore_multi_view_recon_eval_result result{};
    ASSERT_TRUE(runEvaluation(scene, "loopmap", depth.data(), nullptr,
                              intr.data(), c2w.data(), &result,
                              worldPoints.data()));
    const MetricLookup m{result.metrics, result.metric_count};
    EXPECT_LT(m.value("depth", "abs_rel"), 1e-6);
    EXPECT_LT(m.value("pose", "ate_rmse"), 1e-5);
    EXPECT_LT(m.value("pose", "rpe_trans"), 1e-4);
    EXPECT_NEAR(m.value("pose", "auc_5"), 100.0, 1e-6);
    aicore_multi_view_recon_eval_result_free(&result);
    std::error_code ec;
    fs::remove_all(scene.root, ec);
}

TEST(MultiViewReconMetrics, HermeticMapAnythingRaysAndDerivedIntrinsics) {
    SyntheticScene scene;
    ASSERT_TRUE(buildScene(&scene)) << scene.error;
    const int W = scene.width;
    const int H = scene.height;
    const size_t plane = (size_t)W * H;
    std::vector<float> depth_along_ray(plane * 2);
    std::vector<float> rays(plane * 2 * 3);
    std::vector<float> c2w(32);
    for (int i = 0; i < 2; ++i) {
        const double fx = scene.K[i][0], fy = scene.K[i][1];
        const double cx = scene.K[i][2], cy = scene.K[i][3];
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = (size_t)y * W + x;
                const double rx = ((double)x - cx) / fx;
                const double ry = ((double)y - cy) / fy;
                const double rz = 1.0;
                const double n = std::sqrt(rx * rx + ry * ry + rz * rz);
                const double ux = rx / n, uy = ry / n, uz = rz / n;
                const double z = (double)scene.depth[idx] * 2.0;
                depth_along_ray[(size_t)i * plane + idx] = (float)(z / uz);
                const size_t off = ((size_t)i * plane + idx) * 3;
                rays[off] = (float)ux;
                rays[off + 1] = (float)uy;
                rays[off + 2] = (float)uz;
            }
        }
        float m[16];
        std::memcpy(m, scene.c2w[i], sizeof(m));
        m[3] *= 2.0f;
        m[7] *= 2.0f;
        m[11] *= 2.0f;
        std::memcpy(&c2w[(size_t)i * 16], m, sizeof(m));
    }
    aicore_multi_view_recon_eval_result result{};
    ASSERT_TRUE(runEvaluation(scene, "mapanything", depth_along_ray.data(),
                              rays.data(), nullptr, c2w.data(), &result));
    const MetricLookup m{result.metrics, result.metric_count};
    EXPECT_LT(m.value("depth", "abs_rel"), 1e-5);
    EXPECT_LT(m.value("depth", "rmse"), 1e-5);
    EXPECT_NEAR(m.value("depth", "delta1"), 1.0, 1e-5);
    EXPECT_TRUE(m.find("ray", "mean_err_deg")->valid);
    EXPECT_LT(m.value("ray", "mean_err_deg"), 1e-3);
    EXPECT_LT(m.value("ray", "max_err_deg"), 1e-3);
    EXPECT_LT(m.value("intrinsics", "focal_rel_err"), 1e-3);
    EXPECT_LT(m.value("intrinsics", "principal_point_err"), 1e-2);
    EXPECT_LT(m.value("pose", "ate_rmse"), 1e-4);
    aicore_multi_view_recon_eval_result_free(&result);
    std::error_code ec;
    fs::remove_all(scene.root, ec);
}

TEST(MultiViewReconMetrics, HermeticMaskIoUAndNormalHead) {
    SyntheticScene scene;
    const size_t plane = (size_t)scene.width * scene.height;
    scene.depth.assign(plane, 2.0f);  // flat depth -> GT normals (0, 0, 1)
    ASSERT_TRUE(buildScene(&scene)) << scene.error;
    std::vector<float> depth, intr, c2w;
    buildScaledLoopMapInputs(scene, &depth, &intr, &c2w);
    std::vector<float> mask(plane * 2, 1.0f);
    for (int y = 0; y < scene.height; ++y) {
        for (int x = 0; x < scene.width; ++x) {
            if (x >= scene.width / 2) {
                mask[plane + (size_t)y * scene.width + x] = 0.0f;
            }
        }
    }
    std::vector<float> normal(plane * 2 * 3);
    for (size_t i = 0; i < plane * 2; ++i) {
        normal[i * 3 + 0] = 0.0f;
        normal[i * 3 + 1] = 0.0f;
        normal[i * 3 + 2] = 1.0f;
    }
    aicore_multi_view_recon_eval_result result{};
    ASSERT_TRUE(runEvaluation(scene, "moge3", depth.data(), nullptr,
                              intr.data(), c2w.data(), &result, nullptr,
                              mask.data(), normal.data()));
    const MetricLookup m{result.metrics, result.metric_count};
    EXPECT_TRUE(m.find("mask", "iou")->valid);
    EXPECT_NEAR(m.value("mask", "iou"), 0.75, 1e-6);
    EXPECT_TRUE(m.find("normal", "head_consistency")->valid);
    EXPECT_GT(m.value("normal", "head_consistency"), 0.999);
    EXPECT_EQ(m.find("tracking", "chamfer")->valid, 0);
    // Without a mask / normal map the optional metrics stay invalid.
    aicore_multi_view_recon_eval_result plain{};
    ASSERT_TRUE(runEvaluation(scene, "loopmap", depth.data(), nullptr,
                              intr.data(), c2w.data(), &plain));
    const MetricLookup pm{plain.metrics, plain.metric_count};
    EXPECT_EQ(pm.find("mask", "iou")->valid, 0);
    EXPECT_EQ(pm.find("normal", "head_consistency")->valid, 0);
    EXPECT_EQ(pm.find("tracking", "chamfer")->valid, 0);
    aicore_multi_view_recon_eval_result_free(&plain);
    aicore_multi_view_recon_eval_result_free(&result);
    std::error_code ec;
    fs::remove_all(scene.root, ec);
}

TEST(MultiViewReconMetrics, HermeticDust3rCommonFrameZeroError) {
    SyntheticScene scene;
    ASSERT_TRUE(buildScene(&scene)) << scene.error;
    const int W = scene.width;
    const int H = scene.height;
    const size_t plane = (size_t)W * H;
    std::vector<float> localPoints(plane * 2 * 3);
    std::vector<float> depth(plane * 2);
    for (int i = 0; i < 2; ++i) {
        const double fx = scene.K[i][0];
        const double fy = scene.K[i][1];
        const double cx = scene.K[i][2];
        const double cy = scene.K[i][3];
        const float* m = scene.c2w[i];
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = (size_t)y * W + x;
                const double d = scene.depth[idx];
                const double cam[3] = {(x - cx) * d / fx, (y - cy) * d / fy, d};
                const size_t off = ((size_t)i * plane + idx) * 3;
                for (int r = 0; r < 3; ++r) {
                    const double pw = m[r * 4 + 0] * cam[0] +
                                      m[r * 4 + 1] * cam[1] +
                                      m[r * 4 + 2] * cam[2] + m[r * 4 + 3];
                    localPoints[off + (size_t)r] = (float)(2.0 * pw);
                }
                depth[(size_t)i * plane + idx] = localPoints[off + 2];
            }
        }
    }
    aicore_multi_view_recon_eval_result result{};
    ASSERT_TRUE(runEvaluation(scene, "dust3r", depth.data(), localPoints.data(),
                              nullptr, nullptr, &result));
    const MetricLookup m{result.metrics, result.metric_count};
    EXPECT_LT(m.value("depth", "abs_rel"), 1e-5);
    EXPECT_LT(m.value("depth", "rmse"), 1e-5);
    EXPECT_NEAR(m.value("depth", "delta1"), 1.0, 1e-5);
    EXPECT_LT(m.value("cloud", "chamfer"), 1e-5);
    EXPECT_NEAR(m.value("cloud", "fscore"), 1.0, 1e-5);
    EXPECT_GT(m.value("cloud", "normal_consistency"), 0.999);
    EXPECT_EQ(m.find("pose", "ate_rmse")->valid, 0);
    EXPECT_EQ(m.find("intrinsics", "focal_rel_err")->valid, 0);
    EXPECT_TRUE(std::isfinite(result.gt_scale_factor));
    EXPECT_GT(result.gt_scale_factor, 0.0);
    EXPECT_NEAR(result.pred_scale_factor / result.gt_scale_factor, 2.0, 1e-4);
    aicore_multi_view_recon_eval_result_free(&result);
    std::error_code ec;
    fs::remove_all(scene.root, ec);
}

TEST(MultiViewReconMetrics, HermeticPi4TrackingChamfer) {
    SyntheticScene scene;
    ASSERT_TRUE(buildScene(&scene)) << scene.error;
    const int W = scene.width;
    const int H = scene.height;
    const size_t plane = (size_t)W * H;
    std::vector<float> depth, intr, c2w;
    buildScaledLoopMapInputs(scene, &depth, &intr, &c2w);
    std::vector<float> tracks3d(plane * 2 * 3);
    for (int i = 0; i < 2; ++i) {
        const double fx = scene.K[i][0];
        const double fy = scene.K[i][1];
        const double cx = scene.K[i][2];
        const double cy = scene.K[i][3];
        const float* m = &c2w[(size_t)i * 16];
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = (size_t)y * W + x;
                const double d = scene.depth[idx] * 2.0;
                const double cam[3] = {(x - cx) * d / fx, (y - cy) * d / fy, d};
                const size_t off = ((size_t)i * plane + idx) * 3;
                for (int r = 0; r < 3; ++r) {
                    tracks3d[off + (size_t)r] =
                            (float)(m[r * 4 + 0] * cam[0] +
                                    m[r * 4 + 1] * cam[1] +
                                    m[r * 4 + 2] * cam[2] + m[r * 4 + 3]);
                }
            }
        }
    }
    aicore_multi_view_recon_eval_result result{};
    ASSERT_TRUE(runEvaluation(scene, "pi4", depth.data(), nullptr, intr.data(),
                              c2w.data(), &result, nullptr, nullptr, nullptr,
                              tracks3d.data()));
    const MetricLookup m{result.metrics, result.metric_count};
    EXPECT_TRUE(m.find("tracking", "chamfer")->valid);
    EXPECT_LT(m.value("tracking", "chamfer"), 1e-5);
    EXPECT_LT(m.value("depth", "abs_rel"), 1e-5);
    EXPECT_LT(m.value("cloud", "chamfer"), 1e-5);
    aicore_multi_view_recon_eval_result_free(&result);
    std::error_code ec;
    fs::remove_all(scene.root, ec);
}

TEST(MultiViewReconMetrics, InvalidArgumentsAreRejected) {
    aicore_multi_view_recon_eval_options options;
    aicore_multi_view_recon_eval_options_init(&options);
    EXPECT_EQ(options.struct_size, sizeof(options));
    EXPECT_EQ(options.abi_version, AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION);
    aicore_multi_view_recon_eval_result result{};
    result.struct_size = sizeof(result);
    result.abi_version = AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION;
    EXPECT_EQ(aicore_multi_view_recon_evaluate_against_gt(nullptr, &options,
                                                          &result),
              -1);
    EXPECT_EQ(aicore_multi_view_recon_evaluate_input_against_gt(
                      nullptr, &options, &result),
              -1);
    options.gt_path = "";
    EXPECT_EQ(aicore_multi_view_recon_evaluate_against_gt(nullptr, &options,
                                                          &result),
              -1);
    aicore_multi_view_recon_eval_result_free(nullptr);
    aicore_multi_view_recon_eval_result_free(&result);
    EXPECT_EQ(std::string(aicore_multi_view_recon_result_resize_mode(nullptr)),
              std::string());
    EXPECT_EQ(aicore_multi_view_recon_result_image_size(nullptr), 0);
}

}  // namespace
