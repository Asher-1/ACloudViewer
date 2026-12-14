// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Real-model SAM3 CPU/Vulkan acceptance probe for a ggml upgrade worktree.
//
// Usage:
//   bench_sam3_backend_acceptance <sam3-visual-f16.gguf> <image> [runs=10]
//                                 [backend=all|cpu|cuda|vulkan|metal]
//   bench_sam3_backend_acceptance --video-reference <model> <model-sha256>
//       <capture> <capture-sha256> <backend> <warmups> <runs> <threads>
//
//   bench_sam3_backend_acceptance --amg-reference <model> <model-sha256>
//       <image> <capture> <capture-sha256> <backend> <warmups> <runs> <threads>
//
// The probe uses a fixed box prompt and requires every run to return a finite,
// non-empty PVS mask. It executes load -> encode -> PVS -> tracker setup /
// propagation per run, records stage latency, and compares Vulkan to the CPU
// reference: mask IoU >= 0.98, max box error <= 1 px, score error <= 5e-3.

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "aicore/sam3_capi.h"
#include "benchmark_utilities/ValidationProbe.h"
#ifdef AICORE_SAM3_DIAGNOSTICS_AVAILABLE
#include "sam3.h"
#endif

namespace {

constexpr int kWarmupRuns = 2;
// CPU vs GPU mask IoU gate, tiered by weight quantization:
// - f16/f32/q8_0 models: 0.98. CUDA-measured background on cand1.jpg
//   @1008px (RTX 3060) is 0.9997 for f16 (fp16 flash-attention vs f32 CPU);
//   the older 0.985 figure was the Vulkan flash-attention background.
// - q4_0/q4_1 models: 0.97. Both backends approximate the same quantized
//   weights with Q8-quantized activations, but the CPU (serial sum) and
//   CUDA (warp-tree reduction) activation-sum rounding orders differ, and
//   that residual passes through the attention nonlinearity as a small
//   cross-backend mask jitter. Measured envelope on cand1.jpg (RTX 3060)
//   after the Q8_1 s-semantics fix: f16 cpu-vs-cuda 0.9997, q4_1
//   cpu-vs-cuda 0.9987. The tier keeps a safety margin for other GPUs and
//   drivers; real backend bugs (e.g. the Vulkan Q4_1 all-zero output,
//   IoU 0.0) still fail it by a wide margin.
inline double min_mask_iou_for_model(const char *model_path) {
    const std::string path(model_path);
    const bool q4_weights = path.find("-q4_0") != std::string::npos ||
                            path.find("-q4_1") != std::string::npos;
    return q4_weights ? 0.97 : 0.98;
}
constexpr float kMaxBoxErrorPx = 1.0f;
// Presence score = sigmoid(logit). fp16 Vulkan vs f32 CPU shifts the logit by
// ~0.1 around 21, i.e. an absolute score delta of ~1.5e-3 (measured). 5e-3
// keeps a 3x margin over backend numerics while still catching divergence.
constexpr float kMaxScoreError = 5e-3f;

struct Image {
    std::vector<uint8_t> rgb;
    int width = 0;
    int height = 0;
};

struct MaskResult {
    std::vector<uint8_t> mask;
    aicore_sam3_box box{};
    float score = 0.0f;
    int nonzero = 0;
    bool valid = false;
};

struct Timings {
    std::vector<double> load;
    std::vector<double> encode;
    std::vector<double> pvs;
    std::vector<double> track;
    std::vector<double> total;
    long long peak_vram_mib = -1;
    std::string backend;
};

bool load_image(const char *path, Image *out) {
    QImageReader reader(QString::fromUtf8(path));
    reader.setAutoTransform(true);
    const QImage decoded = reader.read();
    if (decoded.isNull()) return false;
    const QImage rgb = decoded.convertToFormat(QImage::Format_RGB888);
    out->width = rgb.width();
    out->height = rgb.height();
    out->rgb.resize(static_cast<size_t>(out->width) * out->height * 3);
    for (int y = 0; y < out->height; ++y) {
        std::memcpy(out->rgb.data() + static_cast<size_t>(y) * out->width * 3,
                    rgb.constScanLine(y), static_cast<size_t>(out->width) * 3);
    }
    return true;
}

long long gpu_vram_mib() {
    QProcess process;
    process.start("nvidia-smi", QStringList{"--query-gpu=memory.used",
                                            "--format=csv,noheader,nounits"});
    if (!process.waitForFinished(5000)) {
        process.kill();
        process.waitForFinished();
        return -1;
    }
    if (process.exitStatus() != QProcess::NormalExit || process.exitCode() != 0)
        return -1;
    bool ok = false;
    const auto line = process.readAllStandardOutput().split('\n').value(0);
    const auto mib = line.trimmed().toLongLong(&ok);
    return ok ? mib : -1;
}

double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(std::ceil(q * values.size())) - 1;
    return values[std::min(index, values.size() - 1)];
}

void print_timing(const char *name, const std::vector<double> &samples) {
    std::printf("\"%s\":{\"median_ms\":%.3f,\"p95_ms\":%.3f}", name,
                percentile(samples, 0.5), percentile(samples, 0.95));
}

double mask_iou(const MaskResult &a, const MaskResult &b) {
    if (!a.valid || !b.valid || a.mask.size() != b.mask.size()) return 0.0;
    size_t inter = 0, uni = 0;
    for (size_t i = 0; i < a.mask.size(); ++i) {
        const bool av = a.mask[i] != 0;
        const bool bv = b.mask[i] != 0;
        inter += av && bv;
        uni += av || bv;
    }
    return uni == 0 ? 1.0 : static_cast<double>(inter) / uni;
}

float max_box_error(const aicore_sam3_box &a, const aicore_sam3_box &b) {
    return std::max({std::fabs(a.x0 - b.x0), std::fabs(a.y0 - b.y0),
                     std::fabs(a.x1 - b.x1), std::fabs(a.y1 - b.y1)});
}

bool copy_result(aicore_sam3_seg_result *result,
                 MaskResult *out,
                 bool allow_empty = false) {
    if (!result || aicore_sam3_seg_det_count(result) <= 0) return false;
    const aicore_sam3_plane_view view = aicore_sam3_seg_mask_at(result, 0);
    if (!view.data || view.width <= 0 || view.height <= 0 ||
        view.row_stride_bytes < static_cast<size_t>(view.width))
        return false;
    out->mask.resize(static_cast<size_t>(view.width) * view.height);
    out->nonzero = 0;
    const auto *data = static_cast<const uint8_t *>(view.data);
    for (int y = 0; y < view.height; ++y) {
        const auto *row = data + static_cast<size_t>(y) * view.row_stride_bytes;
        auto *dst = out->mask.data() + static_cast<size_t>(y) * view.width;
        std::memcpy(dst, row, static_cast<size_t>(view.width));
        out->nonzero += static_cast<int>(std::count_if(
                dst, dst + view.width, [](uint8_t v) { return v != 0; }));
    }
    out->box = aicore_sam3_seg_det_box_at(result, 0);
    out->score = aicore_sam3_seg_det_score_at(result, 0);
    out->valid = std::isfinite(out->score) && std::isfinite(out->box.x0) &&
                 std::isfinite(out->box.y0) && std::isfinite(out->box.x1) &&
                 std::isfinite(out->box.y1) &&
                 (allow_empty || out->nonzero > 0);
    return out->valid;
}

bool run_backend(const char *device,
                 const char *model_path,
                 const Image &image,
                 int warmup_runs,
                 int total_runs,
                 MaskResult *representative,
                 Timings *timings) {
    // The qSAM3 integration log records this successful cand1.jpg box. Keep
    // it proportional so the probe remains valid if the decoded image scale
    // changes while avoiding an arbitrary prompt that could yield no object.
    aicore_sam3_pvs_prompt prompt{};
    prompt.box = {image.width * (947.0f / 1920.0f),
                  image.height * (515.0f / 1280.0f),
                  image.width * (1084.0f / 1920.0f),
                  image.height * (623.0f / 1280.0f)};
    prompt.use_box = 1;
    const size_t stride = static_cast<size_t>(image.width) * 3;

    const int threads = aicore::test::validationThreads(4);
    if (threads < 0) return false;
    for (int run = -warmup_runs; run < total_runs; ++run) {
        const auto begin = std::chrono::steady_clock::now();
        aicore_sam3_options *options = aicore_sam3_options_new();
        aicore_sam3_options_set_device(options, device);
        aicore_sam3_options_set_threads(options, threads);
        aicore_sam3_ctx *ctx = aicore_sam3_load_opts(model_path, options);
        aicore_sam3_options_free(options);
        const auto loaded = std::chrono::steady_clock::now();
        if (!ctx || !aicore_sam3_is_ready(ctx)) {
            std::fprintf(stderr, "[%s] load failed: %s\n", device,
                         ctx ? aicore_sam3_last_error(ctx)
                             : aicore_sam3_last_load_error());
            aicore_sam3_free(ctx);
            return false;
        }
        timings->backend = aicore_sam3_context_backend_name(ctx);
        const size_t selector_length = std::strcspn(device, ":");
        if (std::strcmp(device, "cpu") != 0 &&
            std::strcmp(device, "auto") != 0 &&
            !QString::fromUtf8(timings->backend.c_str())
                     .startsWith(
                             QString::fromUtf8(
                                     device, static_cast<int>(selector_length)),
                             Qt::CaseInsensitive)) {
            std::fprintf(stderr, "[%s] requested backend resolved to %s\n",
                         device, timings->backend.c_str());
            aicore_sam3_free(ctx);
            return false;
        }
        timings->peak_vram_mib =
                std::max(timings->peak_vram_mib, gpu_vram_mib());

        if (aicore_sam3_encode_rgb(ctx, image.rgb.data(), image.width,
                                   image.height, stride, 1) != 0) {
            std::fprintf(stderr, "[%s] encode failed: %s\n", device,
                         aicore_sam3_last_error(ctx));
            aicore_sam3_free(ctx);
            return false;
        }
        const auto encoded = std::chrono::steady_clock::now();
        aicore_sam3_seg_result *pvs =
                aicore_sam3_segment_pvs_rgb(ctx, &prompt, image.rgb.data(),
                                            image.width, image.height, stride);
        const auto segmented = std::chrono::steady_clock::now();
        MaskResult result;
        const bool pvs_ok = copy_result(pvs, &result);
        aicore_sam3_seg_result_free(pvs);
        if (!pvs_ok) {
            std::fprintf(stderr, "[%s] PVS failed/non-finite/empty: %s\n",
                         device, aicore_sam3_last_error(ctx));
            aicore_sam3_free(ctx);
            return false;
        }

        aicore_sam3_tracker_ctx *tracker = aicore_sam3_tracker_create(ctx);
        const auto tracker_begin = std::chrono::steady_clock::now();
        const bool visual_only = aicore_sam3_context_visual_only(ctx) != 0;
        aicore_sam3_seg_result *frame =
                tracker ? (visual_only
                                   ? aicore_sam3_propagate_frame(
                                             tracker, image.rgb.data(),
                                             image.width, image.height, stride)
                                   : aicore_sam3_track_frame(
                                             tracker, image.rgb.data(),
                                             image.width, image.height, stride))
                        : nullptr;
        const bool frame_ok = frame != nullptr;
        aicore_sam3_seg_result_free(frame);
        if (!tracker || !frame_ok ||
            aicore_sam3_tracker_add_instance(tracker, &prompt) < 0) {
            std::fprintf(stderr, "[%s] tracker setup failed: %s\n", device,
                         tracker ? aicore_sam3_tracker_last_error(tracker)
                                 : "tracker allocation failed");
            aicore_sam3_tracker_free(tracker);
            aicore_sam3_free(ctx);
            return false;
        }
        aicore_sam3_seg_result *seeded =
                aicore_sam3_tracker_segment_pvs(tracker, &prompt);
        MaskResult seeded_result;
        const bool seeded_ok = copy_result(seeded, &seeded_result);
        aicore_sam3_seg_result_free(seeded);
        if (!seeded_ok) {
            std::fprintf(stderr,
                         "[%s] tracker PVS failed/non-finite/empty: %s\n",
                         device, aicore_sam3_tracker_last_error(tracker));
            aicore_sam3_tracker_free(tracker);
            aicore_sam3_free(ctx);
            return false;
        }
        aicore_sam3_seg_result *tracked =
                visual_only ? aicore_sam3_propagate_frame(
                                      tracker, image.rgb.data(), image.width,
                                      image.height, stride)
                            : aicore_sam3_track_frame(tracker, image.rgb.data(),
                                                      image.width, image.height,
                                                      stride);
        const auto tracker_end = std::chrono::steady_clock::now();
        const bool tracked_ok = tracked != nullptr;
        aicore_sam3_seg_result_free(tracked);
        if (!tracked_ok) {
            std::fprintf(stderr, "[%s] tracker propagation failed: %s\n",
                         device, aicore_sam3_tracker_last_error(tracker));
            aicore_sam3_tracker_free(tracker);
            aicore_sam3_free(ctx);
            return false;
        }
        aicore_sam3_tracker_free(tracker);
        aicore_sam3_free(ctx);
        timings->peak_vram_mib =
                std::max(timings->peak_vram_mib, gpu_vram_mib());

        if (run >= 0) {
            timings->load.push_back(
                    std::chrono::duration<double, std::milli>(loaded - begin)
                            .count());
            timings->encode.push_back(
                    std::chrono::duration<double, std::milli>(encoded - loaded)
                            .count());
            timings->pvs.push_back(std::chrono::duration<double, std::milli>(
                                           segmented - encoded)
                                           .count());
            timings->track.push_back(std::chrono::duration<double, std::milli>(
                                             tracker_end - tracker_begin)
                                             .count());
            timings->total.push_back(std::chrono::duration<double, std::milli>(
                                             tracker_end - begin)
                                             .count());
            if (run == 0) *representative = std::move(result);
        }
    }
    return true;
}

uint64_t mask_hash(const MaskResult &result) {
    uint64_t hash = 1469598103934665603ULL;
    for (uint8_t value : result.mask) {
        hash ^= value;
        hash *= 1099511628211ULL;
    }
    return hash;
}

void print_report(const char *device, const Timings &t) {
    std::printf("\"%s\":{\"backend\":\"%s\",\"peak_vram_mib\":%lld,", device,
                t.backend.c_str(), t.peak_vram_mib);
    print_timing("load", t.load);
    std::printf(",");
    print_timing("encode", t.encode);
    std::printf(",");
    print_timing("pvs", t.pvs);
    std::printf(",");
    print_timing("track", t.track);
    std::printf(",");
    print_timing("total", t.total);
    std::printf("}");
}

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
QString file_hash(const QString &path) {
    QFile file(path);
    require(file.open(QIODevice::ReadOnly), "cannot open pinned asset");
    QCryptographicHash hash(QCryptographicHash::Sha256);
    require(hash.addData(&file), "cannot hash pinned asset");
    return QString::fromLatin1(hash.result().toHex());
}
QString bytes_hash(const std::vector<uint8_t> &bytes) {
    return QString::fromLatin1(
            QCryptographicHash::hash(
                    QByteArray(reinterpret_cast<const char *>(bytes.data()),
                               static_cast<int>(bytes.size())),
                    QCryptographicHash::Sha256)
                    .toHex());
}

int run_geco_features(int argc, char **argv) {
#ifdef AICORE_SAM3_DIAGNOSTICS_AVAILABLE
    try {
        require(argc == 7,
                "usage: --geco-features <model> <model-sha256> <image> "
                "<cuda|vulkan> <output-prefix>");
        const std::string backend = argv[5];
        require(backend == "cuda" || backend == "vulkan",
                "GeCo feature acceptance requires an explicit GPU backend");
        require(file_hash(QString::fromUtf8(argv[2])) == argv[3],
                "GeCo model SHA-256 mismatch");
        Image pixels;
        require(load_image(argv[4], &pixels), "cannot decode GeCo image");
        sam3_params params;
        params.model_path = argv[2];
        params.n_threads = 4;
        params.device =
                backend == "cuda" ? SAM3_DEVICE_CUDA : SAM3_DEVICE_VULKAN;
        auto model = sam3_load_model(params);
        require(bool(model) && sam3_get_model_type(*model) == SAM3_MODEL_GECO,
                "cannot load native GeCo");
        const QString physical = QString::fromUtf8(sam3_backend_name(*model));
        require(physical.compare(backend == "cuda" ? "CUDA0" : "Vulkan0",
                                 Qt::CaseInsensitive) == 0,
                "GeCo did not select the requested physical GPU");
        auto state = sam3_create_state(*model, params);
        require(bool(state), "cannot create GeCo encoder state");
        sam3_image image;
        image.width = pixels.width;
        image.height = pixels.height;
        image.data = std::move(pixels.rgb);
        require(sam3_encode_image(*state, *model, image),
                "GeCo encoding failed");
        QJsonArray tensors;
        for (const char *name :
             {"sam_hq_image_embedding", "geco_hq_features"}) {
            sam3_tensor_info info;
            std::vector<float> data;
            require(sam3_copy_state_tensor_f32(*state, name, info, data),
                    "cannot copy retained GeCo output");
            require(std::all_of(
                            data.begin(), data.end(),
                            [](float value) { return std::isfinite(value); }),
                    "non-finite GeCo features");
            const QString path =
                    QString::fromUtf8(argv[6]) + "." + name + ".f32";
            QFile file(path);
            require(file.open(QIODevice::WriteOnly),
                    "cannot write GeCo features");
            const auto bytes = qint64(data.size() * sizeof(float));
            require(file.write(reinterpret_cast<const char *>(data.data()),
                               bytes) == bytes,
                    "incomplete GeCo feature write");
            file.close();
            QJsonArray shape;
            for (int i = 3; i >= 0; --i) shape.append(double(info.ne[i]));
            tensors.append(QJsonObject{{"name", QString::fromUtf8(name)},
                                       {"path", path},
                                       {"shape", shape},
                                       {"sha256", file_hash(path)}});
        }
        const QJsonObject report{
                {"status", "passed"},
                {"physical_backend", physical},
                {"image", QString::fromUtf8(argv[4])},
                {"image_sha256", file_hash(QString::fromUtf8(argv[4]))},
                {"model_sha256", QString::fromUtf8(argv[3])},
                {"tensors", tensors}};
        const auto encoded =
                QJsonDocument(report).toJson(QJsonDocument::Compact);
        std::fwrite(encoded.constData(), 1, size_t(encoded.size()), stdout);
        std::printf("\n");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "GeCo feature capture: %s\n", error.what());
        return 1;
    }
#else
    std::fprintf(stderr,
                 "GeCo feature capture requires AICore_BUILD_TESTS=ON\n");
    return 2;
#endif
}

int run_amg_reference(int argc, char **argv) {
    try {
        require(argc == 11,
                "usage: --amg-reference <model> <model-sha256> <image> "
                "<capture> <capture-sha256> <backend> <warmups> <runs> "
                "<threads>");
        const QString model = QString::fromUtf8(argv[2]);
        const QString image_path = QString::fromUtf8(argv[4]);
        const QString capture = QString::fromUtf8(argv[5]);
        const QString device = QString::fromUtf8(argv[7]);
        require(device == "cpu" || device == "cuda" || device == "vulkan" ||
                        device == "metal",
                "an explicit supported backend is required");
        int counts[3];
        for (int i = 0; i < 3; ++i) {
            bool ok = false;
            counts[i] = QString::fromUtf8(argv[8 + i]).toInt(&ok);
            require(ok && counts[i] >= (i == 0 ? 0 : 1) &&
                            counts[i] <= (i == 2 ? 6 : 100),
                    "invalid warmup, run or thread count");
        }
        require(file_hash(model) == QString::fromUtf8(argv[3]),
                "model SHA-256 mismatch");
        require(file_hash(capture) == QString::fromUtf8(argv[6]),
                "AMG capture SHA-256 mismatch");
        QFile source(capture);
        require(source.open(QIODevice::ReadOnly), "cannot read AMG capture");
        const auto document = QJsonDocument::fromJson(source.readAll());
        const auto reference = document.object();
        require(!document.isNull() &&
                        reference["schema"].toString() ==
                                "aicore.sam2.amg-source.v1" &&
                        reference["model_sha256"].toString() == argv[3] &&
                        reference["source_revision"].toString().size() == 40,
                "invalid AMG capture or checkpoint binding");
        require(file_hash(image_path) == reference["image_sha256"].toString(),
                "AMG image SHA-256 mismatch");
        Image image;
        require(load_image(argv[4], &image) &&
                        image.width == reference["width"].toInt() &&
                        image.height == reference["height"].toInt() &&
                        bytes_hash(image.rgb) ==
                                reference["pixels_sha256"].toString(),
                "AMG pixels differ from the official capture");
        const auto options_json = reference["options"].toObject();
        aicore_sam3_amg_options amg{};
        aicore_sam3_amg_options_default(&amg);
        amg.points_per_side = options_json["points_per_side"].toInt(0);
        amg.pred_iou_threshold =
                options_json["pred_iou_threshold"].toDouble(NAN);
        amg.stability_threshold =
                options_json["stability_threshold"].toDouble(NAN);
        amg.stability_offset = options_json["stability_offset"].toDouble(NAN);
        amg.box_nms_threshold = options_json["box_nms_threshold"].toDouble(NAN);
        amg.mask_threshold = options_json["mask_threshold"].toDouble(NAN);
        amg.min_region_area = options_json["min_region_area"].toInt(-1);
        std::vector<MaskResult> truth;
        for (const auto &entry : reference["masks"].toArray()) {
            const auto object = entry.toObject();
            MaskResult mask;
            bool foreground = false;
            for (const auto &run : object["rle"].toArray()) {
                const double count = run.toDouble(-1);
                require(std::isfinite(count) && count >= 0 &&
                                count == std::floor(count) &&
                                count <=
                                        image.rgb.size() / 3 - mask.mask.size(),
                        "invalid AMG mask RLE");
                mask.mask.insert(mask.mask.end(), static_cast<size_t>(count),
                                 foreground ? 255 : 0);
                foreground = !foreground;
            }
            require(mask.mask.size() == image.rgb.size() / 3,
                    "AMG mask dimensions differ from the image");
            mask.score = object["score"].toDouble(NAN);
            mask.valid = std::isfinite(mask.score);
            require(mask.valid, "nonfinite AMG capture score");
            truth.push_back(std::move(mask));
        }
        require(!truth.empty(), "AMG capture has no masks");
        using Options = std::unique_ptr<aicore_sam3_options,
                                        decltype(&aicore_sam3_options_free)>;
        using Context =
                std::unique_ptr<aicore_sam3_ctx, decltype(&aicore_sam3_free)>;
        using Result = std::unique_ptr<aicore_sam3_seg_result,
                                       decltype(&aicore_sam3_seg_result_free)>;
        Options options(aicore_sam3_options_new(), aicore_sam3_options_free);
        require(bool(options), "cannot allocate SAM options");
        aicore_sam3_options_set_device(options.get(), argv[7]);
        aicore_sam3_options_set_threads(options.get(), counts[2]);
        require(aicore_sam3_options_set_sam2_profile(
                        options.get(), AICORE_SAM2_PROFILE_XANYLABELING) == 0,
                "cannot select the official SAM2 profile");
        Context context(aicore_sam3_load_opts(argv[2], options.get()),
                        aicore_sam3_free);
        require(bool(context), aicore_sam3_last_load_error());
        const QString resolved = QString::fromUtf8(
                aicore_sam3_context_backend_name(context.get()));
        require(resolved.startsWith(device, Qt::CaseInsensitive) &&
                        aicore_sam3_context_threads(context.get()) == counts[2],
                "incorrect AMG backend or compute-thread count");
        const aicore_image_view view{image.rgb.data(), image.width,
                                     image.height, size_t(image.width) * 3,
                                     AICORE_IMAGE_RGB8};
        QString initial_hash;
        double minimum_iou = 1, maximum_score_error = 0;
        std::vector<double> elapsed;
        for (int run = 0; run < counts[0] + counts[1]; ++run) {
            Result result(aicore_sam3_generate_masks_image_view(context.get(),
                                                                &amg, &view),
                          aicore_sam3_seg_result_free);
            require(bool(result), aicore_sam3_last_error(context.get()));
            require(aicore_sam3_seg_det_count(result.get()) ==
                            int(truth.size()),
                    "AMG ordered mask count differs from the official capture");
            QCryptographicHash fingerprint(QCryptographicHash::Sha256);
            for (int index = 0; index < int(truth.size()); ++index) {
                const auto plane = aicore_sam3_seg_mask_at(result.get(), index);
                require(plane.data && plane.width == image.width &&
                                plane.height == image.height &&
                                plane.row_stride_bytes >= size_t(image.width),
                        "invalid AMG mask plane");
                MaskResult actual;
                actual.valid = true;
                for (int y = 0; y < image.height; ++y) {
                    const auto *row = static_cast<const uint8_t *>(plane.data) +
                                      size_t(y) * plane.row_stride_bytes;
                    actual.mask.insert(actual.mask.end(), row,
                                       row + image.width);
                }
                const float score =
                        aicore_sam3_seg_det_score_at(result.get(), index);
                require(std::isfinite(score), "nonfinite AMG score");
                minimum_iou =
                        std::min(minimum_iou, mask_iou(actual, truth[index]));
                maximum_score_error =
                        std::max(maximum_score_error,
                                 double(std::fabs(score - truth[index].score)));
                fingerprint.addData(
                        reinterpret_cast<const char *>(actual.mask.data()),
                        int(actual.mask.size()));
                fingerprint.addData(reinterpret_cast<const char *>(&score),
                                    sizeof(score));
            }
            const QString hash =
                    QString::fromLatin1(fingerprint.result().toHex());
            require(initial_hash.isEmpty() || hash == initial_hash,
                    "AMG output changed across repeated forwards");
            initial_hash = hash;
            require(bytes_hash(image.rgb) ==
                            reference["pixels_sha256"].toString(),
                    "AMG modified borrowed image pixels");
            if (run >= counts[0]) {
                aicore_pipeline_timings timings{};
                require(aicore_sam3_last_pipeline_timings(context.get(),
                                                          &timings) == 0 &&
                                std::isfinite(timings.e2e_ms) &&
                                timings.e2e_ms > 0,
                        "invalid AMG pipeline timings");
                elapsed.push_back(timings.e2e_ms);
            }
        }
        require(file_hash(model) == QString::fromUtf8(argv[3]) &&
                        file_hash(capture) == QString::fromUtf8(argv[6]) &&
                        file_hash(image_path) ==
                                reference["image_sha256"].toString(),
                "AMG pinned inputs changed during inference");
        const bool passed = minimum_iou >= .98 && maximum_score_error <= .005;
        const QJsonObject report{
                {"suite", "sam2-amg-official-reference"},
                {"backend", resolved},
                {"source_revision", reference["source_revision"]},
                {"capture_sha256", QString::fromUtf8(argv[6])},
                {"model_sha256", QString::fromUtf8(argv[3])},
                {"image_sha256", reference["image_sha256"]},
                {"min_source_mask_iou", minimum_iou},
                {"max_source_score_error", maximum_score_error},
                {"count_delta", 0},
                {"masks_compared", int(truth.size())},
                {"ordered_masks_equal", 1},
                {"input_unchanged", 1},
                {"steady", 1},
                {"output_hash", initial_hash},
                {"e2e_p50_ms", percentile(elapsed, .5)},
                {"e2e_p95_ms", percentile(elapsed, .95)},
                {"pass", passed}};
        std::printf("%s\n", QJsonDocument(report)
                                    .toJson(QJsonDocument::Compact)
                                    .constData());
        return passed ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "SAM2 AMG official reference: %s\n", error.what());
        return 1;
    }
}

int run_video_reference(int argc, char **argv) {
    // This mode consumes lossless original-camera captures, never another
    // AICore backend as truth. The image-only parity mode remains separate.
    try {
        require(argc == 10,
                "usage: --video-reference <model> <model-sha256> <capture> "
                "<capture-sha256> <backend> <warmups> <runs> <threads>");
        const QString model = QString::fromUtf8(argv[2]);
        const QString capture = QString::fromUtf8(argv[4]);
        const QString device = QString::fromUtf8(argv[6]);
        require(device == "cpu" || device == "cuda" || device == "vulkan" ||
                        device == "metal",
                "an explicit supported backend is required");
        int counts[3];
        for (int i = 0; i < 3; ++i) {
            bool ok = false;
            counts[i] = QString::fromUtf8(argv[7 + i]).toInt(&ok);
            require(ok && counts[i] >= (i == 0 ? 0 : 1) &&
                            counts[i] <= (i == 2 ? 6 : 100),
                    "invalid warmup, run or thread count");
        }
        require(file_hash(model) == QString::fromUtf8(argv[3]),
                "model SHA-256 mismatch");
        require(file_hash(capture) == QString::fromUtf8(argv[5]),
                "camera capture SHA-256 mismatch");
        QFile source(capture);
        require(source.open(QIODevice::ReadOnly), "cannot read capture");
        const auto document = QJsonDocument::fromJson(source.readAll());
        const auto reference = document.object();
        require(!document.isNull() &&
                        reference["schema"].toString() ==
                                "aicore.sam2.camera-source.v1" &&
                        reference["model_sha256"].toString() ==
                                QString::fromUtf8(argv[3]),
                "invalid camera capture or checkpoint binding");
        const auto box = reference["prompt_box"].toArray();
        const auto points = reference["prompt_points"].toArray();
        require((box.size() == 4 && points.isEmpty()) ||
                        (box.isEmpty() && !points.isEmpty()),
                "camera capture requires one box or labeled points");
        aicore_sam3_pvs_prompt prompt{};
        std::vector<aicore_sam3_point> positive, negative;
        if (!box.isEmpty()) {
            prompt.use_box = 1;
            float coordinates[4];
            for (int i = 0; i < 4; ++i) {
                coordinates[i] = static_cast<float>(box[i].toDouble(NAN));
                require(std::isfinite(coordinates[i]),
                        "invalid prompt coordinate");
            }
            prompt.box = {coordinates[0], coordinates[1], coordinates[2],
                          coordinates[3]};
            require(prompt.box.x0 < prompt.box.x1 &&
                            prompt.box.y0 < prompt.box.y1,
                    "empty camera prompt");
        } else {
            for (const auto &value : points) {
                const auto point = value.toArray();
                require(point.size() == 3, "invalid labeled camera point");
                const float x = static_cast<float>(point[0].toDouble(NAN));
                const float y = static_cast<float>(point[1].toDouble(NAN));
                const double label = point[2].toDouble(NAN);
                require(std::isfinite(x) && std::isfinite(y) &&
                                (label == 0 || label == 1),
                        "invalid labeled camera point");
                (label == 1 ? positive : negative).push_back({x, y});
            }
            prompt.pos_points = positive.empty() ? nullptr : positive.data();
            prompt.n_pos_points = static_cast<int>(positive.size());
            prompt.neg_points = negative.empty() ? nullptr : negative.data();
            prompt.n_neg_points = static_cast<int>(negative.size());
        }
        const bool negative_only = positive.empty() && !negative.empty();
        const auto frames = reference["frames"].toArray();
        require(frames.size() >= 2, "camera capture has no propagation frames");
        std::vector<Image> images;
        std::vector<MaskResult> truth;
        const QDir folder = QFileInfo(capture).absoluteDir();
        for (const auto &value : frames) {
            const auto frame = value.toObject();
            const auto ids = frame["source_object_ids"].toArray();
            require(ids.size() == 1 && ids[0].toInt(-1) == 1 &&
                            frame["source_replace"].isBool() &&
                            frame["source_replace"].toBool() == !images.empty(),
                    "unsupported source object identity or frame order");
            const QString name = QDir::cleanPath(frame["image"].toString());
            require(!name.isEmpty() && name != "." && name != ".." &&
                            !QDir::isAbsolutePath(name) &&
                            !name.startsWith("../"),
                    "camera image must be relative to its capture");
            const QString path = folder.filePath(name);
            require(file_hash(path) == frame["file_sha256"].toString(),
                    "camera image file SHA-256 mismatch");
            Image image;
            require(load_image(path.toUtf8().constData(), &image) &&
                            image.width == frame["width"].toInt() &&
                            image.height == frame["height"].toInt() &&
                            bytes_hash(image.rgb) ==
                                    frame["pixels_sha256"].toString(),
                    "camera image pixels differ from the original capture");
            MaskResult mask;
            mask.mask.reserve(static_cast<size_t>(image.width) * image.height);
            const size_t pixel_count =
                    static_cast<size_t>(image.width) * image.height;
            bool foreground = false;
            const auto runs = frame["mask_rle"].toArray();
            require(!runs.isEmpty(), "missing original camera mask");
            for (const auto &run : runs) {
                const double count = run.toDouble(-1);
                require(count >= 0 && count == std::floor(count) &&
                                count <= pixel_count - mask.mask.size(),
                        "invalid original camera mask run");
                mask.mask.insert(mask.mask.end(), static_cast<size_t>(count),
                                 foreground ? 255 : 0);
                foreground = !foreground;
            }
            require(mask.mask.size() == pixel_count &&
                            bytes_hash(mask.mask) ==
                                    frame["mask_sha256"].toString(),
                    "original camera mask SHA-256 mismatch");
            mask.valid = true;
            images.push_back(std::move(image));
            truth.push_back(std::move(mask));
        }
        const auto seed_hash = bytes_hash(images.front().rgb);
        std::vector<double> elapsed;
        QJsonArray outputs;
        QString stable_hash, resolved;
        double minimum_iou = 1.0;
        for (int run = -counts[0]; run < counts[1]; ++run) {
            using Options =
                    std::unique_ptr<aicore_sam3_options,
                                    decltype(&aicore_sam3_options_free)>;
            using Context = std::unique_ptr<aicore_sam3_ctx,
                                            decltype(&aicore_sam3_free)>;
            using Tracker =
                    std::unique_ptr<aicore_sam3_tracker_ctx,
                                    decltype(&aicore_sam3_tracker_free)>;
            using Result =
                    std::unique_ptr<aicore_sam3_seg_result,
                                    decltype(&aicore_sam3_seg_result_free)>;
            Options options(aicore_sam3_options_new(),
                            aicore_sam3_options_free);
            require(bool(options), "cannot allocate SAM options");
            aicore_sam3_options_set_device(options.get(), argv[6]);
            aicore_sam3_options_set_threads(options.get(), counts[2]);
            require(aicore_sam3_options_set_sam2_profile(
                            options.get(), AICORE_SAM2_PROFILE_CAMERA) == 0,
                    "cannot select the camera profile");
            Context context(aicore_sam3_load_opts(argv[2], options.get()),
                            aicore_sam3_free);
            require(bool(context), aicore_sam3_last_load_error());
            require(aicore_sam3_context_model_type(context.get()) ==
                                    AICORE_SAM3_MODEL_SAM2 &&
                            aicore_sam3_context_threads(context.get()) ==
                                    counts[2] &&
                            aicore_sam3_context_sam2_profile(context.get()) ==
                                    AICORE_SAM2_PROFILE_CAMERA,
                    "incorrect camera context or compute-thread count");
            resolved = QString::fromUtf8(
                    aicore_sam3_context_backend_name(context.get()));
            require(!device.isEmpty() && device != "auto" &&
                            resolved.startsWith(device.section(':', 0, 0),
                                                Qt::CaseInsensitive),
                    "requested backend was not selected");
            Tracker tracker(aicore_sam3_tracker_create(context.get()),
                            aicore_sam3_tracker_free);
            require(bool(tracker), "cannot allocate camera tracker");
            QCryptographicHash sequence(QCryptographicHash::Sha256);
            QString initial_mask;
            int instance = -1, initial_proposal_id = -1;
            for (size_t index = 0; index < images.size(); ++index) {
                const auto &image = images[index];
                auto propagate = [&]() {
                    return Result(aicore_sam3_propagate_frame(
                                          tracker.get(), image.rgb.data(),
                                          image.width, image.height,
                                          static_cast<size_t>(image.width) * 3),
                                  aicore_sam3_seg_result_free);
                };
                const auto begin = std::chrono::steady_clock::now();
                Result result = propagate();
                require(bool(result),
                        aicore_sam3_tracker_last_error(tracker.get()));
                if (index == 0) {
                    require(aicore_sam3_seg_det_count(result.get()) == 0,
                            "unseeded tracker retained an object");
                    result.reset();
                    aicore_sam3_pvs_prompt empty_prompt{};
                    require(!aicore_sam3_tracker_segment_pvs(tracker.get(),
                                                             &empty_prompt) &&
                                    std::strstr(aicore_sam3_tracker_last_error(
                                                        tracker.get()),
                                                "no prompts provided"),
                            "tracker accepted an empty prompt");
                    instance = aicore_sam3_tracker_add_instance(tracker.get(),
                                                                &prompt);
                    require(instance == 1,
                            "camera prompt registration changed source "
                            "identity");
                    result.reset(aicore_sam3_tracker_segment_pvs(tracker.get(),
                                                                 &prompt));
                }
                MaskResult actual;
                const auto plane = aicore_sam3_seg_mask_at(result.get(), 0);
                // PVS identifies a mask proposal; VideoWorker associates that
                // seed mask with the id returned by add_instance. Subsequent
                // propagation results must carry the actual tracker id.
                const int proposal_id =
                        aicore_sam3_seg_det_instance_id_at(result.get(), 0);
                const int output_id = index == 0 ? instance : proposal_id;
                require(aicore_sam3_seg_det_count(result.get()) == 1 &&
                                output_id == instance &&
                                copy_result(result.get(), &actual,
                                            negative_only) &&
                                plane.width == image.width &&
                                plane.height == image.height &&
                                actual.mask.size() == truth[index].mask.size(),
                        "camera output count, identity or mask is invalid");
                for (uint8_t pixel : actual.mask)
                    require(pixel == 0 || pixel == 255,
                            "camera mask is not binary");
                const double iou = mask_iou(actual, truth[index]);
                minimum_iou = std::min(minimum_iou, iou);
                require(iou >= .99, "camera source mask IoU is below 0.99");
                const QString digest = bytes_hash(actual.mask);
                sequence.addData(
                        reinterpret_cast<const char *>(actual.mask.data()),
                        static_cast<int>(actual.mask.size()));
                result.reset();
                if (index == 0) {
                    initial_mask = digest;
                    initial_proposal_id = proposal_id;
                    // Match the existing VideoWorker conditioning-frame
                    // replay before the next source frame.
                    Result replay = propagate();
                    require(bool(replay) &&
                                    aicore_sam3_seg_det_count(replay.get()) ==
                                            1 &&
                                    aicore_sam3_seg_det_instance_id_at(
                                            replay.get(), 0) == instance,
                            "conditioning-frame replay failed");
                }
                const double ms =
                        std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - begin)
                                .count();
                require(bytes_hash(image.rgb) ==
                                frames[int(index)]
                                        .toObject()["pixels_sha256"]
                                        .toString(),
                        "camera inference modified borrowed pixels");
                if (run >= 0) {
                    elapsed.push_back(ms);
                    outputs.append(QJsonObject{{"run", run},
                                               {"frame", int(index)},
                                               {"instance_id", output_id},
                                               {"proposal_id", proposal_id},
                                               {"source_mask_iou", iou},
                                               {"mask_sha256", digest}});
                }
            }
            aicore_sam3_tracker_reset(tracker.get());
            require(aicore_sam3_tracker_frame_index(tracker.get()) == 0,
                    "tracker reset retained its frame index");
            const auto &seed = images.front();
            Result empty(
                    aicore_sam3_propagate_frame(
                            tracker.get(), seed.rgb.data(), seed.width,
                            seed.height, static_cast<size_t>(seed.width) * 3),
                    aicore_sam3_seg_result_free);
            require(bool(empty) && aicore_sam3_seg_det_count(empty.get()) == 0,
                    "tracker reset retained an old object");
            empty.reset();
            require(aicore_sam3_tracker_add_instance(tracker.get(), &prompt) ==
                            instance,
                    "tracker reset changed the first instance identity");
            Result reseeded(
                    aicore_sam3_tracker_segment_pvs(tracker.get(), &prompt),
                    aicore_sam3_seg_result_free);
            MaskResult reset_mask;
            require(bool(reseeded) &&
                            aicore_sam3_seg_det_count(reseeded.get()) == 1 &&
                            aicore_sam3_seg_det_instance_id_at(
                                    reseeded.get(), 0) == initial_proposal_id &&
                            copy_result(reseeded.get(), &reset_mask,
                                        negative_only) &&
                            bytes_hash(reset_mask.mask) == initial_mask &&
                            bytes_hash(seed.rgb) == seed_hash,
                    "reset and reseed changed the initial mask or input");
            const QString digest =
                    QString::fromLatin1(sequence.result().toHex());
            if (run == 0) stable_hash = digest;
            if (run > 0)
                require(digest == stable_hash,
                        "video forward repeats changed masks");
        }
        require(file_hash(model) == QString::fromUtf8(argv[3]) &&
                        file_hash(capture) == QString::fromUtf8(argv[5]),
                "model or reference changed during video inference");
        const QJsonObject report{
                {"backend", resolved},
                {"frames_compared", int(images.size())},
                {"forward_frame_evaluations", int(outputs.size())},
                {"min_source_mask_iou", minimum_iou},
                {"count_delta", 0},
                {"ordered_instance_ids_equal", 1},
                {"reset_reuse_exact", 1},
                {"input_unchanged", 1},
                {"gates_passed", true},
                {"output_sha256", stable_hash},
                {"frames", outputs},
                {"e2e_p50_ms", percentile(elapsed, .5)},
                {"e2e_p95_ms", percentile(elapsed, .95)}};
        const auto encoded =
                QJsonDocument(report).toJson(QJsonDocument::Compact);
        std::fwrite(encoded.constData(), 1, size_t(encoded.size()), stdout);
        std::printf("\n");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "SAM2 video source gate: %s\n", error.what());
        std::printf("{\"gates_passed\":false}\n");
        return 1;
    }
}

}  // namespace

int main(int argc, char **argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--geco-features") == 0)
        return run_geco_features(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "--amg-reference") == 0)
        return run_amg_reference(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "--video-reference") == 0)
        return run_video_reference(argc, argv);
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <sam3-visual-f16.gguf> <image> [runs=10] "
                     "[backend=all|cpu|cuda|vulkan|metal]\n",
                     argv[0]);
        return 2;
    }
    const int runs = argc >= 4 ? std::max(1, std::atoi(argv[3])) : 10;
    const std::string selected = argc >= 5 ? argv[4] : "all";
    if (selected.empty()) return 2;
    Image image;
    if (!load_image(argv[2], &image)) {
        std::fprintf(stderr, "unable to decode image: %s\n", argv[2]);
        return 2;
    }
    const std::string candidate_device =
            selected == "all" ? "vulkan" : selected;
    MaskResult cpu, candidate;
    Timings cpu_t, candidate_t;
    const bool parity_checked = candidate_device != "cpu";
    // CPU is the numeric oracle, not the performance candidate. One reference
    // inference is sufficient; repeating the 320 s CPU tracker path for every
    // candidate sample makes the all-model gate needlessly many hours longer.
    const int cpu_runs = candidate_device == "cpu" ? runs : 1;
    const int cpu_warmups = candidate_device == "cpu" ? kWarmupRuns : 0;
    const bool cpu_ok = run_backend("cpu", argv[1], image, cpu_warmups,
                                    cpu_runs, &cpu, &cpu_t);
    const bool candidate_ok =
            candidate_device == "cpu"
                    ? cpu_ok
                    : run_backend(candidate_device.c_str(), argv[1], image,
                                  kWarmupRuns, runs, &candidate, &candidate_t);
    if (candidate_device == "cpu") {
        candidate = cpu;
        candidate_t = cpu_t;
    }
    const double iou = parity_checked ? mask_iou(cpu, candidate) : 1.0;
    const float box_error =
            parity_checked ? max_box_error(cpu.box, candidate.box) : 0.0f;
    const float score_error =
            parity_checked ? std::fabs(cpu.score - candidate.score) : 0.0f;
    const bool gates_ok =
            parity_checked ? cpu_ok && candidate_ok &&
                                     iou >= min_mask_iou_for_model(argv[1]) &&
                                     box_error <= kMaxBoxErrorPx &&
                                     score_error <= kMaxScoreError
                           : cpu_ok;
    std::printf(
            "{\"runs\":%d,\"backend_selector\":\"%s\","
            "\"cpu_nonzero\":%d,\"candidate_nonzero\":%d,"
            "\"mask_iou\":%.8f,\"box_error_px\":%.6f,\"score_error\":%.8f,"
            "\"parity_checked\":%s,\"gates_passed\":%s,"
            "\"output_hash\":\"%016llx\",",
            runs, selected.c_str(), cpu.nonzero, candidate.nonzero, iou,
            box_error, score_error, parity_checked ? "true" : "false",
            gates_ok ? "true" : "false",
            static_cast<unsigned long long>(mask_hash(candidate)));
    print_report("cpu", cpu_t);
    if (candidate_device != "cpu") {
        std::printf(",");
        print_report(candidate_device.c_str(), candidate_t);
    }
    std::printf("}\n");
    return gates_ok ? 0 : 1;
}
