// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Headless multi-view reconstruction command (-MULTI_VIEW_RECONSTRUCT),
// mirroring the SAM3D_GENERATE offscreen pattern: one child process loads
// the model once and runs the AICore multi_view_recon pipeline over the
// required input images (exactly 1 for monocular MoGe-2/MoGe-3, exactly 2
// for pair-wise DUSt3R, >= 2 for the other multi-view architectures),
// exporting a merged world-frame colored point cloud (binary PLY) plus a
// RESULT_JSON manifest. Chunking, Sim3 alignment, assembly and
// the scene filter are the shared MultiViewReconReconstruction driver - the
// GUI worker runs the identical code, so MAX_FRAMES_PER_PASS K here equals
// the dialog's "max frames per pass" K. Model resolution: an existing file
// path wins; otherwise the token is looked up in the published catalog and
// the shared cache dir (…/extract/multi_view_recon_models). Headless runs do
// NOT trigger downloads — the JSON-RPC layer and the dialog own that flow.

#pragma once

#include <CVLog.h>

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QImage>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QStringList>
#include <QtConcurrent>

#include "MultiViewReconGeometry.h"
#include "MultiViewReconModelCatalog.h"
#include "MultiViewReconWorker.h"
#include "ecvCommandLineInterface.h"

#ifdef AICore_ENABLED
#include <aicore/multi_view_recon_capi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "MultiViewReconEvaluation.h"
#include "MultiViewReconLoopExport.h"
#include "MultiViewReconLoopFilter.h"
#include "MultiViewReconLoopSlam.h"
#include "MultiViewReconReconstruction.h"
#include "MultiViewReconSceneMeta.h"
#include "ecvAICoreBatchCommand.h"
#endif  // AICore_ENABLED

// Command keyword (the -SILENT CLI token users type after the binary).
#define COMMAND_MULTI_VIEW_RECONSTRUCT "MULTI_VIEW_RECONSTRUCT"

struct CommandMultiViewReconReconstruct
    : public ccCommandLineInterface::Command {
    CommandMultiViewReconReconstruct()
        : ccCommandLineInterface::Command(
                  QObject::tr("MultiViewRecon multi-view reconstruction"),
                  COMMAND_MULTI_VIEW_RECONSTRUCT) {}

#ifdef AICore_ENABLED

    static const ecvAICoreBatch::OptionTable& options() {
        static const ecvAICoreBatch::OptionTable table = {
                {"IMAGE", "list", "",
                 "Input image; one for MoGe-2/MoGe-3, exactly two for DUSt3R, "
                 "repeat at least twice for multi-view models (LoopMap "
                 "included)"},
                {"VIDEO", "path", "",
                 "Optional video input instead of IMAGE entries (mutually "
                 "exclusive; LoopMap demo). Reconstruction samples it at "
                 "VIDEO_FPS / VIDEO_EVERY; LOOP_MODE slam uses every source "
                 "frame and runs LoopMap on the selected keyframes"},
                {"VIDEO_FPS", "float", "1.0",
                 "VIDEO Reconstruction only: target frames/s; keeps every "
                 "round(source_fps / VIDEO_FPS)-th frame (upstream demo "
                 "video_fps; source fps defaults to 30 when unknown)"},
                {"VIDEO_EVERY", "int", "0",
                 "VIDEO Reconstruction only: keep every N-th source frame "
                 "(upstream loopmap-infer --video-every; exclusive with "
                 "VIDEO_FPS; 0 = use VIDEO_FPS)"},
                {"OUT_DIR", "path", "", "Output directory (required)"},
                {"MODEL", "string", "vggt-omega-1b-512-q8_0.gguf",
                 "GGUF path or published catalog filename"},
                {"DEVICE", "string", "auto", "auto|cpu|cuda|vulkan|metal[:N]"},
                {"IMAGE_SIZE", "int", "0", "0 uses the catalog default"},
                {"RESIZE_MODE",
                 "choice:balanced|max_size|max_size_nocrop|square|strict|"
                 "stretch|crop_resize",
                 "",
                 "Empty uses the catalog default (LoopMap: strict); "
                 "crop_resize is the official MapAnything ETH3D benchmark "
                 "preprocessing (Lanczos cover-resize + centered crop)"},
                {"LOOP_MAX_STEPS", "int", "32",
                 "LoopMap only: maximum refinement passes (>= 1; official "
                 "AdaptiveStopping default 32)"},
                {"LOOP_CUTOFF", "float", "0.2",
                 "LoopMap only: latent-token RMSE stopping cutoff (>= 0; 0 = "
                 "fixed budget)"},
                {"LOOP_PATIENCE", "int", "1",
                 "LoopMap only: consecutive transitions below the cutoff "
                 "required to stop"},
                {"LOOP_DECODE_STEPS", "int list", "",
                 "LoopMap only: extra passes to decode besides K_stop "
                 "(comma-separated, each in [1, LOOP_MAX_STEPS])"},
                {"LOOP_DECODE_ALL", "bool", "1",
                 "LoopMap only: upstream demo 'Decode all passes' (default "
                 "on): decode and keep every executed pass 1..K_stop "
                 "(adaptive stop applies; LOOP_MAX_STEPS is the upper bound; "
                 "takes precedence over LOOP_DECODE_STEPS); set 0 to keep "
                 "only K_stop plus LOOP_DECODE_STEPS"},
                {"LOOP_MODE", "choice:reconstruction|slam", "reconstruction",
                 "LoopMap only: Reconstruction or keyframe SLAM (upstream "
                 "demo_gradio / demo_slam). SLAM runs LoopMap on uniformly "
                 "strided keyframes of the sequence (VIDEO frames or the "
                 "IMAGE sequence) and interpolates every frame's camera"},
                {"LOOP_SLAM_FPS", "float", "0",
                 "LoopMap SLAM: image sequence rate in Hz (0 = unset: image "
                 "sequences use frame indices like demo_slam --fps; a video "
                 "keeps its own timeline: PTS, else video fps, else frame "
                 "indices, with stream_hz = video fps or the PTS-derived "
                 "rate, demo_slam). A positive value gives image sequences a "
                 "constant rate and overrides a VIDEO timeline "
                 "(demo_slam --fps)"},
                {"LOOP_SLAM_MAX_KEYFRAMES", "int", "0",
                 "LoopMap SLAM: at most this many keyframes, last frame "
                 "included (0 = no limit; upstream demo_slam --max-keyframes "
                 "default; the Gradio panel defaults 200)"},
                {"LOOP_SLAM_TOKEN_BUDGET", "int", "1147968",
                 "LoopMap SLAM: keyframes x patches-per-frame budget "
                 "(0 = no limit; upstream DEFAULT_TOKEN_BUDGET)"},
                {"LOOP_SLAM_KEYFRAME_HZ", "float", "0",
                 "LoopMap SLAM: nominal maximum keyframes/s of the stream "
                 "(0 = off)"},
                {"LOOP_SLAM_MIN_KEYFRAME_HZ", "float", "0",
                 "LoopMap SLAM: nominal minimum keyframes/s; may override "
                 "the caps (0 = off)"},
                {"LOOP_SLAM_STRIDE", "int", "0",
                 "LoopMap SLAM: explicit keyframe stride overriding the "
                 "budget/rate rules (0 = derive from rules; upstream "
                 "demo_slam --stride)"},
                {"MAX_POINTS", "int", "2000000",
                 "LoopMap SLAM only: maximum points written to "
                 "keyframes.ply / scene.glb (upstream demo_slam "
                 "--max-points; >= 0)"},
                {"NO_SCENE", "bool", "0",
                 "LoopMap SLAM only: skip keyframes.ply and scene.glb "
                 "(upstream demo_slam --no-scene)"},
                {"LOOP_F32_ACCURACY", "bool", "1",
                 "LoopMap only: exact F32 accuracy profile (upstream default; "
                 "0 selects the faster F16 kernels)"},
                {"NUM_GPUS", "int", "1",
                 "LoopMap only: sequence-parallel rank/device count (upstream "
                 "--num-gpus; > 1 splits the views across that many visible "
                 "GPUs of the selected family, or reuses an explicit indexed "
                 "device / CPU for single-device protocol validation; "
                 "requires MEMORY_MODE != off)"},
                {"ACCELERATE", "choice:auto|balanced|sparse|low_vram|off",
                 "auto",
                 "LoopMap only: unified accelerate preset (auto = balanced on "
                 "GPU, off on CPU; explicit presets also run natively on "
                 "CPU; sparse uses sampled global attention)"},
                {"ACCELERATE_BACKEND", "choice:auto|triton|pytorch", "auto",
                 "LoopMap only: upstream AcceleratedInference.backend "
                 "selector (auto/pytorch resolve to the native ggml path; "
                 "triton is accepted only on CUDA/Vulkan and rejected on "
                 "CPU/Metal)"},
                {"MEMORY_MODE", "choice:auto|off|on|offload|low_vram", "auto",
                 "LoopMap only: unified memory_efficient preset (auto follows "
                 "upstream GPU defaults: 65536-token chunks, host offload "
                 "above 1,000,000 patches, W8A16; CPU resolves to off)"},
                {"QUANTIZE_WEIGHTS", "bool", "",
                 "LoopMap only: W8A16 INT8 trunk weight quantization "
                 "(unset follows the memory preset; 1 on, 0 off)"},
                {"ACCELERATE_BUDGET", "float", "",
                 "LoopMap accelerate: sampled global-attention budget in "
                 "(0, 1]"},
                {"ACCELERATE_DENSE_TOKEN_THRESHOLD", "int", "",
                 "LoopMap accelerate: dense global-attention token threshold "
                 "(>= 0; 0 = always sparse)"},
                {"ACCELERATE_MIN_SAMPLED_KEYS", "int", "",
                 "LoopMap accelerate: minimum sampled keys (>= 2)"},
                {"ACCELERATE_WARM_START_KMEANS", "bool", "",
                 "LoopMap accelerate: warm-start k-means centroids"},
                {"ACCELERATE_SEED", "int", "",
                 "LoopMap accelerate: deterministic sampling seed"},
                {"MEMORY_EFFICIENT", "bool", "",
                 "LoopMap only: legacy override for MEMORY_MODE (0 = off, "
                 "1 = on with HOST_OFFLOAD_ABOVE_PATCHES applied)"},
                {"CHUNK_TOKENS", "int", "0",
                 "LoopMap memory-efficient schedule: query rows per chunk "
                 "override (0 follows the resolved preset)"},
                {"HOST_OFFLOAD_ABOVE_PATCHES", "int", "-1",
                 "LoopMap memory-efficient schedule: custom host-offload "
                 "threshold override in patches (-1 = off; unset follows the "
                 "memory preset)"},
                {"RETAINED_OUTPUTS", "choice:auto|dense|camera|none", "auto",
                 "LoopMap memory-efficient schedule: retained cached taps "
                 "(auto = dense only on endpoint/decode passes)"},
                {"OUT_SIZE", "int pair (H W)", "0 0",
                 "MoGe-2/MoGe-3 only: resample the head outputs to H W "
                 "(two tokens after OUT_SIZE; 0 0 = patch-aligned input "
                 "grid; the official model uses the original image size)"},
                {"OUT_HEIGHT", "int", "0",
                 "MoGe-2/MoGe-3 only: head-output height (0 = input grid)"},
                {"OUT_WIDTH", "int", "0",
                 "MoGe-2/MoGe-3 only: head-output width (0 = input grid)"},
                {"MIN_CONF", "float", "-1",
                 "Negative uses the catalog confidence default"},
                {"CLOUD_PLY", "path", "multi_view_recon_cloud.ply",
                 "Merged point-cloud path relative to OUT_DIR"},
                {"THREADS", "int", "0", "CPU threads (0 = backend default)"},
                {"PER_VIEW", "bool", "0", "Export one PLY per input view"},
                {"RESULT_JSON", "path", "_multi_view_recon_result.json",
                 "Result manifest path"},
                {"RAW_OUTPUT_DIR", "path", "",
                 "Optional raw tensor and camera export directory"},
                {"STAGE_DUMP_DIR", "path", "",
                 "Optional debug graph-stage tensor directory"},
                {"GT_META", "path", "",
                 "Optional metric benchmark camera metadata"},
                {"REF_IMAGES_PATH", "path", "",
                 "Optional known camera positions, COLMAP model_aligner "
                 "text: '<image_name> X Y Z' per line"},
                {"REF_IS_GPS", "bool", "",
                 "Required with REF_IMAGES_PATH: 1 = WGS84 lat lon alt (to "
                 "local ENU, model_aligner --alignment_type enu), 0 = "
                 "cartesian X Y Z"},
                {"MAX_FRAMES_PER_PASS", "int", "64",
                 "Views per forward before overlap-aligned chunking"},
                {"BA", "bool", "0",
                 "Bundle-adjust the finished scene (Caspar-first, Ceres "
                 "fallback); needs BUILD_RECONSTRUCTION"},
        };
        return table;
    }

    bool process(ccCommandLineInterface& cmd) override {
        using ecvAICoreBatch::SchemaHelp;
        const SchemaHelp help = ecvAICoreBatch::handleSchemaHelp(
                cmd, COMMAND_MULTI_VIEW_RECONSTRUCT,
                QStringLiteral("multi_view_recon"),
                QStringLiteral("MultiViewRecon multi-view reconstruction"),
                options());
        if (help != SchemaHelp::NotRequested) return help == SchemaHelp::Done;

        cmd.print("[MULTI_VIEW_RECONSTRUCT]");

        QStringList images;
        QString videoPath;
        double videoFps = 1.0;
        bool videoFpsSet = false;
        int videoEvery = 0;
        bool videoEverySet = false;
        QString outputDir;
        QString modelToken;
        QString device = QStringLiteral("auto");
        int imageSize = 0;
        QString resizeMode;     // empty = not given: catalog entry default
        float minConf = -1.0f;  // <0 = not given: seeded from the catalog
                                // entry default (its own conf_filter scale)
        bool perView = false;   // PER_VIEW 1: one PLY per input view (large)
        QString cloudPly = QStringLiteral("multi_view_recon_cloud.ply");
        QString resultJson;
        QString rawOutputDir;   // RAW_OUTPUT_DIR: parity tensors/camera exports
        QString stageDumpDir;   // STAGE_DUMP_DIR: debug graph stage tensors
        QString gtMetaPath;     // GT_META: optional benchmark metric anchor
        QString refImagesPath;  // REF_IMAGES_PATH: user model_aligner file
        QString refIsGpsToken;  // REF_IS_GPS: required with REF_IMAGES_PATH
        int threads = 0;
        int outHeight = 0;  // MoGe head-output resize target (0 = input grid)
        int outWidth = 0;
        int maxFramesPerPass = 64;  // same default as the GUI worker
        bool maxFramesExplicit = false;
        bool bundleAdjust = false;  // BA: optional post-processing stage
        // LoopMap refinement loop (ignored by other architectures).
        // Official AdaptiveStopping defaults: max_steps 32, cutoff 0.2,
        // patience 1.
        int loopMaxSteps = 32;
        double loopCutoff = 0.2;
        int loopPatience = 1;
        std::vector<int> loopDecodeSteps;
        // Official demo default: decode/retain every executed pass
        // 1..K_stop (adaptive stop bounds it; max_steps is the upper bound).
        bool loopDecodeAll = true;
        QString loopMode = QStringLiteral("reconstruction");
        double loopSlamFps = 0.0;
        int loopSlamMaxKeyframes = 0;
        long long loopSlamTokenBudget = 1147968;
        double loopSlamKeyframeHz = 0.0;
        double loopSlamMinKeyframeHz = 0.0;
        int loopSlamStride = 0;
        int maxPoints = 2000000;
        bool noScene = false;
        bool loopF32Accuracy = true;
        int loopNumGpus = 1;  // LoopMap sequence-parallel rank count
        QString loopAccelerate = QStringLiteral("auto");
        QString loopAccelerateBackend = QStringLiteral("auto");
        QString memoryMode = QStringLiteral("auto");
        bool memoryModeSet = false;
        int loopQuantizeWeights = -1;  // -1 auto, 0 off, 1 on
        double loopAccelBudget = -1.0;
        int loopAccelDenseThreshold = std::numeric_limits<int>::min();
        int loopAccelMinSampledKeys = std::numeric_limits<int>::min();
        int loopAccelWarmStart = -1;
        int loopAccelSeed = std::numeric_limits<int>::min();
        bool memoryEfficient = false;
        bool memoryEfficientSet = false;
        int chunkTokens = 0;  // 0 follows the resolved memory preset
        int hostOffloadAbovePatches = -1;
        bool hostOffloadSet = false;
        int retainedOutputsMode = -1;  // -1 auto, 0 dense, 1 camera, 2 none
        QString retainedOutputs = QStringLiteral("auto");

        // ---- argument walk -------------------------------------------------
        auto take = [&cmd]() -> QString {
            return cmd.arguments().isEmpty() ? QString()
                                             : cmd.arguments().takeFirst();
        };
        while (!cmd.arguments().isEmpty()) {
            const QString token = cmd.arguments().takeFirst().toUpper();
            if (token == QStringLiteral("IMAGE")) {
                const QString path = take();
                if (path.isEmpty()) {
                    return cmd.error(QObject::tr("IMAGE requires a path"));
                }
                images << path;
            } else if (token == QStringLiteral("VIDEO")) {
                const QString path = take();
                if (path.isEmpty()) {
                    return cmd.error(QObject::tr("VIDEO requires a path"));
                }
                videoPath = path;
            } else if (token == QStringLiteral("VIDEO_FPS")) {
                bool ok = false;
                videoFps = take().toDouble(&ok);
                if (!ok || !std::isfinite(videoFps) || videoFps <= 0.0) {
                    return cmd.error(QObject::tr(
                            "VIDEO_FPS must be a finite value > 0"));
                }
                videoFpsSet = true;
            } else if (token == QStringLiteral("VIDEO_EVERY")) {
                bool ok = false;
                videoEvery = take().toInt(&ok);
                if (!ok || videoEvery < 1) {
                    return cmd.error(QObject::tr("VIDEO_EVERY must be >= 1"));
                }
                videoEverySet = true;
            } else if (token == QStringLiteral("OUT_DIR")) {
                outputDir = take();
            } else if (token == QStringLiteral("MODEL")) {
                modelToken = take();
            } else if (token == QStringLiteral("DEVICE")) {
                device = take();
            } else if (token == QStringLiteral("IMAGE_SIZE")) {
                imageSize = take().toInt();
            } else if (token == QStringLiteral("RESIZE_MODE")) {
                resizeMode = take();
            } else if (token == QStringLiteral("OUT_SIZE")) {
                // Upstream vggt-cli spelling: OUT_SIZE H W. Also accept the
                // CLI-harness repeated-key form OUT_SIZE H OUT_SIZE W and a
                // single HxW / H,W token.
                const QString first = take();
                QString second;
                bool splitPair = false;
                if (first.contains(QLatin1Char('x')) ||
                    first.contains(QLatin1Char('X')) ||
                    first.contains(QLatin1Char(','))) {
                    QString normalized = first;
                    normalized.replace(QLatin1Char('X'), QLatin1Char('x'))
                            .replace(QLatin1Char(','), QLatin1Char('x'));
                    QStringList parts = normalized.split(QLatin1Char('x'));
                    parts.removeAll(QString());
                    if (parts.size() == 2) {
                        outHeight = parts[0].trimmed().toInt();
                        outWidth = parts[1].trimmed().toInt();
                        splitPair = true;
                    }
                } else if (!cmd.arguments().isEmpty() &&
                           cmd.arguments().first().toUpper() ==
                                   QStringLiteral("OUT_SIZE")) {
                    take();  // repeated OUT_SIZE key
                    second = take();
                } else {
                    second = take();
                }
                if (!splitPair) {
                    bool okH = false, okW = false;
                    outHeight = first.toInt(&okH);
                    outWidth = second.toInt(&okW);
                    if (!okH || !okW) {
                        return cmd.error(
                                QObject::tr("OUT_SIZE needs two integers H W"));
                    }
                }
                if (outHeight < 0 || outWidth < 0) {
                    return cmd.error(
                            QObject::tr("OUT_SIZE values must be >= 0"));
                }
            } else if (token == QStringLiteral("OUT_HEIGHT")) {
                outHeight = take().toInt();
                if (outHeight < 0) {
                    return cmd.error(QObject::tr("OUT_HEIGHT must be >= 0"));
                }
            } else if (token == QStringLiteral("OUT_WIDTH")) {
                outWidth = take().toInt();
                if (outWidth < 0) {
                    return cmd.error(QObject::tr("OUT_WIDTH must be >= 0"));
                }
            } else if (token == QStringLiteral("MIN_CONF")) {
                minConf = take().toFloat();
            } else if (token == QStringLiteral("CLOUD_PLY")) {
                cloudPly = take();
            } else if (token == QStringLiteral("THREADS")) {
                threads = take().toInt();
            } else if (token == QStringLiteral("PER_VIEW")) {
                perView = take().toInt() != 0;
            } else if (token == QStringLiteral("RESULT_JSON")) {
                resultJson = take();
            } else if (token == QStringLiteral("RAW_OUTPUT_DIR")) {
                rawOutputDir = take();
            } else if (token == QStringLiteral("STAGE_DUMP_DIR")) {
                stageDumpDir = take();
            } else if (token == QStringLiteral("GT_META")) {
                gtMetaPath = take();
            } else if (token == QStringLiteral("REF_IMAGES_PATH")) {
                refImagesPath = take();
            } else if (token == QStringLiteral("REF_IS_GPS")) {
                refIsGpsToken = take();
            } else if (token == QStringLiteral("MAX_FRAMES_PER_PASS")) {
                maxFramesPerPass = take().toInt();
                if (maxFramesPerPass < 2) {
                    return cmd.error(
                            QObject::tr("MAX_FRAMES_PER_PASS must be >= 2"));
                }
                maxFramesExplicit = true;
            } else if (token == QStringLiteral("BA")) {
                bundleAdjust = take().toInt() != 0;
            } else if (token == QStringLiteral("LOOP_MAX_STEPS")) {
                loopMaxSteps = take().toInt();
                if (loopMaxSteps < 1) {
                    return cmd.error(
                            QObject::tr("LOOP_MAX_STEPS must be >= 1"));
                }
            } else if (token == QStringLiteral("LOOP_CUTOFF")) {
                bool ok = false;
                loopCutoff = take().toDouble(&ok);
                if (!ok || !std::isfinite(loopCutoff) || loopCutoff < 0.0) {
                    return cmd.error(
                            QObject::tr("LOOP_CUTOFF must be a finite value "
                                        ">= 0"));
                }
            } else if (token == QStringLiteral("LOOP_PATIENCE")) {
                loopPatience = take().toInt();
                if (loopPatience < 1) {
                    return cmd.error(QObject::tr("LOOP_PATIENCE must be >= 1"));
                }
            } else if (token == QStringLiteral("LOOP_DECODE_STEPS")) {
                const QStringList parts = take().split(QLatin1Char(','));
                loopDecodeSteps.clear();
                for (const QString& part : parts) {
                    if (part.trimmed().isEmpty()) continue;
                    bool ok = false;
                    const int step = part.trimmed().toInt(&ok);
                    if (!ok || step < 1) {
                        return cmd.error(QObject::tr(
                                "LOOP_DECODE_STEPS entries must be positive "
                                "integers"));
                    }
                    loopDecodeSteps.push_back(step);
                }
            } else if (token == QStringLiteral("LOOP_DECODE_ALL")) {
                if (!ecvAICoreBatch::parseBool(take(), &loopDecodeAll)) {
                    return cmd.error(
                            QObject::tr("LOOP_DECODE_ALL expects 0 or 1"));
                }
            } else if (token == QStringLiteral("LOOP_MODE")) {
                loopMode = take().trimmed().toLower();
                if (loopMode != QStringLiteral("reconstruction") &&
                    loopMode != QStringLiteral("slam")) {
                    return cmd.error(QObject::tr(
                            "LOOP_MODE must be reconstruction|slam"));
                }
            } else if (token == QStringLiteral("LOOP_SLAM_FPS")) {
                bool ok = false;
                loopSlamFps = take().toDouble(&ok);
                if (!ok || !std::isfinite(loopSlamFps) || loopSlamFps < 0.0) {
                    return cmd.error(QObject::tr(
                            "LOOP_SLAM_FPS must be a finite value >= 0"));
                }
            } else if (token == QStringLiteral("LOOP_SLAM_MAX_KEYFRAMES")) {
                bool ok = false;
                loopSlamMaxKeyframes = take().toInt(&ok);
                if (!ok || loopSlamMaxKeyframes < 0) {
                    return cmd.error(QObject::tr(
                            "LOOP_SLAM_MAX_KEYFRAMES must be an integer "
                            ">= 0 (0 = no limit)"));
                }
            } else if (token == QStringLiteral("LOOP_SLAM_TOKEN_BUDGET")) {
                bool ok = false;
                loopSlamTokenBudget = take().toLongLong(&ok);
                if (!ok || loopSlamTokenBudget < 0) {
                    return cmd.error(QObject::tr(
                            "LOOP_SLAM_TOKEN_BUDGET must be an integer "
                            ">= 0 (0 = no limit)"));
                }
            } else if (token == QStringLiteral("LOOP_SLAM_KEYFRAME_HZ")) {
                bool ok = false;
                loopSlamKeyframeHz = take().toDouble(&ok);
                if (!ok || !std::isfinite(loopSlamKeyframeHz) ||
                    loopSlamKeyframeHz < 0.0) {
                    return cmd.error(QObject::tr(
                            "LOOP_SLAM_KEYFRAME_HZ must be a finite value "
                            ">= 0 (0 = off)"));
                }
            } else if (token == QStringLiteral("LOOP_SLAM_MIN_KEYFRAME_HZ")) {
                bool ok = false;
                loopSlamMinKeyframeHz = take().toDouble(&ok);
                if (!ok || !std::isfinite(loopSlamMinKeyframeHz) ||
                    loopSlamMinKeyframeHz < 0.0) {
                    return cmd.error(QObject::tr(
                            "LOOP_SLAM_MIN_KEYFRAME_HZ must be a finite "
                            "value >= 0 (0 = off)"));
                }
            } else if (token == QStringLiteral("LOOP_SLAM_STRIDE")) {
                bool ok = false;
                loopSlamStride = take().toInt(&ok);
                if (!ok || loopSlamStride < 0) {
                    return cmd.error(QObject::tr(
                            "LOOP_SLAM_STRIDE must be an integer >= 0 "
                            "(0 = derive from rules)"));
                }
            } else if (token == QStringLiteral("MAX_POINTS")) {
                bool ok = false;
                maxPoints = take().toInt(&ok);
                if (!ok || maxPoints < 0) {
                    return cmd.error(
                            QObject::tr("MAX_POINTS must be an integer >= 0"));
                }
            } else if (token == QStringLiteral("NO_SCENE")) {
                if (!ecvAICoreBatch::parseBool(take(), &noScene)) {
                    return cmd.error(QObject::tr("NO_SCENE expects 0 or 1"));
                }
            } else if (token == QStringLiteral("LOOP_F32_ACCURACY")) {
                if (!ecvAICoreBatch::parseBool(take(), &loopF32Accuracy)) {
                    return cmd.error(
                            QObject::tr("LOOP_F32_ACCURACY expects 0 or 1"));
                }
            } else if (token == QStringLiteral("NUM_GPUS") ||
                       token == QStringLiteral("LOOP_NUM_GPUS")) {
                bool ok = false;
                loopNumGpus = take().toInt(&ok);
                if (!ok || loopNumGpus < 1) {
                    return cmd.error(
                            QObject::tr("NUM_GPUS must be an integer >= 1"));
                }
            } else if (token == QStringLiteral("ACCELERATE")) {
                loopAccelerate = take().trimmed().toLower();
                if (loopAccelerate != QStringLiteral("auto") &&
                    loopAccelerate != QStringLiteral("balanced") &&
                    loopAccelerate != QStringLiteral("sparse") &&
                    loopAccelerate != QStringLiteral("low_vram") &&
                    loopAccelerate != QStringLiteral("off")) {
                    return cmd.error(QObject::tr(
                            "ACCELERATE must be auto|balanced|sparse|low_vram|"
                            "off"));
                }
            } else if (token == QStringLiteral("ACCELERATE_BACKEND")) {
                loopAccelerateBackend = take().trimmed().toLower();
                if (loopAccelerateBackend != QStringLiteral("auto") &&
                    loopAccelerateBackend != QStringLiteral("triton") &&
                    loopAccelerateBackend != QStringLiteral("pytorch")) {
                    return cmd.error(QObject::tr(
                            "ACCELERATE_BACKEND must be auto|triton|pytorch"));
                }
            } else if (token == QStringLiteral("MEMORY_MODE") ||
                       token == QStringLiteral("MEMORY_PRESET")) {
                memoryMode = take().trimmed().toLower();
                if (memoryMode != QStringLiteral("auto") &&
                    memoryMode != QStringLiteral("off") &&
                    memoryMode != QStringLiteral("on") &&
                    memoryMode != QStringLiteral("offload") &&
                    memoryMode != QStringLiteral("low_vram")) {
                    return cmd.error(QObject::tr(
                            "MEMORY_MODE must be auto|off|on|offload|"
                            "low_vram"));
                }
                memoryModeSet = true;
            } else if (token == QStringLiteral("QUANTIZE_WEIGHTS")) {
                bool enable = false;
                if (!ecvAICoreBatch::parseBool(take(), &enable)) {
                    return cmd.error(
                            QObject::tr("QUANTIZE_WEIGHTS expects 0 or 1"));
                }
                loopQuantizeWeights = enable ? 1 : 0;
            } else if (token == QStringLiteral("ACCELERATE_BUDGET")) {
                bool ok = false;
                loopAccelBudget = take().toDouble(&ok);
                if (!ok || !std::isfinite(loopAccelBudget) ||
                    loopAccelBudget <= 0.0 || loopAccelBudget > 1.0) {
                    return cmd.error(
                            QObject::tr("ACCELERATE_BUDGET must be in (0, 1]"));
                }
            } else if (token ==
                       QStringLiteral("ACCELERATE_DENSE_TOKEN_THRESHOLD")) {
                bool ok = false;
                loopAccelDenseThreshold = take().toInt(&ok);
                if (!ok || loopAccelDenseThreshold < 0) {
                    return cmd.error(QObject::tr(
                            "ACCELERATE_DENSE_TOKEN_THRESHOLD must be >= 0"));
                }
            } else if (token == QStringLiteral("ACCELERATE_MIN_SAMPLED_KEYS")) {
                bool ok = false;
                loopAccelMinSampledKeys = take().toInt(&ok);
                if (!ok || loopAccelMinSampledKeys < 2) {
                    return cmd.error(QObject::tr(
                            "ACCELERATE_MIN_SAMPLED_KEYS must be >= 2"));
                }
            } else if (token ==
                       QStringLiteral("ACCELERATE_WARM_START_KMEANS")) {
                bool enable = false;
                if (!ecvAICoreBatch::parseBool(take(), &enable)) {
                    return cmd.error(QObject::tr(
                            "ACCELERATE_WARM_START_KMEANS expects 0 or 1"));
                }
                loopAccelWarmStart = enable ? 1 : 0;
            } else if (token == QStringLiteral("ACCELERATE_SEED")) {
                bool ok = false;
                loopAccelSeed = take().toInt(&ok);
                if (!ok) {
                    return cmd.error(
                            QObject::tr("ACCELERATE_SEED must be an integer"));
                }
            } else if (token == QStringLiteral("MEMORY_EFFICIENT")) {
                if (!ecvAICoreBatch::parseBool(take(), &memoryEfficient)) {
                    return cmd.error(
                            QObject::tr("MEMORY_EFFICIENT expects 0 or 1"));
                }
                memoryEfficientSet = true;
            } else if (token == QStringLiteral("CHUNK_TOKENS")) {
                bool ok = false;
                chunkTokens = take().toInt(&ok);
                if (!ok || chunkTokens < 0) {
                    return cmd.error(QObject::tr(
                            "CHUNK_TOKENS must be an integer >= 0 (0 = "
                            "follow the resolved preset)"));
                }
            } else if (token == QStringLiteral("HOST_OFFLOAD_ABOVE_PATCHES")) {
                bool ok = false;
                hostOffloadAbovePatches = take().toInt(&ok);
                if (!ok || hostOffloadAbovePatches < -1) {
                    return cmd.error(QObject::tr(
                            "HOST_OFFLOAD_ABOVE_PATCHES must be >= -1"));
                }
                hostOffloadSet = true;
            } else if (token == QStringLiteral("RETAINED_OUTPUTS")) {
                retainedOutputs = take().trimmed().toLower();
                if (retainedOutputs == QStringLiteral("auto")) {
                    retainedOutputsMode = -1;
                } else if (retainedOutputs == QStringLiteral("dense")) {
                    retainedOutputsMode = 0;
                } else if (retainedOutputs == QStringLiteral("camera")) {
                    retainedOutputsMode = 1;
                } else if (retainedOutputs == QStringLiteral("none")) {
                    retainedOutputsMode = 2;
                } else {
                    return cmd.error(QObject::tr(
                            "RETAINED_OUTPUTS must be auto|dense|camera|"
                            "none"));
                }
            } else {
                return cmd.error(
                        QObject::tr("Unknown argument after -%1: %2")
                                .arg(COMMAND_MULTI_VIEW_RECONSTRUCT, token));
            }
        }
        if (loopDecodeAll) {
            // Upstream demo: Decode all passes ignores the extra decoded list.
            loopDecodeSteps.clear();
        }
        for (int step : loopDecodeSteps) {
            if (step > loopMaxSteps) {
                return cmd.error(
                        QObject::tr("LOOP_DECODE_STEPS entry %1 exceeds "
                                    "LOOP_MAX_STEPS %2")
                                .arg(step)
                                .arg(loopMaxSteps));
            }
        }
        // Resolve the unified schedule requests. Legacy MEMORY_EFFICIENT /
        // HOST_OFFLOAD_ABOVE_PATCHES tokens still map onto the memory preset
        // so old command lines keep their behavior.
        QString effectiveMemoryPreset = memoryMode;
        if (!memoryModeSet) {
            if (memoryEfficientSet) {
                effectiveMemoryPreset = memoryEfficient ? QStringLiteral("on")
                                                        : QStringLiteral("off");
            } else if (hostOffloadSet) {
                effectiveMemoryPreset = hostOffloadAbovePatches >= 0
                                                ? QStringLiteral("offload")
                                                : QStringLiteral("on");
            }
        }
        const bool loopSlamMode = loopMode == QStringLiteral("slam");
        // Headless SLAM writes the upstream demo_slam progress lines
        // (keyframe selection summary, override/timestamp warnings, saved
        // artifact paths) through cmd.print; the CLI's default LOG_WARNING
        // verbosity would swallow them (same reason as the evaluation table).
        struct SlamVerbosityGuard {
            SlamVerbosityGuard() : previous(CVLog::VerbosityLevel()) {
                CVLog::SetVerbosityLevel(CVLog::LOG_STANDARD);
            }
            ~SlamVerbosityGuard() { CVLog::SetVerbosityLevel(previous); }
            int previous;
        };
        std::unique_ptr<SlamVerbosityGuard> slamVerbosityGuard;
        if (loopSlamMode) {
            slamVerbosityGuard.reset(new SlamVerbosityGuard());
        }
        if ((outHeight > 0) != (outWidth > 0)) {
            return cmd.error(QObject::tr(
                    "OUT_HEIGHT and OUT_WIDTH must both be positive (or use "
                    "OUT_SIZE H W)"));
        }
        if (!videoPath.isEmpty() && !images.isEmpty()) {
            return cmd.error(QObject::tr(
                    "VIDEO and IMAGE are mutually exclusive: give one "
                    "sequence source"));
        }
        if (videoFpsSet && videoEverySet) {
            return cmd.error(QObject::tr(
                    "VIDEO_FPS and VIDEO_EVERY are mutually exclusive"));
        }
        if (!videoPath.isEmpty() && !QFileInfo::exists(videoPath)) {
            return cmd.error(QObject::tr("Video not found: %1").arg(videoPath));
        }
        // No upper view bound: past MAX_FRAMES_PER_PASS the shared driver
        // streams overlapping chunks, exactly like the GUI worker. The
        // per-architecture minimum is enforced once MODEL is resolved below.
        if (videoPath.isEmpty() && images.isEmpty()) {
            return cmd.error(QObject::tr(
                    "MULTI_VIEW_RECONSTRUCT needs IMAGE entries or VIDEO and "
                    "an OUT_DIR (larger sets stream in MAX_FRAMES_PER_PASS "
                    "chunks; an oversized pass halves automatically)"));
        }
        if (outputDir.isEmpty()) {
            return cmd.error(
                    QObject::tr("MULTI_VIEW_RECONSTRUCT needs an OUT_DIR"));
        }
        if (bundleAdjust && !MultiViewReconBundleAdjust::available()) {
            // A build-time gate, not a scene property: failing loudly beats
            // silently exporting an un-adjusted cloud.
            return cmd.error(
                    QObject::tr("BA needs the 3D Reconstruction library: %1")
                            .arg(QString::fromLatin1(
                                    MultiViewReconBundleAdjust::
                                            unavailableReason())));
        }
        if (!QDir().mkpath(outputDir)) {
            return cmd.error(QObject::tr("Cannot create output directory: %1")
                                     .arg(outputDir));
        }
        if (resultJson.isEmpty()) {
            resultJson = QDir(outputDir).filePath(
                    QStringLiteral("_multi_view_recon_result.json"));
        } else if (QFileInfo(resultJson).isRelative()) {
            // A bare RESULT_JSON token anchors to OUT_DIR (like the PLY);
            // it must never land in the process CWD.
            resultJson = QDir(outputDir).filePath(resultJson);
        }
        if (!rawOutputDir.isEmpty() && QFileInfo(rawOutputDir).isRelative()) {
            rawOutputDir = QDir(outputDir).filePath(rawOutputDir);
        }
        if (!rawOutputDir.isEmpty() && !QDir().mkpath(rawOutputDir)) {
            return cmd.error(QObject::tr("Cannot create RAW_OUTPUT_DIR: %1")
                                     .arg(rawOutputDir));
        }
        if (!stageDumpDir.isEmpty() && QFileInfo(stageDumpDir).isRelative()) {
            stageDumpDir = QDir(outputDir).filePath(stageDumpDir);
        }
        if (!stageDumpDir.isEmpty() && !QDir().mkpath(stageDumpDir)) {
            return cmd.error(QObject::tr("Cannot create STAGE_DUMP_DIR: %1")
                                     .arg(stageDumpDir));
        }
        if (!gtMetaPath.isEmpty() && QFileInfo(gtMetaPath).isRelative()) {
            gtMetaPath = QDir(outputDir).filePath(gtMetaPath);
        }
        if (!refImagesPath.isEmpty() && QFileInfo(refImagesPath).isRelative()) {
            refImagesPath = QDir(outputDir).filePath(refImagesPath);
        }

        // ---- sequence preparation (upstream video / SLAM inputs) -----------
        struct PreparedSequence {
            QStringList decodePaths;     // on-disk views to decode
            QVector<QImage> frames;      // pre-decoded video frames
            QStringList labels;          // per-view frame labels
            QStringList sequenceLabels;  // full sequence labels (SLAM)
            QVector<int> sourceIndices;  // sampled source frame indices
            QVector<int> keyframePositions;
            bool loopSlam = false;
            bool isVideo = false;
            int sourceFrameCount = 0;
            int stride = 0;
            int longSide = 0;
            int inferenceHeight = 0;
            int inferenceWidth = 0;
            int patchesPerFrame = 0;
            int videoEvery = 0;
            double sourceFps = 0.0;
            double streamHz = 0.0;
            double requestedVideoFps = 0.0;
            QVector<double> timestamps;
            QString timestampSource;
        };
        auto warnStrideOverride = [&](const MultiViewReconLoopSlam::
                                              KeyframeSelection& sel,
                                      double streamHz) {
            if (loopSlamStride <= 0) return;
            const long long totalPatches =
                    static_cast<long long>(sel.positions.size()) *
                    sel.patchesPerFrame;
            if (loopSlamTokenBudget > 0 && totalPatches > loopSlamTokenBudget) {
                cmd.print(QObject::tr("warning: override selects %1 patches, "
                                      "above LOOP_SLAM_TOKEN_BUDGET %2")
                                  .arg(totalPatches)
                                  .arg(loopSlamTokenBudget));
            }
            if (loopSlamMaxKeyframes > 0 &&
                sel.positions.size() > loopSlamMaxKeyframes) {
                cmd.print(QObject::tr("warning: override selects %1 keyframes, "
                                      "above LOOP_SLAM_MAX_KEYFRAMES %2")
                                  .arg(sel.positions.size())
                                  .arg(loopSlamMaxKeyframes));
            }
            if (loopSlamKeyframeHz > 0.0 && streamHz > 0.0 &&
                streamHz / sel.stride > loopSlamKeyframeHz + 1e-9) {
                cmd.print(
                        QObject::tr("warning: override exceeds nominal "
                                    "LOOP_SLAM_KEYFRAME_HZ"));
            }
        };
        PreparedSequence seq;
        // Image keyframe decode / video keyframe extraction time (reported
        // with the model-side preprocessing as summary.json load_seconds,
        // upstream demo_slam).
        double inputLoadMs = 0.0;
        if (!videoPath.isEmpty()) {
            seq.isVideo = true;
            const QString videoName = QFileInfo(videoPath).fileName();
            if (!loopSlamMode) {
                QString videoError;
                if (videoEvery > 0) {
                    if (!MultiViewReconLoopSlam::sampleVideoEvery(
                                videoPath, videoEvery, &seq.frames,
                                &seq.sourceIndices, &seq.sourceFps,
                                &videoError)) {
                        return cmd.error(QObject::tr("Video %1: %2")
                                                 .arg(videoPath, videoError));
                    }
                    seq.videoEvery = videoEvery;
                    seq.requestedVideoFps = 0.0;
                } else {
                    if (!MultiViewReconLoopSlam::sampleVideoAtFps(
                                videoPath, videoFps, &seq.frames,
                                &seq.sourceIndices, &seq.sourceFps, &videoError,
                                &seq.videoEvery)) {
                        return cmd.error(QObject::tr("Video %1: %2")
                                                 .arg(videoPath, videoError));
                    }
                    seq.requestedVideoFps = videoFps;
                }
                seq.labels.clear();
                for (int index : seq.sourceIndices) {
                    seq.labels << QStringLiteral("video_%1.png")
                                          .arg(index, 6, 10, QLatin1Char('0'));
                }
                cmd.print(QObject::tr("Video %1: %2 view(s) kept (every %3 "
                                      "source frame(s); source fps %4).")
                                  .arg(videoName)
                                  .arg(seq.labels.size())
                                  .arg(seq.videoEvery)
                                  .arg(seq.sourceFps, 0, 'g', 5));
            } else {
                int numFrames = 0;
                int width = 0;
                int height = 0;
                double fps = 0.0;
                QVector<double> presentationTimes;
                QString videoError;
                if (!MultiViewReconLoopSlam::scanVideo(
                            videoPath, &numFrames, &fps, &width, &height,
                            &presentationTimes, &videoError)) {
                    return cmd.error(QObject::tr("Video %1: %2")
                                             .arg(videoPath, videoError));
                }
                const int longSide =
                        imageSize > 0 ? imageSize
                                      : MultiViewReconLoopSlam::kLongSide;
                MultiViewReconLoopSlam::VideoTimelineOptions timelineOptions;
                timelineOptions.explicitFps =
                        loopSlamFps > 0.0 ? loopSlamFps : 0.0;
                // demo_slam: no stream_fps fallback; PTS-only videos derive
                // stream_hz from the presentation-time span.
                timelineOptions.deriveStreamHzFromPts = true;
                MultiViewReconLoopSlam::SequenceTimeline timeline;
                if (!MultiViewReconLoopSlam::buildVideoTimeline(
                            numFrames, fps, presentationTimes, timelineOptions,
                            &timeline, &videoError)) {
                    return cmd.error(QObject::tr("Video %1: %2")
                                             .arg(videoPath, videoError));
                }
                if (timeline.source == QStringLiteral("video_fps") ||
                    timeline.source == QStringLiteral("frame_index")) {
                    cmd.print(QObject::tr(
                                      "warning: video presentation timestamps "
                                      "unavailable; using %1")
                                      .arg(timeline.source));
                }
                MultiViewReconLoopSlam::KeyframeSelectionOptions options;
                options.numFrames = numFrames;
                options.sourceHeight = height;
                options.sourceWidth = width;
                options.longSide = longSide;
                options.tokenBudget = loopSlamTokenBudget;
                options.maxKeyframes = loopSlamMaxKeyframes;
                options.streamHz = timeline.streamHz;
                options.keyframeHz = loopSlamKeyframeHz;
                options.minKeyframeHz = loopSlamMinKeyframeHz;
                options.strideOverride = loopSlamStride;
                MultiViewReconLoopSlam::KeyframeSelection selection;
                if (!MultiViewReconLoopSlam::selectKeyframes(
                            options, &selection, &videoError)) {
                    return cmd.error(QObject::tr("Keyframe selection: %1")
                                             .arg(videoError));
                }
                warnStrideOverride(selection, timeline.streamHz);
                cmd.print(
                        QObject::tr("LoopMap SLAM: %1 frames (%2) at %3x%4 "
                                    "(%5 patches each): stride %6 -> %7 "
                                    "keyframes%8")
                                .arg(numFrames)
                                .arg(videoName)
                                .arg(selection.height)
                                .arg(selection.width)
                                .arg(selection.patchesPerFrame)
                                .arg(selection.stride)
                                .arg(selection.positions.size())
                                .arg(timeline.streamHz > 0.0
                                             ? QObject::tr(", nominally %1 "
                                                           "keyframes/s")
                                                       .arg(timeline.streamHz /
                                                                    selection
                                                                            .stride,
                                                            0, 'f', 2)
                                             : QString()));
                const auto extractT0 = std::chrono::steady_clock::now();
                if (!MultiViewReconLoopSlam::extractVideoFrames(
                            videoPath, selection.positions, &seq.frames,
                            &videoError)) {
                    return cmd.error(QObject::tr("Video %1: %2")
                                             .arg(videoPath, videoError));
                }
                inputLoadMs =
                        std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - extractT0)
                                .count();
                seq.sequenceLabels.clear();
                seq.sequenceLabels.reserve(numFrames);
                for (int i = 0; i < numFrames; ++i) {
                    seq.sequenceLabels << QStringLiteral("%1").arg(
                            i, 6, 10, QLatin1Char('0'));
                }
                seq.labels.clear();
                for (int position : selection.positions) {
                    seq.labels << seq.sequenceLabels.value(position);
                }
                seq.keyframePositions = selection.positions;
                seq.sourceIndices = selection.positions;
                seq.loopSlam = true;
                seq.sourceFrameCount = numFrames;
                seq.stride = selection.stride;
                seq.longSide = longSide;
                seq.inferenceHeight = selection.height;
                seq.inferenceWidth = selection.width;
                seq.patchesPerFrame = selection.patchesPerFrame;
                seq.sourceFps = fps;
                seq.streamHz = timeline.streamHz;
                seq.timestamps = timeline.timestamps;
                seq.timestampSource = timeline.source;
            }
        } else if (!loopSlamMode) {
            seq.decodePaths = images;
            seq.labels = images;
            seq.sourceFrameCount = images.size();
        } else {
            const int numFrames = images.size();
            const int longSide = imageSize > 0
                                         ? imageSize
                                         : MultiViewReconLoopSlam::kLongSide;
            int sourceWidth = 0;
            int sourceHeight = 0;
            QString sizeError;
            if (!MultiViewReconLoopSlam::orientedImageSize(
                        images.first(), &sourceWidth, &sourceHeight,
                        &sizeError)) {
                return cmd.error(
                        QObject::tr("Cannot read the first image size: %1 "
                                    "(%2)")
                                .arg(images.first(), sizeError));
            }
            const MultiViewReconLoopSlam::SequenceTimeline timeline =
                    MultiViewReconLoopSlam::buildImageTimeline(numFrames,
                                                               loopSlamFps);
            MultiViewReconLoopSlam::KeyframeSelectionOptions options;
            options.numFrames = numFrames;
            options.sourceHeight = sourceHeight;
            options.sourceWidth = sourceWidth;
            options.longSide = longSide;
            options.tokenBudget = loopSlamTokenBudget;
            options.maxKeyframes = loopSlamMaxKeyframes;
            options.streamHz = timeline.streamHz;
            options.keyframeHz = loopSlamKeyframeHz;
            options.minKeyframeHz = loopSlamMinKeyframeHz;
            options.strideOverride = loopSlamStride;
            QString keyError;
            MultiViewReconLoopSlam::KeyframeSelection selection;
            if (!MultiViewReconLoopSlam::selectKeyframes(options, &selection,
                                                         &keyError)) {
                return cmd.error(
                        QObject::tr("Keyframe selection: %1").arg(keyError));
            }
            warnStrideOverride(selection, timeline.streamHz);
            cmd.print(
                    QObject::tr("LoopMap SLAM: %1 frames (images) at %2x%3 "
                                "(%4 patches each): stride %5 -> %6 "
                                "keyframes%7")
                            .arg(numFrames)
                            .arg(selection.height)
                            .arg(selection.width)
                            .arg(selection.patchesPerFrame)
                            .arg(selection.stride)
                            .arg(selection.positions.size())
                            .arg(timeline.streamHz > 0.0
                                         ? QObject::tr(", nominally %1 "
                                                       "keyframes/s")
                                                   .arg(timeline.streamHz /
                                                                selection
                                                                        .stride,
                                                        0, 'f', 2)
                                         : QString()));
            seq.sequenceLabels.clear();
            for (const QString& path : images) {
                seq.sequenceLabels << QFileInfo(path).fileName();
            }
            seq.decodePaths.clear();
            seq.labels.clear();
            for (int position : selection.positions) {
                const QString path = images.at(position);
                seq.decodePaths << path;
                seq.labels << path;
            }
            seq.keyframePositions = selection.positions;
            seq.sourceIndices = selection.positions;
            seq.loopSlam = true;
            seq.sourceFrameCount = numFrames;
            seq.stride = selection.stride;
            seq.longSide = longSide;
            seq.inferenceHeight = selection.height;
            seq.inferenceWidth = selection.width;
            seq.patchesPerFrame = selection.patchesPerFrame;
            seq.sourceFps = timeline.streamHz;
            seq.streamHz = timeline.streamHz;
            seq.timestamps = timeline.timestamps;
            seq.timestampSource = timeline.source;
        }

        // Ground-truth evaluation path: explicit GT_META wins; otherwise a
        // WAI scene beside images/ is discovered automatically.
        const QString evalGtPath =
                MultiViewReconEvaluation::discoverGtPath(images, gtMetaPath);

        // ---- reference cameras (read before the model: fail fast) ---------
        // Same readers as the GUI worker. REF_IS_GPS has no default: COLMAP
        // defaults --ref_is_gps to 1 (and ECEF), so silently assuming either
        // value would misread a file copied from a COLMAP command line.
        MultiViewReconSceneMeta::ReferenceCenters reference;
        bool refIsGps = false;
        if (!refImagesPath.isEmpty()) {
            if (!gtMetaPath.isEmpty()) {
                return cmd.error(QObject::tr(
                        "GT_META and REF_IMAGES_PATH are exclusive: give "
                        "one reference frame"));
            }
            if (!ecvAICoreBatch::parseBool(refIsGpsToken, &refIsGps)) {
                return cmd.error(QObject::tr(
                        "REF_IMAGES_PATH needs REF_IS_GPS 0 (cartesian X Y "
                        "Z) or 1 (WGS84 lat lon alt)"));
            }
            QString refError;
            if (!MultiViewReconSceneMeta::loadColmapReferences(
                        refImagesPath, seq.labels, refIsGps, &reference,
                        &refError)) {
                return cmd.error(QObject::tr("Cannot use REF_IMAGES_PATH: %1")
                                         .arg(refError));
            }
        } else if (!refIsGpsToken.isEmpty()) {
            return cmd.error(QObject::tr("REF_IS_GPS needs REF_IMAGES_PATH"));
        } else if (!gtMetaPath.isEmpty()) {
            QString metaError;
            if (!MultiViewReconSceneMeta::loadCenters(gtMetaPath, seq.labels,
                                                      &reference.centers,
                                                      &metaError)) {
                return cmd.error(
                        QObject::tr("Cannot read GT_META: %1").arg(metaError));
            }
        }
        const bool shifted = reference.offset[0] != 0.0 ||
                             reference.offset[1] != 0.0 ||
                             reference.offset[2] != 0.0;
        // PLYs carry true coordinates in double when the frame is large.
        const double* plyOffset = shifted ? reference.offset : nullptr;

        // ---- model resolution ----------------------------------------------

        if (modelToken.isEmpty()) {
            modelToken = QStringLiteral("vggt-omega-1b-512-q8_0.gguf");
        }
        // Official-pipeline guards/config from the catalog entry, keyed by
        // file name so an explicit MODEL path gets the same defaults as the
        // dialog (which always resolves a catalog entry).
        MultiViewReconModelEntry modelEntry;
        MultiViewReconHelpers::findModelByFilename(
                QFileInfo(modelToken).fileName(), &modelEntry);
        if (minConf < 0.0f) minConf = modelEntry.defaultMinConf;
        if (resizeMode.isEmpty()) resizeMode = modelEntry.defaultResizeMode;
        if (resizeMode.isEmpty()) resizeMode = QStringLiteral("balanced");
        // pi4 parity with the dialog: the worker feeds the official Pi4 Space
        // load_images target and AICore passes it through untouched. The
        // catalog default "balanced" would resample a 512x288 frame to
        // 688x384 (43x24 patches instead of 32x18), which both costs ~3x the
        // joint attention and makes this command's result geometry differ
        // from the dialog's for the same input.
        if (modelEntry.variant == QStringLiteral("pi4")) {
            imageSize = MultiViewReconWorker::kPi4ImageSize;
            resizeMode =
                    QString::fromLatin1(MultiViewReconWorker::kPi4ResizeMode);
        }

        const int preparedViews = !seq.frames.isEmpty()
                                          ? seq.frames.size()
                                          : seq.decodePaths.size();
        if (modelEntry.variant == QStringLiteral("dust3r") &&
            preparedViews != 2) {
            return cmd.error(
                    QObject::tr("DUSt3R is a pair-wise model: exactly 2 "
                                "input views are required (got %1).")
                            .arg(preparedViews));
        }
        if (MultiViewReconHelpers::isMonocularVariant(modelEntry.variant)) {
            if (preparedViews != 1) {
                return cmd.error(
                        QObject::tr("%1 is a monocular model: exactly 1 "
                                    "input view is required (got %2).")
                                .arg(modelEntry.displayName)
                                .arg(preparedViews));
            }
        } else if (preparedViews < 2) {
            return cmd.error(
                    QObject::tr("Multi-view reconstruction needs at least 2 "
                                "input views (got %1).")
                            .arg(preparedViews));
        }
        QString modelPath = modelToken;
        if (!QFileInfo::exists(modelPath)) {
            // Catalog lookup: a published filename resolves against the
            // shared AICore cache dir (…/extract/multi_view_recon_models).
            const QString filename = modelToken;
            char* cache = aicore_multi_view_recon_model_cache_dir();
            const QString cacheDir =
                    QString::fromUtf8(cache != nullptr ? cache : "");
            std::free(cache);
            modelPath = QDir(cacheDir).filePath(filename);
        }
        if (!QFileInfo::exists(modelPath)) {
            return cmd.error(
                    QObject::tr("Model not cached: %1 (download it "
                                "through the qMultiViewRecon dialog or pass "
                                "an explicit MODEL path)")
                            .arg(modelPath));
        }

        // ---- decode + borrow the views --------------------------------------
        struct PackedImage {
            QImage image;
            aicore_image_view view{};
        };
        std::vector<PackedImage> packed;
        packed.reserve((size_t)preparedViews);
        if (!seq.frames.isEmpty()) {
            for (const QImage& frame : seq.frames) {
                PackedImage p;
                p.image = frame.convertToFormat(QImage::Format_RGB888);
                if (p.image.isNull()) {
                    return cmd.error(
                            QObject::tr("Failed to decode video "
                                        "keyframe"));
                }
                p.view.data = p.image.constBits();
                p.view.width = p.image.width();
                p.view.height = p.image.height();
                p.view.row_stride_bytes = (size_t)p.image.bytesPerLine();
                p.view.format = AICORE_IMAGE_RGB8;
                packed.push_back(p);
            }
        } else {
            // Parallel decode: full-scene batches are tens of 6201x4135 PNGs;
            // serial decoding costs tens of seconds of wall time.
            const auto decodeT0 = std::chrono::steady_clock::now();
            std::vector<QImage> decoded((size_t)preparedViews);
            std::vector<int> decodeIdx((size_t)preparedViews);
            for (int i = 0; i < preparedViews; ++i) decodeIdx[(size_t)i] = i;
            // Const access only: a non-const QList::operator[] from the
            // pool threads may detach() concurrently.
            const QStringList& paths = seq.decodePaths;
            QtConcurrent::blockingMap(decodeIdx, [&](int i) {
                QImageReader reader(paths.at(i));
                reader.setAutoTransform(true);
                decoded[(size_t)i] =
                        reader.read().convertToFormat(QImage::Format_RGB888);
            });
            for (int i = 0; i < preparedViews; ++i) {
                if (decoded[(size_t)i].isNull()) {
                    return cmd.error(QObject::tr("Failed to decode image: %1")
                                             .arg(seq.decodePaths.at(i)));
                }
                PackedImage p;
                p.image = decoded[(size_t)i];
                p.view.data = p.image.constBits();
                p.view.width = p.image.width();
                p.view.height = p.image.height();
                p.view.row_stride_bytes = (size_t)p.image.bytesPerLine();
                p.view.format = AICORE_IMAGE_RGB8;
                packed.push_back(p);
            }
            inputLoadMs = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - decodeT0)
                                  .count();
        }
        std::vector<aicore_image_view> views;
        views.reserve(packed.size());
        for (const PackedImage& p : packed) views.push_back(p.view);

        // ---- load + run (the SAME shared driver as the GUI worker) ----------
        aicore_multi_view_recon_options* opts =
                aicore_multi_view_recon_options_new();
        aicore_multi_view_recon_options_set_device(opts,
                                                   device.toUtf8().constData());
        aicore_multi_view_recon_options_set_threads(opts, threads);
        // Keyframe SLAM computes its token budget against the resolved grid;
        // pin the preprocessing long side to the one used for the budget so
        // patches_per_frame always matches inference (same as the GUI worker).
        aicore_multi_view_recon_options_set_image_size(
                opts, seq.loopSlam ? seq.longSide : imageSize);
        aicore_multi_view_recon_options_set_resize_mode(
                opts, resizeMode.toUtf8().constData());
        aicore_multi_view_recon_options_set_out_size(opts, outHeight, outWidth);
        aicore_multi_view_recon_options_set_max_steps(opts, loopMaxSteps);
        aicore_multi_view_recon_options_set_cutoff(opts, loopCutoff);
        aicore_multi_view_recon_options_set_patience(opts, loopPatience);
        if (!loopDecodeSteps.empty()) {
            aicore_multi_view_recon_options_set_decode_steps(
                    opts, loopDecodeSteps.data(), (int)loopDecodeSteps.size());
        }
        aicore_multi_view_recon_options_set_f32_accuracy(
                opts, loopF32Accuracy ? 1 : 0);
        aicore_multi_view_recon_options_set_accelerate(
                opts, loopAccelerate.toUtf8().constData());
        aicore_multi_view_recon_options_set_accelerate_backend(
                opts, loopAccelerateBackend.toUtf8().constData());
        aicore_multi_view_recon_options_set_memory_preset(
                opts, effectiveMemoryPreset.toUtf8().constData());
        if (loopQuantizeWeights >= 0) {
            aicore_multi_view_recon_options_set_quantize_weights(
                    opts, loopQuantizeWeights);
        }
        if (loopAccelBudget != -1.0) {
            aicore_multi_view_recon_options_set_accelerate_budget(
                    opts, loopAccelBudget);
        }
        if (loopAccelDenseThreshold != std::numeric_limits<int>::min()) {
            aicore_multi_view_recon_options_set_accelerate_dense_token_threshold(
                    opts, loopAccelDenseThreshold);
        }
        if (loopAccelMinSampledKeys != std::numeric_limits<int>::min()) {
            aicore_multi_view_recon_options_set_accelerate_min_sampled_keys(
                    opts, loopAccelMinSampledKeys);
        }
        if (loopAccelWarmStart != -1) {
            aicore_multi_view_recon_options_set_accelerate_warm_start_kmeans(
                    opts, loopAccelWarmStart);
        }
        if (loopAccelSeed != std::numeric_limits<int>::min()) {
            aicore_multi_view_recon_options_set_accelerate_seed(opts,
                                                                loopAccelSeed);
        }
        if (chunkTokens > 0) {
            aicore_multi_view_recon_options_set_chunk_tokens(opts, chunkTokens);
        }
        if (hostOffloadSet) {
            aicore_multi_view_recon_options_set_host_offload_above_patches(
                    opts, hostOffloadAbovePatches);
        }
        aicore_multi_view_recon_options_set_retained_outputs(
                opts, retainedOutputsMode);
        aicore_multi_view_recon_options_set_num_gpus(opts, loopNumGpus);
        if (!stageDumpDir.isEmpty()) {
            aicore_multi_view_recon_options_set_dump_dir(
                    opts, stageDumpDir.toUtf8().constData());
        }
        const auto loadT0 = std::chrono::steady_clock::now();
        aicore_multi_view_recon_ctx* ctx = aicore_multi_view_recon_load_opts(
                modelPath.toUtf8().constData(), opts);
        const double modelLoadMs =
                std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - loadT0)
                        .count();
        aicore_multi_view_recon_options_free(opts);
        if (ctx == nullptr || aicore_multi_view_recon_is_ready(ctx) == 0) {
            QString message = QStringLiteral("?");
            if (ctx != nullptr) {
                const char* err = aicore_multi_view_recon_last_error(ctx);
                if (err != nullptr) message = QString::fromUtf8(err);
                aicore_multi_view_recon_free(ctx);
            }
            return cmd.error(QObject::tr("Model load failed: %1").arg(message));
        }
        // The context is freed on every exit path below.
        std::unique_ptr<aicore_multi_view_recon_ctx,
                        void (*)(aicore_multi_view_recon_ctx*)>
                ctxGuard(ctx, aicore_multi_view_recon_free);

        MultiViewReconReconstruction::Options ro;
        ro.maxFramesPerPass = maxFramesPerPass;
        // LoopMap's memory-efficient schedules chunk internally while
        // retaining one joint attention over every view; keep them in a
        // single forward instead of the shared driver's independent windows
        // unless the caller set MAX_FRAMES_PER_PASS explicitly.
        const QString loadedArch = QString::fromUtf8(
                aicore_multi_view_recon_result_architecture(ctx));
        if (loopSlamMode && loadedArch != QStringLiteral("loopmap")) {
            return cmd.error(
                    QObject::tr("LOOP_MODE slam is LoopMap only (loaded "
                                "architecture: %1)")
                            .arg(loadedArch));
        }
        if (loadedArch == QStringLiteral("loopmap") && loopDecodeAll) {
            // Upstream demo "Decode all passes": request every pass
            // 1..max_steps so every executed pass 1..K_stop is decoded and
            // retained; the adaptive loop still stops at K_stop <= max_steps.
            const int maxSteps = std::max(1, loopMaxSteps);
            std::vector<int> allSteps;
            allSteps.reserve((size_t)maxSteps);
            for (int s = 1; s <= maxSteps; ++s) allSteps.push_back(s);
            aicore_multi_view_recon_ctx_set_decode_steps(ctx, allSteps.data(),
                                                         (int)allSteps.size());
        }
        const QString loopAccelResolved = QString::fromLatin1(
                aicore_multi_view_recon_context_accelerate_preset(ctx));
        const QString loopMemResolved = QString::fromLatin1(
                aicore_multi_view_recon_context_memory_preset(ctx));
        if (loopSlamMode) {
            // SLAM interpolates keyframe cameras onto the full sequence;
            // streaming windows would drop keyframe timeline alignment.
            ro.maxFramesPerPass = (int)views.size();
        } else if (loadedArch == QStringLiteral("loopmap") &&
                   !maxFramesExplicit &&
                   (loopAccelResolved != QStringLiteral("off") ||
                    loopMemResolved != QStringLiteral("off"))) {
            ro.maxFramesPerPass = (int)views.size();
        }
        ro.overlap = 2;
        ro.buildCloud = true;
        ro.bundleAdjust = bundleAdjust;
        ro.loopProgress = [&cmd, loopCutoff](int chunk, int step, int maxSteps,
                                             double signalRmse, bool endpoint,
                                             double passMs, double elapsedMs) {
            const QString signalText =
                    signalRmse >= 0.0 ? QString::number(signalRmse, 'g', 7)
                                      : QStringLiteral("n/a");
            cmd.print(QObject::tr("LoopMap chunk %1 pass %2/%3: "
                                  "latent_rmse\u2193=%4 (unitless, cutoff=%5), "
                                  "pass_ms=%6 ms, elapsed_ms=%7 ms%8")
                              .arg(chunk)
                              .arg(step)
                              .arg(maxSteps)
                              .arg(signalText)
                              .arg(loopCutoff, 0, 'g', 4)
                              .arg(passMs, 0, 'f', 1)
                              .arg(elapsedMs, 0, 'f', 1)
                              .arg(endpoint ? QStringLiteral(" [K_stop]")
                                            : QString()));
        };
        const int passes =
                (int)MultiViewReconGeometry::plan_chunk_starts(
                        (int)views.size(),
                        std::min((int)views.size(), ro.maxFramesPerPass),
                        ro.overlap)
                        .size();
        // RAW_OUTPUT_DIR is the frames-contract export of ONE forward; a
        // streamed run has no single model output to compare.
        if (!rawOutputDir.isEmpty() && passes > 1) {
            return cmd.error(
                    QObject::tr("RAW_OUTPUT_DIR needs a single forward: %1 "
                                "views stream in %2 chunks at "
                                "MAX_FRAMES_PER_PASS %3")
                            .arg(views.size())
                            .arg(passes)
                            .arg(maxFramesPerPass));
        }
        MultiViewReconReconstruction::Result rec;
        std::string runError;
        if (MultiViewReconReconstruction::run(
                    ctx, views.data(), (int)views.size(), ro, &rec, &runError,
                    {}, {}, {}, [&](const std::string& note) {
                        cmd.print(QObject::tr("device memory: %1 -> halving "
                                              "the pass")
                                          .arg(QString::fromStdString(note)));
                    }) != MultiViewReconReconstruction::kOk) {
            return cmd.error(QObject::tr("Inference failed: %1")
                                     .arg(QString::fromStdString(runError)));
        }
        if (bundleAdjust) {
            const MultiViewReconBundleAdjust::Report& ba = rec.ba;
            if (!ba.ok) {
                cmd.print(QObject::tr("bundle adjustment skipped: %1")
                                  .arg(QString::fromStdString(ba.message)));
            } else {
                cmd.print(QObject::tr("bundle adjustment (%1): %2 tracks, %3 "
                                      "observations, reprojection %4 -> %5 px, "
                                      "%6 ms")
                                  .arg(QString::fromStdString(ba.backend))
                                  .arg(ba.tracks)
                                  .arg(ba.observations)
                                  .arg(ba.initialRmsePx, 0, 'f', 3)
                                  .arg(ba.finalRmsePx, 0, 'f', 3)
                                  .arg(ba.elapsedMs, 0, 'f', 0));
            }
        }
        if (!rawOutputDir.isEmpty() && rec.chunks.size() > 1) {
            return cmd.error(
                    QObject::tr("RAW_OUTPUT_DIR needs a single forward, but "
                                "the device admitted only %1 views per pass")
                            .arg(rec.framesPerPass));
        }
        if (loopSlamMode && rec.chunks.size() > 1) {
            return cmd.error(
                    QObject::tr("LoopMap SLAM needs a single forward over "
                                "all %1 keyframes, but the device admitted "
                                "only %2 views per pass; lower "
                                "LOOP_SLAM_TOKEN_BUDGET / "
                                "LOOP_SLAM_MAX_KEYFRAMES or use a low-VRAM "
                                "MEMORY_MODE")
                            .arg(views.size())
                            .arg(rec.framesPerPass));
        }
        const QString architecture = QString::fromStdString(rec.architecture);

        // Optional raw contract export: these files retain the exact AICore
        // result layout and are directly comparable to upstream vggt-cli bins.
        // Single pass only (checked above), so ctx still holds that forward.
        if (!rawOutputDir.isEmpty()) {
            auto writeRaw = [&](const QString& name, const void* data,
                                size_t bytes) -> bool {
                if (data == nullptr || bytes == 0) return true;
                QFile file(QDir(rawOutputDir).filePath(name));
                return file.open(QIODevice::WriteOnly | QIODevice::Truncate) &&
                       file.write(static_cast<const char*>(data),
                                  static_cast<qint64>(bytes)) ==
                               static_cast<qint64>(bytes);
            };
            const size_t denseCount = static_cast<size_t>(rec.views) *
                                      static_cast<size_t>(rec.height) *
                                      rec.width;
            const float* depth = aicore_multi_view_recon_result_depth(ctx);
            const float* conf = aicore_multi_view_recon_result_conf(ctx);
            int32_t rawTextEmbeddingDim = 0;
            const float* rawTextEmbedding =
                    aicore_multi_view_recon_result_text_embedding(
                            ctx, &rawTextEmbeddingDim);
            const float* rawMetricScale =
                    aicore_multi_view_recon_result_scale(ctx);
            const bool loopmapArch = architecture == "loopmap";
            int32_t rawSignalsCount = 0;
            const float* rawSignals =
                    loopmapArch ? aicore_multi_view_recon_result_signals(
                                          ctx, &rawSignalsCount)
                                : nullptr;
            std::vector<float> rawIntrinsicsNorm;
            if (const float* pixelIntr =
                        aicore_multi_view_recon_result_intrinsics(ctx)) {
                rawIntrinsicsNorm.assign(static_cast<size_t>(rec.views) * 9,
                                         0.0f);
                for (int v = 0; v < rec.views; ++v) {
                    const float* k = pixelIntr + static_cast<size_t>(v) * 4;
                    float* m = &rawIntrinsicsNorm[static_cast<size_t>(v) * 9];
                    if (loopmapArch) {
                        // loopmap-cli writes the pixel 3x3 matrix.
                        m[0] = k[0];
                        m[2] = k[2];
                        m[4] = k[1];
                        m[5] = k[3];
                    } else {
                        m[0] = k[0] / static_cast<float>(rec.width);
                        m[2] = k[2] / static_cast<float>(rec.width);
                        m[4] = k[1] / static_cast<float>(rec.height);
                        m[5] = k[3] / static_cast<float>(rec.height);
                    }
                    m[8] = 1.0f;
                }
            }
            // Export every typed family output under the exact vggt-cli file
            // names. Missing heads intentionally produce no file; parity must
            // therefore check presence per architecture rather than treating
            // a synthesized zero tensor as a model result.
            if (!writeRaw(QStringLiteral("pose.bin"),
                          aicore_multi_view_recon_result_pose(ctx),
                          static_cast<size_t>(rec.views) * rec.poseStride *
                                  sizeof(float)) ||
                !writeRaw(QStringLiteral("depth.bin"), depth,
                          denseCount * sizeof(float)) ||
                !writeRaw(QStringLiteral("depth_conf.bin"), conf,
                          denseCount * sizeof(float)) ||
                !writeRaw(QStringLiteral("conf.bin"), conf,
                          denseCount * sizeof(float)) ||
                !writeRaw(QStringLiteral("points.bin"),
                          aicore_multi_view_recon_result_points(ctx),
                          denseCount * 3 * sizeof(float)) ||
                !writeRaw(QStringLiteral("local_points.bin"),
                          aicore_multi_view_recon_result_local_points(ctx),
                          denseCount * 3 * sizeof(float)) ||
                !writeRaw(QStringLiteral("mask.bin"),
                          aicore_multi_view_recon_result_mask(ctx),
                          denseCount * sizeof(float)) ||
                !writeRaw(QStringLiteral("scale.bin"), rawMetricScale,
                          rawMetricScale != nullptr ? sizeof(float) : 0) ||
                !writeRaw(QStringLiteral("intrinsics.bin"),
                          rawIntrinsicsNorm.data(),
                          rawIntrinsicsNorm.size() * sizeof(float)) ||
                !writeRaw(QStringLiteral("normal.bin"),
                          aicore_multi_view_recon_result_normal(ctx),
                          denseCount * 3 * sizeof(float)) ||
                !writeRaw(QStringLiteral("text_embedding.bin"),
                          rawTextEmbedding,
                          rawTextEmbedding != nullptr
                                  ? static_cast<size_t>(rawTextEmbeddingDim) *
                                            sizeof(float)
                                  : 0) ||
                !writeRaw(QStringLiteral("signals.bin"), rawSignals,
                          rawSignals != nullptr && rawSignalsCount > 0
                                  ? static_cast<size_t>(rawSignalsCount) *
                                            sizeof(float)
                                  : 0)) {
                return cmd.error(
                        QObject::tr("Cannot write raw parity outputs: %1")
                                .arg(rawOutputDir));
            }
            // Driver c2w (stride 9 and 16 alike; chunk 0 frame == model
            // frame). dust3r publishes no pose: its rows are NaN, skip.
            const bool posed = !rec.c2w.empty() && std::isfinite(rec.c2w[0]);
            if (posed &&
                !writeRaw(QStringLiteral("camera_to_world.bin"), rec.c2w.data(),
                          rec.c2w.size() * sizeof(float))) {
                return cmd.error(QObject::tr("Cannot write c2w exports: %1")
                                         .arg(rawOutputDir));
            }
            // LoopMap decoded passes: loopmap-cli writes every decoded pass
            // besides the K_stop aliases above. select_loop_pass exposes each
            // pass through the same typed result accessors, then the primary
            // K_stop selection is restored.
            if (loopmapArch) {
                const int passCount =
                        aicore_multi_view_recon_result_loop_pass_count(ctx);
                int restore = 0;
                for (int i = 0; i < passCount; ++i) {
                    if (aicore_multi_view_recon_result_loop_pass_step(ctx, i) ==
                        rec.chunks.front().loopStopStep) {
                        restore = i;
                    }
                }
                for (int pi = 0; pi < passCount; ++pi) {
                    if (aicore_multi_view_recon_result_select_loop_pass(
                                ctx, pi) != 0) {
                        return cmd.error(
                                QObject::tr("Cannot select decoded pass %1")
                                        .arg(pi));
                    }
                    const int passStep =
                            aicore_multi_view_recon_result_loop_pass_step(ctx,
                                                                          pi);
                    const QString passPrefix =
                            QStringLiteral("pass%1.").arg(passStep);
                    const float* passPose =
                            aicore_multi_view_recon_result_pose(ctx);
                    const float* passC2w =
                            aicore_multi_view_recon_result_camera_to_world(ctx);
                    const float* passDepth =
                            aicore_multi_view_recon_result_depth(ctx);
                    const float* passPoints =
                            aicore_multi_view_recon_result_points(ctx);
                    const float* passIntr =
                            aicore_multi_view_recon_result_intrinsics(ctx);
                    std::vector<float> passIntrinsics33;
                    if (passIntr != nullptr) {
                        passIntrinsics33.assign(
                                static_cast<size_t>(rec.views) * 9, 0.0f);
                        for (int v = 0; v < rec.views; ++v) {
                            const float* k =
                                    passIntr + static_cast<size_t>(v) * 4;
                            float* m =
                                    &passIntrinsics33[static_cast<size_t>(v) *
                                                      9];
                            m[0] = k[0];
                            m[2] = k[2];
                            m[4] = k[1];
                            m[5] = k[3];
                            m[8] = 1.0f;
                        }
                    }
                    if (!writeRaw(passPrefix + QStringLiteral("pose_enc.bin"),
                                  passPose,
                                  static_cast<size_t>(rec.views) *
                                          rec.poseStride * sizeof(float)) ||
                        !writeRaw(passPrefix + QStringLiteral("c2w.bin"),
                                  passC2w,
                                  static_cast<size_t>(rec.views) * 16 *
                                          sizeof(float)) ||
                        !writeRaw(passPrefix + QStringLiteral("intrinsics.bin"),
                                  passIntrinsics33.data(),
                                  passIntrinsics33.size() * sizeof(float)) ||
                        !writeRaw(passPrefix + QStringLiteral("depth.bin"),
                                  passDepth, denseCount * sizeof(float)) ||
                        !writeRaw(passPrefix + QStringLiteral("points.bin"),
                                  passPoints, denseCount * 3 * sizeof(float))) {
                        return cmd.error(
                                QObject::tr("Cannot write decoded pass raw "
                                            "outputs: %1")
                                        .arg(rawOutputDir));
                    }
                }
                if (passCount > 0 &&
                    aicore_multi_view_recon_result_select_loop_pass(
                            ctx, restore) != 0) {
                    return cmd.error(
                            QObject::tr("Cannot restore the K_stop pass"));
                }
            }
        }

        // Optional reference frame. Model outputs remain in their native
        // learned frame by default; a 2 cm voxel is meaningful only after a
        // caller supplies metric reference camera centers. Same anchor as
        // the GUI worker.
        const QString referencePath =
                !refImagesPath.isEmpty() ? refImagesPath : gtMetaPath;
        bool anchored = false;
        MultiViewReconReconstruction::ReferenceAnchor anchor;
        if (!referencePath.isEmpty()) {
            std::string anchorError;
            if (!MultiViewReconReconstruction::anchor_to_reference(
                        rec, reference.centers, &anchor, &anchorError)) {
                return cmd.error(
                        QObject::tr("Reference-frame anchor (%1): %2")
                                .arg(referencePath,
                                     QString::fromStdString(anchorError)));
            }
            anchored = true;
        }

        // Ground-truth accuracy evaluation (console table + RESULT_JSON
        // accuracy_metrics). No GT is an informational skip, not an error.
        // The table is the human-readable acceptance summary paired with the
        // machine-readable RESULT_JSON object; the CLI verbosity default
        // (LOG_WARNING, main.cpp) would swallow cmd.print, so raise it for
        // this block only (same pattern as AICore batch HELP).
        struct EvalVerbosityGuard {
            EvalVerbosityGuard() : previous(CVLog::VerbosityLevel()) {
                CVLog::SetVerbosityLevel(CVLog::LOG_STANDARD);
            }
            ~EvalVerbosityGuard() { CVLog::SetVerbosityLevel(previous); }
            int previous;
        };
        QJsonObject accuracyMetricsJson;
        bool hasAccuracyMetrics = false;
        if (evalGtPath.isEmpty()) {
            EvalVerbosityGuard verbosityGuard;
            cmd.print(
                    QString::fromLatin1(MultiViewReconEvaluation::kNoGtNotice));
        } else {
            const QString memoryLabel =
                    architecture == QStringLiteral("loopmap")
                            ? effectiveMemoryPreset
                            : QString();
            const bool loopmap = architecture == QStringLiteral("loopmap");
            const int loopStopStep =
                    !rec.chunks.empty() ? rec.chunks.front().loopStopStep : 0;
            const int loopPassCount =
                    !rec.chunks.empty() ? rec.chunks.front().loopPassCount : 0;
            const double inferenceMs =
                    !rec.chunks.empty() && rec.chunks.front()
                                                           .loopTiming
                                                           .inferenceTotalMs > 0
                            ? rec.chunks.front().loopTiming.inferenceTotalMs
                            : rec.e2eMs;
            const MultiViewReconEvaluation::Report evalReport =
                    MultiViewReconEvaluation::evaluateScene(
                            rec, architecture, ctx,
                            seq.loopSlam ? seq.decodePaths
                                         : (seq.isVideo ? seq.labels : images),
                            evalGtPath, loopmap);
            if (evalReport.ok) {
                EvalVerbosityGuard verbosityGuard;
                const QStringList lines =
                        MultiViewReconEvaluation::formatConsole(
                                evalReport,
                                QFileInfo(modelPath).completeBaseName(),
                                memoryLabel, resizeMode, loopStopStep,
                                loopMaxSteps, loopPassCount,
                                (int)rec.chunks.size(), inferenceMs);
                for (const QString& line : lines) cmd.print(line);
                accuracyMetricsJson =
                        MultiViewReconEvaluation::toJson(evalReport);
                hasAccuracyMetrics = true;
            } else {
                EvalVerbosityGuard verbosityGuard;
                cmd.print(QObject::tr("[MultiViewRecon] Accuracy evaluation "
                                      "failed: %1")
                                  .arg(evalReport.error));
            }
        }

        // ---- scene-wide official filter stack (shared with the GUI) --------
        MultiViewReconReconstruction::Cloud& cloud = rec.cloud;
        MultiViewReconReconstruction::FilterOptions fo;
        fo.minConf = minConf;
        const MultiViewReconReconstruction::FilterReport fr =
                MultiViewReconReconstruction::filter_scene(
                        cloud, rec.architecture, fo,
                        anchored || rec.hasMetricScale);
        if (!fr.ok) {
            return cmd.error(QObject::tr("Scene filter: %1")
                                     .arg(QString::fromStdString(fr.rule)));
        }
        const size_t exported =
                fr.voxelApplied ? fr.fused.size() : cloud.size();
        cmd.print(QObject::tr("official filter %1: %2 -> %3 points, voxel "
                              "%4: -> %5 points")
                          .arg(QString::fromStdString(fr.rule))
                          .arg(fr.input)
                          .arg(fr.kept)
                          .arg(fr.voxelApplied ? QString::number(fo.voxelSize)
                                               : QStringLiteral("off"))
                          .arg(exported));

        // ---- export: binary PLY (XYZ + uchar RGB) --------------------------
        const QString plyPath = QDir(outputDir).absoluteFilePath(cloudPly);
        if (!MultiViewReconReconstruction::write_ply(
                    plyPath.toStdString(), cloud,
                    fr.voxelApplied ? &fr.fused : nullptr, plyOffset)) {
            return cmd.error(QObject::tr("Cannot write %1").arg(plyPath));
        }

        // ---- LoopMap keyframe SLAM exports ----------------------------------
        QString trajectoryNpzPath;
        QString trajectoryTumPath;
        QString keyframesPlyPath;
        QString sceneGlbPath;
        QString summaryJsonPath;
        QJsonObject slamKeyframesNpz;
        int trajectoryStep = 0;
        int slamStopStep = 0;
        bool haveSlamTrajectory = false;
        if (loopSlamMode) {
            const int stopStep =
                    !rec.chunks.empty() ? rec.chunks.front().loopStopStep : 0;
            const int passCount =
                    aicore_multi_view_recon_result_loop_pass_count(ctx);
            if (passCount <= 0) {
                return cmd.error(QObject::tr(
                        "LoopMap SLAM: no decoded pass is available"));
            }
            const int keyframeCount = seq.keyframePositions.size();
            if (keyframeCount <= 0 || keyframeCount != (int)views.size()) {
                return cmd.error(QObject::tr(
                        "LoopMap SLAM: keyframe count does not match the "
                        "decoded views"));
            }
            const size_t plane = static_cast<size_t>(rec.width) * rec.height;
            if (plane == 0) {
                return cmd.error(QObject::tr("LoopMap SLAM: empty dense grid"));
            }
            QStringList keyframeLabels;
            keyframeLabels.reserve(keyframeCount);
            for (int position : seq.keyframePositions) {
                keyframeLabels << seq.sequenceLabels.value(position);
            }
            QVector<QImage> loopImages;
            loopImages.reserve(keyframeCount);
            for (int k = 0; k < keyframeCount; ++k) {
                std::vector<uint8_t> rgb;
                if (!MultiViewReconReconstruction::processedRgbGrid(
                            views[(size_t)k], ctx, k, rec.height, rec.width,
                            &rgb)) {
                    return cmd.error(QObject::tr("LoopMap SLAM: cannot build "
                                                 "the processed image of "
                                                 "keyframe %1")
                                             .arg(k + 1));
                }
                QImage image(rec.width, rec.height, QImage::Format_RGB888);
                for (int y = 0; y < rec.height; ++y) {
                    std::memcpy(image.scanLine(y),
                                &rgb[static_cast<size_t>(y) * rec.width * 3],
                                static_cast<size_t>(rec.width) * 3);
                }
                loopImages.append(image);
            }
            MultiViewReconResult exportResult;
            exportResult.architecture = architecture;
            exportResult.viewCount = keyframeCount;
            exportResult.denseHeight = rec.height;
            exportResult.denseWidth = rec.width;
            exportResult.frameLabels = keyframeLabels;
            exportResult.loopImages = loopImages;
            exportResult.loopStopStep = stopStep;
            exportResult.loopSlam = true;
            exportResult.loopSourceFrameCount = seq.sourceFrameCount;
            exportResult.loopKeyframePositions = seq.keyframePositions;
            exportResult.loopTimestamps = seq.timestamps;
            exportResult.loopTimestampSource = seq.timestampSource;
            exportResult.loopSequenceLabels = seq.sequenceLabels;
            auto fillDensePass = [&](int step, MultiViewReconLoopPass* dense,
                                     QString* error) -> bool {
                const float* c2wPass =
                        aicore_multi_view_recon_result_camera_to_world(ctx);
                const float* intrPass =
                        aicore_multi_view_recon_result_intrinsics(ctx);
                const float* depthPass =
                        aicore_multi_view_recon_result_depth(ctx);
                const float* pointsPass =
                        aicore_multi_view_recon_result_points(ctx);
                if (c2wPass == nullptr || intrPass == nullptr ||
                    depthPass == nullptr || pointsPass == nullptr) {
                    if (error != nullptr) {
                        *error = QObject::tr(
                                         "decoded pass %1 has no dense "
                                         "camera/geometry output")
                                         .arg(step);
                    }
                    return false;
                }
                dense->step = step;
                dense->isStop = step == stopStep;
                dense->camPoses16.resize(keyframeCount * 16);
                dense->intrinsics.resize(keyframeCount * 4);
                dense->depth.resize(static_cast<int>(
                        static_cast<size_t>(keyframeCount) * plane));
                dense->points.resize(static_cast<int>(
                        static_cast<size_t>(keyframeCount) * plane * 3));
                const float depthScale = anchored ? anchor.sim3.s : 1.0f;
                for (int k = 0; k < keyframeCount; ++k) {
                    const float* srcC2w = c2wPass + (size_t)k * 16;
                    float* dstC2w = dense->camPoses16.data() + (size_t)k * 16;
                    if (anchored) {
                        std::fill(dstC2w, dstC2w + 16, 0.0f);
                        MultiViewReconGeometry::sim3_apply_c2w(anchor.sim3,
                                                               srcC2w, dstC2w);
                    } else {
                        std::copy(srcC2w, srcC2w + 16, dstC2w);
                    }
                    std::copy(intrPass + (size_t)k * 4,
                              intrPass + (size_t)k * 4 + 4,
                              dense->intrinsics.data() + (size_t)k * 4);
                    const float* sd = depthPass + (size_t)k * plane;
                    float* dd = dense->depth.data() + (size_t)k * plane;
                    for (size_t q = 0; q < plane; ++q) {
                        dd[q] = std::isfinite(sd[q]) ? sd[q] * depthScale
                                                     : sd[q];
                    }
                    const float* sp = pointsPass + (size_t)k * plane * 3;
                    float* dp = dense->points.data() + (size_t)k * plane * 3;
                    std::copy(sp, sp + plane * 3, dp);
                    if (anchored) {
                        for (size_t q = 0; q < plane; ++q) {
                            float* p = dp + q * 3;
                            if (std::isfinite(p[0]) && std::isfinite(p[1]) &&
                                std::isfinite(p[2])) {
                                MultiViewReconGeometry::apply_sim3(
                                        anchor.sim3.R, anchor.sim3.t,
                                        anchor.sim3.s, p, 1, p);
                            }
                        }
                    }
                }
                return true;
            };
            int restoreIndex = 0;
            int selectedStopIndex = -1;
            QVector<int> decodedSteps;
            double interpMs = 0.0;
            for (int pi = 0; pi < passCount; ++pi) {
                const int step =
                        aicore_multi_view_recon_result_loop_pass_step(ctx, pi);
                if (aicore_multi_view_recon_result_select_loop_pass(ctx, pi) !=
                    0) {
                    return cmd.error(
                            QObject::tr("LoopMap SLAM: cannot select decoded "
                                        "pass %1")
                                    .arg(pi));
                }
                const float* c2w =
                        aicore_multi_view_recon_result_camera_to_world(ctx);
                const float* intr =
                        aicore_multi_view_recon_result_intrinsics(ctx);
                if (c2w == nullptr || intr == nullptr) {
                    return cmd.error(QObject::tr("LoopMap SLAM: decoded pass "
                                                 "%1 has no camera "
                                                 "poses or intrinsics")
                                             .arg(step));
                }
                // The primary K_stop pass mirrors the assembled scene, so a
                // bundle-adjusted result carries its refined keyframe poses
                // and intrinsics in rec; use them to keep the exported
                // trajectory in sync with the BA-refined cloud.
                if (step == stopStep &&
                    rec.c2w.size() == (size_t)keyframeCount * 16 &&
                    rec.intrinsics.size() == (size_t)keyframeCount * 4) {
                    c2w = rec.c2w.data();
                    intr = rec.intrinsics.data();
                }
                QVector<float> keyPoses(keyframeCount * 16);
                QVector<float> keyIntrinsics(keyframeCount * 4);
                for (int k = 0; k < keyframeCount; ++k) {
                    const float* src = c2w + k * 16;
                    float* dst = keyPoses.data() + k * 16;
                    if (anchored) {
                        std::fill(dst, dst + 16, 0.0f);
                        MultiViewReconGeometry::sim3_apply_c2w(anchor.sim3, src,
                                                               dst);
                    } else {
                        std::copy(src, src + 16, dst);
                    }
                    const float* ki = intr + k * 4;
                    std::copy(ki, ki + 4, keyIntrinsics.data() + k * 4);
                }
                QVector<float> poses;
                QVector<float> interpIntrinsics;
                QString interpError;
                const auto interpT0 = std::chrono::steady_clock::now();
                if (!MultiViewReconLoopSlam::interpolateCameraToWorld(
                            seq.keyframePositions, keyPoses,
                            seq.sourceFrameCount, seq.timestamps, &poses,
                            &interpError) ||
                    !MultiViewReconLoopSlam::interpolateIntrinsics(
                            seq.keyframePositions, keyIntrinsics,
                            seq.sourceFrameCount, seq.timestamps,
                            &interpIntrinsics, &interpError)) {
                    return cmd.error(
                            QObject::tr("LoopMap SLAM camera interpolation: "
                                        "%1")
                                    .arg(interpError));
                }
                interpMs += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - interpT0)
                                    .count();
                MultiViewReconLoopPass pass;
                pass.step = step;
                pass.isStop = step == stopStep;
                pass.trajectoryPoses16 = poses;
                pass.trajectoryIntrinsics = interpIntrinsics;
                exportResult.loopPasses.append(pass);
                decodedSteps.append(step);
                // keyframes_K_stop.npz / keyframes_K<step>.npz: the upstream
                // demo_slam per-decoded-pass reconstruction record.
                MultiViewReconLoopPass densePass;
                QString denseError;
                if (!fillDensePass(step, &densePass, &denseError)) {
                    return cmd.error(
                            QObject::tr("LoopMap SLAM: %1").arg(denseError));
                }
                const QString passName =
                        step == stopStep ? QStringLiteral("K_stop")
                                         : QStringLiteral("K%1").arg(step);
                const QString keyNpzPath = QDir(outputDir).filePath(
                        QStringLiteral("keyframes_%1.npz").arg(passName));
                QString exportError;
                if (!MultiViewReconLoopExport::exportPass(
                            exportResult, densePass,
                            MultiViewReconLoopExport::Format::Npz, keyNpzPath,
                            &exportError)) {
                    return cmd.error(QObject::tr("Cannot write %1: %2")
                                             .arg(keyNpzPath, exportError));
                }
                slamKeyframesNpz.insert(passName, keyNpzPath);
                if (step == stopStep) {
                    selectedStopIndex = pi;
                    restoreIndex = pi;
                    trajectoryStep = step;
                }
            }
            if (selectedStopIndex < 0) {
                // Upstream shown pass: K_stop when decoded, else the highest
                // decoded pass.
                int bestIndex = 0;
                int bestStep = -1;
                for (int pi = 0; pi < passCount; ++pi) {
                    const int candidate =
                            aicore_multi_view_recon_result_loop_pass_step(ctx,
                                                                          pi);
                    if (candidate > bestStep) {
                        bestStep = candidate;
                        bestIndex = pi;
                    }
                }
                selectedStopIndex = bestIndex;
                restoreIndex = bestIndex;
                trajectoryStep = bestStep;
            }
            if (aicore_multi_view_recon_result_select_loop_pass(
                        ctx, restoreIndex) != 0) {
                return cmd.error(QObject::tr(
                        "LoopMap SLAM: cannot restore the K_stop pass"));
            }
            std::sort(decodedSteps.begin(), decodedSteps.end());
            decodedSteps.erase(
                    std::unique(decodedSteps.begin(), decodedSteps.end()),
                    decodedSteps.end());
            const MultiViewReconLoopPass& stopPass =
                    exportResult.loopPasses.at(selectedStopIndex);
            trajectoryNpzPath =
                    QDir(outputDir).filePath(QStringLiteral("trajectory.npz"));
            trajectoryTumPath = QDir(outputDir).filePath(
                    QStringLiteral("trajectory_tum.txt"));
            QString exportError;
            if (!MultiViewReconLoopExport::exportPass(
                        exportResult, stopPass,
                        MultiViewReconLoopExport::Format::TrajectoryNpz,
                        trajectoryNpzPath, &exportError)) {
                return cmd.error(QObject::tr("Cannot write %1: %2")
                                         .arg(trajectoryNpzPath, exportError));
            }
            if (!MultiViewReconLoopExport::exportPass(
                        exportResult, stopPass,
                        MultiViewReconLoopExport::Format::Tum,
                        trajectoryTumPath, &exportError)) {
                return cmd.error(QObject::tr("Cannot write %1: %2")
                                         .arg(trajectoryTumPath, exportError));
            }
            // keyframes.ply + scene.glb for the shown trajectory pass
            // (upstream demo_slam --max-points / --no-scene).
            if (!noScene) {
                MultiViewReconLoopPass scenePass;
                QString denseError;
                if (!fillDensePass(trajectoryStep, &scenePass, &denseError)) {
                    return cmd.error(
                            QObject::tr("LoopMap SLAM: %1").arg(denseError));
                }
                for (const MultiViewReconLoopPass& p :
                     exportResult.loopPasses) {
                    if (p.step != trajectoryStep) continue;
                    scenePass.trajectoryPoses16 = p.trajectoryPoses16;
                    scenePass.trajectoryIntrinsics = p.trajectoryIntrinsics;
                    break;
                }
                MultiViewReconLoopFilter::Filters sceneFilters;
                sceneFilters.maxPoints = maxPoints;
                keyframesPlyPath = QDir(outputDir).filePath(
                        QStringLiteral("keyframes.ply"));
                MultiViewReconLoopFilter::Selection selection;
                QString filterError;
                if (!MultiViewReconLoopFilter::selectDisplayPoints(
                            exportResult, scenePass, sceneFilters, {},
                            &selection, &filterError)) {
                    return cmd.error(
                            QObject::tr(
                                    "LoopMap SLAM: cannot select keyframes.ply "
                                    "points: %1")
                                    .arg(filterError));
                }
                MultiViewReconReconstruction::Cloud plyCloud;
                plyCloud.xyz.assign(selection.xyz.begin(), selection.xyz.end());
                plyCloud.rgb.assign(selection.rgb.begin(), selection.rgb.end());
                plyCloud.view.assign((size_t)selection.pointCount(), 0);
                if (!MultiViewReconReconstruction::write_ply(
                            keyframesPlyPath.toStdString(), plyCloud, nullptr,
                            plyOffset)) {
                    return cmd.error(QObject::tr("Cannot write %1")
                                             .arg(keyframesPlyPath));
                }
                sceneGlbPath =
                        QDir(outputDir).filePath(QStringLiteral("scene.glb"));
                MultiViewReconLoopExport::ExportOptions glbOptions;
                glbOptions.filters = sceneFilters;
                if (!MultiViewReconLoopExport::exportPass(
                            exportResult, scenePass,
                            MultiViewReconLoopExport::Format::Glb, sceneGlbPath,
                            glbOptions, &exportError)) {
                    return cmd.error(QObject::tr("Cannot write %1: %2")
                                             .arg(sceneGlbPath, exportError));
                }
                cmd.print(QObject::tr("LoopMap SLAM scene: %1 keyframe "
                                      "point(s) -> %2, %3")
                                  .arg(selection.pointCount())
                                  .arg(keyframesPlyPath, sceneGlbPath));
            }
            // summary.json (upstream demo_slam schema).
            summaryJsonPath =
                    QDir(outputDir).filePath(QStringLiteral("summary.json"));
            QJsonObject summary;
            if (seq.isVideo) {
                summary["source"] = videoPath;
            } else if (!images.isEmpty()) {
                summary["source"] = QFileInfo(images.first()).absolutePath();
            } else {
                summary["source"] = QString();
            }
            summary["timestamp_source"] = seq.timestampSource;
            summary["trajectory_step"] = trajectoryStep;
            summary["num_frames"] = static_cast<qint64>(seq.sourceFrameCount);
            summary["stream_hz"] = seq.streamHz > 0.0
                                           ? QJsonValue(seq.streamHz)
                                           : QJsonValue(QJsonValue::Null);
            summary["resolution_hw"] =
                    QJsonArray{seq.inferenceHeight, seq.inferenceWidth};
            summary["patches_per_frame"] = seq.patchesPerFrame;
            summary["stride"] = seq.stride;
            summary["num_keyframes"] = seq.keyframePositions.size();
            auto optionalNumber = [](double value) {
                return value > 0.0 ? QJsonValue(value)
                                   : QJsonValue(QJsonValue::Null);
            };
            summary["keyframe_selection"] = QJsonObject{
                    {"token_budget",
                     QJsonValue(static_cast<qint64>(loopSlamTokenBudget))},
                    {"max_keyframes", loopSlamMaxKeyframes > 0
                                              ? QJsonValue(loopSlamMaxKeyframes)
                                              : QJsonValue(QJsonValue::Null)},
                    {"keyframe_hz", optionalNumber(loopSlamKeyframeHz)},
                    {"min_keyframe_hz", optionalNumber(loopSlamMinKeyframeHz)},
                    { "stride",
                      loopSlamStride > 0 ? QJsonValue(loopSlamStride)
                                         : QJsonValue(QJsonValue::Null) }};
            summary["max_steps"] = loopMaxSteps;
            summary["stopping_rule"] = QJsonObject{
                    {"criterion", QStringLiteral("latent_token_rmse")},
                    {"cutoff", loopCutoff},
                    { "patience",
                      loopPatience }};
            summary["stop_step"] = stopStep;
            const MultiViewReconReconstruction::Chunk* chunk0 =
                    !rec.chunks.empty() ? &rec.chunks.front() : nullptr;
            summary["stopped"] = chunk0 != nullptr && chunk0->loopStopped;
            summary["executed_steps"] =
                    chunk0 != nullptr ? chunk0->loopExecutedSteps : 0;
            QJsonArray decodedJson;
            for (int step : decodedSteps) decodedJson.append(step);
            summary["decoded_steps"] = decodedJson;
            QJsonArray signalsJson;
            if (chunk0 != nullptr) {
                for (float value : chunk0->loopSignals) {
                    if (std::isfinite(value))
                        signalsJson.append(double(value));
                    else
                        signalsJson.append(QJsonValue(QJsonValue::Null));
                }
            }
            summary["signals"] = signalsJson;
            summary["accelerate"] = loopAccelResolved;
            summary["memory_efficient"] =
                    loopMemResolved != QStringLiteral("off");
            summary["num_gpus"] = loopNumGpus;
            // Upstream demo_slam timings: load_seconds covers keyframe image
            // loading/preprocessing; loop_seconds covers the model loop and
            // the per-pass camera interpolation (model load is reported in
            // the RESULT_JSON manifest as model_load_ms).
            const double preprocessMs = std::max(0.0, rec.preprocessMs);
            summary["load_seconds"] = (inputLoadMs + preprocessMs) / 1000.0;
            summary["loop_seconds"] =
                    std::max(0.0, rec.e2eMs - preprocessMs + interpMs) / 1000.0;
            const QByteArray summaryData =
                    QJsonDocument(summary).toJson(QJsonDocument::Indented);
            QFile summaryFile(summaryJsonPath);
            if (!summaryFile.open(QIODevice::WriteOnly | QIODevice::Truncate) ||
                summaryFile.write(summaryData) != summaryData.size()) {
                return cmd.error(
                        QObject::tr("Cannot write %1").arg(summaryJsonPath));
            }
            slamStopStep = stopStep;
            haveSlamTrajectory = true;
            cmd.print(QObject::tr("LoopMap SLAM trajectory: %1 frames (%2 "
                                  "keyframes, stride %3) -> %4, %5 (timestamp "
                                  "source: %6)")
                              .arg(seq.sourceFrameCount)
                              .arg(keyframeCount)
                              .arg(seq.stride)
                              .arg(trajectoryNpzPath, trajectoryTumPath,
                                   seq.timestampSource));
        }

        // ---- RESULT_JSON manifest -------------------------------------------
        QJsonObject report;
        report["schema"] = QStringLiteral("acloudviewer.aicore.batch/1");
        report["keyword"] = QStringLiteral(COMMAND_MULTI_VIEW_RECONSTRUCT);
        report["task"] = QStringLiteral("multi_view_recon");
        report["succeeded"] = 1;
        report["failed"] = 0;
        report["model"] = modelPath;
        report["architecture"] = architecture;
        report["backend"] = QString::fromStdString(rec.device);
        report["views"] = static_cast<qint64>(rec.views);
        report["height"] = static_cast<qint64>(rec.height);
        report["width"] = static_cast<qint64>(rec.width);
        report["points"] = static_cast<qint64>(exported);
        report["e2e_ms"] = rec.e2eMs;
        report["model_load_ms"] = modelLoadMs;
        report["ply"] = plyPath;
        report["min_conf"] = minConf;
        report["resize_mode"] = resizeMode;
        report["out_height"] = outHeight;
        report["out_width"] = outWidth;
        report["max_frames_per_pass"] = maxFramesPerPass;
        report["frames_per_pass"] = rec.framesPerPass;
        if (!rec.memoryNotes.empty()) {
            QJsonArray notes;
            for (const std::string& note : rec.memoryNotes)
                notes.append(QString::fromStdString(note));
            report["memory_downshifts"] = notes;
        }
        auto loopReport = [](const MultiViewReconReconstruction::Chunk& c) {
            QJsonArray sig;
            for (float v : c.loopSignals) sig.append(v);
            QJsonArray passSteps;
            for (int step : c.loopPassSteps) passSteps.append(step);
            QJsonArray timingSteps;
            for (int step : c.loopTimingSteps) timingSteps.append(step);
            QJsonArray passMs;
            for (double ms : c.loopPassMs) passMs.append(ms);
            QJsonObject timing{{"build_graphs", c.loopTiming.buildGraphsMs},
                               {"encode", c.loopTiming.encodeMs},
                               {"refine_total", c.loopTiming.refineTotalMs},
                               {"decode_total", c.loopTiming.decodeTotalMs},
                               { "inference_total",
                                 c.loopTiming.inferenceTotalMs }};
            return QJsonObject{{"stop_step", c.loopStopStep},
                               {"stopped", c.loopStopped},
                               {"executed_steps", c.loopExecutedSteps},
                               {"passes", c.loopPassCount},
                               {"pass_steps", passSteps},
                               {"signals", sig},
                               {"pass_timing_steps", timingSteps},
                               {"pass_ms", passMs},
                               { "timing_ms",
                                 timing }};
        };
        QJsonArray chunkList;
        for (const MultiViewReconReconstruction::Chunk& c : rec.chunks) {
            QJsonObject chunkReport{
                    {"start", c.start},
                    {"count", c.count},
                    {"scale", c.toGlobal.s},
                    {"correspondences", static_cast<qint64>(c.correspondences)},
                    {"residual_median", c.residualMedian},
                    { "e2e_ms",
                      c.e2eMs }};
            if (c.loopPassCount > 0) {
                chunkReport["loop"] = loopReport(c);
            }
            chunkList.append(chunkReport);
        }
        report["chunks"] = chunkList;
        if (!rec.chunks.empty() && rec.chunks.front().loopPassCount > 0) {
            const MultiViewReconReconstruction::Chunk& c = rec.chunks.front();
            report["loop"] = loopReport(c);
            report["loop_max_steps"] = loopMaxSteps;
            report["loop_cutoff"] = loopCutoff;
            report["loop_patience"] = loopPatience;
            QJsonArray decodeList;
            for (int step : loopDecodeSteps) decodeList.append(step);
            report["loop_decode_steps"] = decodeList;
            report["loop_decode_all"] = loopDecodeAll;
            report["loop_mode"] = loopMode;
            report["loop_f32_accuracy"] = loopF32Accuracy;
            report["loop_accelerate"] = loopAccelerate;
            report["loop_accelerate_preset"] = loopAccelResolved;
            report["loop_accelerate_backend"] = loopAccelerateBackend;
            report["loop_accelerate_backend_resolved"] = QString::fromLatin1(
                    aicore_multi_view_recon_context_accelerate_backend(ctx));
            report["loop_accelerated"] =
                    aicore_multi_view_recon_context_accelerated(ctx) != 0;
            report["loop_memory_mode"] = effectiveMemoryPreset;
            report["loop_memory_preset"] = loopMemResolved;
            report["loop_memory_efficient"] =
                    loopMemResolved != QStringLiteral("off");
            report["loop_quantize_weights"] =
                    aicore_multi_view_recon_context_quantize_weights(ctx) != 0;
            report["loop_chunk_tokens"] =
                    aicore_multi_view_recon_context_chunk_tokens(ctx);
            report["loop_host_offload_above_patches"] =
                    aicore_multi_view_recon_context_host_offload_above_patches(
                            ctx);
            report["loop_retained_outputs"] =
                    aicore_multi_view_recon_context_retained_outputs(ctx);
            report["loop_num_gpus"] = loopNumGpus;
            report["loop_weights_buffer_bytes"] = static_cast<qint64>(
                    aicore_multi_view_recon_result_weights_buffer_bytes(ctx));
            report["loop_w8a16_resident_bytes"] = static_cast<qint64>(
                    aicore_multi_view_recon_result_w8a16_resident_bytes(ctx));
            report["loop_w8a16_f16_bytes"] = static_cast<qint64>(
                    aicore_multi_view_recon_result_w8a16_f16_bytes(ctx));
            report["loop_device_free_bytes"] = static_cast<qint64>(
                    aicore_multi_view_recon_result_device_free_bytes(ctx));
            report["loop_device_total_bytes"] = static_cast<qint64>(
                    aicore_multi_view_recon_result_device_total_bytes(ctx));
        }
        if (haveSlamTrajectory) {
            QJsonObject slam;
            slam["mode"] = QStringLiteral("slam");
            slam["source"] = seq.isVideo ? QStringLiteral("video")
                                         : QStringLiteral("images");
            slam["stride"] = seq.stride;
            slam["stride_override"] = loopSlamStride;
            slam["num_frames"] = static_cast<qint64>(seq.sourceFrameCount);
            slam["stream_hz"] = seq.streamHz > 0.0 ? QJsonValue(seq.streamHz)
                                                   : QJsonValue();
            slam["resolution_hw"] =
                    QJsonArray{seq.inferenceHeight, seq.inferenceWidth};
            slam["patches_per_frame"] = seq.patchesPerFrame;
            QJsonArray keyframes;
            for (int position : seq.keyframePositions) {
                keyframes.append(position);
            }
            slam["keyframes"] = keyframes;
            slam["num_keyframes"] = seq.keyframePositions.size();
            slam["timestamp_source"] = seq.timestampSource;
            slam["trajectory_npz"] = trajectoryNpzPath;
            slam["trajectory_tum"] = trajectoryTumPath;
            slam["trajectory_step"] = trajectoryStep;
            slam["stop_step"] = slamStopStep;
            slam["keyframe_selection"] = QJsonObject{
                    {"token_budget", static_cast<qint64>(loopSlamTokenBudget)},
                    {"max_keyframes", loopSlamMaxKeyframes},
                    {"keyframe_hz", loopSlamKeyframeHz},
                    {"min_keyframe_hz", loopSlamMinKeyframeHz},
                    { "stride",
                      loopSlamStride > 0 ? QJsonValue(loopSlamStride)
                                         : QJsonValue() }};
            slam["fps"] = loopSlamFps;
            slam["max_points"] = maxPoints;
            slam["no_scene"] = noScene;
            slam["keyframes_npz"] = slamKeyframesNpz;
            if (!keyframesPlyPath.isEmpty())
                slam["keyframes_ply"] = keyframesPlyPath;
            if (!sceneGlbPath.isEmpty()) slam["scene_glb"] = sceneGlbPath;
            if (!summaryJsonPath.isEmpty())
                slam["summary_json"] = summaryJsonPath;
            report["loop_slam"] = slam;
            report["trajectory_npz"] = trajectoryNpzPath;
            report["trajectory_tum"] = trajectoryTumPath;
        }
        if (!videoPath.isEmpty()) {
            QJsonObject video;
            video["path"] = videoPath;
            video["mode"] = loopSlamMode ? QStringLiteral("slam")
                                         : QStringLiteral("reconstruction");
            video["source_fps"] = seq.sourceFps;
            if (loopSlamMode) {
                video["keyframes"] = seq.keyframePositions.size();
            } else {
                video["sampled_views"] = seq.labels.size();
                video["every"] = seq.videoEvery;
                if (seq.requestedVideoFps > 0.0) {
                    video["fps"] = seq.requestedVideoFps;
                }
            }
            report["video"] = video;
        }
        report["filter"] = QJsonObject{
                {"rule", QString::fromStdString(fr.rule)},
                {"floor", std::isfinite(fr.confFloor) ? QJsonValue(fr.confFloor)
                                                      : QJsonValue()},
                {"input", static_cast<qint64>(fr.input)},
                {"kept", static_cast<qint64>(fr.kept)},
                { "voxel",
                  fr.voxelApplied ? QJsonValue(fo.voxelSize) : QJsonValue() }};
        if (!stageDumpDir.isEmpty()) report["stage_dump_dir"] = stageDumpDir;
        if (hasAccuracyMetrics)
            report["accuracy_metrics"] = accuracyMetricsJson;
        if (bundleAdjust) {
            const MultiViewReconBundleAdjust::Report& ba = rec.ba;
            QJsonObject baReport{
                    {"requested", 1},
                    {"ok", ba.ok ? 1 : 0},
                    {"message", QString::fromStdString(ba.message)},
                    {"backend", QString::fromStdString(ba.backend)},
                    {"gauge", QString::fromStdString(ba.gauge)},
                    {"views", ba.views},
                    {"posed_views", ba.posedViews},
                    {"fitted_intrinsics", ba.fittedIntrinsics},
                    {"grid_stride", ba.gridStride},
                    {"samples", ba.samples},
                    {"tracks", ba.tracks},
                    {"observations", ba.observations},
                    {"iterations", ba.iterations},
                    {"initial_reprojection_rmse_px", ba.initialRmsePx},
                    {"final_reprojection_rmse_px", ba.finalRmsePx},
                    {"max_focal_change_pct", ba.maxFocalChangePct},
                    {"align_scale", ba.alignScale},
                    { "elapsed_ms",
                      ba.elapsedMs }};
            report["ba"] = baReport;
        }
        if (anchored) {
            const MultiViewReconGeometry::Sim3& gt = anchor.sim3;
            QJsonArray rot, trans;
            for (float v : gt.R) rot.append(v);
            for (float v : gt.t) trans.append(v);
            const QJsonObject sim3{
                    {"scale", gt.s},
                    {"rotation", rot},
                    {"translation", trans},
                    {"cameras", anchor.pairs},
                    {"center_residual_median", anchor.residualMedian},
                    { "cross_spread",
                      anchor.crossSpread }};
            // per_chunk: upstream --align gt (each chunk on its own; the
            // top-level Sim3 is chunk 0's); scene: one Sim3 for the whole
            // (chained) scene.
            QJsonObject anchorReport = sim3;
            anchorReport["mode"] = anchor.perChunk ? QStringLiteral("per_chunk")
                                                   : QStringLiteral("scene");
            if (anchor.perChunk) {
                QJsonArray fits;
                for (const auto& f : anchor.chunks) {
                    fits.append(QJsonObject{
                            {"scale", f.sim3.s},
                            {"cameras", f.pairs},
                            {"center_residual_median", f.residualMedian},
                            { "cross_spread",
                              f.crossSpread }});
                }
                anchorReport["chunks"] = fits;
            }
            if (!anchor.perChunkRefused.empty()) {
                anchorReport["per_chunk_refused"] =
                        QString::fromStdString(anchor.perChunkRefused);
            }
            if (refImagesPath.isEmpty()) {
                report["gt_meta"] = gtMetaPath;
                report["gt_sim3"] = anchorReport;
            } else {
                // Translation is in the local frame: true = local + offset.
                QJsonObject ref = anchorReport;
                ref["path"] = refImagesPath;
                ref["coordinates"] = refIsGps ? QStringLiteral("gps_enu")
                                              : QStringLiteral("xyz");
                ref["matched_images"] = reference.matched;
                ref["offset"] =
                        QJsonArray{reference.offset[0], reference.offset[1],
                                   reference.offset[2]};
                if (refIsGps) {
                    ref["enu_origin_lat_lon_alt"] = QJsonArray{
                            reference.enuOrigin[0], reference.enuOrigin[1],
                            reference.enuOrigin[2]};
                }
                report["reference_sim3"] = ref;
            }
            report["ply_xyz"] = shifted ? QStringLiteral("double")
                                        : QStringLiteral("float");
        }
        if (rec.hasMetricScale) report["metric_scale"] = rec.metricScale;
        if (!rec.textEmbedding.empty()) {
            double acc = 0.0;
            for (float e : rec.textEmbedding) acc += double(e) * double(e);
            report["text_embedding"] = QJsonObject{
                    {"dim", static_cast<qint64>(rec.textEmbedding.size())},
                    { "l2",
                      std::sqrt(acc) }};
            const QString embPath = QDir(outputDir).absoluteFilePath(
                    QStringLiteral("text_embedding.bin"));
            QFile embFile(embPath);
            const qint64 bytes =
                    (qint64)(rec.textEmbedding.size() * sizeof(float));
            if (embFile.open(QIODevice::WriteOnly | QIODevice::Truncate) &&
                embFile.write(
                        reinterpret_cast<const char*>(rec.textEmbedding.data()),
                        bytes) == bytes) {
                report["text_embedding_bin"] = embPath;
            }
        }
        if (perView) {
            // One PLY per input view from the confidence-kept population
            // (no voxel merge: that is a fused-cloud stage), exactly the GUI
            // per-view entities. cloud.view is ascending -> one linear pass.
            QJsonArray perViewList;
            size_t begin = 0;
            for (int v = 0; v < rec.views; ++v) {
                std::vector<size_t> idx;
                while (begin < cloud.size() && cloud.view[begin] == v) {
                    idx.push_back(begin++);
                }
                const QString vp = QDir(outputDir).absoluteFilePath(
                        QStringLiteral("multi_view_recon_view_%1.ply")
                                .arg(v + 1));
                if (!MultiViewReconReconstruction::write_ply(
                            vp.toStdString(), cloud, &idx, plyOffset)) {
                    return cmd.error(QObject::tr("Cannot write %1").arg(vp));
                }
                perViewList.append(vp);
                cmd.print(QObject::tr("view %1 -> %2 (%3 points)")
                                  .arg(v + 1)
                                  .arg(vp)
                                  .arg(idx.size()));
            }
            report["per_view_ply"] = perViewList;
        }
        const QByteArray reportData =
                QJsonDocument(report).toJson(QJsonDocument::Indented);
        QFile jsonFile(resultJson);
        if (!jsonFile.open(QIODevice::WriteOnly | QIODevice::Truncate) ||
            jsonFile.write(reportData) != reportData.size()) {
            return cmd.error(QObject::tr("Cannot write %1").arg(resultJson));
        }

        cmd.print(QObject::tr("reconstruction done: %1 points -> %2 (%3 ms, "
                              "%4 forward(s))")
                          .arg(exported)
                          .arg(plyPath)
                          .arg(rec.e2eMs, 0, 'f', 0)
                          .arg(rec.chunks.size()));
        cmd.print(QObject::tr("Result JSON: %1").arg(resultJson));
        return true;
    }
#else   // !AICore_ENABLED
    bool process(ccCommandLineInterface& cmd) override {
        return cmd.error(QObject::tr("-%1 requires AICore_ENABLED")
                                 .arg(COMMAND_MULTI_VIEW_RECONSTRUCT));
    }
#endif  // AICore_ENABLED
};
