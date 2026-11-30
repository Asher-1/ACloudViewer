// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Real-asset smoke for the persistent-worker context cache: two consecutive
// VLXSeekWorker runs must keep the loaded three-model AICore context (second
// run reports modelLoadMs == 0) and produce identical results, mirroring the
// same-context determinism the AICore vlx probe already enforces.
//
// Exit codes: 0 pass, 1 invariant failure, 77 missing model/image asset or
// insufficient GPU capacity for the dual-context run 4.

#include <QApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFileInfo>
#include <QTimer>
#include <cstdio>

#include "VLXSeekWorker.h"

namespace {

constexpr int kDeadlineMs = 10 * 60 * 1000;

// One worker run: start the thread and spin the event loop until the queued
// taskFinished lands (QThread::wait alone returns before queued signals are
// delivered on the main thread).
bool runOnce(VLXSeekWorker* worker, bool* okFlag, QString* error) {
    QEventLoop loop;
    bool done = false;
    QObject::connect(worker, &VLXSeekWorker::taskFinished, [&](bool success) {
        *okFlag = success;
        done = true;
        loop.quit();
    });
    QObject::connect(worker, &VLXSeekWorker::logMessage,
                     [&](const QString& m) { *error = m; });
    QTimer killer;
    killer.setSingleShot(true);
    QObject::connect(&killer, &QTimer::timeout, &loop, &QEventLoop::quit);
    worker->start();
    killer.start(kDeadlineMs);
    loop.exec();
    killer.stop();
    return done;
}

}  // namespace

int main(int argc, char** argv) {
    QApplication app(argc, argv);

    const QString modelsDir = qEnvironmentVariable(
            "AICORE_TEST_VLX_MODELS_DIR",
            QDir::homePath() + "/cloudViewer_data/extract/vlx_seek_models");
    const QString image = qEnvironmentVariable(
            "AICORE_TEST_VLX_IMAGE",
            modelsDir + "/../vlx_seek_test_images/demo_image.jpg");
    const QString wedetect = modelsDir + "/wedetect-base-uni-f32.gguf";
    const QString vision = modelsDir + "/vlx-vision-10b-q8_0.gguf";
    const QString llm = modelsDir + "/vlx-10b-llm-q8_0.gguf";
    for (const QString& p : {wedetect, vision, llm, image}) {
        if (!QFileInfo::exists(p)) {
            std::fprintf(stderr, "[skip] missing asset %s\n",
                         p.toUtf8().constData());
            return 77;
        }
    }

    VLXSeekWorker::Settings settings;
    settings.wedetectPath = wedetect;
    settings.visionPath = vision;
    settings.llmPath = llm;
    settings.device = QStringLiteral("auto");
    settings.maxNewTokens = 64;
    settings.inputPath = image;
    settings.task = QStringLiteral("detection");
    settings.text = QStringLiteral("person");
    settings.lang = QStringLiteral("en");

    // One result sink swapped per run; connected exactly once (the dialog
    // keeps a persistent worker and must not re-connect per run either).
    VLXSeekRunResult sink;
    VLXSeekWorker worker(settings);
    QObject::connect(&worker, &VLXSeekWorker::resultReady,
                     [&](const VLXSeekRunResult& r) { sink = r; });

    // ---- run 1: cold context (modelLoadMs > 0) ----
    bool ok1 = false;
    QString err1;
    if (!runOnce(&worker, &ok1, &err1) || !ok1) {
        std::fprintf(stderr, "[fail] run 1: %s\n", err1.toUtf8().constData());
        return 1;
    }
    const VLXSeekRunResult first = sink;
    if (!(first.modelLoadMs > 0.0)) {
        std::fprintf(stderr, "[fail] run 1 modelLoadMs=%.3f must be > 0\n",
                     first.modelLoadMs);
        return 1;
    }
    std::printf("run 1: load=%.0fms e2e=%.0fms answer='%s'\n",
                first.modelLoadMs, first.e2eMs,
                first.answer.toUtf8().constData());

    // ---- run 2: same settings through the persistent worker (the dialog
    // path): the cached context must skip the load (modelLoadMs == 0) and
    // reproduce the identical result ----
    bool ok2 = false;
    QString err2;
    worker.setSettings(settings);
    if (!runOnce(&worker, &ok2, &err2) || !ok2) {
        std::fprintf(stderr, "[fail] run 2: %s\n", err2.toUtf8().constData());
        return 1;
    }
    const VLXSeekRunResult second = sink;
    if (!(second.modelLoadMs == 0.0)) {
        std::fprintf(stderr,
                     "[fail] run 2 modelLoadMs=%.3f must be 0 (context was "
                     "reloaded)\n",
                     second.modelLoadMs);
        return 1;
    }
    if (second.answer != first.answer ||
        second.promptTokens != first.promptTokens ||
        second.completionTokens != first.completionTokens ||
        second.boxes.size() != first.boxes.size()) {
        std::fprintf(stderr, "[fail] run 2 drifted from run 1: '%s' vs '%s'\n",
                     second.answer.toUtf8().constData(),
                     first.answer.toUtf8().constData());
        return 1;
    }
    std::printf("run 2: load=0ms e2e=%.0fms identical result confirmed\n",
                second.e2eMs);

    // ---- run 3: a DIFFERENT-sized image through the same reused context ----
    // Regression guard: the resident vision graphs (mmproj/fpn) are sized for
    // the first image's grid. A stale-sized graph reused for a new image emits
    // garbage features, so the reused-context answer drifts from a fresh
    // context run of that same image. demo_image2.jpg (1024x731) has a
    // different grid than demo_image.jpg (500x399), exercising the rebuild.
    const QString image2 =
            modelsDir + "/../vlx_seek_test_images/demo_image2.jpg";
    if (!QFileInfo::exists(image2)) {
        std::fprintf(stderr, "[skip] missing asset %s\n",
                     image2.toUtf8().constData());
        return 77;
    }
    VLXSeekWorker::Settings settings2 = settings;
    settings2.inputPath = image2;
    worker.setSettings(settings2);
    bool ok3 = false;
    QString err3;
    if (!runOnce(&worker, &ok3, &err3) || !ok3) {
        std::fprintf(stderr, "[fail] run 3 (reused, new image): %s\n",
                     err3.toUtf8().constData());
        return 1;
    }
    const VLXSeekRunResult reused = sink;

    // Fresh-context reference for the same second image.
    VLXSeekRunResult freshSink;
    VLXSeekWorker freshWorker(settings2);
    QObject::connect(&freshWorker, &VLXSeekWorker::resultReady,
                     [&](const VLXSeekRunResult& r) { freshSink = r; });
    bool ok4 = false;
    QString err4;
    if (!runOnce(&freshWorker, &ok4, &err4) || !ok4) {
        // Run 4 keeps the run-1 context resident while loading a second full
        // context (~2x model VRAM). On GPUs too small for both, the AICore
        // admission guard rejects the load cleanly; that is an environment
        // capacity limit, not a reuse-contract failure — skip honestly like
        // a missing asset instead of failing the gate.
        if (err4.contains(QStringLiteral("GPU memory headroom insufficient"))) {
            std::fprintf(stderr, "[skip] run 4: %s\n",
                         err4.toUtf8().constData());
            return 77;
        }
        std::fprintf(stderr, "[fail] run 4 (fresh, new image): %s\n",
                     err4.toUtf8().constData());
        return 1;
    }
    if (reused.answer != freshSink.answer ||
        reused.promptTokens != freshSink.promptTokens ||
        reused.completionTokens != freshSink.completionTokens ||
        reused.boxes.size() != freshSink.boxes.size()) {
        std::fprintf(stderr,
                     "[fail] cross-image reuse drifted from fresh context: "
                     "'%s' vs '%s' (stale-sized vision graph)\n",
                     reused.answer.toUtf8().constData(),
                     freshSink.answer.toUtf8().constData());
        return 1;
    }
    std::printf(
            "run 3/4: cross-image reuse matches fresh context "
            "(%d boxes)\n",
            reused.boxes.size());
    std::puts("VLXSeek ctx reuse smoke: PASS (second run reuses the context)");
    return 0;
}
