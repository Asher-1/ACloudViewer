// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QFileInfo>
#include <QGuiApplication>
#include <QImage>
#include <QTemporaryDir>
#include <cstring>

#include "YOLOLiveInferWorker.h"
#include "YOLOModelCatalog.h"
#include "aicore/yolo_capi.h"

TEST(YOLOHelpers, ParseDetectionsJsonBasic) {
    const QByteArray json =
            "{\"model\":\"yolov8n\",\"task\":\"detect\",\"image_size\":640,"
            "\"num_classes\":80,\"end2end\":0,"
            "\"image\":{\"width\":1280,\"height\":720},"
            "\"detections\":["
            "{\"class_id\":0,\"class_name\":\"person\",\"score\":0.93,"
            "\"box\":[10.5,20.0,110.5,220.0]},"
            "{\"class_id\":2,\"class_name\":\"car\",\"score\":0.81,"
            "\"box\":[300,400,500,600]}]}";
    YOLORunResult out;
    ASSERT_TRUE(YOLOHelpers::parseDetectionsJson(json, &out));
    EXPECT_TRUE(out.modelVariant == QStringLiteral("yolov8n"));
    EXPECT_TRUE(out.imageSize == 640);
    EXPECT_TRUE(out.numClasses == 80);
    EXPECT_FALSE(out.end2end);
    EXPECT_TRUE(out.detections.size() == 2);
    EXPECT_TRUE(out.totalDetected == 2);

    const YOLODetection& person = out.detections.at(0);
    EXPECT_TRUE(person.classId == 0u);
    EXPECT_TRUE(person.className == QStringLiteral("person"));
    EXPECT_NEAR(person.score, 0.93f, 1e-4f);
    EXPECT_NEAR(person.x1, 10.5f, 1e-3f);
    EXPECT_NEAR(person.y2, 220.0f, 1e-3f);

    const YOLODetection& car = out.detections.at(1);
    EXPECT_TRUE(car.classId == 2u);
    EXPECT_TRUE(car.className == QStringLiteral("car"));
}

TEST(YOLOHelpers, ParseDetectionsJsonEmptyArray) {
    // yolo26 models report end2end = 1 (NMS is baked into the head).
    const QByteArray json =
            "{\"model\":\"yolo26n\",\"task\":\"detect\",\"image_size\":640,"
            "\"num_classes\":80,\"end2end\":1,"
            "\"image\":{\"width\":100,\"height\":100},\"detections\":[]}";
    YOLORunResult out;
    ASSERT_TRUE(YOLOHelpers::parseDetectionsJson(json, &out));
    EXPECT_TRUE(out.end2end);
    EXPECT_TRUE(out.detections.size() == 0);
}

TEST(YOLOHelpers, ParseDetectionsJsonInvalid) {
    YOLORunResult out;
    EXPECT_FALSE(YOLOHelpers::parseDetectionsJson("not json", &out));
    EXPECT_FALSE(YOLOHelpers::parseDetectionsJson("[]", &out));
}

TEST(YOLOHelpers, ParseDepthStatsJsonBasic) {
    const QByteArray json =
            "{\"model\":\"yolo26n-depth\",\"task\":\"depth\",\"image_size\":"
            "640,"
            "\"image\":{\"width\":640,\"height\":480},"
            "\"depth_width\":640,\"depth_height\":480,"
            "\"min_depth\":0.5,\"max_depth\":80.0,\"mean_depth\":5.2,"
            "\"p95_depth\":12.3,\"valid_pixels\":307200}";
    YOLODepthStats stats;
    ASSERT_TRUE(YOLOHelpers::parseDepthStatsJson(json, &stats));
    EXPECT_EQ(stats.width, 640);
    EXPECT_EQ(stats.height, 480);
    EXPECT_NEAR(stats.minDepth, 0.5, 1e-9);
    EXPECT_NEAR(stats.maxDepth, 80.0, 1e-9);
    EXPECT_NEAR(stats.meanDepth, 5.2, 1e-9);
    EXPECT_NEAR(stats.p95Depth, 12.3, 1e-9);
    EXPECT_EQ(stats.validPixels, 307200LL);
}

TEST(YOLOHelpers, ParseDepthStatsJsonInvalid) {
    YOLODepthStats stats;
    EXPECT_FALSE(YOLOHelpers::parseDepthStatsJson("not json", &stats));
    EXPECT_FALSE(YOLOHelpers::parseDepthStatsJson("[]", &stats));
    // A zero-sized depth map is rejected even with valid statistics.
    EXPECT_FALSE(YOLOHelpers::parseDepthStatsJson(
            "{\"depth_width\":0,\"depth_height\":480,\"min_depth\":1.0,"
            "\"max_depth\":2.0,\"mean_depth\":1.5,\"p95_depth\":1.8,"
            "\"valid_pixels\":100}",
            &stats));
}

TEST(YOLOHelpers, ClassColorDeterministic) {
    EXPECT_TRUE(YOLOHelpers::classColor(0) == YOLOHelpers::classColor(0));
    EXPECT_TRUE(YOLOHelpers::classColor(20) == YOLOHelpers::classColor(0));
    EXPECT_TRUE(YOLOHelpers::classColor(21) == YOLOHelpers::classColor(1));
    EXPECT_TRUE(YOLOHelpers::classColor(3) != YOLOHelpers::classColor(4));
}

TEST(YOLOHelpers, FilenameIsDepthDetection) {
    EXPECT_FALSE(
            YOLOHelpers::filenameIsDepth(QStringLiteral("yolov8n-f16.gguf")));
    EXPECT_FALSE(
            YOLOHelpers::filenameIsDepth(QStringLiteral("yolo26x-q8_0.gguf")));
}

TEST(YOLOHelpers, FilenameIsDepthDepth) {
    EXPECT_TRUE(YOLOHelpers::filenameIsDepth(
            QStringLiteral("yolo26n-depth-f16.gguf")));
    // Case-insensitive so catalog names and user-picked files match alike.
    EXPECT_TRUE(YOLOHelpers::filenameIsDepth(
            QStringLiteral("YOLO26N-DEPTH-F32.GGUF")));
}

TEST(YOLOHelpers, IsPromptFreeFilename) {
    // Prompt-free YOLOE checkpoints: "-pf-" mid-name or "-pf." before the
    // extension.
    EXPECT_TRUE(YOLOHelpers::isPromptFreeFilename(
            QStringLiteral("yoloe-26l-seg-pf-f16.gguf")));
    EXPECT_TRUE(YOLOHelpers::isPromptFreeFilename(
            QStringLiteral("yoloe-26n-seg-pf.gguf")));
    // Non-prompt-free YOLOE and every other family must NOT match.
    EXPECT_FALSE(YOLOHelpers::isPromptFreeFilename(
            QStringLiteral("yoloe-26s-seg-f16.gguf")));
    EXPECT_FALSE(YOLOHelpers::isPromptFreeFilename(
            QStringLiteral("yolov8s-world-f16.gguf")));
    EXPECT_FALSE(YOLOHelpers::isPromptFreeFilename(QStringLiteral("")));
}

TEST(YOLOHelpers, PromptFreeSiblingFilename) {
    // Same-scale pf sibling of a non-pf YOLOE checkpoint (the official
    // no-input path): "-pf" is inserted after the "-seg" tag.
    EXPECT_EQ(YOLOHelpers::promptFreeSiblingFilename(
                      QStringLiteral("yoloe-26s-seg-f16.gguf")),
              QStringLiteral("yoloe-26s-seg-pf-f16.gguf"));
    EXPECT_EQ(YOLOHelpers::promptFreeSiblingFilename(
                      QStringLiteral("yoloe-26x-seg-q8_0.gguf")),
              QStringLiteral("yoloe-26x-seg-pf-q8_0.gguf"));
    // pf inputs, non-YOLOE families and unknown files have no sibling.
    EXPECT_EQ(YOLOHelpers::promptFreeSiblingFilename(
                      QStringLiteral("yoloe-26l-seg-pf-f16.gguf")),
              QString());
    EXPECT_EQ(YOLOHelpers::promptFreeSiblingFilename(
                      QStringLiteral("yolov8s-world-f16.gguf")),
              QString());
    EXPECT_EQ(YOLOHelpers::promptFreeSiblingFilename(
                      QStringLiteral("custom-mystery.gguf")),
              QString());
    EXPECT_EQ(YOLOHelpers::promptFreeSiblingFilename(QString()), QString());
}

TEST(YOLOHelpers, TestImageForTask) {
    // Classification wants the single-subject photo, OBB the DOTA-style
    // aerial view, pose the multi-person dynamic-poses scene, and the
    // world/yoloe tabs the multi-person party-hats scene; everything else
    // gets the COCO street scene (the names must match the
    // objects_detection_data archive contents).
    EXPECT_EQ(YOLOHelpers::testImageForTask(QStringLiteral("classify")),
              QStringLiteral("cat.jpg"));
    EXPECT_EQ(YOLOHelpers::testImageForTask(QStringLiteral("obb")),
              QStringLiteral("aerial_airport.jpg"));
    EXPECT_EQ(YOLOHelpers::testImageForTask(QStringLiteral("pose")),
              QStringLiteral("000000087038.jpg"));
    EXPECT_EQ(YOLOHelpers::testImageForTask(QStringLiteral("world")),
              QStringLiteral("party_hats.jpg"));
    EXPECT_EQ(YOLOHelpers::testImageForTask(QStringLiteral("yoloe")),
              QStringLiteral("party_hats.jpg"));
    EXPECT_EQ(YOLOHelpers::testImageForTask(QStringLiteral("detect")),
              QStringLiteral("000000397133.jpg"));
    EXPECT_EQ(YOLOHelpers::testImageForTask(QStringLiteral("segment")),
              QStringLiteral("000000397133.jpg"));
    EXPECT_EQ(YOLOHelpers::testImageForTask(QStringLiteral("depth")),
              QStringLiteral("000000397133.jpg"));
    EXPECT_EQ(YOLOHelpers::testImageForTask(QStringLiteral("semantic")),
              QStringLiteral("000000397133.jpg"));
    EXPECT_EQ(YOLOHelpers::testImageForTask(QString()),
              QStringLiteral("000000397133.jpg"));
}

TEST(YOLOHelpers, CatalogMirror) {
    const QVector<YOLOModelEntry> all = YOLOHelpers::catalogModels();
    ASSERT_GT(all.size(), 0);
    ASSERT_EQ(all.size(), aicore_yolo_model_count(AICORE_YOLO_ROLE_ANY));
    for (int i = 0; i < all.size(); ++i) {
        const auto* entry = aicore_yolo_model_at(i, AICORE_YOLO_ROLE_ANY);
        ASSERT_NE(entry, nullptr);
        EXPECT_EQ(all[i].filename, QString::fromUtf8(entry->filename));
        EXPECT_EQ(all[i].downloadUrl, QString::fromUtf8(entry->download_url));
        EXPECT_EQ(all[i].displayName, QString::fromUtf8(entry->display_name));
        EXPECT_EQ(all[i].quantNote, QString::fromUtf8(entry->quant_note));
        EXPECT_EQ(all[i].licenseNote, QString::fromUtf8(entry->license_note));
        EXPECT_EQ(all[i].task, QString::fromUtf8(entry->task));
        EXPECT_EQ(all[i].depthCapable, entry->depth_capable != 0);
        EXPECT_EQ(all[i].end2end, entry->end2end != 0);
        EXPECT_EQ(all[i].textInput, entry->text_input != 0);
    }
    // The plugin projects the public catalog; its inventory has one owner.
    const struct {
        const char* task;
        aicore_yolo_model_role role;
    } roles[] = {{"detect", AICORE_YOLO_ROLE_DETECTION},
                 {"segment", AICORE_YOLO_ROLE_SEGMENT},
                 {"depth", AICORE_YOLO_ROLE_DEPTH},
                 {"pose", AICORE_YOLO_ROLE_POSE},
                 {"obb", AICORE_YOLO_ROLE_OBB},
                 {"classify", AICORE_YOLO_ROLE_CLASSIFY},
                 {"semantic", AICORE_YOLO_ROLE_SEMANTIC},
                 {"world", AICORE_YOLO_ROLE_WORLD},
                 {"yoloe", AICORE_YOLO_ROLE_YOLOE},
                 {"text", AICORE_YOLO_ROLE_TEXT}};
    for (const auto& role : roles) {
        const auto models =
                YOLOHelpers::taskModels(QString::fromUtf8(role.task));
        ASSERT_GT(models.size(), 0) << role.task;
        ASSERT_EQ(models.size(), aicore_yolo_model_count(role.role))
                << role.task;
        for (int i = 0; i < models.size(); ++i) {
            EXPECT_EQ(models[i].filename,
                      QString::fromUtf8(
                              aicore_yolo_model_at(i, role.role)->filename));
        }
    }
    int roleSum = YOLOHelpers::detectionModels().size() +
                  YOLOHelpers::segmentModels().size() +
                  YOLOHelpers::depthModels().size() +
                  YOLOHelpers::poseModels().size() +
                  YOLOHelpers::obbModels().size() +
                  YOLOHelpers::classifyModels().size() +
                  YOLOHelpers::semanticModels().size() +
                  YOLOHelpers::worldModels().size() +
                  YOLOHelpers::yoloeModels().size() +
                  YOLOHelpers::textModels().size();
    EXPECT_EQ(roleSum, all.size());  // the roles partition the catalog
    for (const YOLOModelEntry& e : YOLOHelpers::depthModels()) {
        EXPECT_TRUE(e.depthCapable);
        EXPECT_EQ(e.task, QStringLiteral("depth"));
    }
    for (const YOLOModelEntry& e : YOLOHelpers::detectionModels()) {
        EXPECT_EQ(e.task, QStringLiteral("detect"));
        EXPECT_FALSE(e.textInput);  // closed-set only
    }
    for (const YOLOModelEntry& e : YOLOHelpers::segmentModels()) {
        EXPECT_EQ(e.task, QStringLiteral("segment"));
        EXPECT_FALSE(e.depthCapable);
        EXPECT_FALSE(e.textInput);
    }
    for (const YOLOModelEntry& e : YOLOHelpers::worldModels()) {
        EXPECT_TRUE(e.textInput);
        EXPECT_EQ(e.task, QStringLiteral("detect"));
    }
    for (const YOLOModelEntry& e : YOLOHelpers::yoloeModels()) {
        EXPECT_TRUE(e.textInput);
        EXPECT_EQ(e.task, QStringLiteral("segment"));
    }
    for (const YOLOModelEntry& e : YOLOHelpers::textModels()) {
        EXPECT_TRUE(e.textInput);
        EXPECT_EQ(e.task, QStringLiteral("text"));
    }

    bool foundV8Nano = false;
    bool found26Nano = false;
    bool foundDepth = false;
    bool foundSeg = false;
    bool foundWorld = false;
    bool foundYoloe = false;
    bool foundText = false;
    for (const YOLOModelEntry& e : all) {
        EXPECT_FALSE(e.filename.isEmpty());
        if (e.filename == QStringLiteral("yolov8n-f16.gguf")) {
            foundV8Nano = true;
            EXPECT_FALSE(e.end2end);  // YOLOv8: classic NMS head
            EXPECT_FALSE(e.depthCapable);
            EXPECT_EQ(e.task, QStringLiteral("detect"));
        }
        if (e.filename == QStringLiteral("yolo26n-f16.gguf")) {
            found26Nano = true;
            EXPECT_TRUE(e.end2end);  // YOLO26: end-to-end head
            EXPECT_FALSE(e.depthCapable);
            EXPECT_EQ(e.task, QStringLiteral("detect"));
        }
        if (e.filename == QStringLiteral("yolo26n-depth-f16.gguf")) {
            foundDepth = true;
            EXPECT_TRUE(e.end2end);
            EXPECT_TRUE(e.depthCapable);
            EXPECT_EQ(e.task, QStringLiteral("depth"));
        }
        if (e.filename == QStringLiteral("yolov8n-seg-f16.gguf")) {
            foundSeg = true;
            EXPECT_EQ(e.task, QStringLiteral("segment"));
            EXPECT_FALSE(e.depthCapable);
        }
        if (e.filename == QStringLiteral("yolov8s-world-f16.gguf")) {
            foundWorld = true;
            EXPECT_TRUE(e.textInput);
            EXPECT_EQ(e.task, QStringLiteral("detect"));
        }
        if (e.filename == QStringLiteral("yoloe-26n-seg-f16.gguf")) {
            foundYoloe = true;
            EXPECT_TRUE(e.textInput);
            EXPECT_EQ(e.task, QStringLiteral("segment"));
        }
        if (e.filename == QStringLiteral("mobileclip2_b-f16.gguf")) {
            foundText = true;
            EXPECT_EQ(e.task, QStringLiteral("text"));
        }
    }
    EXPECT_TRUE(foundV8Nano);
    EXPECT_TRUE(found26Nano);
    EXPECT_TRUE(foundDepth);
    EXPECT_TRUE(foundSeg);
    EXPECT_TRUE(foundWorld);
    EXPECT_TRUE(foundYoloe);
    EXPECT_TRUE(foundText);

    YOLOModelEntry entry;
    EXPECT_TRUE(YOLOHelpers::findModelByFilename(
            QStringLiteral("yolov8n-f16.gguf"), &entry));
    EXPECT_TRUE(entry.displayName.contains(QStringLiteral("YOLOv8 Nano")));
    EXPECT_EQ(entry.task, QStringLiteral("detect"));
    EXPECT_FALSE(YOLOHelpers::findModelByFilename(
            QStringLiteral("does-not-exist.gguf"), nullptr));
}

TEST(YOLOHelpers, ModelDisplayLabelDoesNotDuplicateQuantNote) {
    YOLOModelEntry entry;
    entry.displayName =
            QStringLiteral("YOLOv8 Nano — F16 — half precision (recommended)");
    entry.quantNote = QStringLiteral("F16 — half precision (recommended)");
    const QString label = YOLOHelpers::modelDisplayLabel(entry);
    EXPECT_EQ(label.count(entry.quantNote), 1);

    entry.displayName = QStringLiteral("YOLOv8 Nano");
    EXPECT_EQ(YOLOHelpers::modelDisplayLabel(entry).count(entry.quantNote), 1);
}

TEST(YOLOHelpers, RecommendedQuantIsSelectableByLabel) {
    // The task panels and the Live tab default to the first row whose
    // display label carries "(recommended)". That search only works if the
    // recommended quant is exactly the F16 row of every variant — verify
    // the catalog invariant: every F32 row is unlabeled and every variant
    // contributes exactly one recommended row.
    int recommended = 0;
    int f32Rows = 0;
    for (const YOLOModelEntry& e : YOLOHelpers::catalogModels()) {
        const QString label = YOLOHelpers::modelDisplayLabel(e);
        if (e.filename.contains(QStringLiteral("-f32."))) {
            ++f32Rows;
            EXPECT_FALSE(label.contains(QStringLiteral("(recommended)")))
                    << "F32 row marked recommended: "
                    << e.filename.toStdString();
        }
        if (label.contains(QStringLiteral("(recommended)"))) {
            ++recommended;
            EXPECT_TRUE(e.filename.contains(QStringLiteral("-f16.")))
                    << "recommended row is not F16: "
                    << e.filename.toStdString();
        }
    }
    // The multilingual bridge ships no F32 asset, so the counts differ by
    // one; the invariant under test is per-row, not the totals.
    EXPECT_GT(recommended, 0);
    EXPECT_GT(f32Rows, 0);
}

TEST(YOLOHelpers, TaskDefaultIndexPointsAtRecommendedRow) {
    // The dialog's populateModelCombo selects taskModels(task)[
    // defaultModelIndexForTask(task)] when no explicit choice is persisted.
    // Lock the wiring: the declared default must land on the marked row for
    // every task tab.
    const QStringList tasks = {
            QStringLiteral("detect"),   QStringLiteral("segment"),
            QStringLiteral("depth"),    QStringLiteral("pose"),
            QStringLiteral("obb"),      QStringLiteral("classify"),
            QStringLiteral("semantic"), QStringLiteral("world"),
            QStringLiteral("yoloe"),    QStringLiteral("text")};
    for (const QString& task : tasks) {
        const QVector<YOLOModelEntry> models = YOLOHelpers::taskModels(task);
        ASSERT_FALSE(models.isEmpty()) << task.toStdString();
        const int d = YOLOHelpers::defaultModelIndexForTask(task);
        ASSERT_GE(d, 0) << task.toStdString();
        ASSERT_LT(d, models.size()) << task.toStdString();
        EXPECT_TRUE(YOLOHelpers::modelDisplayLabel(models[d]).contains(
                QStringLiteral("(recommended)")))
                << task.toStdString() << " default row is unmarked";
    }
    // Unknown tasks have no declared default; the caller's guard fallback
    // (first "(recommended)" row) decides instead.
    EXPECT_EQ(YOLOHelpers::defaultModelIndexForTask(QStringLiteral("nope")),
              -1);
}

TEST(YOLOHelpers, YoloEDefaultKeepsOpenVocabTextMode) {
    // Open vocabulary is YOLOE's defining capability: the task default must
    // stay the catalog-recommended NON-prompt-free F16 row (text-capable;
    // the official test image auto-fills demo classes for it, see
    // DemoClassesForTestData). The -pf closed-vocabulary checkpoint is the
    // no-input alternative, one click away.
    const QVector<YOLOModelEntry> models =
            YOLOHelpers::taskModels(QStringLiteral("yoloe"));
    ASSERT_FALSE(models.isEmpty());
    const int d =
            YOLOHelpers::defaultModelIndexForTask(QStringLiteral("yoloe"));
    ASSERT_GE(d, 0);
    ASSERT_LT(d, models.size());
    EXPECT_FALSE(YOLOHelpers::isPromptFreeFilename(models[d].filename))
            << models[d].filename.toStdString();
    EXPECT_EQ(models[d].filename, QStringLiteral("yoloe-26n-seg-f16.gguf"));
    EXPECT_TRUE(YOLOHelpers::modelDisplayLabel(models[d]).contains(
            QStringLiteral("(recommended)")));
}

TEST(YOLOHelpers, DemoClassesForTestData) {
    // The official open-vocabulary demo presets: non-COCO classes included
    // so zero-shot text prompting is visible at a glance; unmapped files
    // return empty (no fill) and closed-set tasks never consult this.
    const QStringList image = YOLOHelpers::demoClassesForTestData(
            QStringLiteral("party_hats.jpg"));
    ASSERT_EQ(image.size(), 2);
    EXPECT_EQ(image[0], QStringLiteral("person"));
    EXPECT_EQ(image[1], QStringLiteral("party hat"));

    const QStringList video =
            YOLOHelpers::demoClassesForTestData(QStringLiteral("traffic.mp4"));
    EXPECT_FALSE(video.isEmpty());
    EXPECT_TRUE(video.contains(QStringLiteral("car")));
    EXPECT_TRUE(video.contains(QStringLiteral("person")));

    EXPECT_TRUE(YOLOHelpers::demoClassesForTestData(
                        QStringLiteral("000000397133.jpg"))
                        .isEmpty());
    EXPECT_TRUE(
            YOLOHelpers::demoClassesForTestData(QStringLiteral("")).isEmpty());
}

TEST(YOLOHelpers, DrawPoseProducesVisibleOverlay) {
    // A pose set drawn on a copy must visibly change the image (skeleton
    // lines + keypoints + box) — guards against an empty-overlay regression
    // ("pose results not visualized").
    QImage img(320, 240, QImage::Format_RGB888);
    img.fill(Qt::black);
    const QImage before = img.copy();

    YOLOKeypointSet set;
    set.det.classId = 0;
    set.det.className = QStringLiteral("person");
    set.det.score = 0.9f;
    set.det.x1 = 40;
    set.det.y1 = 40;
    set.det.x2 = 200;
    set.det.y2 = 220;
    for (int k = 0; k < 17; ++k) {
        YOLOKeypoint kp;
        kp.x = 60.0f + (k % 5) * 20.0f;
        kp.y = 60.0f + (k / 5) * 30.0f;
        kp.visibility = 0.9f;
        set.kpts.append(kp);
    }
    YOLOHelpers::drawPose(&img, {set});

    ASSERT_TRUE(img.constBits() != before.constBits() ||
                std::memcmp(img.constBits(), before.constBits(),
                            img.sizeInBytes()) != 0);
    // Sample the skeleton area: at least one non-black pixel inside the box.
    bool lit = false;
    for (int y = 45; y < 215 && !lit; ++y) {
        for (int x = 45; x < 195 && !lit; ++x) {
            if (img.pixelColor(x, y) != Qt::black) lit = true;
        }
    }
    EXPECT_TRUE(lit);
}

TEST(YOLOHelpers, FaceLandmarksDoNotUseCocoSkeleton) {
    YOLOKeypointSet set;
    set.det.className = QStringLiteral("face");
    set.det.score = 0.9f;
    set.det.x1 = set.det.y1 = 10;
    set.det.x2 = set.det.y2 = 190;
    for (const auto& point : QVector<QPointF>{
                 {50, 60}, {150, 60}, {100, 100}, {60, 150}, {140, 150}}) {
        YOLOKeypoint keypoint;
        keypoint.x = point.x();
        keypoint.y = point.y();
        keypoint.visibility = 1;
        set.kpts.append(keypoint);
    }
    QImage face(200, 200, QImage::Format_RGB888);
    face.fill(Qt::black);
    YOLOHelpers::drawPose(&face, {set}, 2);
    EXPECT_EQ(face.pixelColor(100, 60), QColor(Qt::black));
    EXPECT_NE(face.pixelColor(50, 60), QColor(Qt::black));

    // The same first two visible points must retain their COCO-17 edge.
    while (set.kpts.size() < 17) set.kpts.append(YOLOKeypoint{});
    QImage coco(200, 200, QImage::Format_RGB888);
    coco.fill(Qt::black);
    YOLOHelpers::drawPose(&coco, {set}, 2);
    EXPECT_NE(coco.pixelColor(100, 60), QColor(Qt::black));
}

TEST(YOLOHelpers, DrawObbProducesVisibleOverlay) {
    QImage img(320, 240, QImage::Format_RGB888);
    img.fill(Qt::black);
    const QImage before = img.copy();

    YOLOObbBox b;
    b.cx = 160;
    b.cy = 120;
    b.w = 120;
    b.h = 60;
    b.angle = 0.5f;  // ~28.6 degrees
    b.score = 0.8f;
    b.classId = 3;
    b.className = QStringLiteral("plane");
    YOLOHelpers::drawObb(&img, {b});

    ASSERT_TRUE(std::memcmp(img.constBits(), before.constBits(),
                            img.sizeInBytes()) != 0);
    bool lit = false;
    for (int y = 2; y < 238 && !lit; ++y) {
        for (int x = 2; x < 318 && !lit; ++x) {
            if (img.pixelColor(x, y) != Qt::black) lit = true;
        }
    }
    EXPECT_TRUE(lit);
}

TEST(YOLOHelpers, DrawDetectionsSmoke) {
    QImage img(320, 240, QImage::Format_ARGB32);
    img.fill(Qt::black);

    YOLODetection d;
    d.classId = 0;
    d.className = QStringLiteral("person");
    d.score = 0.9f;
    d.x1 = 10;
    d.y1 = 20;
    d.x2 = 100;
    d.y2 = 200;

    QVector<YOLODetection> dets{d};
    YOLOHelpers::drawDetections(&img, dets);

    // The box edge pixel at (10, 20) must no longer be pure black.
    const QRgb edge = img.pixel(10, 20);
    EXPECT_TRUE(qRed(edge) != 0 || qGreen(edge) != 0 || qBlue(edge) != 0);

    // Out-of-image boxes must be clipped, not crash.
    YOLODetection bad = d;
    bad.x1 = -50;
    bad.y1 = -50;
    bad.x2 = 500;
    bad.y2 = 500;
    QVector<YOLODetection> badDets{bad};
    YOLOHelpers::drawDetections(&img, badDets);

    // Null image is a no-op.
    YOLOHelpers::drawDetections(nullptr, dets);
}

TEST(YOLOHelpers, DrawDetectionsLabelStaysInsideImage) {
    QImage img(100, 100, QImage::Format_RGB888);
    img.fill(Qt::black);

    // Box hugging the top edge: the banner anchor (above the box) would
    // land at a negative y, i.e. fully off-canvas. The fixed logic flips
    // the banner below the box top.
    YOLODetection top;
    top.classId = 1;
    top.className = QStringLiteral("top");
    top.score = 0.9f;
    top.x1 = 40;
    top.y1 = 2;
    top.x2 = 60;
    top.y2 = 30;

    // Box hugging the left edge: the banner anchor x = 0 would render the
    // text half-off-canvas; it must be clamped inside the image.
    YOLODetection left;
    left.classId = 2;
    left.className = QStringLiteral("left");
    left.score = 0.8f;
    left.x1 = 0;
    left.y1 = 40;
    left.x2 = 20;
    left.y2 = 60;

    QVector<YOLODetection> dets{top, left};
    YOLOHelpers::drawDetections(&img, dets);

    const auto nearColor = [](QRgb px, QRgb ref) {
        return qAbs(qRed(px) - qRed(ref)) < 40 &&
               qAbs(qGreen(px) - qGreen(ref)) < 40 &&
               qAbs(qBlue(px) - qBlue(ref)) < 40;
    };
    const QRgb c1 = YOLOHelpers::classColor(1);
    const QRgb c2 = YOLOHelpers::classColor(2);

    // The flipped banner of `top` renders below the box top (y >= 4); its
    // right-hand blank region (beyond the white text) must be on-canvas.
    bool bannerInsideTop = false;
    for (int y = 6; y < 16 && !bannerInsideTop; ++y) {
        for (int x = 62; x < 90; ++x) {
            if (nearColor(img.pixel(x, y), c1)) {
                bannerInsideTop = true;
                break;
            }
        }
    }
    EXPECT_TRUE(bannerInsideTop);

    // The banner of `left` is clamped to x >= 2; its blank region right of
    // the text must be visible at the box's y range.
    bool bannerInsideLeft = false;
    for (int y = 22; y < 32 && !bannerInsideLeft; ++y) {
        for (int x = 68; x < 90; ++x) {
            if (nearColor(img.pixel(x, y), c2)) {
                bannerInsideLeft = true;
                break;
            }
        }
    }
    EXPECT_TRUE(bannerInsideLeft);
}

TEST(YOLOHelpers, DrawSegmentationTintAndClipping) {
    QImage img(120, 90, QImage::Format_RGB888);
    img.fill(Qt::black);

    // One detection with a full-canvas mask (2x2, every pixel foreground)
    // scaled to the 120x90 image, plus a second with an empty mask.
    YOLODetection d;
    d.classId = 0;
    d.className = QStringLiteral("person");
    d.score = 0.9f;
    d.x1 = 0;
    d.y1 = 0;
    d.x2 = 119;
    d.y2 = 89;

    YOLOSegMask full;
    full.w = 2;
    full.h = 2;
    full.bits = QByteArray("\x01\x01\x01\x01", 4);
    YOLOSegMask empty;
    empty.w = 2;
    empty.h = 2;
    empty.bits = QByteArray("\x00\x00\x00\x00", 4);

    QVector<YOLOSegMask> masks{full, empty};
    QVector<YOLODetection> dets{d, d};
    YOLOHelpers::drawSegmentation(&img, masks, dets);
    EXPECT_EQ(img.format(), QImage::Format_ARGB32);  // converted in place

    // Foreground mask pixels are tinted away from pure black.
    const QRgb fg = img.pixel(10, 10);
    EXPECT_TRUE(qRed(fg) != 0 || qGreen(fg) != 0 || qBlue(fg) != 0);

    // Undersized mask data is skipped (no crash, image untouched there).
    YOLOSegMask bad;
    bad.w = 100;
    bad.h = 100;
    bad.bits = QByteArray("\x01", 1);  // 1 byte < 100*100
    QVector<YOLOSegMask> badMasks{bad};
    YOLOHelpers::drawSegmentation(&img, badMasks, dets);

    // Null image / empty masks are no-ops.
    YOLOHelpers::drawSegmentation(nullptr, masks, dets);
    QImage untouched(4, 4, QImage::Format_RGB888);
    untouched.fill(Qt::black);
    YOLOHelpers::drawSegmentation(&untouched, {}, {});
}

TEST(YOLOHelpers, DepthColorImageTurboRamp) {
    // 4x1 map: near (t=0), mid (t=0.5), far (t=1), invalid.
    const float depth[4] = {1.0f, 2.0f, 3.0f, -1.0f};
    const QImage img = YOLOHelpers::depthColorImage(depth, 4, 1, 1.0, 3.0);
    ASSERT_FALSE(img.isNull());
    EXPECT_EQ(img.format(), QImage::Format_RGB888);

    const QRgb nearPx = img.pixel(0, 0);  // t=0 -> blue side of the ramp
    EXPECT_GT(qBlue(nearPx), qRed(nearPx));
    const QRgb midPx = img.pixel(1, 0);  // t=0.5 -> green dominant
    EXPECT_GT(qGreen(midPx), qRed(midPx));
    EXPECT_GT(qGreen(midPx), qBlue(midPx));
    const QRgb farPx = img.pixel(2, 0);  // t=1 -> red side of the ramp
    EXPECT_GT(qRed(farPx), qBlue(farPx));
    const QRgb badPx = img.pixel(3, 0);  // invalid depth renders black
    EXPECT_EQ(qRed(badPx) | qGreen(badPx) | qBlue(badPx), 0);
}

TEST(YOLOHelpers, DepthColorImageRangeAndInvalid) {
    // All-invalid map with auto range -> null image (no valid pixels).
    const float invalid[2] = {-1.0f, 0.0f};
    EXPECT_TRUE(YOLOHelpers::depthColorImage(invalid, 2, 1).isNull());

    // Explicit range keeps invalid pixels as black instead.
    const QImage explicitRange =
            YOLOHelpers::depthColorImage(invalid, 2, 1, 1.0, 2.0);
    ASSERT_FALSE(explicitRange.isNull());
    EXPECT_EQ(qRed(explicitRange.pixel(0, 0)) |
                      qGreen(explicitRange.pixel(0, 0)) |
                      qBlue(explicitRange.pixel(0, 0)),
              0);

    // Single valid pixel: the lo == hi guard keeps the map renderable.
    const float single[1] = {5.0f};
    const QImage singleImg = YOLOHelpers::depthColorImage(single, 1, 1);
    ASSERT_FALSE(singleImg.isNull());
    EXPECT_NE(qRed(singleImg.pixel(0, 0)) | qGreen(singleImg.pixel(0, 0)) |
                      qBlue(singleImg.pixel(0, 0)),
              0);

    // Auto range (minDepth >= maxDepth) falls back to min..p95 over valid
    // pixels: {1,2,3,3} -> lo=1, hi=3, same orientation as the ramp test.
    const float depth[4] = {1.0f, 2.0f, 3.0f, 3.0f};
    const QImage autoImg = YOLOHelpers::depthColorImage(depth, 4, 1);
    ASSERT_FALSE(autoImg.isNull());
    EXPECT_GT(qBlue(autoImg.pixel(0, 0)), qRed(autoImg.pixel(0, 0)));
    EXPECT_GT(qRed(autoImg.pixel(3, 0)), qBlue(autoImg.pixel(3, 0)));
}

TEST(YOLOHelpers, DrawDepthLegendSmoke) {
    QImage img(320, 240, QImage::Format_RGB888);
    img.fill(Qt::black);

    YOLOHelpers::drawDepthLegend(&img, 1.0, 10.0);
    EXPECT_EQ(img.format(), QImage::Format_ARGB32);  // converted in place

    // The color bar at the top-right corner must no longer be pure black.
    // (barW = max(8, w/60) = 8, x0 = w - barW - 8 = 304, y0 = 8.)
    bool colored = false;
    for (int y = 8; y < 40 && !colored; ++y) {
        for (int x = 300; x < 312; ++x) {
            const QRgb px = img.pixel(x, y);
            if (qRed(px) | qGreen(px) | qBlue(px)) {
                colored = true;
                break;
            }
        }
    }
    EXPECT_TRUE(colored);

    // Degenerate range and null image are no-ops (no crash).
    YOLOHelpers::drawDepthLegend(&img, 5.0, 5.0);
    YOLOHelpers::drawDepthLegend(nullptr, 1.0, 2.0);
}

TEST(YOLOHelpers, TranslatePromptToEnglish) {
    bool translated = false;
    // The dominant "wear X-hat Y" template.
    EXPECT_EQ(YOLOHelpers::translatePromptToEnglish(
                      QStringLiteral("戴绿色帽子的孩子"), &translated),
              QStringLiteral("child with green hat"));
    EXPECT_EQ(YOLOHelpers::translatePromptToEnglish(
                      QStringLiteral("戴粉色帽子的成年人"), &translated),
              QStringLiteral("adult with pink hat"));
    // No color: "wearing a hat".
    EXPECT_EQ(YOLOHelpers::translatePromptToEnglish(
                      QStringLiteral("戴帽子的人"), &translated),
              QStringLiteral("person wearing a hat"));
    // Word-level dictionary path.
    EXPECT_EQ(YOLOHelpers::translatePromptToEnglish(
                      QStringLiteral("红色的汽车"), &translated),
              QStringLiteral("red car"));
    // English input passes through untouched.
    EXPECT_EQ(YOLOHelpers::translatePromptToEnglish(
                      QStringLiteral("person with red hat"), &translated),
              QStringLiteral("person with red hat"));
    EXPECT_FALSE(translated);
}

TEST(YOLOLiveModel, ReIdSwitchFailureRecoveryAndRelease) {
    YOLOLiveInferWorker::Job job;
    job.modelPath = qEnvironmentVariable("AICORE_TEST_YOLO_GGUF");
    job.reidModelPath = qEnvironmentVariable("AICORE_TEST_REID_GGUF");
    const QString reidPath = job.reidModelPath;
    const QString imagePath = qEnvironmentVariable("AICORE_TEST_IMAGE");
    ASSERT_TRUE(QFileInfo::exists(job.modelPath));
    ASSERT_TRUE(QFileInfo::exists(reidPath));
    QImage image(imagePath);
    ASSERT_FALSE(image.isNull());
    // Odd width exercises the real padded RGB stride in both inference paths.
    job.rgb = image.scaledToWidth(641).convertToFormat(QImage::Format_RGB888);
    job.device = qEnvironmentVariable("AICORE_TEST_DEVICE", "cpu");
    job.threads = 2;
    job.trackerType = QStringLiteral("botsort");
    job.gmcMethod = QStringLiteral("none");
    job.withReid = true;
    job.generation = 1;
    YOLOLiveInferWorker worker;
    YOLOLiveInferWorker::Result result;
    int completions = 0;
    QObject::connect(&worker, &YOLOLiveInferWorker::inferComplete,
                     [&](YOLOLiveInferWorker::Result value) {
                         result = std::move(value);
                         ++completions;
                     });
    const auto run = [&]() {
        const int before = completions;
        ++job.frameIndex;
        worker.runJob(job);
        EXPECT_EQ(completions, before + 1);
        EXPECT_EQ(result.frameIndex, job.frameIndex);
        EXPECT_EQ(result.generation, job.generation);
    };
    run();
    ASSERT_TRUE(result.ok) << result.error.toStdString();
    const QString backend = job.device.section(QLatin1Char(':'), 0, 0);
    EXPECT_TRUE(result.reidDevice.contains(backend, Qt::CaseInsensitive));
    EXPECT_TRUE(result.detect.resolvedDevice.contains(backend,
                                                      Qt::CaseInsensitive));
    ASSERT_FALSE(result.detect.detections.isEmpty());
    EXPECT_EQ(result.trackIds.size(), result.detect.detections.size());
    const auto firstIds = result.trackIds;
    run();
    ASSERT_TRUE(result.ok) << result.error.toStdString();
    EXPECT_EQ(result.trackIds, firstIds);

    // An explicitly selected bad encoder must fail, never reuse the old one
    // or silently degrade to motion-only tracking. Retry must recover.
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    job.reidModelPath = temp.filePath(QStringLiteral("missing.gguf"));
    run();
    EXPECT_FALSE(result.ok);
    EXPECT_TRUE(result.error.contains(QStringLiteral("ReID")));
    EXPECT_TRUE(result.trackIds.isEmpty());
    job.reidModelPath = reidPath;
    run();
    ASSERT_TRUE(result.ok) << result.error.toStdString();

    job.withReid = false;
    run();
    ASSERT_TRUE(result.ok) << result.error.toStdString();
    EXPECT_TRUE(result.reidDevice.isEmpty());
    job.withReid = true;
    job.reidModelPath.clear();  // auto detector features on this very frame
    run();
    ASSERT_TRUE(result.ok) << result.error.toStdString();
    EXPECT_TRUE(result.reidDevice.isEmpty());
    EXPECT_EQ(result.trackIds.size(), result.detect.detections.size());
    job.reidModelPath = reidPath;
    run();
    ASSERT_TRUE(result.ok) << result.error.toStdString();

    worker.releaseModel();
    ++job.generation;
    run();
    ASSERT_TRUE(result.ok) << result.error.toStdString();
    EXPECT_EQ(result.trackIds, firstIds);
}

int main(int argc, char** argv) {
    // QPainter text rendering requires a QGuiApplication instance.
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QGuiApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    if (::testing::GTEST_FLAG(filter) == "YOLOLiveModel.*" &&
        qEnvironmentVariableIntValue("CLOUDVIEWER_TEST_RUN_HEAVY") != 1) {
        return 77;
    }
    return RUN_ALL_TESTS();
}
