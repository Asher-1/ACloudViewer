// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Pure contract of the WeVisOne-VL panel: upstream task table, prompt
// handling, catalog partners and the typed-result mapping. Loads no weights;
// the answer strings below are verbatim outputs of the published 2b q8_0 set.

#include <aicore/asset_digests.h>
#include <aicore/wevisone_capi.h>
#include <gtest/gtest.h>

#include "AnnotationCanvas.h"
#include "AnnotationWorker.h"
#include "WeVisOneLabeling.h"

namespace {

aicore_wevisone_result_item item(
        int kind, float x1, float y1, float x2, float y2, const char* label) {
    aicore_wevisone_result_item value{};
    value.struct_size = sizeof(value);
    value.x1 = x1;
    value.y1 = y1;
    value.x2 = x2;
    value.y2 = y2;
    value.kind = kind;
    value.label = label;
    return value;
}

QString partnerFilename(const char* vlm, aicore_wevisone_model_role role) {
    const auto* entry = WeVisOneLabeling::partner(vlm, role);
    return entry && entry->filename ? QString::fromUtf8(entry->filename)
                                    : QString();
}

// Verbatim answer of wevisone-detection-2b-q8_0 on the livingroom demo.
const char* kDetectionAnswer =
        "<ref>sofa</ref><box><30><454><964><876></box>, "
        "<ref>pillow</ref><box><100><459><301><589>,<108><545><333><688>,"
        "<629><528><809><666>,<724><464><924><664></box>, "
        "<ref>lamp</ref><box><29><133><122><571></box>";

}  // namespace

TEST(WeVisOneLabeling, ListsUpstreamTasksInPanelOrder) {
    // Task table of examples/vision_foundation/wevisone_vl/README.md; Box
    // Matting has no local inference contract.
    const QStringList expected{
            QStringLiteral("detection"),     QStringLiteral("referring"),
            QStringLiteral("point"),         QStringLiteral("count_box"),
            QStringLiteral("count_point"),   QStringLiteral("ocr"),
            QStringLiteral("ocr_grounding"), QStringLiteral("segmentation"),
            QStringLiteral("matting"),       QStringLiteral("visual_prompt"),
            QStringLiteral("freeform")};
    EXPECT_EQ(WeVisOneLabeling::taskIds(), expected);
    for (const QString& taskId : expected) {
        const QString modelTask = WeVisOneLabeling::modelTask(taskId);
        EXPECT_TRUE(modelTask.startsWith(WeVisOneLabeling::prefix()));
        EXPECT_EQ(WeVisOneLabeling::subTask(modelTask), taskId);
    }
    EXPECT_TRUE(WeVisOneLabeling::subTask(QStringLiteral("yoloe")).isEmpty());
}

TEST(WeVisOneLabeling, DetectionSplitsClassesOnUpstreamSeparators) {
    // "comma, period or newline separated" class list, one category per
    // line for the model; blanks are dropped.
    const QByteArray query = WeVisOneLabeling::query(
            QStringLiteral("detection"), " sofa, pillow. lamp\nbook ");
    EXPECT_EQ(query, QByteArray("sofa\npillow\nlamp\nbook"));
    EXPECT_EQ(WeVisOneLabeling::query(QStringLiteral("detection"), ",,a."),
              QByteArray("a"));
    EXPECT_TRUE(WeVisOneLabeling::query(QStringLiteral("detection"), "  ")
                        .isEmpty());
}

TEST(WeVisOneLabeling, OtherTasksKeepThePromptVerbatim) {
    // Upstream strips the trailing period for other remote models only; a
    // WeVisOne-VL referring expression keeps it.
    EXPECT_EQ(WeVisOneLabeling::query(
                      QStringLiteral("referring"),
                      QStringLiteral("  the red cup, on the left. ")),
              QByteArray("the red cup, on the left."));
    EXPECT_EQ(WeVisOneLabeling::query(QStringLiteral("ocr"),
                                      QStringLiteral("ignored")),
              QByteArray("ignored"));
}

TEST(WeVisOneLabeling, PromptRequirementsFollowTheUpstreamTable) {
    for (const QString& taskId : WeVisOneLabeling::taskIds()) {
        const bool noText = taskId == QStringLiteral("ocr") ||
                            taskId == QStringLiteral("freeform") ||
                            taskId == QStringLiteral("visual_prompt");
        EXPECT_EQ(WeVisOneLabeling::needsText(taskId), !noText)
                << taskId.toUtf8().constData();
        EXPECT_EQ(WeVisOneLabeling::usesReferenceBoxes(taskId),
                  taskId == QStringLiteral("visual_prompt"))
                << taskId.toUtf8().constData();
        const bool described = taskId == QStringLiteral("count_box") ||
                               taskId == QStringLiteral("count_point") ||
                               taskId == QStringLiteral("freeform");
        EXPECT_EQ(WeVisOneLabeling::hasDescription(taskId), described)
                << taskId.toUtf8().constData();
    }
}

TEST(WeVisOneLabeling, PartnersComeFromTheCatalogOfTheSameFamily) {
    EXPECT_EQ(partnerFilename("wevisone-vlm-2b-q8_0.gguf",
                              AICORE_WEVISONE_ROLE_MMPROJ),
              QStringLiteral("mmproj-wevisone-vlm-2b-f16.gguf"));
    EXPECT_EQ(partnerFilename("wevisone-vlm-2b-q4_K_M.gguf",
                              AICORE_WEVISONE_ROLE_DECODER),
              QStringLiteral("wevisone-mask-decoder-2b-f32.gguf"));
    EXPECT_EQ(partnerFilename("wevisone-vlm-4b-f16.gguf",
                              AICORE_WEVISONE_ROLE_MMPROJ),
              QStringLiteral("mmproj-wevisone-vlm-4b-f16.gguf"));
    EXPECT_EQ(partnerFilename("wevisone-vlm-4b-q8_0.gguf",
                              AICORE_WEVISONE_ROLE_DECODER),
              QStringLiteral("wevisone-mask-decoder-4b-f32.gguf"));
    EXPECT_EQ(partnerFilename("yolov8n-q8_0.gguf", AICORE_WEVISONE_ROLE_MMPROJ),
              QString());
    EXPECT_EQ(partnerFilename(nullptr, AICORE_WEVISONE_ROLE_DECODER),
              QString());
    // Every partner carries the URL and digest the plugin download path
    // consumes from the catalog.
    for (const char* vlm :
         {"wevisone-vlm-2b-f16.gguf", "wevisone-vlm-4b-q4_K_M.gguf"}) {
        for (const auto role :
             {AICORE_WEVISONE_ROLE_MMPROJ, AICORE_WEVISONE_ROLE_DECODER}) {
            const auto* entry = WeVisOneLabeling::partner(vlm, role);
            ASSERT_NE(entry, nullptr) << vlm;
            EXPECT_NE(entry->download_url, nullptr) << vlm;
            EXPECT_STREQ(entry->sha256,
                         aicore::AssetDigestForFile(entry->filename))
                    << vlm;
        }
    }
}

TEST(WeVisOneLabeling, MapsTypedItemsToShapes) {
    const AnnotationShape sofa = WeVisOneLabeling::shapeFor(
            item(AICORE_WEVISONE_RESULT_ITEM_BOX, 19.2f, 290.56f, 616.96f,
                 560.64f, "sofa"),
            QStringLiteral("fallback"));
    EXPECT_EQ(sofa.type, QStringLiteral("rectangle"));
    EXPECT_EQ(sofa.label, QStringLiteral("sofa"));
    EXPECT_EQ(sofa.points.size(), 4);
    EXPECT_EQ(sofa.points.first(), QPointF(19.2f, 290.56f));
    EXPECT_EQ(sofa.points.at(2), QPointF(616.96f, 560.64f));
    EXPECT_TRUE(sofa.mask.isNull());

    // A pointing item carries the degenerate [x, y, x, y] box.
    const AnnotationShape tip = WeVisOneLabeling::shapeFor(
            item(AICORE_WEVISONE_RESULT_ITEM_POINT, 5.0f, 7.0f, 5.0f, 7.0f, ""),
            QStringLiteral("fallback"));
    EXPECT_EQ(tip.type, QStringLiteral("point"));
    EXPECT_EQ(tip.points, QVector<QPointF>{QPointF(5.0f, 7.0f)});
    EXPECT_EQ(tip.label, QStringLiteral("fallback"));

    const AnnotationShape nullLabel = WeVisOneLabeling::shapeFor(
            item(AICORE_WEVISONE_RESULT_ITEM_BOX, 0, 0, 1, 1, nullptr),
            QStringLiteral("person"));
    EXPECT_EQ(nullLabel.label, QStringLiteral("person"));
}

TEST(WeVisOneLabeling, StripsCoordinateTokensFromDescriptions) {
    // Freeform answers keep the reference text and drop every coordinate
    // block, marker and leftover tag.
    EXPECT_EQ(WeVisOneLabeling::descriptionText(
                      QString::fromUtf8(kDetectionAnswer)),
              QStringLiteral("sofa, pillow, lamp"));
    EXPECT_EQ(WeVisOneLabeling::descriptionText(
                      QStringLiteral("There are <ref>3</ref> cats<point>[[5, "
                                     "5]]</point> here")),
              QStringLiteral("There are 3 cats here"));
    EXPECT_EQ(WeVisOneLabeling::descriptionText(
                      QStringLiteral("<ref>person</ref><box><9><71><750>"
                                     "<1000><OBJ></box>")),
              QStringLiteral("person"));
    EXPECT_EQ(WeVisOneLabeling::descriptionText(
                      QStringLiteral("  A plain answer. ")),
              QStringLiteral("A plain answer."));
    EXPECT_TRUE(WeVisOneLabeling::descriptionText(QString()).isEmpty());
    EXPECT_EQ(WeVisOneLabeling::descriptionText(
                      QStringLiteral("an <b>unclosed tag")),
              QStringLiteral("an unclosed tag"));
}

TEST(WeVisOnePanel, WidgetMembershipFollowsTheUpstreamMetaWidgets) {
    // toggle_preserve_existing_annotations: the YOLO family, RF-DETR, SAM 3,
    // SCRFD, the remote server and its local WeVisOne-VL path.
    for (const char* task :
         {"detect", "segment", "pose", "world", "yoloe", "dfine-detect",
          "dfine-segment", "dfine-obb", "rfdetr-detect", "rfdetr-segment",
          "sam3-pvs", "facedetect", "remote-server", "wevisone-detection"})
        EXPECT_TRUE(annotationHasReplaceToggle(QString::fromLatin1(task)))
                << task;
    // SAM/SAM-HQ/SAM2 share the SAM task but always append upstream.
    EXPECT_TRUE(annotationHasReplaceToggle(QStringLiteral("sam3-pvs"),
                                           QStringLiteral("sam3-q8_0.gguf")));
    for (const char* filename :
         {"sam_vit_b_q8_0.gguf", "sam_hq_vit_b_q8_0.gguf",
          "sam2.1_hiera_tiny_q8_0.gguf"})
        EXPECT_FALSE(annotationHasReplaceToggle(QStringLiteral("sam3-pvs"),
                                                QString::fromLatin1(filename)))
                << filename;
    // Attribute and OCR replace unconditionally; the remaining tasks append.
    for (const char* task :
         {"attribute", "ocr", "rmbg", "gkd", "ram", "relate"})
        EXPECT_FALSE(annotationHasReplaceToggle(QString::fromLatin1(task)))
                << task;
    // mask_fineness_slider: SAM 3, RF-DETR segmentation and the remote
    // server only (YOLOE declares neither slider nor contour refinement).
    for (const char* task :
         {"sam3-pvs", "grounding-sam", "grounding-sam2", "rfdetr-segment",
          "remote-server", "wevisone-matting"})
        EXPECT_TRUE(annotationHasMaskFineness(QString::fromLatin1(task)))
                << task;
    for (const char* task :
         {"yoloe", "detect", "segment", "rfdetr-detect", "facedetect"})
        EXPECT_FALSE(annotationHasMaskFineness(QString::fromLatin1(task)))
                << task;
}

// Upstream 1b820ca2 test cases: only an exactly axis-aligned quad is a
// rectangle; a tilted or diamond quad keeps four distinct corners.
TEST(AnnotationWorker, OcrQuadIsRectangleOnlyWhenAxisAligned) {
    const QPoint aligned[4] = {QPoint(10, 10), QPoint(110, 10), QPoint(110, 30),
                               QPoint(10, 30)};
    EXPECT_TRUE(annotationQuadIsAxisAligned(aligned));
    const QPoint tilted[4] = {QPoint(100, 100), QPoint(300, 60),
                              QPoint(310, 110), QPoint(110, 150)};
    const QPoint almostAligned[4] = {QPoint(100, 100), QPoint(300, 60),
                                     QPoint(310, 111), QPoint(110, 150)};
    const QPoint sheared[4] = {QPoint(10, 10), QPoint(110, 10), QPoint(130, 30),
                               QPoint(30, 30)};
    const QPoint diamond[4] = {QPoint(100, 100), QPoint(200, 50),
                               QPoint(225, 100), QPoint(125, 150)};
    for (const auto* quad : {&tilted, &almostAligned, &sheared, &diamond})
        EXPECT_FALSE(annotationQuadIsAxisAligned(*quad));
    // The predicate is corner-order specific (top, right, bottom, left
    // edges) and exact: one pixel off on the closing edge is not a rectangle.
    const QPoint closingEdgeOff[4] = {QPoint(10, 10), QPoint(110, 10),
                                      QPoint(110, 30), QPoint(11, 30)};
    EXPECT_FALSE(annotationQuadIsAxisAligned(closingEdgeOff));
    const QPoint verticalFirst[4] = {QPoint(110, 10), QPoint(110, 30),
                                     QPoint(10, 30), QPoint(10, 10)};
    EXPECT_FALSE(annotationQuadIsAxisAligned(verticalFirst));
}
