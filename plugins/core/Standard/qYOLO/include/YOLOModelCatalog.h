// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QByteArray>
#include <QImage>
#include <QMetaType>
#include <QString>
#include <QStringList>
#include <QVector>
#include <cstdint>

/** One typed detection (shared by detect/segment/pose accessors). */
struct YOLODetection {
    uint32_t classId = 0;
    QString className;
    float score = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
};

/** COCO-17 keypoint in source-image pixels. */
struct YOLOKeypoint {
    float x = 0.0f;
    float y = 0.0f;
    float visibility = 1.0f;
};

/** One pose detection: box + decoded keypoints. */
struct YOLOKeypointSet {
    YOLODetection det;
    QVector<YOLOKeypoint> kpts;
};

/** Oriented box in source-image pixels (angle radians, unrotated w/h). */
struct YOLOObbBox {
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float angle = 0.0f;  // radians
    float score = 0.0f;
    uint32_t classId = 0;
    QString className;
};

/** One classification entry (softmax probability). */
struct YOLOClassProb {
    uint32_t classId = 0;
    QString className;
    float prob = 0.0f;
};

/** Depth statistics parsed from aicore_yolo_last_depth_json. */
struct YOLODepthStats {
    int width = 0;          // depth map (= original image) width
    int height = 0;         // depth map (= original image) height
    double minDepth = 0.0;  // meters, over valid pixels
    double maxDepth = 0.0;
    double meanDepth = 0.0;
    double p95Depth = 0.0;  // robust far bound for colorization
    long long validPixels = 0;
};

/** Binary instance mask of one segmented detection (source-image pixels,
 *  full image size, one byte per pixel: 0 = background, 1 = foreground).
 *  AICore remaps masks from the letterbox canvas to the original image
 *  space, so they align 1:1 with the detection boxes. */
struct YOLOSegMask {
    QByteArray bits;  // w * h bytes
    int w = 0;
    int h = 0;
};

/** Result envelope of one YOLO detect inference. */
struct YOLORunResult {
    QString imagePath;
    QString imageName;
    QImage annotatedImage;
    QVector<YOLODetection> detections;
    QVector<YOLOSegMask> masks;  // valid when the model task is "segment"
    QString task;                // "detect" | "segment" | "pose" | "obb" |
                                 // "semantic" | "classify" (world/yoloe map
                                 // to detect/segment)
    double runtimeMs = 0.0;
    int totalDetected = 0;
    QString modelVariant;
    int imageSize = 0;
    int numClasses = 0;
    bool end2end = false;
    QString resolvedDevice;
    QString modelPath;
    QByteArray resultJson;

    // ---- pose results (task == "pose") ----
    QVector<YOLOKeypointSet> keypointSets;
    int kptCount = 0;  // keypoints per set (17 for the COCO models)
    // ---- obb results (task == "obb") ----
    QVector<YOLOObbBox> obbBoxes;
    // ---- classify results (task == "classify") ----
    QVector<YOLOClassProb> classifications;  // full softmax table
    // ---- semantic results (task == "semantic") ----
    QByteArray semanticClassMap;  // width*height bytes, one class id/pixel
    int semanticWidth = 0;
    int semanticHeight = 0;
    int semanticNumClasses = 0;
};

/** Result envelope of one YOLO depth inference (typed float map + stats). */
struct YOLODepthResult {
    QString imagePath;
    QString imageName;
    QImage annotatedImage;    // turbo colorized depth
    QVector<float> depthMap;  // row-major, width * height floats (meters)
    int width = 0;
    int height = 0;
    YOLODepthStats stats;
    double runtimeMs = 0.0;
    QString modelVariant;
    int imageSize = 0;
    QString resolvedDevice;
    QString modelPath;
    QByteArray resultJson;  // last_depth_json stats envelope
};

Q_DECLARE_METATYPE(YOLORunResult)
Q_DECLARE_METATYPE(YOLODepthResult)

/** Catalog entry mirroring aicore_yolo_model_entry. */
struct YOLOModelEntry {
    QString filename;
    QString downloadUrl;
    QString displayName;
    QString quantNote;
    QString licenseNote;
    // GGUF task: "detect" | "segment" | "depth" | "pose" | "obb" |
    // "semantic" | "classify" | "text". The model combo of each task tab is
    // filtered on this field (plus textInput for the open-vocabulary
    // families), so a detect tab never offers a segment model and the
    // world/yoloe tabs never offer closed-set models.
    QString task;
    bool depthCapable = false;
    bool end2end = false;
    bool textInput = false;  // YOLO-World / YOLOE / text towers
};

namespace YOLOHelpers {

/** Enumerate the published catalog from AICore. */
QVector<YOLOModelEntry> catalogModels();
/** All pure object-detection catalog entries (closed-set, task ==
 *  "detect"). */
QVector<YOLOModelEntry> detectionModels();
/** All instance-segmentation catalog entries (closed-set, task ==
 *  "segment"). */
QVector<YOLOModelEntry> segmentModels();
/** All metric-depth catalog entries (task == "depth"). */
QVector<YOLOModelEntry> depthModels();
/** All keypoint-pose entries (task == "pose"). */
QVector<YOLOModelEntry> poseModels();
/** All oriented-box entries (task == "obb"). */
QVector<YOLOModelEntry> obbModels();
/** All classification entries (task == "classify"). */
QVector<YOLOModelEntry> classifyModels();
/** All semantic-segmentation entries (task == "semantic"). */
QVector<YOLOModelEntry> semanticModels();
/** YOLO-World open-vocabulary detectors (CLIP text tower). */
QVector<YOLOModelEntry> worldModels();
/** YOLOE open-vocabulary segmenters (MobileCLIP text tower). */
QVector<YOLOModelEntry> yoloeModels();
/** Text-encoder towers (CLIP ViT-B/32, MobileCLIP2-B). */
QVector<YOLOModelEntry> textModels();
/** Filter the full catalog on a tab task id ("detect"|"segment"|"depth"|
 *  "pose"|"obb"|"classify"|"semantic"|"world"|"yoloe"|"text"). */
QVector<YOLOModelEntry> taskModels(const QString& task);
/** Index (within taskModels(task)) of the catalog-declared default row for
 *  the task's role view (aicore_yolo_model_default_index); -1 when AICore
 *  is not available or the task is unknown. */
int defaultModelIndexForTask(const QString& task);
/** Default text-encoder GGUF filename of an open-vocabulary family
 *  ("world" -> CLIP ViT-B/32, "yoloe" -> MobileCLIP2-B). Shared by the
 *  dialog's text-model combo and the -YOLO_PREDICT batch command. */
QString defaultTextModelForTask(const QString& task);
/** Open-vocabulary family of a catalog filename: "world", "yoloe" or empty
 *  for closed-set / unknown models. */
QString openVocabularyFamily(const QString& filename);
/** Lookup by GGUF filename; returns false when unknown. */
bool findModelByFilename(const QString& filename, YOLOModelEntry* out);

/** Model cache directory for qYOLO (aicore_yolo_model_cache_dir). */
QString modelCacheDir();

/** Build the user-facing catalog label without duplicating a quantization
 *  note that is already part of displayName. */
QString modelDisplayLabel(const YOLOModelEntry& entry);

/** Parse the AICore YOLO detect JSON envelope into a run result. Returns
 *  true on success; the detections array may be empty (no objects). */
bool parseDetectionsJson(const QByteArray& json, YOLORunResult* out);

/** Parse the aicore_yolo_last_depth_json statistics envelope. */
bool parseDepthStatsJson(const QByteArray& json, YOLODepthStats* out);

/** Official ultralytics Annotator default line width for an image of the
 *  given size: max(round(sum(shape) / 2 * 0.003), 2) — the numpy sum
 *  includes the 3 color channels (kept for exact parity). Shared by the
 *  capture rendering and the live preview overlay. */
int officialAnnotatorLineWidth(int imageWidth, int imageHeight);

/** Qt label font pixel size matching the official cv2 text metrics:
 *  fontScale = lineWidth / 3 with Hershey glyph height ~ 22 px per unit. */
int officialAnnotatorFontPixelSize(int lineWidth);

/** Draw bounding boxes + class/score labels onto the image. Pure pixel
 *  logic — unit tested without AICore. trackIds (when non-empty) is
 *  index-aligned with detections and prefixes each label with the
 *  official "id:<n>" plot format; entries <= 0 (untracked) render
 *  without an id prefix. thickness <= 0 selects the official Annotator
 *  default for the image size (officialAnnotatorLineWidth). */
void drawDetections(QImage* image,
                    const QVector<YOLODetection>& detections,
                    int thickness = 0,
                    const QVector<int>& trackIds = QVector<int>());

/** Draw instance masks as a translucent per-class tint over the image,
 *  then the detection boxes/labels on top. masks and detections are
 *  index-aligned (mask i belongs to detection i). trackIds and thickness
 *  behave as in drawDetections. */
void drawSegmentation(QImage* image,
                      const QVector<YOLOSegMask>& masks,
                      const QVector<YOLODetection>& detections,
                      int thickness = 0,
                      const QVector<int>& trackIds = QVector<int>());

/** Draw pose results: COCO-17 skeleton lines between visible keypoints,
 *  keypoint dots and the box/label (keypoints in source pixels).
 *  keypointSets may be empty (draws nothing). thickness behaves as in
 *  drawDetections (box/label/skeleton strokes). */
void drawPose(QImage* image,
              const QVector<YOLOKeypointSet>& keypointSets,
              int thickness = 0);

/** COCO-17 topology for 17-keypoint results; other layouts have no inferred
 *  edges. Shared by still-image rendering and scaled live previews. */
QVector<QPair<int, int>> cocoSkeletonEdges(int keypointCount = 17);

/** Draw oriented boxes as rotated rectangles with a center mark and label
 *  (coordinates in source pixels). thickness behaves as in
 *  drawDetections. */
void drawObb(QImage* image,
             const QVector<YOLOObbBox>& boxes,
             int thickness = 0);

/** Blend the semantic class map (width*height bytes, one class id per
 *  source pixel) over the image at 50% alpha using the Cityscapes-19
 *  palette (deterministic fallback beyond 19 classes). */
void drawSemantic(QImage* image,
                  const QByteArray& classMap,
                  int width,
                  int height,
                  int numClasses);

/** Draw a top-k classification banner (top-left). */
void drawClassifications(QImage* image,
                         const QVector<YOLOClassProb>& classifications,
                         int topK = 5);

/** Turbo-style colorization of a metric depth map (near = blue, far = red;
 *  same mapping as drawDepthLegend). When minDepth >= maxDepth the valid
 *  (finite, > 0) pixel range is computed automatically (min .. p95).
 *  Invalid pixels render black. Returns a null image on invalid input. */
QImage depthColorImage(const float* depth,
                       int width,
                       int height,
                       double minDepth = 0.0,
                       double maxDepth = 0.0);

/** Colorbar legend (top-right corner) with min/max labels in meters. */
void drawDepthLegend(QImage* image, double minDepth, double maxDepth);

/** Deterministic per-class palette (20 colors, COCO-consistent). */
QRgb classColor(uint32_t classId);

/** Official ultralytics Colors() palette (20 fixed hex codes): stable
 *  per-track-id identity color used by solutions annotation (colors(id)).
 *  Negative ids wrap modulo 20 like the official int(i) % n. */
QRgb trackIdColor(int trackId);

/** True when the model filename looks like a depth variant. */
bool filenameIsDepth(const QString& filename);

/** True when the GGUF filename is a prompt-free YOLOE checkpoint ("-pf-"
 *  / "-pf." in the name): it matches the built-in 4585-entry vocabulary
 *  and rejects an explicit class list. */
bool isPromptFreeFilename(const QString& filename);

/** The 497 MegaSG / RA-4M object categories RelateAnything's official
 *  detectors are re-parameterised to, read from the AICore relation task's
 *  public C ABI. Empty when AICore is not built, so callers hide the
 *  "RA-4M 497" preset instead of failing. */
QStringList ra4mVocabulary();

/** Same-scale prompt-free sibling of a non-prompt-free YOLOE GGUF filename
 *  ("yoloe-26s-seg-f16.gguf" -> "yoloe-26s-seg-pf-f16.gguf"), verified
 *  against the catalog. Empty when the input is not a non-pf YOLOE
 *  checkpoint or the catalog ships no such sibling. This is the official
 *  no-input path for YOLOE: the -pf variant matches its built-in 4585-entry
 *  vocabulary with no text and no visual prompt (upstream *-seg-pf.pt). */
QString promptFreeSiblingFilename(const QString& filename);

/** Translate a Chinese detection prompt into English for the text towers
 *  (LaBSE/MobileCLIP heads are English-trained; bridged Chinese vectors
 *  lose the color/age discriminative directions). Uses a "wear X-hat Y"
 *  template plus a word-level dictionary (COCO classes, colors, people);
 *  words outside the dictionary are dropped. Returns the input unchanged
 *  when it contains no CJK characters. *translated reports whether any
 *  conversion happened. */
QString translatePromptToEnglish(const QString& text, bool* translated);

/** Per-task default sample image from the shared objects_detection_data
 *  test-data cache: the classification tab wants a single-subject photo
 *  (cat.jpg), OBB models are trained on DOTA aerial imagery
 *  (aerial_airport.jpg), pose wants multiple people in dynamic poses
 *  (000000087038.jpg), and the world/yoloe tabs want the multi-person
 *  party-hats scene (party_hats.jpg — differently colored hats per person,
 *  verified to demonstrate text-prompt selectivity); every other task uses
 *  the COCO street scene. */
QString testImageForTask(const QString& task);

/** Open-vocabulary class list auto-filled on the world / yoloe panels when
 *  the official test image or video is loaded (GKD-style sample preset):
 *  short category nouns, including non-COCO ones, so a zero-input Run
 *  demonstrates open-vocabulary text prompting. Empty when the file has no
 *  demo mapping. */
QStringList demoClassesForTestData(const QString& fileName);

}  // namespace YOLOHelpers
