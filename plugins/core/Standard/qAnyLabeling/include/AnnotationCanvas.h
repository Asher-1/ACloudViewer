// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QColor>
#include <QHash>
#include <QImage>
#include <QJsonArray>
#include <QJsonObject>
#include <QPointF>
#include <QRectF>
#include <QSet>
#include <QTimer>
#include <QVariantAnimation>
#include <QVector>
#include <QWidget>
#include <algorithm>
#include <cstdint>

#include "AnnotationCuboid.h"
#include "RelateOptions.h"

struct AnnotationShape {
    QString label;
    QString type;
    QVector<QPointF> points;
    QImage mask;
    QJsonObject extra;
    bool visible = true;
    bool locked = false;
    // Display cache: the source paints masks as a binary silhouette filled
    // with the shape color at mask_opacity; the tinted image is rebuilt
    // only when the mask or color changes. It is display-only and never
    // serialized. displayInstanceId backs the instance display mode the
    // same way: assigned lazily by the canvas, never serialized.
    mutable QImage displaySilhouette;
    mutable quint64 displaySilhouetteSource = 0;
    mutable QColor displaySilhouetteColor;
    mutable int displayInstanceId = -1;

    static AnnotationShape fromJson(const QJsonObject& object);
    QJsonObject toJson() const;
};

QColor annotationShapeColor(const QString& label, const QJsonObject& extra);
QColor annotationLabelColor(int labelId);

struct AnnotationPrompt {
    // Catalog template identity remains independent of a custom file's name.
    QString catalogModelFilename;
    // EdgeSAM's optional Chinese-CLIP crop classifier and ordered labels.
    QString clipImageModelPath;
    QString clipTextModelPath;
    QStringList clipClasses;
    // Model class names selected before the detector post-processing/NMS.
    QStringList filterClasses;
    QVector<QPointF> positive;
    QVector<QPointF> negative;
    QVector<QRectF> exemplarBoxes;
    QRectF box;
    bool useBox = false;
    QString label;
    QString text;
    QString groundingKeywords;
    double groundingTextThreshold = 0.25;
    QString groundingOutput = QStringLiteral("rectangle");
    bool groundingCrop = false;
    bool fineGrainedProposals = false;
    QString textModelPath;
    double iouThreshold = 0.7;
    // YOLO-World -> RAM: tag each detected crop into its object description.
    QString objectTaggingModelPath;
    // RAM's output configuration: filtering uses English model labels before
    // translation, matching the upstream adapter's delete/filter precedence.
    QString ramTagMode = QStringLiteral("en");
    QStringList ramDeleteTags;
    QStringList ramFilterTags;
    // Explicit optional OCR layout head. Cache contents never enable stages.
    QString ocrLayoutModelPath;
    QString ocrClassifierModelPath;
    // Original selected text polygons, not their axis-aligned bounding boxes.
    QVector<QVector<QPointF>> ocrQuads;
    // Selected box proposals for GKD or SAM3 in source-image pixels.
    QVector<QRectF> rois;
    QVector<int> roiGroupIds;
    QVector<int> roiSourceIndices;
    QVector<QString> roiLabels;
    // YOLOE SAVPE visual prompts in original-image pixel coordinates.
    QVector<QRectF> visualPrompts;
    // Upstream "mask fineness": a mask contour is simplified with a
    // Douglas-Peucker tolerance of this factor times its perimeter.
    double maskEpsilon = 0.001;
    bool automaticMasks = false;
    // Upstream toggle_preserve_existing_annotations checked (Replace (Off)):
    // the models declaring the toggle append instead of overwriting.
    bool preserveShapes = false;
    // GKD 1-shot support prompt. The image is borrowed by the worker only
    // for the duration of the AICore call; points use its pixel coordinates.
    QImage visualSupportImage;
    QVector<QPointF> visualSupportPoints;

    // RelateAnything: thresholds, edge caps, custom predicates and the
    // detector stage used when fewer than two rectangles are selected.
    RelateOptions relate;
    // Detector (YOLO / RF-DETR GGUF) for that stage; empty = none, in which
    // case at least two rectangles must be selected.
    QString relateDetectorPath;
    QStringList relateDetectorClasses;  // vocabulary detectors only
    QString relateDetectorTextModel;
    QString relateStudentPath;
    QString relateTokenizerPath;

    // SAHI-compatible tiled detection options. These stay in the plugin
    // prompt because tiling is orchestration around the existing AICore
    // detector, not a new inference ABI.
    bool slicedDetection = false;
    int sliceWidth = 512;
    int sliceHeight = 512;
    double sliceOverlap = 0.2;
    double sliceMergeThreshold = 0.45;

    bool isEmpty() const {
        return positive.isEmpty() && negative.isEmpty() &&
               exemplarBoxes.isEmpty() && !useBox && text.isEmpty() &&
               rois.isEmpty() && visualPrompts.isEmpty() &&
               visualSupportPoints.isEmpty();
    }
};

Q_DECLARE_METATYPE(AnnotationPrompt)

class AnnotationCanvas final : public QWidget {
    Q_OBJECT
public:
    explicit AnnotationCanvas(QWidget* parent = nullptr);
    void setImage(const QImage& image);
    const QImage& image() const { return m_image; }
    void setCompareImage(const QImage& image);
    void clearCompareImage();
    void setCompareSplit(double split);
    void setShapeOpacity(int value);
    int shapeOpacity() const { return m_shapeOpacity; }
    void setMaskOpacity(int value);
    int maskOpacity() const { return m_maskOpacity; }
    /** Adjustable overlay grid over the image (upstream canvas grid). */
    void setGridOptions(bool enabled,
                        int size,
                        const QString& color,
                        int opacity,
                        bool labels);
    /** Wheel navigation mode: "direct" (default, wheel zooms) or
     *  "traditional" (wheel pans, upstream 27ec8fa8). */
    void setWheelNavigationMode(const QString& mode);
    /** Base font size (world units) of the attribute overlay boxes. */
    void setAttributeFontSize(int size);
    int attributeFontSize() const { return m_attributeFontSize; }
    /** Group label geometry and text color; the label keeps a constant
     *  screen size. Source _group_label_rect and _group_label_text_color. */
    static QRectF groupLabelRect(int groupId,
                                 int count,
                                 const QRectF& groupRect,
                                 int fontSize,
                                 double scale);
    static QColor groupLabelTextColor(const QColor& background);
    void setMagicWandOptions(int threshold,
                             double dragSensitivity,
                             double luminanceWeight);
    void setMagicWandOpacity(double opacity);
    void setMagicWandSimplifyEpsilon(double epsilon);
    void setShapeStyle(int pointSize, double lineWidth);
    void setHitEpsilon(double epsilon);
    void setCrosshair(bool visible,
                      double width,
                      const QColor& color,
                      double opacity);
    void setDoubleClickClose(bool enabled) { m_doubleClickClose = enabled; }
    void setDoubleClickEditLabel(bool enabled) {
        m_doubleClickEditLabel = enabled;
    }
    void setWheelRectangleEditing(bool enabled,
                                  double adjustStep,
                                  double scaleStep);
    void setBrushPointDistance(double distance);
    void setBrushHistoryLimits(int maxSteps, int maxMemoryMb);
    void setRotationIncrements(double largeDegrees, double smallDegrees);
    // Upstream ecd44cb7 Shape.reset_rotation_within_bounds: a rotation box
    // with a corner outside [0, width-1] x [0, height-1] becomes the
    // axis-aligned box of its clipped extents. Returns true when it changed.
    static bool resetRotationWithinBounds(AnnotationShape& shape,
                                          int imageWidth,
                                          int imageHeight);
    /** Source creation finalise clipping: rectangles/rotations clamp their
     *  extents, quadrilaterals clamp their vertices and open/closed polylines
     *  are Sutherland-Hodgman clipped. Returns false when the clipped shape
     *  degenerates and must be discarded. */
    static bool clipShapeToPixmap(AnnotationShape& shape,
                                  int imageWidth,
                                  int imageHeight);
    void setResetOutOfBoundsRotation(bool enabled) {
        m_resetOutOfBoundsRotation = enabled;
    }
    void setCuboidDefaults(const QPointF& depthVector, double minDepth);
    /** Shape color styling, matching the source shape.* settings group. */
    enum class ShapeColorMode { Auto, Manual };
    void setShapeColorMode(ShapeColorMode mode);
    void setDefaultShapeColor(const QColor& color);
    void setShiftAutoShapeColor(int shift);
    void setLabelOrder(const QStringList& labels);
    QColor shapeColor(const AnnotationShape& shape) const {
        return effectiveLineColor(shape, false);
    }
    void setShapeStyleColors(const QColor& line,
                             const QColor& fill,
                             const QColor& vertex,
                             const QColor& selectLine,
                             const QColor& selectFill,
                             const QColor& hoverVertex);
    void setBrightness(int value);
    void setContrast(int value);
    void setBrightnessContrast(int brightness, int contrast);
    int brightness() const { return m_brightness; }
    int contrast() const { return m_contrast; }
    const QImage& displayImage() const { return m_displayImage; }
    void setShapes(const QVector<AnnotationShape>& shapes);
    /** Transient RelateAnything overlay. Each entry carries subject_index /
     *  object_index (canvas shape indices), predicate, score and type. It is
     *  display-only and cleared whenever the shapes or image change, because
     *  the indices would otherwise go stale. */
    void setRelations(const QJsonArray& relations);
    void clearRelations();
    void setHighlightedRelation(int row);
    // Geometry of a drawable overlay relation: image-space end points, the
    // quadratic control point and the subject colour. Fails when either end
    // shape is missing or hidden.
    bool relationGeometry(int row,
                          QPointF* start,
                          QPointF* end,
                          QPointF* control,
                          QColor* color) const;
    // Widget-space predicate chip of a relation (empty when labels are off).
    QRectF relationLabelRect(int row) const;
    int relationLabelAt(const QPointF& widgetPoint) const;
    // Render the current source image and annotation overlays at source
    // resolution for export. Selection handles and interactive prompts are
    // intentionally excluded.
    QImage renderVisualizationImage(
            const QVector<AnnotationShape>& shapes) const;
    struct VisualizationOptions {
        bool showLabels, showScores, showGroups, showTexts, showMasks;
        bool showShapes, showLinking, showDegrees, showAttributes;
    };
    VisualizationOptions visualizationOptions() const;
    QImage renderVisualizationImage(const QImage& source,
                                    const QVector<AnnotationShape>& shapes,
                                    const VisualizationOptions& options) const;
    void setShapeDescription(int index, const QString& description);
    // Upstream shape.other_data["shape_id"]: the stable identity persisted
    // relations refer to. Assigned lazily when a shape joins a relation.
    void setShapeId(int index, const QString& id);
    /** Writes one shape field in place, keeping selection and relations (the
     *  classifier attribute form edits without setShapes' full reset). An
     *  undefined value removes the field. */
    void setShapeExtra(int index, const QString& key, const QJsonValue& value);
    void setShapeRecognition(int index,
                             const QString& description,
                             double score,
                             const QString& language);
    const QVector<AnnotationShape>& shapes() const { return m_shapes; }
    void setTool(const QString& type);
    QString tool() const { return m_tool; }
    bool creating() const { return m_creating; }
    /** Source drawing(): a shape creation tool is active. The SAM prompt
     *  and magic wand tools are not drawing modes. */
    bool drawing() const {
        return m_tool != QStringLiteral("edit") &&
               m_tool != QStringLiteral("sam_point") &&
               m_tool != QStringLiteral("sam_box") &&
               m_tool != QStringLiteral("magic_wand");
    }
    int selectedIndex() const { return m_selected; }
    const QSet<int>& selectedIndices() const { return m_selectedIndices; }
    void selectShape(int index);
    void setSelectedShapes(const QVector<int>& indices);
    void setCurrentLabel(const QString& label) { m_label = label; }
    QString currentLabel() const { return m_label; }
    AnnotationPrompt prompt() const;
    const QVector<AnnotationShape>& promptMarks() const {
        return m_promptMarks;
    }
    void clearPrompt();
    void setAutoDecode(bool enabled);
    bool autoDecode() const { return m_autoDecode; }
    void setPromptInferenceRunning(bool running) {
        m_promptInferenceRunning = running;
    }
    void undoLastPoint();
    void addPointToEdge();
    void removeSelectedPoint();
    void removeLastPromptPoint(bool negative);
    void deleteSelected();
    void discardLastShape();
    /** Zoom mode of the source label_widget: fit window, fit width, or a
     *  manual scale set by the user. */
    enum class ZoomMode { FitWindow, FitWidth, Manual };
    void fitImage();
    void fitWidth();
    void zoomOriginal();
    /** Source add_zoom: the increment is applied in percent with ceil for
     *  zooming in and floor for zooming out. */
    void zoomBy(double increment);
    /** Absolute image scale (source canvas.scale), 0.10 .. 10.0. */
    double zoomFactor() const { return m_zoom; }
    ZoomMode zoomMode() const { return m_zoomMode; }
    /** Source set_zoom(value): stops the animation and applies the scale
     *  around the viewport center. */
    void setZoomFactor(double scale);
    /** Source set_zoom(value, pos): the image point keeps its viewport
     *  position while the scale changes. */
    void setZoomFactor(double scale, const QPointF& imageAnchor);
    /** Source zoom_request: 1.1 ** (delta / 120) anchored at the cursor,
     *  animated over 90 ms. Rapid events accumulate on the end value. */
    void zoomRequest(int delta, const QPointF& viewportPos);
    /** Source pan_canvas: free pan in direct mode, bounded by the image
     *  extent in traditional mode. */
    void panBy(const QPointF& delta);
    /** Zoom so imageRect fills 1/widthDivisor of the viewport width, then
     *  center it; matches the source label-review zoom formula. */
    void zoomToRect(const QRectF& imageRect, double widthDivisor);
    /** Source selected_shapes_copy: the Ctrl+right-drag shadow. */
    bool shapesCopyActive() const { return !m_shapesCopy.isEmpty(); }
    /** Source end_move: append the copies or move the originals. */
    void commitShapesCopy(bool copy);
    void cancelShapesCopy();
    void setFillDrawing(bool enabled);
    bool fillDrawing() const { return m_fillDrawing; }
    void setShowShapes(bool visible);
    bool showShapes() const { return m_showShapes; }
    void setShowMasks(bool visible);
    bool showMasks() const { return m_showMasks; }
    void setShowLabels(bool visible);
    bool showLabels() const { return m_showLabels; }
    void setShowScores(bool visible);
    bool showScores() const { return m_showScores; }
    void setShowGroups(bool visible);
    bool showGroups() const { return m_showGroups; }
    void setShowTexts(bool visible);
    bool showTexts() const { return m_showTexts; }
    void setShowAttributes(bool visible);
    bool showAttributes() const { return m_showAttributes; }
    void setShowDegrees(bool visible);
    bool showDegrees() const { return m_showDegrees; }
    void setShowLinking(bool visible);
    bool showLinking() const { return m_showLinking; }
    /** Source canvas display modes: label colors by label id (default),
     *  instance assigns a stable per-shape hue, group colors by group_id,
     *  and bitmap renders white shapes over black without the image. */
    enum class DisplayMode { Label, Instance, Group, Bitmap };
    void setDisplayMode(DisplayMode mode);
    DisplayMode displayMode() const { return m_displayMode; }
    QRectF viewportImageRect();
    void navigateTo(const QPointF& imageRatio);
    bool brushEditing() const { return m_brushEditing; }
    bool setBrushEditing(bool enabled, bool cancel = false);
    /** Upstream create_brush_polygon (Ctrl+N): polygon drawing where a
     *  freehand stroke appends a vertex every brush_point_distance screen
     *  pixels and closes when it returns to its start. Stays on until the
     *  tool returns to edit or the image changes. */
    bool brushPolygonMode() const { return m_brushPolygonMode; }
    void setBrushPolygonMode(bool enabled);
    void brushUndo();
    void brushRedo();
    void setBrushRadius(int radius);
    void setBrushErase(bool erase) { setBrushOperation(erase ? 1 : 0); }
    // 0 = paint, 1 = erase, 2 = invert the mask under the brush.
    void setBrushOperation(int operation) {
        const int clamped = std::max(0, std::min(2, operation));
        if (m_brushOperation == clamped) return;
        m_brushOperation = clamped;
        update();
        emit brushOperationChanged(m_brushOperation);
    }
    void setBrushLabel(const QString& label) { m_brushLabel = label; }
    void setBrushClassId(int id) { m_brushClassId = id; }
    QSize minimumSizeHint() const override { return QSize(440, 320); }

signals:
    void autoDecodeChanged(bool enabled);
    void toolChanged();
    void editStarted();
    void shapesChanged();
    void shapeSelected(int index);
    /** Hover moved onto/out of a shape vertex, matching the source
     *  canvas.vertex_selected signal used to enable point deletion. */
    void vertexHovered(bool hovered);
    void shapeFinished(int index);
    void shapeDoubleClicked(int index);
    /** A double click on the selected relation's predicate chip asks the
     *  owner to edit it; row is the index in the canvas overlay. */
    void relationEditRequested(int row);
    /** Delete pressed while a relation chip is selected; row is the index
     *  in the canvas overlay. */
    void relationDeleteRequested(int row);
    void creationCanceled();
    void brushEditingChanged(bool enabled);
    void brushPolygonModeChanged(bool enabled);
    void brushHistoryChanged(bool canUndo, bool canRedo);
    void brushRadiusChanged(int radius);
    void brushOperationChanged(int operation);
    void promptChanged();
    void viewChanged();
    void displayAdjustmentChanged();
    void displayModeChanged(int mode);
    /** Live creation measurements, matching the source show_shape /
     *  show_line_length / show_circle_radius signals. */
    void shapeMeasured(int height, int width, QPointF pos);
    void lineMeasured(double length, QPointF pos);
    void circleMeasured(double radius, QPointF pos);

protected:
    void paintEvent(QPaintEvent*) override;
    QColor effectiveLineColor(const AnnotationShape& shape,
                              bool selected) const;
    /** Source mask compositing: a binary silhouette filled with the shape
     *  color, cached for shape masks. */
    QImage shapeSilhouette(const AnnotationShape& shape,
                           const QColor& color) const;
    QImage tintedSilhouette(const QImage& mask,
                            const QColor& color,
                            QImage& cache,
                            quint64& sourceKey,
                            QColor& cacheColor) const;
    // Scratch cache for masks that are not shape-owned (brush previews).
    mutable QImage m_brushSilhouetteCache;
    mutable quint64 m_brushSilhouetteKey = 0;
    mutable QColor m_brushSilhouetteColor;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    bool event(QEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void keyReleaseEvent(QKeyEvent* event) override;

private:
    QPointF toImage(const QPointF& point) const;
    QPointF clamp(const QPointF& point) const;
    bool outOfPixmap(const QPointF& point) const;
    QPointF intersectionPoint(const QPointF& from, const QPointF& to) const;
    /** Center the image in the widget and apply the pan; the scale is the
     *  absolute zoom factor. */
    void updateTransform();
    /** anchored: keep anchorImage at anchorViewport (wheel); otherwise the
     *  fit modes start from a zero pan and manual zoom keeps the center. */
    void applyZoom(double value,
                   const QPointF& anchorImage,
                   const QPointF& anchorViewport,
                   bool anchored);
    /** Traditional navigation keeps the image covering the viewport: the
     *  pan is bounded per axis and centered when the image is smaller. */
    void constrainPan();
    void restorePanCursor();
    /** Source _prepare_right_click: select the shape under the cursor
     *  before the context menu opens (Ctrl toggles it into the selection). */
    void prepareRightClick(const QPointF& point, bool multipleSelectionMode);
    /** Source bounded_move_shapes / bounded_move_vertex / calculate_offsets. */
    void calculateMoveOffsets(const QVector<AnnotationShape*>& shapes,
                              const QPointF& point);
    bool boundedMoveShapes(const QVector<AnnotationShape*>& shapes,
                           const QPointF& point);
    void boundedMoveVertex(AnnotationShape& shape,
                           int vertex,
                           const QPointF& point);
    /** Shift-constrained square endpoint for rectangle/rotation creation,
     *  bounded to the image like the source _constrain_rectangle_pos. */
    QPointF constrainRectanglePos(const QPointF& point,
                                  Qt::KeyboardModifiers modifiers) const;
    /** Display color for instance/group modes; assigns a stable instance id
     *  on first use (display-only, like the silhouette caches). */
    QColor displayOverrideColor(const AnnotationShape& shape) const;
    /** Interactive-paint line color: effectiveLineColor with the instance/
     *  group display override applied (exports stay label-colored). */
    QColor paintColor(const AnnotationShape& shape, bool selected) const;
    /** Binary-mask display pass: white shapes over black, no image. */
    void paintBitmapShapes(QPainter& painter) const;
    /** Live creation endpoint update shared by mouse moves and the Shift
     *  press/release resync. */
    void updateCreatingShape(const QPointF& rawPoint,
                             Qt::KeyboardModifiers modifiers);
    void finishShape();
    void cancelShape();
    // Canvas.reset_rotation_within_bounds: gated by the setting, no-op
    // without an image.
    void resetRotationWithinBounds(AnnotationShape& shape) const;
    int hitShape(const QPointF& point,
                 int* vertex,
                 annotationCuboid::Face* face = nullptr) const;
    int hitGroup(const QPointF& point) const;
    /** Group box, member marks, leader and label: one owner for the live
     *  canvas (scale = m_scale) and the exported image (scale = 1). Source
     *  _paint_groups. */
    void paintGroups(QPainter& painter,
                     const QVector<AnnotationShape>& shapes,
                     double scale) const;
    /** KIE key -> value links between grouped shapes (source paint). */
    void paintLinking(QPainter& painter,
                      const QVector<AnnotationShape>& shapes,
                      double scale) const;
    QPointF rotationHandle(const AnnotationShape& shape) const;
    void moveVertex(AnnotationShape& shape, int vertex, const QPointF& point);
    void startMagicWand(const QPointF& imagePoint, const QPointF& screenPoint);
    void updateMagicWand(int threshold);
    void clearMagicWand();
    void finishMagicWand();
    void paintBrush(const QPointF& point, int operation);
    int effectiveBrushOperation(Qt::KeyboardModifiers modifiers) const;
    void finishBrushStroke();
    void rotateSelectedBy(double degrees);
    /** Keyboard nudge of the selected shapes, bounded to the image like the
     *  source bounded_move_shapes. Shift accelerates an active group. */
    void moveSelectedBy(const QPointF& direction,
                        Qt::KeyboardModifiers modifiers);
    /** Close a keyboard edit burst: a held arrow/rotation key yields one undo
     *  step and one shapesChanged, like the source _finish_keyboard_edit. */
    void finishKeyboardEdit();
    /** Sticky rotation handle (source c0fa744d): rotate the grabbed shape so
     *  its handle follows the cursor. */
    void rotateSelectedTowards(const QPointF& point,
                               Qt::KeyboardModifiers modifiers);
    void finishRotationDrag();
    /** Ctrl rubber-band selection (source 07753945): an undragged press
     *  toggles the shape under the cursor, a drag adds the enclosed shapes. */
    void cancelBoxSelection();
    void finishBoxSelection();
    /** Alt-drag vertex eraser for the selected polygon/linestrip. */
    bool canEraseSelectedVertices() const;
    void eraseSelectedVertexAt(const QPointF& point);

    QImage m_image;
    QImage m_compareImage;
    QVector<AnnotationShape> m_shapes;
    QJsonArray m_relations;
    int m_highlightedRelation = -1;
    int m_selectedRelation = -1;
    QString m_tool = QStringLiteral("edit");
    QString m_label;
    int m_selected = -1;
    QSet<int> m_selectedIndices;
    int m_dragVertex = -1;
    annotationCuboid::Face m_dragFace = annotationCuboid::Face::None;
    bool m_dragging = false;
    bool m_dragChanged = false;
    QVector<int> m_dragIndices;
    QVector<QVector<QPointF>> m_dragOriginalPoints;
    QVector<QImage> m_dragOriginalMasks;
    QPointF m_dragStartPoint;
    bool m_rotating = false;
    bool m_rotationReleasePending = false;
    bool m_boxSelecting = false;
    QPointF m_boxSelectStart;
    QRectF m_boxSelectRect;
    bool m_vertexErasing = false;
    bool m_vertexEraseChanged = false;
    bool m_keyboardEditing = false;
    bool m_keyboardChanged = false;
    // Panning gesture state shared by the middle button, Space+left, the
    // Alt+left drawing pan and the right-button drag.
    bool m_panning = false;
    Qt::MouseButton m_panButton = Qt::NoButton;
    bool m_spaceHeld = false;
    // Right-button panning: arm on press, pan after the drag threshold, and
    // treat a release without movement as the right click.
    QPointF m_rightPanStart;
    bool m_rightPanArmed = false;
    bool m_rightPanning = false;
    // A right drag pans instead of opening the platform context menu.
    bool m_suppressContextMenu = false;
    // Ctrl+right-drag shadow copies (source selected_shapes_copy).
    QVector<AnnotationShape> m_shapesCopy;
    QPointF m_prevPoint;
    QVector<QPointF> m_moveOffsets;
    bool m_creating = false;
    // Ordered transient marks are the owner; local task options are projected
    // by prompt(), while remote protocols preserve every mark in this order.
    QVector<AnnotationShape> m_promptMarks;
    bool m_autoDecode = false;
    bool m_promptInferenceRunning = false;
    QTimer* m_autoDecodeTimer = nullptr;
    QPointF m_autoDecodePosition;
    QRectF m_promptBox;
    bool m_promptBoxDragging = false;
    QPointF m_promptBoxStart;
    bool m_magicActive = false;
    QPointF m_magicAnchor;
    QVector<float> m_magicDistances;
    QVector<uint8_t> m_magicMask;
    QVector<QPointF> m_magicPolygon;
    int m_magicThreshold = 15;
    int m_magicDefaultThreshold = 15;
    double m_magicDragSensitivity = 3.0;
    double m_magicLuminanceWeight = 0.5;
    double m_magicOpacity = 0.6;
    double m_magicSimplifyEpsilon = 0.5;
    int m_shapePointSize = 10;
    double m_shapeLineWidth = 4.0;
    double m_hitEpsilon = 10.0;
    bool m_crosshairVisible = true;
    double m_crosshairWidth = 2.0;
    QColor m_crosshairColor = QColor(QStringLiteral("#00FF00"));
    ShapeColorMode m_shapeColorMode = ShapeColorMode::Auto;
    QColor m_defaultShapeColor = QColor(0, 255, 0);
    int m_shiftAutoShapeColor = 0;
    QHash<QString, int> m_labelColorIds;
    QColor m_lineColor = QColor(0, 255, 0, 128);
    QColor m_fillColor = QColor(220, 220, 220, 150);
    QColor m_vertexFillColor = QColor(0, 255, 0, 255);
    QColor m_selectLineColor = QColor(255, 255, 255, 255);
    QColor m_selectFillColor = QColor(0, 255, 0, 155);
    QColor m_hoverVertexFillColor = QColor(255, 255, 255, 255);
    int m_hoverVertex = -1;
    int m_hoverShape = -1;
    double m_crosshairOpacity = 0.5;
    bool m_doubleClickClose = true;
    bool m_doubleClickEditLabel = true;
    bool m_wheelRectangleEditing = false;
    double m_wheelAdjustStep = 2.0;
    double m_wheelScaleStep = 0.05;
    double m_brushPointDistance = 25.0;
    int m_brushMaxUndoSteps = 30;
    int m_brushMaxUndoMemoryMb = 128;
    double m_rotationLargeIncrement = 1.0;
    double m_rotationSmallIncrement = 0.1;
    bool m_resetOutOfBoundsRotation = false;
    QPointF m_cuboidDepthVector = QPointF(24.0, -24.0);
    double m_cuboidMinDepth = 5.0;
    bool m_brushEditing = false;
    bool m_brushPolygonMode = false;
    bool m_brushStrokeActive = false;
    int m_brushTarget = -1;
    int m_brushRadius = 12;
    int m_brushOperation = 0;
    int m_brushStrokeOperation = 0;
    QImage m_brushStrokeBaseline;
    QImage m_brushStrokeCoverage;
    QString m_brushLabel;
    int m_brushClassId = -1;
    QPointF m_brushLast;
    QImage m_brushMask;
    QVector<QImage> m_brushHistory;
    QVector<QImage> m_brushRedo;
    QPointF m_start;
    QPointF m_last;
    QPointF m_hover;
    QPointF m_pan;
    QPointF m_panStart;
    double m_rotationStart = 0.0;
    QVector<QPointF> m_rotationPoints;
    double m_zoom = 1.0;
    ZoomMode m_zoomMode = ZoomMode::FitWindow;
    QVariantAnimation m_zoomAnimation;
    QPointF m_zoomAnchorImage;
    QPointF m_zoomAnchorViewport;
    bool m_fillDrawing = true;
    double m_compareSplit = 0.5;
    double m_scale = 1.0;
    QPointF m_origin;
    bool m_showShapes = true;
    bool m_showMasks = true;
    bool m_showLabels = true;
    bool m_showScores = true;
    bool m_showGroups = false;
    bool m_showTexts = true;
    bool m_showAttributes = true;
    bool m_showDegrees = false;
    bool m_showLinking = true;
    int m_shapeOpacity = 100;
    bool m_gridEnabled = false;
    int m_gridSize = 100;
    QColor m_gridColor = Qt::white;
    int m_gridOpacity = 100;
    bool m_gridLabels = false;
    int m_attributeFontSize = 8;
    QString m_wheelNavigationMode = QStringLiteral("direct");
    int m_maskOpacity = 80;
    DisplayMode m_displayMode = DisplayMode::Label;
    mutable int m_nextInstanceId = 0;
    int m_brightness = 50;
    int m_contrast = 50;
    QImage m_displayImage;

    void rebuildDisplayImage();
};
