// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QApplication>
#include <QColor>
#include <QCursor>
#include <QEvent>
#include <QHash>
#include <QImage>
#include <QLabel>
#include <QLineF>
#include <QMatrix4x4>
#include <QOpenGLBuffer>
#include <QOpenGLFramebufferObject>
#include <QOpenGLFunctions_3_3_Core>
#include <QOpenGLShaderProgram>
#include <QOpenGLVertexArrayObject>
#include <QOpenGLWidget>
#include <QPainter>
#include <QPolygonF>
#include <QSet>
#include <QSurfaceFormat>
#include <QVariantAnimation>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

#include "PointCloudColors.h"
#include "PointCloudDocument.h"
#include "PointCloudViewTransform.h"
#include "PointCloudWindow.h"
#include "QtCompat.h"

// Upstream selection.validate_polygon: a contour must be a simple polygon.
// Returns an empty string for a usable contour, otherwise the reason the view
// reports instead of selecting.
inline QString pointCloudPolygonError(const QPolygonF& polygon) {
    if (polygon.size() < 3)
        return PointCloudWindow::tr("A polygon needs at least three vertices.");
    for (const QPointF& point : polygon)
        if (!std::isfinite(point.x()) || !std::isfinite(point.y()))
            return PointCloudWindow::tr("Polygon vertices must be finite.");
    for (int i = 0; i < polygon.size(); ++i)
        for (int j = i + 1; j < polygon.size(); ++j)
            if (polygon.at(i) == polygon.at(j))
                return PointCloudWindow::tr(
                        "Polygon vertices must be distinct.");
    double area = 0;
    for (int i = 0; i < polygon.size(); ++i) {
        const QPointF& a = polygon.at(i);
        const QPointF& b = polygon.at((i + 1) % polygon.size());
        area += a.x() * b.y() - b.x() * a.y();
    }
    if (std::abs(area) < 1e-7)
        return PointCloudWindow::tr("The polygon must have a nonzero area.");
    const auto orientation = [](const QPointF& a, const QPointF& b,
                                const QPointF& c) {
        return (b.x() - a.x()) * (c.y() - a.y()) -
               (b.y() - a.y()) * (c.x() - a.x());
    };
    // O(n^2) pairwise edge test; a hand-drawn contour has a few dozen vertices.
    for (int i = 0; i < polygon.size(); ++i) {
        const QPointF& a = polygon.at(i);
        const QPointF& b = polygon.at((i + 1) % polygon.size());
        for (int j = i + 2; j < polygon.size(); ++j) {
            if (i == 0 && j == polygon.size() - 1) continue;
            const QPointF& c = polygon.at(j);
            const QPointF& d = polygon.at((j + 1) % polygon.size());
            const bool overlap =
                    std::max(std::min(a.x(), b.x()), std::min(c.x(), d.x())) <=
                            std::min(std::max(a.x(), b.x()),
                                     std::max(c.x(), d.x())) &&
                    std::max(std::min(a.y(), b.y()), std::min(c.y(), d.y())) <=
                            std::min(std::max(a.y(), b.y()),
                                     std::max(c.y(), d.y()));
            if (overlap && orientation(a, b, c) * orientation(a, b, d) <= 0 &&
                orientation(c, d, a) * orientation(c, d, b) <= 0)
                return PointCloudWindow::tr(
                        "Self-intersecting polygons are not supported.");
        }
    }
    return QString();
}

// Upstream select_polygon containment: even-odd crossing plus the contour
// boundary, so a pixel center that lies exactly on an edge is inside.
inline bool pointCloudPolygonContains(const QPolygonF& polygon,
                                      const QPointF& p) {
    bool inside = false, boundary = false;
    for (int i = 0; i < polygon.size(); ++i) {
        const QPointF& a = polygon.at(i);
        const QPointF& b = polygon.at((i + 1) % polygon.size());
        const double dx = b.x() - a.x(), dy = b.y() - a.y();
        const double cross = (p.x() - a.x()) * dy - (p.y() - a.y()) * dx;
        boundary |= std::abs(cross) <= 1e-7 &&
                    p.x() >= std::min(a.x(), b.x()) &&
                    p.x() <= std::max(a.x(), b.x()) &&
                    p.y() >= std::min(a.y(), b.y()) &&
                    p.y() <= std::max(a.y(), b.y());
        if (dy != 0)
            inside ^= ((a.y() > p.y()) != (b.y() > p.y())) &&
                      (p.x() < a.x() + (p.y() - a.y()) * dx / dy);
    }
    return inside || boundary;
}

// Z-up perspective main view of a point cloud frame, following the upstream
// CuboidViewport / PointCloudViewport contract. Declared in a header so tests
// can read the camera state behind a gesture.

class PointCloudView final : public QOpenGLWidget,
                             protected QOpenGLFunctions_3_3_Core {
public:
    enum Tool { Browse, Brush, Polygon };
    using ColorMode = PointCloudColorMode;

    explicit PointCloudView(QWidget* parent = nullptr) : QOpenGLWidget(parent) {
        m_emptyOverlay.setText(PointCloudWindow::tr(
                "Open a BIN, PLY, or PCD point cloud to begin."));
        m_emptyOverlay.setAlignment(Qt::AlignCenter);
        m_emptyOverlay.setStyleSheet(
                "color: #cbd2df; background: transparent;");
        m_emptyOverlay.setAttribute(Qt::WA_TransparentForMouseEvents);
        // The live upstream window uses CuboidViewport even for segmentation.
        m_camera.perspective = true;
        m_camera.minimumScale = m_camera.perspectiveMinimumScale();
        m_camera.maximumScale = m_camera.perspectiveMaximumScale();
        QSurfaceFormat surface = format();
        surface.setVersion(3, 3);
        surface.setProfile(QSurfaceFormat::CoreProfile);
        surface.setDepthBufferSize(24);
        surface.setSamples(4);
        setFormat(surface);
        setFocusPolicy(Qt::StrongFocus);
        m_focusAnimation.setObjectName(
                QStringLiteral("CuboidPerspectiveFocusAnimation"));
        m_focusAnimation.setEasingCurve(QEasingCurve::Linear);
        m_focusAnimation.setStartValue(0.0);
        m_focusAnimation.setEndValue(1.0);
        connect(&m_focusAnimation, &QVariantAnimation::valueChanged, this,
                [this](const QVariant& value) {
                    double progress = value.toDouble();
                    if (progress < 1)
                        progress = -std::expm1(-focusDecay() *
                                               m_focusAnimation.currentTime() /
                                               1000.0);
                    for (int axis = 0; axis < 3; ++axis)
                        m_camera.center[axis] = m_focusStart.center[axis] +
                                                (m_focusTarget.center[axis] -
                                                 m_focusStart.center[axis]) *
                                                        progress;
                    m_camera.setScale(
                            m_focusStart.scale +
                            (m_focusTarget.scale - m_focusStart.scale) *
                                    progress);
                    m_camera.yaw =
                            m_focusStart.yaw +
                            (m_focusTarget.yaw - m_focusStart.yaw) * progress;
                    m_camera.pitch = m_focusStart.pitch + (m_focusTarget.pitch -
                                                           m_focusStart.pitch) *
                                                                  progress;
                    update();
                });
    }
    std::function<void(const QVector<int>&)> onSelection;
    std::function<void(int)> onCuboidSelected;
    std::function<void(const PointCloudCuboid&)> onCuboidEdited;
    std::function<void(const CuboidVector&, const CuboidVector&)>
            onCuboidCreated;
    std::function<void()> onCreationCancelled;
    std::function<void()> onCreationPreviewChanged;
    // Upstream selection_started/cancelled/completed: the window recomputes
    // the finish/cancel action state whenever the polygon or the brush
    // stroke starts or ends.
    std::function<void()> onSelectionStateChanged;
    const PointCloudCuboid* creationPreview() const {
        return m_hasCreationPreview ? &m_creationPreview : nullptr;
    }
    void setEditPreview(const PointCloudCuboid* box) {
        m_hasEditPreview = box != nullptr;
        if (box) m_editPreview = *box;
        update();
    }
    void setCreating(bool value) {
        m_focusAnimation.stop();
        m_creating = value;
        const bool hadPreview = m_hasCreationPreview;
        m_hasCreationPreview = false;
        setMouseTracking(value);
        setCursor(value ? Qt::CrossCursor : Qt::ArrowCursor);
        update();
        if (hadPreview && onCreationPreviewChanged) onCreationPreviewChanged();
    }
    void initializeCreationPreview() {
        updateCreationPreview(mapFromGlobal(QCursor::pos()));
    }
    std::function<void(const QString&)> onSelectionError;
    // Emits "top"/"front"/"side" after a preset view and "" after any other
    // camera move (upstream camera_view_changed).
    std::function<void(const QString&)> onViewChanged;
    std::function<void()> onResized;
    bool detection = false;
    int selectedCuboid = 0;
    QSet<int> hiddenCuboids;
    QMap<quint16, QString> classNames;
    void setFrame(const PointCloudFrame* frame) {
        m_focusAnimation.stop();
        m_frame = frame;
        m_geometryDirty = true;
        rebuildVisibleIndices();
        rebuildIntensityRange();
        m_hasEditPreview = false;
        setCreating(false);
        m_camera.yaw = -45;
        m_camera.pitch = 35;
        fit();
        updateColors();
    }
    bool prepareFrame(const PointCloudFrame* frame, QString* error) {
        const auto* previous = m_frame;
        const auto camera = m_camera;
        setFrame(frame);
        // Hidden workspaces have no drawable yet. Validate the real buffers
        // before the window replaces its document and undo history.
        if (!isVisible()) return true;
        if (isValid()) {
            makeCurrent();
            for (int i = 0; i < 8 && glGetError() != GL_NO_ERROR; ++i) {
            }
            doneCurrent();
        }
        const auto image = grabFramebuffer();
        bool valid = false;
        if (isValid()) {
            makeCurrent();
            m_vbo.bind();
            const int positionBytes = m_vbo.size();
            m_vbo.release();
            m_colorsVbo.bind();
            const int colorBytes = m_colorsVbo.size();
            m_colorsVbo.release();
            valid = m_shader.isLinked() && !image.isNull() &&
                    defaultFramebufferObject() &&
                    glCheckFramebufferStatus(GL_FRAMEBUFFER) ==
                            GL_FRAMEBUFFER_COMPLETE &&
                    (frame->points.isEmpty() ||
                     (positionBytes ==
                              frame->points.size() * 3 * int(sizeof(float)) &&
                      colorBytes == positionBytes)) &&
                    glGetError() == GL_NO_ERROR;
            doneCurrent();
        }
        if (valid) return true;
        setFrame(previous);
        m_camera = camera;
        if (error)
            *error = QCoreApplication::translate(
                    "PointCloudView", "Point-cloud rendering failed");
        return false;
    }
    void setTool(Tool tool) {
        m_tool = tool;
        cancelPolygon();
    }
    Tool tool() const { return m_tool; }
    void setThrough(bool value) { m_through = value; }
    void setPointSize(int size) {
        m_pointSize = size;
        update();
    }
    QColor pointColorAt(int index) const {
        const auto color = pointColor(index);
        return QColor::fromRgbF(color.x(), color.y(), color.z());
    }
    QVector3D pointColor(int index) const {
        if (!m_frame || index < 0 || index >= m_frame->points.size())
            return {128 / 255.f, 155 / 255.f, 176 / 255.f};
        const QVector4D& point = m_frame->points[index];
        const quint32 label =
                index < m_frame->labels.size() ? m_frame->labels[index] : 0;
        const QColor* rgb =
                index < m_frame->rgb.size() ? &m_frame->rgb[index] : nullptr;
        return selectedTint(
                pointCloudDisplayColor(label, point.w(), rgb, m_colorMode,
                                       m_pointSemanticColors, m_intensityLow,
                                       m_intensityHigh),
                label);
    }
    // Upstream _refresh_display: the selected instance rows tint their points
    // toward the highlight color (40% display color, 60% [1, .85, .2]).
    void setSelectedLabels(const QSet<quint32>& labels) {
        if (m_selectedLabels == labels) return;
        m_selectedLabels = labels;
        updateColors();
    }
    QVector3D selectedTint(const QVector3D& color, quint32 label) const {
        if (!label || !m_selectedLabels.contains(label)) return color;
        return {color.x() * 0.4f + 0.6f, color.y() * 0.4f + 0.51f,
                color.z() * 0.4f + 0.12f};
    }
    void setBrushSize(int size) { m_brushSize = size; }
    void setColorMode(ColorMode mode) {
        if (m_colorMode == mode) return;
        m_colorMode = mode;
        updateColors();
    }
    void setVisibility(const QSet<quint16>& hiddenSemantics,
                       const QSet<quint32>& hiddenInstances) {
        m_hiddenSemantics = hiddenSemantics;
        m_hiddenInstances = hiddenInstances;
        rebuildVisibleIndices();
        // Upstream set_visible_mask cancels an unfinished selection: the
        // stroke was drawn against a filter that no longer holds.
        cancelPolygon();
        m_upload = true;
        update();
    }
    const QVector<int>& visibleIndices() const { return m_visibleIndices; }
    // Read-only camera state, for tests that assert what a gesture changed.
    const PointCloudViewTransform& camera() const { return m_camera; }
    // Test accessor: whether initializeGL has linked the point shader.
    bool rendererReady() const { return m_shader.isLinked(); }
    void setSemanticColors(const QHash<quint16, QColor>& colors) {
        if (m_semanticColors == colors) return;
        m_semanticColors = colors;
        update();
    }
    void setPointSemanticColors(const QHash<quint16, QColor>& colors) {
        if (m_pointSemanticColors == colors) return;
        m_pointSemanticColors = colors;
        updateColors();
    }
    void setView(int view) {
        m_focusAnimation.stop();
        m_camera.setView(view);
        update();
        static const char* const kNames[] = {"top", "front", "side"};
        if (view >= 0 && view < 3 && onViewChanged)
            onViewChanged(QString::fromLatin1(kNames[view]));
    }
    bool selectionActive() const { return !m_polygon.isEmpty() || m_brushing; }
    // Upstream _near_polygon_start: a closed contour needs three vertices and
    // the click within 10 logical pixels of the first one.
    bool nearPolygonStart(const QPointF& at) const {
        return m_polygon.size() >= 3 &&
               QLineF(at, m_polygon.first()).length() <= 10;
    }
    const QPolygonF& polygon() const { return m_polygon; }
    bool creating() const { return m_creating; }
    // Upstream move_camera: ignored while a selection is being drawn.
    void moveCamera(const QString& command) {
        if (!m_frame || m_frame->points.isEmpty() || selectionActive()) return;
        const auto start = m_camera;
        auto target = m_focusAnimation.state() == QAbstractAnimation::Running
                              ? m_focusTarget
                              : start;
        // Translation follows the currently displayed basis, while repeated
        // commands accumulate on the pending target (including full turns).
        const auto axes = start.basis();
        if (!target.moveCamera(command)) return;
        if (command == "U" || command == "O" || command == "J" ||
            command == "L") {
            const int axis = command == "U" || command == "O" ? 1 : 0;
            const double direction = command == "U" || command == "J" ? -2 : 2;
            target.center =
                    m_focusAnimation.state() == QAbstractAnimation::Running
                            ? m_focusTarget.center
                            : start.center;
            for (int i = 0; i < 3; ++i)
                target.center[i] += axes[axis][i] * direction;
        }
        animateCamera(start, target);
        if (onViewChanged) onViewChanged(QString());
        setFocus();
    }
    // Upstream reset_view: the default orientation fitted to all points.
    void resetView() {
        m_focusAnimation.stop();
        m_camera.yaw = -45;
        m_camera.pitch = 35;
        fit();
        if (onViewChanged) onViewChanged(QString());
    }
    void focusCuboid(const PointCloudCuboid& box) {
        m_focusAnimation.stop();
        const auto start = m_camera;
        auto target = start;
        target.focus(box, size());
        animateCamera(start, target);
    }
    void fit() {
        m_focusAnimation.stop();
        m_axes.clear();
        if (m_frame && !m_frame->points.isEmpty()) {
            m_camera.fit(m_frame->points, size());
            auto low = m_frame->points.first(), high = low;
            for (const auto& point : m_frame->points)
                for (int axis = 0; axis < 3; ++axis) {
                    low[axis] = std::min(low[axis], point[axis]);
                    high[axis] = std::max(high[axis], point[axis]);
                }
            const bool containsOrigin = low.x() <= 0 && low.y() <= 0 &&
                                        low.z() <= 0 && high.x() >= 0 &&
                                        high.y() >= 0 && high.z() >= 0;
            for (int axis = 0; axis < 3; ++axis)
                for (int end = 0; end < 2; ++end) {
                    for (int coordinate = 0; coordinate < 3; ++coordinate)
                        m_axes.append(float(
                                (containsOrigin ? 0
                                                : m_camera.center[coordinate]) +
                                (end && coordinate == axis ? 5 : 0)));
                    for (int color = 0; color < 3; ++color)
                        m_axes.append(color == axis ? 1 : 0);
                    m_axes.append(1);
                }
        }
        m_axesDirty = true;
        update();
    }
    void updateColors(const QVector<int>* indices = nullptr) {
        if (!indices) {
            m_colorsDirty = true;
            m_changedColors.clear();
        } else if (!m_colorsDirty) {
            for (int index : *indices) m_changedColors.insert(index);
        }
        m_upload = true;
        update();
    }
    void finishPolygon() {
        // Upstream returns without a message when no contour is being drawn.
        if (m_tool != Polygon || m_polygon.isEmpty()) return;
        // Upstream keeps an invalid contour active and reports the reason, so
        // the user can fix it instead of losing the drawn vertices.
        const QString error = pointCloudPolygonError(m_polygon);
        if (!error.isEmpty()) {
            if (onSelectionError) onSelectionError(error);
            return;
        }
        select(
                [this](const QPointF& p) {
                    return pointCloudPolygonContains(m_polygon, p);
                },
                false, m_polygon.boundingRect());
        m_polygon.clear();
        update();
        if (onSelectionStateChanged) onSelectionStateChanged();
    }
    void cancelPolygon() {
        const bool hadSelection = !m_polygon.isEmpty() || m_brushing;
        m_polygon.clear();
        m_brushing = false;
        m_hasBrushPosition = false;
        m_stroke.clear();
        update();
        if (hadSelection && onSelectionStateChanged) onSelectionStateChanged();
    }

protected:
    void resizeEvent(QResizeEvent* event) override {
        QOpenGLWidget::resizeEvent(event);
        m_emptyOverlay.setGeometry(rect());
        if (onResized) onResized();
    }
    void initializeGL() override {
        initializeOpenGLFunctions();
        glClearColor(0, 0, 0, 1);
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_PROGRAM_POINT_SIZE);
        float range[2] = {1, 1};
        glGetFloatv(GL_ALIASED_POINT_SIZE_RANGE, range);
        m_maxPointSize = std::max(1.0f, range[1]);
        m_vao.create();
        m_vao.bind();
        m_shader.create();
        m_shader.addShaderFromSourceCode(
                QOpenGLShader::Vertex,
                "#version 330 core\nlayout(location=0) in vec3 position;\n"
                "layout(location=1) in vec3 color;\nuniform mat4 matrix;\n"
                "uniform vec2 viewport; uniform float size, pointScale, "
                "maxPointSize;\n"
                "out vec3 shade; flat out uint owner;\n"
                "void main(){vec4 clip=matrix*vec4(position,1);"
                "float pixels=size; if(pointScale>0) "
                "pixels=floor(clamp(pointScale/"
                "max(clip.w,.1),1,maxPointSize)+.5);"
                "if(any(greaterThan(abs(clip.xyz),vec3(clip.w))) || "
                "clip.x>=clip.w || clip.y<=-clip.w)"
                "gl_Position=vec4(2,2,2,1); else {"
                "vec2 screen=(clip.xy/clip.w+1)*viewport*.5; "
                "screen.y=viewport.y-screen.y;"
                "screen=floor(screen)+vec2(mod(pixels,2)*.5); "
                "screen.y=viewport.y-screen.y;"
                "clip.xy=(screen/viewport*2-1)*clip.w; gl_Position=clip;}"
                "gl_PointSize=pixels;shade=color;owner=uint(gl_VertexID)+1u;}");
        m_shader.addShaderFromSourceCode(
                QOpenGLShader::Fragment,
                "#version 330 core\nin vec3 shade; flat in uint owner; uniform "
                "bool picking; out vec4 pixel;\n"
                "void "
                "main(){pixel=picking?vec4(float(owner&255u),float((owner>>8)&"
                "255u),"
                "float((owner>>16)&255u),float((owner>>24)&255u))/"
                "255:vec4(shade,1);}");
        m_shader.link();
        m_shader.bind();
        m_shader.enableAttributeArray(0);
        m_shader.enableAttributeArray(1);
        m_vbo.create();
        m_vbo.bind();
        m_shader.setAttributeBuffer(0, GL_FLOAT, 0, 3, 3 * sizeof(float));
        m_colorsVbo.create();
        m_colorsVbo.bind();
        m_shader.setAttributeBuffer(1, GL_FLOAT, 0, 3, 3 * sizeof(float));
        m_indicesVbo.create();
        m_indicesVbo.bind();
        m_shader.release();
        m_colorsVbo.release();
        m_vao.release();
        m_meshVao.create();
        m_meshVao.bind();
        m_meshVbo.create();
        m_meshVbo.bind();
        m_meshShader.addShaderFromSourceCode(
                QOpenGLShader::Vertex,
                "#version 330 core\nlayout(location=0) in vec3 position;"
                "layout(location=1) in vec4 color;uniform mat4 matrix;out vec4 "
                "shade;"
                "void "
                "main(){gl_Position=matrix*vec4(position,1);shade=color;}");
        m_meshShader.addShaderFromSourceCode(
                QOpenGLShader::Fragment,
                "#version 330 core\nin vec4 shade;out vec4 pixel;void "
                "main(){pixel=shade;}");
        m_meshShader.link();
        m_meshShader.bind();
        m_meshShader.enableAttributeArray(0);
        m_meshShader.enableAttributeArray(1);
        m_meshShader.setAttributeBuffer(0, GL_FLOAT, 0, 3, 7 * sizeof(float));
        m_meshShader.setAttributeBuffer(1, GL_FLOAT, 3 * sizeof(float), 4,
                                        7 * sizeof(float));
        m_meshShader.release();
        m_meshVbo.release();
        m_meshVao.release();
    }
    void paintGL() override {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
        glDisable(GL_DITHER);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        // Upstream paints the empty-cloud message in a separate QWidget
        // overlay, leaving the GL framebuffer clear for capture and picking.
        const bool empty = !m_frame || m_frame->points.isEmpty();
        m_emptyOverlay.setVisible(empty &&
                                  !property("captureGeometryOnly").toBool());
        if (empty) return;
        if (m_upload) upload();
        drawPoints(false);
        drawCuboids();
        if (property("captureGeometryOnly").toBool()) return;
        // QPainter overlays are in screen coordinates, independent of the
        // point-cloud depth buffer populated above.
        glDisable(GL_DEPTH_TEST);
        if (detection) {
            QPainter painter(this);
            painter.setRenderHint(QPainter::Antialiasing);
            const auto transform = matrix();
            auto boxes = m_frame->cuboids;
            if (m_hasEditPreview)
                for (auto& box : boxes)
                    if (box.id == m_editPreview.id) box = m_editPreview;
            if (m_hasCreationPreview) boxes.append(m_creationPreview);
            for (const auto& box : boxes) {
                if (hiddenCuboids.contains(box.id) ||
                    m_hiddenSemantics.contains(quint16(box.classId)))
                    continue;
                const auto corners = box.corners();
                QPointF screen[8];
                bool visible = false;
                double left = std::numeric_limits<double>::infinity(),
                       top = left;
                for (int i = 0; i < 8; ++i) {
                    const auto& p = corners[i];
                    const auto clip =
                            transform *
                            QVector4D(float(p[0]), float(p[1]), float(p[2]), 1);
                    if (clip.w() <= 0) continue;
                    screen[i] = {(clip.x() / clip.w() + 1) * width() / 2,
                                 (1 - clip.y() / clip.w()) * height() / 2};
                    left = std::min(left, screen[i].x());
                    top = std::min(top, screen[i].y());
                    visible = true;
                }
                if (!visible) continue;
                const QColor color = m_semanticColors.value(
                        quint16(box.classId), QColor("#64b5f6"));
                painter.setPen(
                        QPen(color, box.id == selectedCuboid ? 2.5 : 1.3));
                if (box.id != 0)
                    painter.drawText(
                            QPointF(left, top - 7),
                            QStringLiteral("#%1 %2%3")
                                    .arg(box.id)
                                    .arg(classNames.value(
                                                 quint16(box.classId),
                                                 QString::number(box.classId)),
                                         box.locked ? PointCloudWindow::tr(
                                                              " [locked]")
                                                    : QString()));
            }
            painter.setPen(QColor("#cbd2df"));
            painter.drawText(QPointF(12, 22), PointCloudWindow::tr("3D"));
        }
        if (!m_polygon.isEmpty()) {
            QPainter painter(this);
            painter.setPen(QPen(QColor(72, 160, 239), 2));
            painter.drawPolyline(m_polygon);
        }
        glEnable(GL_DEPTH_TEST);
    }
    void mousePressEvent(QMouseEvent* event) override {
        m_focusAnimation.stop();
        m_last = qtCompatMouseEventPos(event);
        if (detection && m_creating) {
            updateCreationPreview(m_last);
            return;
        }
        // Upstream ignores a second button pressed during a navigation.
        if (m_navigationButton != Qt::NoButton) return;
        m_navigationStart = m_last;
        m_navigationDragged = false;
        m_selectClick = detection && event->button() == Qt::LeftButton &&
                        !event->modifiers();
        // Upstream _mouse_press routes a control-click to the pan drag before
        // the polygon branch, so it never adds a vertex.
        if (m_tool == Polygon && event->button() == Qt::LeftButton &&
            !event->modifiers().testFlag(Qt::ControlModifier)) {
            // Upstream closes the contour when the click lands within 10
            // logical pixels of the first vertex, and ignores a repeated one.
            if (nearPolygonStart(m_last)) {
                finishPolygon();
                return;
            }
            if (m_polygon.isEmpty() || m_last != m_polygon.last()) {
                const bool started = m_polygon.isEmpty();
                m_polygon.append(m_last);
                if (started && onSelectionStateChanged)
                    onSelectionStateChanged();
            }
            update();
            return;
        }
        if (m_tool == Brush && event->button() == Qt::LeftButton) {
            m_brushing = true;
            m_hasBrushPosition = false;
            collectBrush(m_last);
            if (onSelectionStateChanged) onSelectionStateChanged();
            return;
        }
        m_panning = event->button() == Qt::RightButton ||
                    event->button() == Qt::MiddleButton ||
                    (event->button() == Qt::LeftButton &&
                     event->modifiers().testFlag(Qt::ControlModifier));
        m_orbiting = event->button() == Qt::LeftButton && !m_panning;
        m_navigationButton = event->button();
    }
    void mouseMoveEvent(QMouseEvent* event) override {
        const QPointF current = qtCompatMouseEventPos(event);
        if (detection && m_creating) {
            updateCreationPreview(current);
            return;
        }
        navigateTo(current);
    }
    void leaveEvent(QEvent* event) override {
        QOpenGLWidget::leaveEvent(event);
        if (!m_hasCreationPreview) return;
        m_hasCreationPreview = false;
        update();
        if (onCreationPreviewChanged) onCreationPreviewChanged();
    }
    void mouseReleaseEvent(QMouseEvent* event) override {
        // Upstream _mouse_release feeds the release position to _mouse_move, so
        // the drag ends where the pointer was released, and only the button
        // that started the navigation ends it.
        if (m_navigationButton != Qt::NoButton) {
            if (event->button() != m_navigationButton) return;
            navigateTo(qtCompatMouseEventPos(event));
        }
        if (m_selectClick && !m_navigationDragged && onCuboidSelected)
            onCuboidSelected(hitCuboid(qtCompatMouseEventPos(event)));
        m_selectClick = false;
        if (event->button() == Qt::LeftButton && m_brushing) {
            m_brushing = false;
            m_hasBrushPosition = false;
            QVector<int> indices;
            indices.reserve(m_stroke.size());
            for (int index : m_stroke) indices.append(index);
            m_stroke.clear();
            if (onSelection && !indices.isEmpty()) onSelection(indices);
            if (onSelectionStateChanged) onSelectionStateChanged();
        }
        m_panning = false;
        m_orbiting = false;
        m_navigationButton = Qt::NoButton;
    }
    void mouseDoubleClickEvent(QMouseEvent* event) override {
        // Upstream _mouse_double_click completes the contour explicitly.
        if (m_tool == Polygon && event->button() == Qt::LeftButton &&
            !event->modifiers().testFlag(Qt::ControlModifier)) {
            finishPolygon();
            event->accept();
            return;
        }
        if (detection && event->button() == Qt::LeftButton &&
            !event->modifiers()) {
            if (m_creating) {
                updateCreationPreview(qtCompatMouseEventPos(event));
                if (m_hasCreationPreview && onCuboidCreated)
                    onCuboidCreated(m_creationPreview.center,
                                    m_creationPreview.size);
            } else {
                const int id = hitCuboid(qtCompatMouseEventPos(event));
                if (onCuboidSelected) onCuboidSelected(id);
                if (id && m_frame) {
                    for (const auto& box : m_frame->cuboids)
                        if (box.id == id) {
                            focusCuboid(box);
                            break;
                        }
                } else
                    fit();
            }
            m_panning = m_orbiting = false;
            m_navigationButton = Qt::NoButton;
            m_selectClick = false;
            event->accept();
            return;
        }
        QOpenGLWidget::mouseDoubleClickEvent(event);
    }
    void wheelEvent(QWheelEvent* event) override {
        m_focusAnimation.stop();
        if (m_tool == Brush &&
            event->modifiers().testFlag(Qt::ControlModifier)) {
            m_brushSize = std::clamp(
                    m_brushSize + event->angleDelta().y() / 120 * 2, 2, 100);
        } else {
            const double previous = m_camera.scale;
            m_camera.zoom(event->angleDelta().y());
            if (!m_polygon.isEmpty()) {
                const QPointF center(width() / 2.0, height() / 2.0);
                for (auto& point : m_polygon)
                    point = center +
                            (point - center) * (previous / m_camera.scale);
            }
        }
        event->accept();
        update();
        if (detection && m_creating) {
            updateCreationPreview(qtCompatWheelEventPos(event));
        }
    }
    void keyPressEvent(QKeyEvent* event) override {
        if (detection && (m_tool == Browse || m_creating) && m_frame &&
            event->modifiers() == Qt::NoModifier) {
            int x = 0, y = 0;
            switch (event->key()) {
                case Qt::Key_Left:
                    x = -1;
                    break;
                case Qt::Key_Right:
                    x = 1;
                    break;
                case Qt::Key_Up:
                    y = 1;
                    break;
                case Qt::Key_Down:
                    y = -1;
                    break;
                default:
                    break;
            }
            if (x || y) {
                for (const auto& box : m_frame->cuboids)
                    if (box.id == selectedCuboid && !box.locked &&
                        onCuboidEdited) {
                        const auto changed = m_camera.nudgedCuboid(box, x, y);
                        cancelPolygon();
                        onCuboidEdited(changed);
                        event->accept();
                        return;
                    }
            }
        }
        const bool cameraLetter = event->modifiers() == Qt::AltModifier;
        const bool cameraArrow = event->modifiers() == Qt::ShiftModifier;
        QString command;
        if (cameraLetter &&
            (event->key() == Qt::Key_U || event->key() == Qt::Key_I ||
             event->key() == Qt::Key_O || event->key() == Qt::Key_J ||
             event->key() == Qt::Key_K || event->key() == Qt::Key_L))
            command = QChar(event->key());
        if (cameraArrow) {
            if (event->key() == Qt::Key_Left) command = "Left";
            if (event->key() == Qt::Key_Right) command = "Right";
            if (event->key() == Qt::Key_Up) command = "Up";
            if (event->key() == Qt::Key_Down) command = "Down";
        }
        if (!command.isEmpty() && m_frame && !m_frame->points.isEmpty() &&
            m_polygon.isEmpty() && !m_brushing) {
            moveCamera(command);
            event->accept();
            return;
        }
        if (event->key() == Qt::Key_Return || event->key() == Qt::Key_Enter)
            finishPolygon();
        else if (event->key() == Qt::Key_Escape) {
            cancelPolygon();
            if (m_creating) {
                setCreating(false);
                if (onCreationCancelled) onCreationCancelled();
            }
        } else
            QOpenGLWidget::keyPressEvent(event);
    }

private:
    QLabel m_emptyOverlay{this};
    void rebuildIntensityRange() {
        m_intensityLow = 0;
        m_intensityHigh = 1;
        if (!m_frame || m_frame->points.isEmpty()) return;
        double low = std::numeric_limits<double>::infinity();
        double high = -low;
        for (const auto& point : m_frame->points) {
            if (!std::isfinite(point.w())) continue;
            low = std::min(low, double(point.w()));
            high = std::max(high, double(point.w()));
        }
        if (std::isfinite(low)) {
            m_intensityLow = low;
            m_intensityHigh = high;
        }
    }
    void rebuildVisibleIndices() {
        const auto before = m_visibleIndices;
        m_visibleIndices.clear();
        if (!m_frame) return;
        m_visibleIndices.reserve(m_frame->points.size());
        for (int i = 0; i < m_frame->points.size(); ++i) {
            const quint32 label =
                    i < m_frame->labels.size() ? m_frame->labels[i] : 0;
            if (m_hiddenSemantics.contains(quint16(label)) ||
                m_hiddenInstances.contains(label))
                continue;
            m_visibleIndices.append(i);
        }
        if (before != m_visibleIndices || m_geometryDirty) {
            m_visibilityDirty = true;
            m_upload = true;
        }
    }
    void drawCuboids() {
        QVector<PointCloudCuboid> visible;
        if (detection)
            for (const auto& member : m_frame->cuboids) {
                const auto& box =
                        m_hasEditPreview && member.id == m_editPreview.id
                                ? m_editPreview
                                : member;
                if (!hiddenCuboids.contains(box.id) &&
                    !m_hiddenSemantics.contains(quint16(box.classId)))
                    visible.append(box);
            }
        if (m_axesDirty || visible != m_meshBoxes ||
            m_meshSelected != selectedCuboid ||
            m_meshColors != m_semanticColors ||
            m_meshPreviewActive != m_hasCreationPreview ||
            (m_hasCreationPreview && m_meshPreview != m_creationPreview)) {
            PointCloudCuboidMesh mesh;
            QString error;
            if (!pointCloudCuboidMesh(
                        visible, selectedCuboid, m_semanticColors,
                        m_hasCreationPreview ? &m_creationPreview : nullptr,
                        false, &mesh, &error)) {
                if (onSelectionError) onSelectionError(error);
                return;
            }
            mesh.vertices += m_axes;
            m_axesDirty = false;
            m_meshVbo.bind();
            m_meshVbo.allocate(mesh.vertices.constData(),
                               int(mesh.vertices.size() * sizeof(float)));
            m_meshVbo.release();
            m_meshFaces = mesh.faceVertices;
            m_meshCount = mesh.vertices.size() / 7;
            m_meshBoxes = visible;
            m_meshSelected = selectedCuboid;
            m_meshColors = m_semanticColors;
            m_meshPreviewActive = m_hasCreationPreview;
            m_meshPreview = m_creationPreview;
        }
        if (!m_meshCount) return;
        m_meshShader.bind();
        m_meshShader.setUniformValue("matrix", matrix());
        m_meshVao.bind();
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glDepthMask(GL_TRUE);
        const int axesStart = m_meshCount - m_axes.size() / 7;
        glLineWidth(1);
        glDrawArrays(GL_LINES, axesStart, m_meshCount - axesStart);
        glEnable(GL_BLEND);
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE,
                            GL_ONE_MINUS_SRC_ALPHA);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(1, 1);
        glDrawArrays(GL_TRIANGLES, 0, m_meshFaces);
        glDisable(GL_POLYGON_OFFSET_FILL);
        glDisable(GL_CULL_FACE);
        glLineWidth(1);
        glDrawArrays(GL_LINES, m_meshFaces, axesStart - m_meshFaces);
        glDisable(GL_BLEND);
        m_meshVao.release();
        m_meshShader.release();
    }
    // The pointer moved to `current`, on a move or on the releasing release.
    void navigateTo(const QPointF& current) {
        if (detection && (m_orbiting || m_panning) && !m_navigationDragged) {
            if (QLineF(current, m_navigationStart).length() <
                QApplication::startDragDistance())
                return;
            m_navigationDragged = true;
        }
        const QPointF delta = current - m_last;
        m_last = current;
        if (m_brushing)
            collectBrush(current);
        else if (m_orbiting) {
            m_camera.orbit(delta.x(), delta.y());
            update();
            // Upstream clears the fixed-view label as soon as the orbit moves.
            if ((delta.x() || delta.y()) && onViewChanged)
                onViewChanged(QString());
        } else if (m_panning) {
            m_camera.pan(delta.x(), delta.y(), height());
            if (m_tool == Polygon)
                for (auto& point : m_polygon) point += delta;
            update();
        }
    }
    int hitCuboid(const QPointF& at) const {
        if (!m_frame) return 0;
        QVector<PointCloudCuboid> visible;
        for (const auto& box : m_frame->cuboids) {
            if (hiddenCuboids.contains(box.id) ||
                m_hiddenSemantics.contains(quint16(box.classId)))
                continue;
            visible.append(box);
        }
        return m_camera.hit(at, size(), visible);
    }
    void updateCreationPreview(const QPointF& at) {
        if (!m_creating || !m_frame) return;
        if (!QRectF(rect()).contains(at)) {
            m_hasCreationPreview = false;
            update();
            if (onCreationPreviewChanged) onCreationPreviewChanged();
            return;
        }
        QVector<int> visible;
        visible.reserve(m_frame->points.size());
        for (int i = 0; i < m_frame->points.size(); ++i) {
            const auto label = m_frame->labels[i];
            if (!m_hiddenSemantics.contains(quint16(label)) &&
                !m_hiddenInstances.contains(label))
                visible.append(i);
        }
        PointCloudCuboid box;
        m_hasCreationPreview = false;
        if (m_camera.creationPreview(at, size(), m_frame->points, visible,
                                     &box)) {
            box.id = 0;
            m_creationPreview = box;
            m_hasCreationPreview = true;
        }
        update();
        if (onCreationPreviewChanged) onCreationPreviewChanged();
    }
    QMatrix4x4 matrix() const { return m_camera.matrix(size()); }
    void upload() {
        if (m_geometryDirty || m_visibilityDirty) {
            m_surfaceOwners = {};
            m_projectionValid = false;
        }
        const auto allocate = [this](QOpenGLBuffer& buffer,
                                     const QVector<float>& values,
                                     const char* counter) {
            buffer.bind();
            buffer.allocate(values.constData(),
                            int(values.size() * sizeof(float)));
            buffer.release();
            setProperty(counter, property(counter).toInt() + 1);
        };
        if (m_geometryDirty) {
            QVector<float> positions;
            positions.reserve(m_frame->points.size() * 3);
            for (const auto& point : m_frame->points)
                positions << point.x() << point.y() << point.z();
            allocate(m_vbo, positions, "positionUploads");
        }
        if (m_colorsDirty) {
            QVector<float> colors;
            colors.reserve(m_frame->points.size() * 3);
            for (int i = 0; i < m_frame->points.size(); ++i) {
                const auto color = pointColor(i);
                colors << color.x() << color.y() << color.z();
            }
            allocate(m_colorsVbo, colors, "colorUploads");
            setProperty("colorUploadPoints", m_frame->points.size());
        } else if (!m_changedColors.isEmpty()) {
            m_colorsVbo.bind();
            for (int index : m_changedColors) {
                const auto color = pointColor(index);
                const float rgb[] = {color.x(), color.y(), color.z()};
                m_colorsVbo.write(index * 3 * sizeof(float), rgb, sizeof(rgb));
            }
            m_colorsVbo.release();
            setProperty("colorUploads", property("colorUploads").toInt() + 1);
            setProperty("colorUploadPoints", m_changedColors.size());
        }
        if (m_visibilityDirty) {
            m_vao.bind();
            m_indicesVbo.bind();
            m_indicesVbo.allocate(m_visibleIndices.constData(),
                                  int(m_visibleIndices.size() * sizeof(int)));
            m_vao.release();
        }
        m_geometryDirty = m_colorsDirty = m_visibilityDirty = false;
        m_changedColors.clear();
        m_upload = false;
    }
    QSize physicalSize() const {
        return {std::max(1, qRound(width() * devicePixelRatioF())),
                std::max(1, qRound(height() * devicePixelRatioF()))};
    }
    float pointScale() const {
        return m_camera.perspective ? .05f * (m_pointSize / 2.0f) *
                                              physicalSize().height() / 2.0f
                                    : 0;
    }
    int pixelSize(float depth) const {
        if (!m_camera.perspective)
            return std::max(1, qRound(m_pointSize * devicePixelRatioF()));
        return int(std::floor(std::clamp(pointScale() / std::max(depth, .1f),
                                         1.0f, m_maxPointSize) +
                              .5f));
    }
    void drawPoints(bool picking) {
        m_shader.bind();
        m_shader.setUniformValue("matrix", matrix());
        m_shader.setUniformValue(
                "viewport",
                QVector2D(physicalSize().width(), physicalSize().height()));
        m_shader.setUniformValue(
                "size",
                float(std::max(1, qRound(m_pointSize * devicePixelRatioF()))));
        m_shader.setUniformValue("pointScale", pointScale());
        m_shader.setUniformValue("maxPointSize", m_maxPointSize);
        m_shader.setUniformValue("picking", picking);
        m_vao.bind();
        glDrawElements(GL_POINTS, m_visibleIndices.size(), GL_UNSIGNED_INT,
                       nullptr);
        m_vao.release();
        m_shader.release();
    }
    QImage captureSurface() {
        if (!isValid()) return {};
        if (!m_upload && !m_surfaceOwners.isNull() &&
            m_surfaceOwners.size() == physicalSize() &&
            m_surfaceMatrix == matrix() && m_surfacePointSize == m_pointSize)
            return m_surfaceOwners;
        makeCurrent();
        for (int i = 0; i < 8 && glGetError() != GL_NO_ERROR; ++i) {
        }
        if (m_upload) upload();
        QImage owners;
        {
            QOpenGLFramebufferObjectFormat format;
            format.setAttachment(
                    QOpenGLFramebufferObject::CombinedDepthStencil);
            format.setInternalTextureFormat(GL_RGBA8);
            QOpenGLFramebufferObject framebuffer(physicalSize(), format);
            if (framebuffer.isValid() && framebuffer.bind()) {
                const bool blend = glIsEnabled(GL_BLEND),
                           dither = glIsEnabled(GL_DITHER),
                           srgb = glIsEnabled(GL_FRAMEBUFFER_SRGB);
                glDisable(GL_BLEND);
                glDisable(GL_DITHER);
                glDisable(GL_FRAMEBUFFER_SRGB);
                GLboolean depthWrite = GL_TRUE;
                glGetBooleanv(GL_DEPTH_WRITEMASK, &depthWrite);
                glEnable(GL_DEPTH_TEST);
                glDepthFunc(GL_LESS);
                glDepthMask(GL_TRUE);
                glViewport(0, 0, physicalSize().width(),
                           physicalSize().height());
                glClearColor(0, 0, 0, 0);
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                drawPoints(true);
                owners = QImage(physicalSize(), QImage::Format_RGBA8888);
                if (!owners.isNull()) {
                    glReadPixels(0, 0, owners.width(), owners.height(), GL_RGBA,
                                 GL_UNSIGNED_BYTE, owners.bits());
                    if (glGetError() != GL_NO_ERROR)
                        owners = {};
                    else
                        owners = owners.mirrored(false, true);
                }
                glDepthMask(depthWrite);
                if (blend) glEnable(GL_BLEND);
                if (dither) glEnable(GL_DITHER);
                if (srgb) glEnable(GL_FRAMEBUFFER_SRGB);
                glClearColor(0, 0, 0, 1);
            }
            glBindFramebuffer(GL_FRAMEBUFFER, defaultFramebufferObject());
        }
        doneCurrent();
        setProperty("surfacePickingAvailable", !owners.isNull());
        m_surfaceOwners = owners;
        m_surfaceMatrix = matrix();
        m_surfacePointSize = m_pointSize;
        return owners;
    }
    void collectBrush(const QPointF& at) {
        const QPointF start =
                m_brushing && m_hasBrushPosition ? m_brushPosition : at;
        m_brushPosition = at;
        m_hasBrushPosition = true;
        select(
                [this, start, at](const QPointF& p) {
                    const QPointF axis = at - start;
                    const double squared = QPointF::dotProduct(axis, axis);
                    const double t =
                            squared > 0 ? std::clamp(QPointF::dotProduct(
                                                             p - start, axis) /
                                                             squared,
                                                     0.0, 1.0)
                                        : 0;
                    return QLineF(p, start + axis * t).length() <= m_brushSize;
                },
                true,
                QRectF(start, at).normalized().adjusted(
                        -m_brushSize, -m_brushSize, m_brushSize, m_brushSize));
    }
    void select(const std::function<bool(const QPointF&)>& contains,
                bool accumulate = false,
                const QRectF& bounds = {}) {
        if (!m_frame || !onSelection) return;
        if (!isValid()) {
            if (onSelectionError)
                onSelectionError(PointCloudWindow::tr(
                        "The OpenGL viewport is not ready for selection."));
            return;
        }
        QImage owners;
        if (!m_through) {
            owners = captureSurface();
            if (owners.isNull()) {
                if (onSelectionError)
                    onSelectionError(PointCloudWindow::tr(
                            "The OpenGL viewport is not ready for selection."));
                return;
            }
        } else if (m_upload) {
            makeCurrent();
            upload();
            doneCurrent();
        }
        const QMatrix4x4 transform = matrix();
        const QSize size = physicalSize();
        const double ratio = devicePixelRatioF();
        const QRect region =
                QRectF(bounds.topLeft() * ratio, bounds.bottomRight() * ratio)
                        .toAlignedRect()
                        .intersected(QRect(QPoint(0, 0), size));
        if (region.isEmpty()) return;
        if (!m_projectionValid || m_projectionMatrix != transform ||
            m_projectionSize != size || m_projectionPointSize != m_pointSize) {
            m_projected.fill({}, m_visibleIndices.size());
            m_tileColumns = (size.width() + 15) / 16;
            const int tileRows = (size.height() + 15) / 16;
            m_selectionTiles.clear();
            m_selectionTiles.resize(m_tileColumns * tileRows);
            m_selectionMaxPixels = 1;
            // O(n + viewport tiles), O(n + viewport tiles) storage. A point
            // belongs to its center tile once; queries expand by the largest
            // footprint so even a large perspective point cannot be missed.
            for (int local = 0; local < m_visibleIndices.size(); ++local) {
                const auto clip =
                        transform *
                        QVector4D(m_frame->points[m_visibleIndices[local]]
                                          .toVector3D(),
                                  1);
                if (clip.w() <= 0) continue;
                const float depth = clip.z() / clip.w();
                const double x = (clip.x() / clip.w() + 1) * size.width() / 2.0,
                             y = (1 - clip.y() / clip.w()) * size.height() /
                                 2.0;
                if (!std::isfinite(x) || !std::isfinite(y) || depth < -1 ||
                    depth > 1 || x < 0 || y < 0 || x >= size.width() ||
                    y >= size.height())
                    continue;
                const int pixels = pixelSize(clip.w());
                m_projected[local] = {QPoint(int(std::floor(x)) - pixels / 2,
                                             int(std::floor(y)) - pixels / 2),
                                      depth, pixels};
                m_selectionTiles[(int(y) / 16) * m_tileColumns + int(x) / 16]
                        .append(local);
                m_selectionMaxPixels = std::max(m_selectionMaxPixels, pixels);
            }
            m_projectionMatrix = transform;
            m_projectionSize = size;
            m_projectionPointSize = m_pointSize;
            m_projectionValid = true;
            setProperty("selectionProjectionBuilds", ++m_projectionBuilds);
        }
        const int margin = (m_selectionMaxPixels + 1) / 2;
        const QRect tileRegion =
                region.adjusted(-margin, -margin, margin, margin)
                        .intersected(QRect(QPoint(0, 0), size));
        QVector<int> candidates;
        for (int y = tileRegion.top() / 16; y <= tileRegion.bottom() / 16; ++y)
            for (int x = tileRegion.left() / 16; x <= tileRegion.right() / 16;
                 ++x)
                candidates += m_selectionTiles[y * m_tileColumns + x];
        // O(k log k), needed only for source point order after gathering tiles.
        std::sort(candidates.begin(), candidates.end());
        setProperty("selectionCandidateCount", candidates.size());
        QVector<int> selected;
        for (int local : candidates) {
            const auto& p = m_projected[local];
            bool hit = false;
            for (int y = std::max(region.top(), p.origin.y());
                 y < std::min(region.bottom() + 1, p.origin.y() + p.size) &&
                 !hit;
                 ++y)
                for (int x = std::max(region.left(), p.origin.x());
                     x < std::min(region.right() + 1, p.origin.x() + p.size);
                     ++x) {
                    if (!contains(QPointF((x + .5) / ratio, (y + .5) / ratio)))
                        continue;
                    if (!m_through) {
                        const auto* rgba = owners.constScanLine(y) + x * 4;
                        const quint32 owner = quint32(rgba[0]) |
                                              (quint32(rgba[1]) << 8) |
                                              (quint32(rgba[2]) << 16) |
                                              (quint32(rgba[3]) << 24);
                        if (!owner || owner > quint32(m_frame->points.size()))
                            continue;
                        // Equal-depth points sharing a footprint all remain
                        // selectable, including ties hidden by GL_LESS.
                        if (owner != quint32(m_visibleIndices[local] + 1)) {
                            const auto found = std::lower_bound(
                                    m_visibleIndices.cbegin(),
                                    m_visibleIndices.cend(), int(owner) - 1);
                            if (found == m_visibleIndices.cend() ||
                                *found != int(owner) - 1)
                                continue;
                            const auto& front = m_projected[int(
                                    found - m_visibleIndices.cbegin())];
                            if (front.origin != p.origin ||
                                front.depth != p.depth)
                                continue;
                        }
                    }
                    hit = true;
                    break;
                }
            if (hit) selected.append(m_visibleIndices[local]);
        }
        if (accumulate)
            for (int index : selected) m_stroke.insert(index);
        else if (!selected.isEmpty())
            onSelection(selected);
    }

    void animateCamera(const PointCloudViewTransform& start,
                       const PointCloudViewTransform& target) {
        m_focusAnimation.stop();
        m_focusStart = start;
        m_focusTarget = target;
        double delta = std::max(
                {std::abs(target.scale - start.scale) /
                         PointCloudViewTransform::tangent(),
                 std::abs(target.yaw - start.yaw) * std::acos(-1.0) / 180,
                 std::abs(target.pitch - start.pitch) * std::acos(-1.0) / 180,
                 1e-5});
        for (int axis = 0; axis < 3; ++axis)
            delta = std::max(
                    delta, std::abs(target.center[axis] - start.center[axis]));
        m_focusAnimation.setDuration(std::max(
                1,
                int(std::ceil(std::log(delta / 1e-5) / focusDecay() * 1000))));
        m_camera = start;
        m_focusAnimation.start();
        update();
    }

    const PointCloudFrame* m_frame = nullptr;
    QOpenGLVertexArrayObject m_vao;
    QOpenGLBuffer m_vbo{QOpenGLBuffer::VertexBuffer};
    QOpenGLBuffer m_colorsVbo{QOpenGLBuffer::VertexBuffer};
    QOpenGLBuffer m_indicesVbo{QOpenGLBuffer::IndexBuffer};
    QOpenGLShaderProgram m_shader;
    QOpenGLVertexArrayObject m_meshVao;
    QOpenGLBuffer m_meshVbo{QOpenGLBuffer::VertexBuffer};
    QOpenGLShaderProgram m_meshShader;
    QVector<float> m_axes;
    bool m_axesDirty = true;
    QVector<PointCloudCuboid> m_meshBoxes;
    QHash<quint16, QColor> m_meshColors;
    PointCloudCuboid m_meshPreview;
    int m_meshSelected = -1, m_meshFaces = 0, m_meshCount = 0;
    bool m_meshPreviewActive = false;
    PointCloudViewTransform m_camera;
    QVariantAnimation m_focusAnimation{this};
    PointCloudViewTransform m_focusStart, m_focusTarget;
    static double focusDecay() { return -60 * std::log(0.95); }
    int m_pointSize = 2;
    int m_brushSize = 14;
    Tool m_tool = Browse;
    ColorMode m_colorMode = ColorMode::Semantic;
    // Upstream _refresh_display: the label codes of the selected instance
    // rows, tinted in the display colors.
    QSet<quint32> m_selectedLabels;
    bool m_upload = true;
    bool m_geometryDirty = true, m_colorsDirty = true, m_visibilityDirty = true;
    QSet<int> m_changedColors;
    bool m_through = false;
    bool m_brushing = false;
    bool m_hasBrushPosition = false;
    QPointF m_brushPosition;
    float m_maxPointSize = 1;
    struct Projected {
        QPoint origin;
        float depth = 0;
        int size = 0;
    };
    QVector<Projected> m_projected;
    QVector<QVector<int>> m_selectionTiles;
    QMatrix4x4 m_projectionMatrix;
    QSize m_projectionSize;
    int m_projectionPointSize = 0, m_selectionMaxPixels = 1, m_tileColumns = 0;
    int m_projectionBuilds = 0;
    bool m_projectionValid = false;
    QImage m_surfaceOwners;
    QMatrix4x4 m_surfaceMatrix;
    int m_surfacePointSize = 0;
    bool m_creating = false;
    bool m_hasCreationPreview = false;
    PointCloudCuboid m_creationPreview;
    bool m_hasEditPreview = false;
    PointCloudCuboid m_editPreview;
    QPointF m_navigationStart;
    bool m_navigationDragged = false;
    bool m_selectClick = false;
    Qt::MouseButton m_navigationButton = Qt::NoButton;
    bool m_panning = false;
    bool m_orbiting = false;
    QPointF m_last;
    QPolygonF m_polygon;
    QSet<int> m_stroke;
    QVector<int> m_visibleIndices;
    QSet<quint16> m_hiddenSemantics;
    double m_intensityLow = 0;
    double m_intensityHigh = 1;
    QSet<quint32> m_hiddenInstances;
    QHash<quint16, QColor> m_semanticColors;
    QHash<quint16, QColor> m_pointSemanticColors;
};
