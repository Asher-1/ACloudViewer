// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QAbstractButton>
#include <QAction>
#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDeadlineTimer>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QEventLoop>
#include <QFile>
#include <QFileDialog>
#include <QGraphicsScene>
#include <QGraphicsView>
#include <QGridLayout>
#include <QHash>
#include <QHelpEvent>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeyEvent>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QLineF>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QMouseEvent>
#include <QOpenGLFunctions>
#include <QOpenGLWidget>
#include <QPaintEngine>
#include <QPainter>
#include <QPainterPath>
#include <QProgressDialog>
#include <QPushButton>
#include <QRadioButton>
#include <QScreen>
#include <QSettings>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QStackedWidget>
#include <QStatusBar>
#include <QStyleOptionViewItem>
#include <QStyledItemDelegate>
#include <QTabWidget>
#include <QTemporaryDir>
#include <QTextItem>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>
#include <QToolTip>
#include <QVariantAnimation>
#include <QWheelEvent>
#include <QWindow>
#include <QtEndian>
#include <QtTest/QtTest>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>

#include "PointCloudCameraPanel.h"
#include "PointCloudControls.h"
#include "PointCloudCuboidView.h"
#include "PointCloudDatasetExporter.h"
#include "PointCloudIcons.h"
#include "PointCloudTaskDialog.h"
#include "PointCloudView.h"
#include "PointCloudWindow.h"
#include "QtCompat.h"
// Direct input synthesis via QApplication::sendEvent, so the suite keeps
// its GoogleTest assertions (tests/README.md) without linking the Qt
// test library. Default positions match the removed helpers
// (the center of the target widget).
namespace {

QPoint synthesizedPos(const QWidget* widget, const QPoint& pos) {
    return pos.isNull() ? QRect(QPoint(0, 0), widget->size()).center() : pos;
}

void sendMouseEvent(QWidget* widget,
                    QEvent::Type type,
                    Qt::MouseButton button,
                    Qt::MouseButtons buttons,
                    Qt::KeyboardModifiers modifiers,
                    const QPoint& pos) {
    const QPoint center = synthesizedPos(widget, pos);
    QMouseEvent event(type, QPointF(center),
                      QPointF(widget->mapToGlobal(center)), button, buttons,
                      modifiers);
    QApplication::sendEvent(widget, &event);
}

void testMouseMove(QWidget* widget, const QPoint& pos = QPoint()) {
    sendMouseEvent(widget, QEvent::MouseMove, Qt::NoButton, Qt::NoButton,
                   Qt::NoModifier, pos);
}

void testMousePress(QWidget* widget,
                    Qt::MouseButton button,
                    Qt::KeyboardModifiers modifiers,
                    const QPoint& pos = QPoint()) {
    sendMouseEvent(widget, QEvent::MouseButtonPress, button, button, modifiers,
                   pos);
}

void testMouseRelease(QWidget* widget,
                      Qt::MouseButton button,
                      Qt::KeyboardModifiers modifiers,
                      const QPoint& pos = QPoint()) {
    sendMouseEvent(widget, QEvent::MouseButtonRelease, button, Qt::NoButton,
                   modifiers, pos);
}

void testMouseClick(QWidget* widget,
                    Qt::MouseButton button,
                    Qt::KeyboardModifiers modifiers,
                    const QPoint& pos = QPoint()) {
    testMousePress(widget, button, modifiers, pos);
    testMouseRelease(widget, button, modifiers, pos);
}

void testMouseDClick(QWidget* widget,
                     Qt::MouseButton button,
                     Qt::KeyboardModifiers modifiers,
                     const QPoint& pos = QPoint()) {
    sendMouseEvent(widget, QEvent::MouseButtonDblClick, button, button,
                   modifiers, pos);
}

void testKeyClick(QWidget* widget, Qt::Key key) {
    QKeyEvent press(QEvent::KeyPress, key, Qt::NoModifier);
    QApplication::sendEvent(widget, &press);
    QKeyEvent release(QEvent::KeyRelease, key, Qt::NoModifier);
    QApplication::sendEvent(widget, &release);
}

void testWait(int milliseconds) {
    const QDeadlineTimer deadline(milliseconds);
    while (!deadline.hasExpired())
        QApplication::processEvents(QEventLoop::AllEvents, 50);
}

}  // namespace

static QWheelEvent wheelEvent(
        const QPointF& position,
        const QPointF& globalPosition,
        int delta,
        Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
#if QT_VERSION >= QT_VERSION_CHECK(5, 12, 0)
    return QWheelEvent(position, globalPosition, QPoint(), QPoint(0, delta),
                       Qt::NoButton, modifiers, Qt::NoScrollPhase, false);
#else
    return QWheelEvent(position, globalPosition, QPoint(), QPoint(0, delta),
                       delta, Qt::Vertical, Qt::NoButton, modifiers,
                       Qt::NoScrollPhase, Qt::MouseEventNotSynthesized, false);
#endif
}

namespace {
QString screenshotPath;
QString fixturePath;
// The shared class list stores the class ID in UserRole.
int classListRow(QListWidget* list, int id) {
    if (!list) return -1;
    for (int row = 0; row < list->count(); ++row)
        if (list->item(row)->data(Qt::UserRole).toInt() == id) return row;
    return -1;
}
// Upstream PointCloudListWidget control rectangles, in viewport coordinates.
struct RowControls {
    QRect lock, eye, remove;
};
RowControls rowControls(QListWidget* list, int row, bool allowRemove) {
    const QRect rect = list->visualItemRect(list->item(row));
    const QRect remove(rect.right() - 27, rect.center().y() - 12, 24, 24);
    return {remove.translated(allowRemove ? -48 : -24, 0),
            remove.translated(allowRemove ? -24 : 0, 0), remove};
}
void clickControl(QListWidget* list, const QRect& rect) {
    const QPoint position = rect.center();
    QMouseEvent down(QEvent::MouseButtonPress, position, Qt::LeftButton,
                     Qt::LeftButton, Qt::NoModifier);
    QMouseEvent up(QEvent::MouseButtonRelease, position, Qt::LeftButton,
                   Qt::NoButton, Qt::NoModifier);
    QApplication::sendEvent(list->viewport(), &down);
    QApplication::sendEvent(list->viewport(), &up);
    QApplication::processEvents();
}
bool triggerAction(QWidget* window, const QString& name) {
    auto* action = window->findChild<QAction*>(name);
    if (!action || !action->isEnabled()) return false;
    action->trigger();
    return true;
}
// Upstream test_export_dialog.py and test_cuboids.py patch QMessageBox while a
// worker thread runs. The local dialog is modal and the action blocks inside
// it, so this driver reacts on a timer while the action is on the stack.
struct ModalDriver {
    explicit ModalDriver(QWidget* parent, int interval = 10) : window(parent) {
        timer.setInterval(interval);
        timer.setTimerType(Qt::PreciseTimer);
        QObject::connect(&timer, &QTimer::timeout, window, [this]() {
            if (activeWarning()) return;
            if (onTick) onTick();
        });
        // A QTimer does not fire again while its own timeout handler is on the
        // stack, so a warning raised by onTick runs a nested loop that only a
        // second timer can reach.
        dismiss.setInterval(10);
        QObject::connect(&dismiss, &QTimer::timeout, window, [this]() {
            auto* box = activeWarning();
            if (!box) return;
            // Upstream separates _error reports from _confirm questions and
            // the leave decision: a report (a single Ok button) is a warning,
            // any decision box is answered and recorded as a confirmation.
            if (box->standardButtons() == QMessageBox::Ok)
                warnings.append(box->text());
            else
                confirmations.append(box->text());
            if (auto* button = box->button(answer))
                button->click();
            else
                box->accept();
        });
    }
    ~ModalDriver() {
        timer.stop();
        dismiss.stop();
    }
    void start() {
        dismiss.start();
        timer.start();
    }
    static QMessageBox* activeWarning() {
        return qobject_cast<QMessageBox*>(QApplication::activeModalWidget());
    }
    // The answer given to the next message box.
    QMessageBox::StandardButton answer = QMessageBox::Ok;
    QWidget* window;
    QTimer timer, dismiss;
    QStringList warnings;
    QStringList confirmations;
    std::function<void()> onTick;
};
bool triggerText(QWidget* window, const QString& text) {
    for (auto* action : window->findChildren<QAction*>())
        if (action->isEnabled() && action->text() == text) {
            action->trigger();
            return true;
        }
    return false;
}
void sendMouse(QWidget* target,
               QEvent::Type type,
               const QPointF& point,
               Qt::MouseButton button,
               Qt::MouseButtons buttons,
               Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
    QMouseEvent event(type, point, button, buttons, modifiers);
    QApplication::sendEvent(target, &event);
}
// Screen position of a world point in the perspective main view.
QPointF perspectiveProject(const PointCloudViewTransform& camera,
                           const QSize& size,
                           const CuboidVector& world) {
    const QVector4D clip =
            camera.matrix(size) * QVector4D(world[0], world[1], world[2], 1);
    return {(clip.x() / clip.w() + 1) * size.width() / 2,
            (1 - clip.y() / clip.w()) * size.height() / 2};
}
// Vertical extent of a box on the main view, in pixels.
double projectedHeight(const PointCloudView& view,
                       const PointCloudCuboid& box) {
    double low = std::numeric_limits<double>::infinity(), high = -low;
    for (const auto& corner : box.corners()) {
        const double y =
                perspectiveProject(view.camera(), view.size(), corner).y();
        low = std::min(low, y);
        high = std::max(high, y);
    }
    return high - low;
}
// PointCloudView has no Q_OBJECT (it exposes no signals/slots), so Qt 6.10's
// QObject::findChild static_assert rejects it. Locate the uniquely named main
// view through its QOpenGLWidget base and cast at the call site.
QOpenGLWidget* findPointCloudView(QWidget* root) {
    return root->findChild<QOpenGLWidget*>(
            QStringLiteral("PointCloudMainView"));
}
QByteArray fileBytes(const QString& path) {
    QFile file(path);
    return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
}
// The three orthographic views, in the upstream views[1:3] order.
QVector<PointCloudCuboidView*> sideViews(QWidget* window) {
    QVector<PointCloudCuboidView*> sides;
    for (const auto* name :
         {"CuboidView_0_1", "CuboidView_0_2", "CuboidView_1_2"}) {
        auto* side = static_cast<PointCloudCuboidView*>(
                window->findChild<QWidget*>(name));
        if (side) sides.append(side);
    }
    return sides;
}
QVector<CuboidVector> fixturePoints(const QByteArray& data) {
    QVector<CuboidVector> points;
    for (int offset = 0; offset + 16 <= data.size(); offset += 16) {
        CuboidVector point{};
        for (int axis = 0; axis < 3; ++axis) {
            const auto bits =
                    qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(
                            data.constData() + offset + 4 * axis));
            float value = 0;
            std::memcpy(&value, &bits, 4);
            point[axis] = value;
        }
        points.append(point);
    }
    return points;
}
QVector<QPointF> sideCloud(PointCloudCuboidView* side,
                           const QVector<CuboidVector>& points) {
    QVector<QPointF> projected;
    for (const auto& point : points) projected.append(side->project(point));
    return projected;
}
// Two opposite corner handles stand for the projected box.
QVector<QPointF> sideHandles(const PointCloudCuboidView* side) {
    return {side->handlePosition(1), side->handlePosition(4)};
}
QVector<QPointF> sideCorners(const PointCloudCuboidView* side,
                             const PointCloudCuboid& box) {
    QVector<QPointF> projected;
    for (const auto& corner : box.corners())
        projected.append(side->project(corner));
    return projected;
}
bool near(const QVector<QPointF>& a,
          const QVector<QPointF>& b,
          double tolerance) {
    if (a.size() != b.size()) return false;
    for (int i = 0; i < a.size(); ++i)
        if (QLineF(a[i], b[i]).length() > tolerance) return false;
    return true;
}
bool near(const CuboidVector& a, const CuboidVector& b, double tolerance) {
    for (int i = 0; i < 3; ++i)
        if (std::abs(a[i] - b[i]) > tolerance) return false;
    return true;
}
QVector<QPointF> shifted(const QVector<QPointF>& points,
                         const QPointF& offset) {
    auto result = points;
    for (auto& point : result) point += offset;
    return result;
}
QPointF rotated(const QPointF& vector, double angle) {
    return {vector.x() * std::cos(angle) - vector.y() * std::sin(angle),
            vector.x() * std::sin(angle) + vector.y() * std::cos(angle)};
}
QPointF viewCenter(const QWidget* widget) {
    return {widget->width() / 2.0, widget->height() / 2.0};
}
void escape(QWidget* target) {
    QKeyEvent event(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
    QApplication::sendEvent(target, &event);
}
}  // namespace

TEST(PointCloudOrthographic,
     EditEventsCommitOnlyMatchingReleaseAndSnapRotation) {
    for (const auto axes : {std::pair<int, int>{0, 1}, {0, 2}, {1, 2}}) {
        PointCloudCuboid seed;
        seed.size = {{4, 4, 4}};
        PointCloudFrame frame;
        frame.path = "gesture.bin";
        frame.points.append(QVector4D(0, 0, 0, 1));
        frame.cuboids.append(seed);
        PointCloudDocument document;
        document.setFrame(frame);
        PointCloudCuboidView view(axes.first, axes.second, "gesture");
        view.resize(600, 400);
        view.setDocument(&document, seed.id);
        int commits = 0;
        bool valid = true;
        PointCloudCuboid edited;
        view.onEdited = [&](const PointCloudCuboid& box) {
            ++commits;
            edited = box;
            valid &= document.setCuboid(box);
            view.setDocument(&document, seed.id);
        };
        auto mouse = [&](QEvent::Type type, QPointF position,
                         Qt::MouseButton button, Qt::MouseButtons buttons,
                         Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
            QMouseEvent event(type, position, button, buttons, modifiers);
            QApplication::sendEvent(&view, &event);
        };
        // 4 metres span 300 pixels after the source 50-pixel focus padding.
        // The final release is the only event carrying this displacement.
        mouse(QEvent::MouseButtonPress, {300, 200}, Qt::LeftButton,
              Qt::LeftButton);
        mouse(QEvent::MouseButtonRelease, {310, 205}, Qt::RightButton,
              Qt::LeftButton);
        ASSERT_TRUE(commits == 0);
        mouse(QEvent::MouseButtonRelease, {330, 215}, Qt::LeftButton,
              Qt::NoButton);
        ASSERT_TRUE(valid && commits == 1);
        ASSERT_TRUE(std::abs(edited.center[axes.first] - .4) < 1e-10);
        ASSERT_TRUE(std::abs(edited.center[axes.second] + .2) < 1e-10);

        document.setFrame(frame);
        view.setDocument(&document, seed.id);
        view.focusCuboid();
        mouse(QEvent::MouseButtonPress, {300, 200}, Qt::RightButton,
              Qt::RightButton);
        mouse(QEvent::MouseMove, {315, 200}, Qt::NoButton, Qt::RightButton);
        QEvent leave(QEvent::Leave);
        QApplication::sendEvent(&view, &leave);
        ASSERT_TRUE(valid && commits == 2);
        ASSERT_TRUE(std::abs(edited.center[axes.first] - .2) < 1e-10);
        mouse(QEvent::MouseButtonRelease, {360, 200}, Qt::RightButton,
              Qt::NoButton);
        ASSERT_TRUE(commits == 2);

        document.setFrame(frame);
        view.setDocument(&document, seed.id);
        view.focusCuboid();
        mouse(QEvent::MouseMove, {300, 22}, Qt::NoButton, Qt::NoButton);
        ASSERT_TRUE(view.cursor().shape() == Qt::OpenHandCursor);
        mouse(QEvent::MouseButtonPress, {300, 22}, Qt::LeftButton,
              Qt::LeftButton);
        ASSERT_TRUE(view.cursor().shape() == Qt::ClosedHandCursor);
        const double angle = 22 * std::acos(-1.0) / 180;
        mouse(QEvent::MouseButtonRelease,
              {300 + 178 * std::sin(angle), 200 - 178 * std::cos(angle)},
              Qt::LeftButton, Qt::NoButton, Qt::ShiftModifier);
        const int axis = 3 - axes.first - axes.second;
        const double direction = axes.first == 0 && axes.second == 2 ? -1 : 1;
        ASSERT_TRUE(valid && commits == 3);
        // Top -> upper right is clockwise, hence negative in world XY.
        ASSERT_TRUE(std::abs(edited.rotation[axis] +
                             direction * std::acos(-1.0) / 12) < 1e-10);
        ASSERT_TRUE(view.cursor().shape() == Qt::ArrowCursor);
    }
}

TEST(PointCloudOrthographic, FocusAndWheelObeyZoomLimits) {
    // Upstream test_cuboid_focus_obeys_zoom_limits and
    // test_view_wheel_zoom_limits on the three orthographic side views.
    for (const auto axes : {std::pair<int, int>{0, 1}, {0, 2}, {1, 2}}) {
        PointCloudCuboid box;
        box.id = 1;
        box.size = {{0.01, 0.01, 0.01}};
        PointCloudFrame frame;
        frame.path = "limits.bin";
        frame.cuboids.append(box);
        PointCloudDocument document;
        document.setFrame(frame);
        PointCloudCuboidView view(axes.first, axes.second, "limits");
        view.resize(600, 400);
        view.setDocument(&document, box.id);
        view.focusCuboid();
        EXPECT_DOUBLE_EQ(view.scale(), PointCloudCuboidView::minimumScale());
        box.size = {{1000, 1000, 1000}};
        ASSERT_TRUE(document.setCuboid(box));
        view.setDocument(&document, box.id);
        view.focusCuboid();
        EXPECT_DOUBLE_EQ(view.scale(), PointCloudCuboidView::maximumScale());
        auto wheel = [&](int delta) {
            QWheelEvent event = wheelEvent({300, 200}, {300, 200}, delta);
            QApplication::sendEvent(&view, &event);
        };
        for (int i = 0; i < 100; ++i) wheel(120);
        EXPECT_DOUBLE_EQ(view.scale(), PointCloudCuboidView::minimumScale());
        for (int i = 0; i < 100; ++i) wheel(-120);
        EXPECT_DOUBLE_EQ(view.scale(), PointCloudCuboidView::maximumScale());
    }
}

TEST(PointCloudOrthographic,
     DepthCropRespectsCreationVisibilityColorsAndPointSize) {
    PointCloudCuboid box;
    box.id = 1;
    box.size = {{4, 1, 4}};
    PointCloudFrame frame;
    frame.path = QStringLiteral("crop.bin");
    frame.cuboids.append(box);
    frame.points = {QVector4D(-0.5f, 0.59f, 0.25f, 1),
                    QVector4D(0.5f, 0.61f, 0.25f, 1)};
    PointCloudDocument document;
    document.setFrame(frame);
    auto visiblePointPixels = [](PointCloudCuboidView& view) {
        QImage image(view.size(), QImage::Format_ARGB32);
        image.fill(Qt::transparent);
        view.render(&image);
        int count = 0;
        const QColor pointColor(QStringLiteral("#809bb0"));
        for (int y = 0; y < image.height(); ++y)
            for (int x = 0; x < image.width(); ++x)
                count += image.pixelColor(x, y) == pointColor;
        return count;
    };

    PointCloudCuboidView side(0, 2, QStringLiteral("Side"));
    side.resize(600, 400);
    side.setDocument(&document, box.id);
    side.show();
    QApplication::processEvents();
    ASSERT_TRUE(side.depthCropEnabled());
    ASSERT_TRUE(visiblePointPixels(side) == 1);
    side.setDepthCropEnabled(false);
    ASSERT_TRUE(visiblePointPixels(side) == 2);
    side.setDepthCropEnabled(true);
    side.setCreating(true);
    ASSERT_TRUE(visiblePointPixels(side) == 2);
    side.setCreating(false);
    QVector<int> visibleIndices{1};
    side.setVisiblePointIndices(&visibleIndices);
    side.setDepthCropEnabled(false);
    ASSERT_TRUE(visiblePointPixels(side) == 1);
    visibleIndices[0] = 0;
    side.update();
    ASSERT_TRUE(visiblePointPixels(side) == 1);

    auto colorPixels = [](PointCloudCuboidView& view, const QColor& color) {
        QImage image(view.size(), QImage::Format_ARGB32);
        image.fill(Qt::transparent);
        view.render(&image);
        int count = 0;
        for (int y = 0; y < image.height(); ++y)
            for (int x = 0; x < image.width(); ++x)
                count += image.pixelColor(x, y) == color;
        return count;
    };
    side.setVisiblePointIndices(nullptr);
    side.setDepthCropEnabled(false);
    const QColor firstColor(QStringLiteral("#d92d20"));
    const QColor secondColor(QStringLiteral("#168f6a"));
    side.setPointColorProvider([firstColor, secondColor](int index) {
        return index == 0 ? firstColor : secondColor;
    });
    ASSERT_TRUE(side.pointSize() == 2);
    const int smallPointPixels = colorPixels(side, firstColor);
    side.setPointSize(10);
    const int largePointPixels = colorPixels(side, firstColor);
    ASSERT_TRUE(smallPointPixels > 0 && largePointPixels > smallPointPixels);
    ASSERT_TRUE(colorPixels(side, secondColor) > 0);
    side.setPointSize(2);

    PointCloudCuboid frontBox = box;
    frontBox.size = {{1, 4, 4}};
    PointCloudFrame frontFrame = frame;
    frontFrame.cuboids = {frontBox};
    frontFrame.points = {QVector4D(0.59f, -0.5f, 0.25f, 1),
                         QVector4D(0.61f, 0.5f, 0.25f, 1)};
    PointCloudDocument frontDocument;
    frontDocument.setFrame(frontFrame);
    PointCloudCuboidView front(1, 2, QStringLiteral("Front"));
    front.resize(600, 400);
    front.setDocument(&frontDocument, frontBox.id);
    front.show();
    QApplication::processEvents();
    ASSERT_TRUE(front.depthCropEnabled());
    ASSERT_TRUE(visiblePointPixels(front) == 1);

    PointCloudFrame topFrame = frame;
    topFrame.points = {QVector4D(-0.5f, 0.1f, 0.75f, 1),
                       QVector4D(0.5f, 0.2f, -0.75f, 1)};
    PointCloudDocument topDocument;
    topDocument.setFrame(topFrame);
    PointCloudCuboidView top(0, 1, QStringLiteral("Top"));
    top.resize(600, 400);
    top.setDocument(&topDocument, box.id);
    top.show();
    QApplication::processEvents();
    ASSERT_TRUE(top.depthCropEnabled());
    ASSERT_TRUE(visiblePointPixels(top) == 2);
}

#define PROBE_REQUIRE(x)                                         \
    do {                                                         \
        if (!(x)) {                                              \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
            return 1;                                            \
        }                                                        \
    } while (false)

static int runPointCloudProbe(int argc, char** argv) {
    if (argc == 3 &&
        QString::fromLocal8Bit(argv[1]) == "--cuboid-gesture-probe") {
        QFile input(QString::fromLocal8Bit(argv[2]));
        PROBE_REQUIRE(input.open(QIODevice::ReadOnly));
        const auto cases = QJsonDocument::fromJson(input.readAll()).array();
        QJsonArray output;
        for (const auto& value : cases) {
            const auto item = value.toObject();
            PointCloudCuboid box;
            PROBE_REQUIRE(PointCloudCuboid::fromJson(item["box"].toObject(),
                                                     &box, nullptr));
            PointCloudFrame frame;
            frame.path = "gesture.bin";
            frame.cuboids.append(box);
            if (!item["empty"].toBool())
                frame.points.append(QVector4D(0, 0, 0, 1));
            PointCloudDocument document;
            document.setFrame(frame);
            PointCloudCuboidView view(item["h"].toInt(), item["v"].toInt(),
                                      "probe");
            view.resize(600, 400);
            view.setDocument(&document, box.id);
            QJsonArray edits, cursors;
            bool validEdits = true;
            view.onEdited = [&](const PointCloudCuboid& changed) {
                edits.append(changed.toJson());
                validEdits &= document.setCuboid(changed);
                view.setDocument(&document, box.id);
            };
            for (const auto& eventValue : item["events"].toArray()) {
                const auto event = eventValue.toObject();
                const QString kind = event["kind"].toString();
                if (kind == "leave") {
                    QEvent leave(QEvent::Leave);
                    QApplication::sendEvent(&view, &leave);
                } else {
                    const auto point = event["point"].toArray();
                    const auto type = kind == "press" ? QEvent::MouseButtonPress
                                      : kind == "release"
                                              ? QEvent::MouseButtonRelease
                                              : QEvent::MouseMove;
                    QMouseEvent mouse(
                            type,
                            QPointF(point[0].toDouble(), point[1].toDouble()),
                            Qt::MouseButton(event["button"].toInt()),
                            Qt::MouseButtons(event["buttons"].toInt()),
                            event["shift"].toBool() ? Qt::ShiftModifier
                                                    : Qt::NoModifier);
                    QApplication::sendEvent(&view, &mouse);
                }
                cursors.append(int(view.cursor().shape()));
            }
            PROBE_REQUIRE(validEdits);
            output.append(QJsonObject{{"case", item["case"]},
                                      {"edits", edits},
                                      {"cursors", cursors}});
        }
        const auto data = QJsonDocument(output).toJson(QJsonDocument::Compact);
        std::fwrite(data.constData(), 1, data.size(), stdout);
        return 0;
    }
    if (argc == 3 &&
        QString::fromLocal8Bit(argv[1]) == "--camera-render-probe") {
        QFile input(QString::fromLocal8Bit(argv[2]));
        PROBE_REQUIRE(input.open(QIODevice::ReadOnly));
        const auto cases = QJsonDocument::fromJson(input.readAll()).array();
        QString probeError;
        for (const auto& value : cases) {
            const auto item = value.toObject();
            PointCloudFrame frame;
            frame.path = "frame.bin";
            for (const auto& point : item["points"].toArray()) {
                const auto p = point.toArray();
                frame.points.append(QVector4D(p[0].toDouble(), p[1].toDouble(),
                                              p[2].toDouble(),
                                              p[3].toDouble()));
            }
            for (const auto& label : item["labels"].toArray())
                frame.labels.append(quint32(label.toDouble()));
            for (const auto& color : item["rgb"].toArray()) {
                const auto c = color.toArray();
                frame.rgb.append(
                        QColor(c[0].toInt(), c[1].toInt(), c[2].toInt()));
            }
            for (const auto& box : item["cuboids"].toArray()) {
                PointCloudCuboid cuboid;
                PROBE_REQUIRE(PointCloudCuboid::fromJson(box.toObject(),
                                                         &cuboid, nullptr));
                frame.cuboids.append(cuboid);
            }
            PointCloudCameraSource source;
            source.imagePaths.insert("frame", item["image"].toString());
            PROBE_REQUIRE(loadPointCloudCalibration(
                    item["calibration"].toString(), &source.calibration,
                    &probeError));
            source.hasCalibration = true;
            PointCloudCameraPanel panel;
            panel.setSource(source);
            panel.setFrame(&frame);
            QHash<quint16, QColor> pointColors;
            QHash<int, QColor> cuboidColors;
            const auto palette = item["palette"].toObject();
            for (auto it = palette.begin(); it != palette.end(); ++it) {
                pointColors.insert(it.key().toInt(),
                                   QColor(it.value().toString()));
                cuboidColors.insert(it.key().toInt(),
                                    QColor(it.value().toString()));
            }
            panel.setPointColorStyle(PointCloudColorMode(item["mode"].toInt()),
                                     pointColors);
            panel.setCuboidStyle(cuboidColors, item["selected"].toInt(-1),
                                 true);
            if (item.contains("preview")) {
                PointCloudCuboid preview;
                PROBE_REQUIRE(PointCloudCuboid::fromJson(
                        item["preview"].toObject(), &preview, nullptr));
                panel.setCreationPreview(&preview);
            }
            if (item.contains("edit_preview")) {
                PointCloudCuboid preview;
                PROBE_REQUIRE(PointCloudCuboid::fromJson(
                        item["edit_preview"].toObject(), &preview, nullptr));
                panel.setEditPreview(&preview);
                if (item["clear_edit"].toBool()) panel.setEditPreview(nullptr);
            }
            QSet<quint32> hidden;
            for (const auto& instance : item["hidden_instances"].toArray())
                for (quint32 label : frame.labels)
                    if ((label >> 16) != 0 &&
                        (label >> 16) == quint32(instance.toInt()))
                        hidden.insert(label);
            panel.setVisibility({}, hidden, {});
            panel.findChild<QButtonGroup*>("PointCloudCameraColor")
                    ->button(item["depth"].toBool() ? 0 : 1)
                    ->setChecked(true);
            panel.findChild<QSlider*>("PointCloudCameraPointSize")
                    ->setValue(item["size"].toInt(1));
            panel.findChild<QSlider*>("PointCloudCameraOpacity")
                    ->setValue(item["opacity"].toInt(65));
            auto* view =
                    panel.findChild<QGraphicsView*>("PointCloudCameraView");
            PROBE_REQUIRE(view && panel.projectionEnabled());
            const QSize size =
                    source.calibration.imageSize * item["scale"].toDouble(1);
            QImage rendered(size, QImage::Format_ARGB32);
            rendered.fill(Qt::black);
            QPainter painter(&rendered);
            view->scene()->render(
                    &painter, QRectF(QPointF(), size),
                    QRectF(QPointF(), source.calibration.imageSize));
            painter.end();
            PROBE_REQUIRE(rendered.save(item["output"].toString()));
        }
        return 0;
    }
    if (argc == 3 && QString::fromLocal8Bit(argv[1]) == "--render-probe") {
        QFile input(QString::fromLocal8Bit(argv[2]));
        PROBE_REQUIRE(input.open(QIODevice::ReadOnly));
        const auto cases = QJsonDocument::fromJson(input.readAll()).array();
        for (const auto& value : cases) {
            const auto item = value.toObject();
            PointCloudWindow window;
            window.openFile(item["cloud"].toString());
            PROBE_REQUIRE(
                    window.loadClassDefinitions(item["classes"].toString()));
            window.setDetectionTask(true);
            if (item.contains("color_mode"))
                window.findChild<QComboBox*>("PointCloudColorMode")
                        ->setCurrentIndex(item["color_mode"].toInt());
            auto* objects = window.findChild<QListWidget*>("PointCloudCuboids");
            objects->setCurrentRow(item["selected"].toInt(-1));
            auto* view = window.findChild<QOpenGLWidget*>();
            // The fit shortcut is owned by the view that is reparented below.
            auto* fit = window.findChild<QAction*>("PointCloudFit");
            PROBE_REQUIRE(view && fit);
            // Keep the real document/control wiring, isolate only the GL
            // surface so platform-specific text metrics do not mask geometry.
            view->setProperty("captureGeometryOnly", true);
            view->setParent(nullptr);
            view->resize(640, 480);
            view->show();
            fit->trigger();
            if (item.contains("view"))
                window.findChild<QAction*>("PointCloudView" +
                                           item["view"].toString())
                        ->trigger();
            window.findChild<QSlider*>("PointCloudPointSize")->setValue(8);
            QEventLoop loop;
            QTimer::singleShot(150, &loop, &QEventLoop::quit);
            loop.exec();
            const QImage image = view->grabFramebuffer();
            PROBE_REQUIRE(!image.isNull() &&
                          image.save(item["output"].toString()));
            delete view;
        }
        return 0;
    }
    return 2;
}
#undef PROBE_REQUIRE

class PointCloudWorkspaceTest : public ::testing::Test {
protected:
    QTemporaryDir temporary;
    std::unique_ptr<PointCloudWindow> workspace;
    QByteArray data;
    QString path, boxesPath, classesPath, error;
    PointCloudCuboid seed;
    QOpenGLWidget* view = nullptr;
    QTabWidget* task = nullptr;
    QListWidget* objects = nullptr;
    void SetUp() override {
        ASSERT_FALSE((!temporary.isValid()));
        QCoreApplication::setOrganizationName("qAnyLabelingTests");
        QCoreApplication::setApplicationName("PointCloudCamera");
        QSettings::setDefaultFormat(QSettings::IniFormat);
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                           temporary.path());
        QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                           temporary.path());
        for (int i = 0; i < 100; ++i) {
            for (float value :
                 {float(i % 10) - 5, float(i / 10) - 5, 0.0f, 0.5f}) {
                quint32 bits;
                std::memcpy(&bits, &value, 4);
                char raw[4];
                qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(raw));
                data.append(raw, 4);
            }
        }
        path = temporary.path() + QStringLiteral("/sample.bin");
        QFile file(path);
        ASSERT_FALSE((!file.open(QIODevice::WriteOnly) ||
                      file.write(data) != data.size()));
        file.close();
        seed.size = {{4, 4, 1}};
        boxesPath = temporary.filePath("sample.cuboids.json");
        ASSERT_TRUE(savePointCloudCuboids(boxesPath, path, {seed}, &error));
        workspace = std::make_unique<PointCloudWindow>();
        auto& window = *workspace;
        window.show();
        window.openFile(path);
        QJsonArray classEntries;
        classEntries.append(QJsonObject{
                {QStringLiteral("id"), 0},
                {QStringLiteral("name"), QStringLiteral("Unlabeled")},
                {QStringLiteral("color"), QStringLiteral("#D92D20")}});
        classesPath = temporary.filePath("classes.json");
        QFile classesFile(classesPath);
        ASSERT_TRUE(classesFile.open(QIODevice::WriteOnly));
        ASSERT_TRUE(classesFile.write(
                            QJsonDocument(
                                    QJsonObject{{QStringLiteral("version"), 1},
                                                {QStringLiteral("classes"),
                                                 classEntries}})
                                    .toJson()) > 0);
        classesFile.close();
        ASSERT_TRUE(window.loadClassDefinitions(classesPath));
        QEventLoop initialRender;
        QTimer::singleShot(250, &initialRender, &QEventLoop::quit);
        initialRender.exec();
        view = window.findChild<QOpenGLWidget*>();
        ASSERT_FALSE((!view));
        const QImage image = view->grabFramebuffer();
        ASSERT_FALSE((image.isNull())) << "OpenGL framebuffer is empty\n";
        int changed = 0;
        const QRgb background = image.pixel(0, 0);
        for (int y = 0; y < image.height(); ++y)
            for (int x = 0; x < image.width(); ++x)
                changed += image.pixel(x, y) != background;
        ASSERT_FALSE((changed < 30))
                << "Point cloud did not render: %d changed pixels\n";
        task = window.findChild<QTabWidget*>("pointcloudTabs");
        objects = window.findChild<QListWidget*>("PointCloudCuboids");
        ASSERT_TRUE(task && objects && objects->count() == 1);
    }
    QListWidget* classList() const {
        return workspace->findChild<QListWidget*>("pointcloudList");
    }
    int classRow(int id) const { return classListRow(classList(), id); }
    QString classText(int id) const {
        const int row = classRow(id);
        return row < 0 ? QString() : classList()->item(row)->text();
    }
    // "Lock all objects" locks every object, as upstream does.
    bool toggleLockAll() {
        for (auto* action : workspace->findChildren<QAction*>())
            if (action->isEnabled() &&
                (action->text() == "Lock all objects" ||
                 action->text() == "Unlock all objects")) {
                action->trigger();
                return true;
            }
        return false;
    }
};

TEST_F(PointCloudWorkspaceTest,
       CuboidEditingPreviewUndoCreationAndLoadCancellation) {
    auto& window = *workspace;
    // The whole-frame loader runs off the GUI thread, as upstream does.
    // Its nested event loop must accept cancellation without replacing the
    // active document, even when the worker finishes in the same iteration.
    const QString cancelledPath = temporary.filePath("cancelled.bin");
    QFile cancelledFile(cancelledPath);
    ASSERT_TRUE(cancelledFile.open(QIODevice::WriteOnly));
    ASSERT_TRUE(cancelledFile.write(data) == data.size());
    cancelledFile.close();
    bool responsiveDuringLoad = false;
    QTimer::singleShot(0, &window, [&]() {
        auto* progress =
                window.findChild<QProgressDialog*>("PointCloudLoadProgress");
        responsiveDuringLoad = progress && !window.centralWidget()->isEnabled();
        if (progress) progress->cancel();
    });
    window.openFile(cancelledPath);
    ASSERT_TRUE(responsiveDuringLoad && window.centralWidget()->isEnabled() &&
                objects->count() == 1);
    ASSERT_TRUE(QFile::remove(cancelledPath));
    window.findChild<QComboBox*>("PointCloudColorMode")->setCurrentIndex(0);
    objects->setCurrentRow(0);
    QApplication::processEvents();
    // Detection is the default tab. Upstream opens the orthographic pane at
    // zero height; the user reveals it by dragging the splitter.
    auto* orthographic =
            window.findChild<QSplitter*>("PointCloudOrthographicViews");
    ASSERT_TRUE(orthographic);
    qobject_cast<QSplitter*>(orthographic->parentWidget())
            ->setSizes({400, 300});
    QApplication::processEvents();
    auto* sideView = static_cast<PointCloudCuboidView*>(
            window.findChild<QWidget*>("CuboidView_0_2"));
    ASSERT_TRUE(sideView);
    QImage sideColors(sideView->size(), QImage::Format_ARGB32);
    sideColors.fill(Qt::transparent);
    sideView->render(&sideColors);
    int semanticColorPixels = 0;
    for (int y = 0; y < sideColors.height(); ++y)
        for (int x = 0; x < sideColors.width(); ++x)
            semanticColorPixels +=
                    sideColors.pixelColor(x, y) == QColor("#D92D20");
    if (!semanticColorPixels) {
        std::fprintf(stderr, "Semantic render: %dx%d, dpr %.3f, visible %d\n",
                     sideView->width(), sideView->height(),
                     sideView->devicePixelRatioF(), int(sideView->isVisible()));
        const QString artifacts = qEnvironmentVariable("QAL_UI_ARTIFACT_DIR");
        if (!artifacts.isEmpty())
            sideColors.save(QDir(artifacts).filePath("semantic-side.png"));
        QHash<QRgb, int> colors;
        for (int y = 0; y < sideColors.height(); ++y)
            for (int x = 0; x < sideColors.width(); ++x)
                ++colors[sideColors.pixel(x, y)];
        for (auto it = colors.cbegin(); it != colors.cend(); ++it)
            if (it.value() > 10)
                std::fprintf(stderr, "Color %08x: %d pixels\n",
                             unsigned(it.key()), it.value());
    }
    ASSERT_TRUE(semanticColorPixels > 0);
    auto* cropAction = window.findChild<QAction*>("PointCloudCropDepth");
    ASSERT_TRUE(cropAction && cropAction->isCheckable() &&
                cropAction->isChecked());
    ASSERT_TRUE(objects->contextMenuPolicy() == Qt::ActionsContextMenu &&
                objects->actions().contains(cropAction));
    ASSERT_TRUE(orthographic && orthographic->count() == 3);
    auto* pointSize = window.findChild<QSlider*>("PointCloudPointSize");
    ASSERT_TRUE(pointSize);
    pointSize->setValue(8);
    for (const auto& name :
         {"CuboidView_0_1", "CuboidView_0_2", "CuboidView_1_2"}) {
        auto* ortho = static_cast<PointCloudCuboidView*>(
                window.findChild<QWidget*>(name));
        ASSERT_TRUE(ortho && ortho->pointSize() == 8);
    }
    pointSize->setValue(2);
    cropAction->setChecked(false);
    for (const auto& name :
         {"CuboidView_0_1", "CuboidView_0_2", "CuboidView_1_2"}) {
        auto* ortho = static_cast<PointCloudCuboidView*>(
                window.findChild<QWidget*>(name));
        ASSERT_TRUE(ortho && !ortho->depthCropEnabled());
    }
    cropAction->setChecked(true);
    ASSERT_TRUE(task->currentIndex() == 0 &&
                task->tabToolTip(0) == "Detection" &&
                task->tabToolTip(1) == "Segmentation");
    view->repaint();
    const QImage detectionImage = view->grabFramebuffer();
    int coloredEdges = 0;
    for (int y = 0; y < detectionImage.height(); ++y)
        for (int x = 0; x < detectionImage.width(); ++x) {
            const QColor c = detectionImage.pixelColor(x, y);
            coloredEdges +=
                    c.green() > 70 && std::abs(c.green() - c.blue()) > 25;
        }
    ASSERT_TRUE(coloredEdges > 20);
    auto trigger = [&window](const QString& name) {
        auto* action = window.findChild<QAction*>(name);
        if (!action || !action->isEnabled()) return false;
        action->trigger();
        return true;
    };
    ASSERT_TRUE(trigger("CuboidDuplicate") && objects->count() == 2);
    ASSERT_TRUE(trigger("CuboidCopy") && trigger("CuboidPaste") &&
                objects->count() == 3);
    ASSERT_TRUE(toggleLockAll());
    ASSERT_TRUE(trigger("CuboidDelete") && objects->count() == 3);
    ASSERT_TRUE(toggleLockAll());
    ASSERT_TRUE(trigger("CuboidDelete") && objects->count() == 2);
    objects->setCurrentRow(0);
    bool edited = false;
    QTimer::singleShot(0, &window, [&]() {
        auto* dialog = window.findChild<QDialog*>("CuboidPropertiesDialog");
        if (!dialog) return;
        auto* field = dialog->findChild<QDoubleSpinBox*>("Cuboid_rotation_2");
        if (field) {
            field->setValue(30);
            QMetaObject::invokeMethod(field, "editingFinished");
            edited = true;
        }
        dialog->accept();
    });
    ASSERT_TRUE(trigger("CuboidProperties") && edited);
    // Actual orthographic body drag commits one document edit.
    auto* top = static_cast<PointCloudCuboidView*>(
            window.findChild<QWidget*>("CuboidView_0_1"));
    ASSERT_TRUE(top && top->isVisible());
    const auto originalOrthoSizes = orthographic->sizes();
    ASSERT_TRUE(originalOrthoSizes.size() == 3 &&
                originalOrthoSizes[0] + originalOrthoSizes[1] +
                                originalOrthoSizes[2] >
                        0);
    auto* expandButton =
            top->findChild<QToolButton*>("PointCloudCuboidExpandButton");
    ASSERT_TRUE(expandButton);
    QEvent enterTop(QEvent::Enter);
    QApplication::sendEvent(top, &enterTop);
    ASSERT_TRUE(expandButton->isVisible());
    QEvent leaveTop(QEvent::Leave);
    QApplication::sendEvent(top, &leaveTop);
    ASSERT_TRUE(!expandButton->isVisible());
    expandButton->click();
    QApplication::processEvents();
    // Upstream toggle_expanded_view leaves the main viewport visible.
    ASSERT_TRUE(top->isExpanded() && !top->isHidden());
    ASSERT_TRUE(!view->isHidden() && view->height() > 0);
    ASSERT_TRUE(window.findChild<QWidget*>("CuboidView_0_2")->isHidden());
    ASSERT_TRUE(window.findChild<QWidget*>("CuboidView_1_2")->isHidden());
    expandButton->click();
    QApplication::processEvents();
    ASSERT_TRUE(!top->isExpanded());
    ASSERT_TRUE(!view->isHidden());
    ASSERT_TRUE(!window.findChild<QWidget*>("CuboidView_0_2")->isHidden());
    ASSERT_TRUE(!window.findChild<QWidget*>("CuboidView_1_2")->isHidden());
    ASSERT_TRUE(orthographic->sizes() == originalOrthoSizes);
    expandButton->click();
    QApplication::processEvents();
    ASSERT_TRUE(top->isExpanded());
    task->setCurrentIndex(1);
    QApplication::processEvents();
    ASSERT_TRUE(!top->isExpanded());
    ASSERT_TRUE(!view->isHidden());
    ASSERT_TRUE(!window.findChild<QWidget*>("CuboidView_0_2")->isHidden());
    ASSERT_TRUE(!window.findChild<QWidget*>("CuboidView_1_2")->isHidden());
    task->setCurrentIndex(0);
    QApplication::processEvents();
    ASSERT_TRUE(trigger("CuboidFocus"));
    auto* perspectiveAnimation = view->findChild<QVariantAnimation*>(
            "CuboidPerspectiveFocusAnimation");
    ASSERT_TRUE(perspectiveAnimation && perspectiveAnimation->duration() > 0 &&
                perspectiveAnimation->easingCurve().type() ==
                        QEasingCurve::Linear);
    QKeyEvent cameraMove(QEvent::KeyPress, Qt::Key_I, Qt::AltModifier);
    QApplication::sendEvent(view, &cameraMove);
    // A camera command replaces the focus target with its own animated target.
    ASSERT_TRUE(perspectiveAnimation->state() == QAbstractAnimation::Running);
    auto* focusAnimation = top->findChild<QVariantAnimation*>(
            "CuboidOrthographicFocusAnimation");
    ASSERT_TRUE(focusAnimation && focusAnimation->duration() == 250 &&
                focusAnimation->state() == QAbstractAnimation::Running);
    focusAnimation->setCurrentTime(125);
    ASSERT_TRUE(std::abs(focusAnimation->currentValue().toDouble() - 0.5) <
                1e-6);
    top->focusCuboid();
    ASSERT_TRUE(focusAnimation->state() == QAbstractAnimation::Stopped);
    QApplication::processEvents();
    auto mouse = [&](QEvent::Type type, const QPointF& point,
                     Qt::MouseButton button, Qt::MouseButtons buttons) {
        QMouseEvent event(type, point, button, buttons, Qt::NoModifier);
        QApplication::sendEvent(top, &event);
    };
    const QPointF center(top->width() / 2.0, top->height() / 2.0);
    auto* cameraPanel = window.findChild<PointCloudCameraPanel*>();
    ASSERT_TRUE(cameraPanel);
    view->setProperty("captureGeometryOnly", true);
    const QImage beforePreview = view->grabFramebuffer();
    mouse(QEvent::MouseButtonPress, center, Qt::LeftButton, Qt::LeftButton);
    mouse(QEvent::MouseMove, center + QPointF(25, 0), Qt::NoButton,
          Qt::LeftButton);
    ASSERT_TRUE(top->editPreview() && cameraPanel->editPreview());
    const auto preview = *top->editPreview();
    for (const auto& name : {"CuboidView_0_2", "CuboidView_1_2"}) {
        auto* other = static_cast<PointCloudCuboidView*>(
                window.findChild<QWidget*>(name));
        ASSERT_TRUE(other && other->editPreview() &&
                    *other->editPreview() == preview);
    }
    ASSERT_TRUE(*cameraPanel->editPreview() == preview);
    ASSERT_TRUE(beforePreview != view->grabFramebuffer());
    QKeyEvent cancelPreview(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
    QApplication::sendEvent(top, &cancelPreview);
    ASSERT_TRUE(!top->editPreview() && !cameraPanel->editPreview());
    ASSERT_TRUE(beforePreview == view->grabFramebuffer());
    view->setProperty("captureGeometryOnly", false);
    mouse(QEvent::MouseButtonPress, center, Qt::LeftButton, Qt::LeftButton);
    mouse(QEvent::MouseMove, center + QPointF(18, 0), Qt::NoButton,
          Qt::LeftButton);
    mouse(QEvent::MouseButtonRelease, center + QPointF(18, 0), Qt::LeftButton,
          Qt::NoButton);
    ASSERT_TRUE(!top->editPreview() && !cameraPanel->editPreview());
    window.saveWork();
    QVector<PointCloudCuboid> saved;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &saved, &error));
    ASSERT_TRUE(saved.size() == 2 &&
                std::abs(saved[0].rotation[2] - 3.141592653589793 / 6) < 1e-10);
    ASSERT_TRUE(saved[0].center[0] > 0.01 && saved[0].center[1] > 0.01);
    // Main-view arrows move in the current camera basis, create an undoable
    // document edit, and never move a locked object or consume modified arrows.
    const auto beforeNudge = saved;
    auto key = [&](int code, Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
        QKeyEvent event(QEvent::KeyPress, code, modifiers);
        QApplication::sendEvent(view, &event);
    };
    // Upstream has no Save command; save_work stands in for the removed one.
    auto saveBoxes = [&] {
        window.saveWork();
        return loadPointCloudCuboids(boxesPath, path, &saved, &error);
    };
    key(Qt::Key_Right);
    ASSERT_TRUE(saveBoxes());
    const double movement = .1 / std::sqrt(2.0);
    ASSERT_TRUE(std::abs(saved[0].center[0] - beforeNudge[0].center[0] -
                         movement) < 1e-10);
    ASSERT_TRUE(std::abs(saved[0].center[1] - beforeNudge[0].center[1] +
                         movement) < 1e-10);
    for (auto* action : window.findChildren<QAction*>())
        if (action->text() == "Undo") {
            action->trigger();
            break;
        }
    ASSERT_TRUE(saveBoxes() && saved == beforeNudge);
    key(Qt::Key_Right, Qt::ShiftModifier);
    ASSERT_TRUE(saveBoxes() && saved == beforeNudge);
    ASSERT_TRUE(toggleLockAll());
    ASSERT_TRUE(saveBoxes());
    const auto lockedBoxes = saved;
    key(Qt::Key_Up);
    ASSERT_TRUE(saveBoxes() && saved == lockedBoxes);
    ASSERT_TRUE(toggleLockAll() && saveBoxes() && saved == beforeNudge);
    // Create from an orthographic rectangle and derive hidden depth from
    // points.
    // Creation uses the label selected on the detection page.
    const QString drawClasses = temporary.filePath("draw-classes.json");
    QFile drawFile(drawClasses);
    ASSERT_TRUE(drawFile.open(QIODevice::WriteOnly));
    ASSERT_TRUE(
            drawFile.write(
                    R"({"version":1,"detection":{"classes":[{"id":1,"name":"Object",)"
                    R"("color":"#112233"}]},"segmentation":{"classes":[{"id":0,)"
                    R"("name":"Unlabeled","color":"#D92D20"}]}})") > 0);
    drawFile.close();
    ASSERT_TRUE(window.loadClassDefinitions(drawClasses, &error));
    ASSERT_TRUE(classRow(1) >= 0);
    classList()->setCurrentRow(classRow(1));
    ASSERT_TRUE(trigger("CuboidDraw"));
    QApplication::processEvents();
    const QPointF origin(top->width() / 2.0, top->height() / 2.0);
    mouse(QEvent::MouseButtonPress, origin - QPointF(35, 35), Qt::LeftButton,
          Qt::LeftButton);
    mouse(QEvent::MouseMove, origin + QPointF(35, 35), Qt::NoButton,
          Qt::LeftButton);
    mouse(QEvent::MouseButtonRelease, origin + QPointF(35, 35), Qt::LeftButton,
          Qt::NoButton);
    ASSERT_TRUE(objects->count() == 3);
    window.saveWork();
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &saved, &error) &&
                saved.size() == 3);
    ASSERT_TRUE(saved.last().size[2] == 0.01 && saved.last().classId == 1);

    // Loading runs off the UI thread; cancelled and invalid candidates retain
    // the displayed document and file list. A reentrant open is rejected.
    {
        QTemporaryDir other;
        ASSERT_TRUE(other.isValid());
        const QString candidate = other.filePath("candidate.bin");
        QFile large(candidate);
        ASSERT_TRUE(large.open(QIODevice::WriteOnly));
        const QByteArray block = data.repeated(64);
        for (int i = 0; i < 256; ++i)
            ASSERT_TRUE(large.write(block) == block.size());
        large.close();
        auto* frames = window.findChild<QListWidget*>("FileList");
        const int previousCount = frames->count(),
                  previousRow = frames->currentRow();
        const auto beforeBoxes = saved;
        bool responsive = false, reentrant = false;
        QTimer::singleShot(0, &window, [&] {
            auto* progress = window.findChild<QProgressDialog*>(
                    "PointCloudLoadProgress");
            if (!progress) return;
            responsive = true;
            window.openFile(path);
            reentrant = frames->count() == previousCount;
            progress->cancel();
        });
        window.openFile(candidate);
        ASSERT_TRUE(responsive && reentrant &&
                    frames->count() == previousCount &&
                    frames->currentRow() == previousRow &&
                    objects->count() == beforeBoxes.size());
        ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &saved, &error) &&
                    saved == beforeBoxes);
        const QString broken = other.filePath("broken.bin");
        QFile invalid(broken);
        ASSERT_TRUE(invalid.open(QIODevice::WriteOnly));
        ASSERT_TRUE(invalid.write("bad", 3) == 3);
        invalid.close();
        bool warned = false;
        QTimer dismiss;
        dismiss.setInterval(10);
        QObject::connect(&dismiss, &QTimer::timeout, &window, [&] {
            if (auto* box = window.findChild<QMessageBox*>()) {
                warned = true;
                box->accept();
            }
        });
        dismiss.start();
        window.openFile(broken);
        dismiss.stop();
        ASSERT_TRUE(warned && frames->count() == previousCount &&
                    frames->currentRow() == previousRow &&
                    objects->count() == beforeBoxes.size());
    }
}

TEST_F(PointCloudWorkspaceTest,
       TaskClassesAndDatasetDialogsPreserveTransactionalImports) {
    auto& window = *workspace;
    auto trigger = [&window](const QString& name) {
        auto* action = window.findChild<QAction*>(name);
        if (!action || !action->isEnabled()) return false;
        action->trigger();
        return true;
    };
    objects->setCurrentRow(0);
    ASSERT_TRUE(trigger("CuboidDuplicate"));
    ASSERT_TRUE(trigger("CuboidDuplicate"));
    window.saveWork();
    QVector<PointCloudCuboid> saved;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &saved, &error));
    ASSERT_EQ(saved.size(), 3);
    QListWidget* classes = classList();
    ASSERT_NE(classes, nullptr);
    // Separate task class tables survive switch/save/load and dataset import.
    PointCloudFrame labeledFrame;
    ASSERT_TRUE(loadPointCloudFrame(path, &labeledFrame, &error));
    labeledFrame.labels[0] = 9u | (12u << 16);
    ASSERT_TRUE(savePointCloudLabels(labeledFrame, &error));
    const QString unmatchedPath = temporary.filePath("unmatched.bin");
    QFile unmatched(unmatchedPath);
    ASSERT_TRUE(unmatched.open(QIODevice::WriteOnly) &&
                unmatched.write(data) == data.size());
    unmatched.close();
    PointCloudCuboid reserved = seed;
    reserved.classId = 50;
    const QString unmatchedBoxes = temporary.filePath("unmatched.cuboids.json");
    ASSERT_TRUE(savePointCloudCuboids(unmatchedBoxes, unmatchedPath, {reserved},
                                      &error));
    window.openFile(path);
    const QJsonArray detectionClasses{
            QJsonObject{{"id", 1}, {"name", "Vehicle"}, {"color", "#123456"}}};
    const QJsonArray segmentationClasses{
            QJsonObject{
                    {"id", 0}, {"name", "Background"}, {"color", "#808080"}},
            QJsonObject{{"id", 9}, {"name", "Road"}, {"color", "#345678"}}};
    const QString classPath = temporary.filePath("classes.json");
    QFile configFile(classPath);
    const QByteArray config =
            QJsonDocument(
                    QJsonObject{
                            {"version", 1},
                            {"detection",
                             QJsonObject{{"classes", detectionClasses}}},
                            {"segmentation",
                             QJsonObject{{"classes", segmentationClasses}}}})
                    .toJson();
    ASSERT_TRUE(configFile.open(QIODevice::WriteOnly) &&
                configFile.write(config) == config.size());
    configFile.close();
    ASSERT_TRUE(window.loadClassDefinitions(classPath, &error));
    ASSERT_TRUE(classRow(9) < 0 && classText(1).contains("Vehicle"));
    task->setCurrentIndex(1);
    ASSERT_TRUE(classRow(0) >= 0 && classText(9).contains("Road") &&
                classRow(1) < 0);
    task->setCurrentIndex(0);
    ASSERT_TRUE(window.saveClassDefinitions(classPath, &error));
    ASSERT_TRUE(!window.saveClassDefinitions(unmatchedBoxes, &error));
    QFile groupedFile(classPath);
    ASSERT_TRUE(groupedFile.open(QIODevice::ReadOnly));
    auto grouped = QJsonDocument::fromJson(groupedFile.readAll()).object();
    groupedFile.close();
    ASSERT_TRUE(grouped["detection"].toObject()["classes"].toArray() ==
                        detectionClasses &&
                grouped["segmentation"].toObject()["classes"].toArray() ==
                        segmentationClasses);

    // Exercise the real export menu/dialog for each format.
    for (const QString& format :
         {QStringLiteral("datumaro"), QStringLiteral("kitti_raw"),
          QStringLiteral("sly_pointcloud")}) {
        const QString archive = temporary.filePath(format + "-ui.zip");
        bool dialogFilled = false;
        QTimer::singleShot(0, &window, [&]() {
            auto* dialog =
                    window.findChild<QDialog*>("PointCloudDatasetDialog");
            if (!dialog) return;
            auto* field =
                    dialog->findChild<QLineEdit*>("PointCloudDatasetPath");
            auto* selector =
                    dialog->findChild<QComboBox*>("PointCloudDatasetFormat");
            if (!field || !selector) return;
            field->setText(archive);
            selector->setCurrentIndex(selector->findData(format));
            dialogFilled = true;
            dialog->accept();
        });
        ASSERT_TRUE(trigger("PointCloudDatasetExport") && dialogFilled &&
                    QFile::exists(archive));
        PointCloudDatasetImportResult exported;
        ASSERT_TRUE(importPointCloudDataset(archive, format, &exported, {},
                                            &error) &&
                    exported.frames.size() == 2);
    }
    PointCloudDatasetExportOptions external;
    external.outputPath = temporary.filePath("import-ui.zip");
    external.format = "datumaro";
    PointCloudFrame importedFrame = labeledFrame;
    PointCloudCuboid importedBox = seed;
    importedBox.id = 13;
    importedBox.center = {{2, 3, 4}};
    importedFrame.cuboids = {importedBox};
    external.frames = {importedFrame};
    external.classNames.insert(1, "Truck");
    ASSERT_TRUE(exportPointCloudDataset(external, {}, &error));
    PointCloudDatasetImportPlan plan;
    ASSERT_TRUE(window.prepareDatasetImport(external.outputPath, "datumaro",
                                            classPath, &plan, {}, &error));
    ASSERT_TRUE(plan.targets.size() == 1 &&
                plan.targets[0].cuboids[0].classId == 51);
    ASSERT_TRUE(trigger("CuboidDuplicate") && objects->count() == 4);
    ASSERT_TRUE(!window.applyDatasetImport(plan, {}, &error) &&
                error.contains("changed"));
    for (auto* action : window.findChildren<QAction*>())
        if (action->text() == "Undo") {
            action->trigger();
            break;
        }
    ASSERT_TRUE(objects->count() == 3);
    ASSERT_TRUE(window.prepareDatasetImport(external.outputPath, "datumaro",
                                            classPath, &plan, {}, &error));
    ASSERT_TRUE(!window.applyDatasetImport(
            plan, [](int current, int) { return current < 1; }, &error));
    ASSERT_TRUE(objects->count() == 3);
    QVector<PointCloudCuboid> afterCancel;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &afterCancel, &error) &&
                afterCancel == saved);
    objects->setCurrentRow(0);
    bool changedDuringImport = false;
    ASSERT_TRUE(!window.applyDatasetImport(
            plan,
            [&](int, int) {
                if (!changedDuringImport) {
                    changedDuringImport = true;
                    trigger("CuboidDuplicate");
                }
                return true;
            },
            &error));
    ASSERT_TRUE(changedDuringImport && error.contains("changed during") &&
                objects->count() == 4);
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &afterCancel, &error) &&
                afterCancel == saved);
    for (auto* action : window.findChildren<QAction*>())
        if (action->text() == "Undo") {
            action->trigger();
            break;
        }
    ASSERT_TRUE(objects->count() == 3);

    // The actual import dialog previews the replacement before applying it.
    bool importFilled = false, importConfirmed = false;
    QTimer confirmation;
    confirmation.setInterval(10);
    QObject::connect(&confirmation, &QTimer::timeout, &window, [&]() {
        auto* box =
                qobject_cast<QMessageBox*>(QApplication::activeModalWidget());
        if (box && box->text().startsWith("Import ")) {
            importConfirmed = true;
            box->button(QMessageBox::Yes)->click();
        }
    });
    confirmation.start();
    QTimer::singleShot(0, &window, [&]() {
        auto* dialog = window.findChild<QDialog*>("PointCloudDatasetDialog");
        if (!dialog) return;
        auto* field = dialog->findChild<QLineEdit*>("PointCloudDatasetPath");
        auto* config =
                dialog->findChild<QLineEdit*>("PointCloudDatasetClasses");
        if (!field || !config) return;
        field->setText(external.outputPath);
        config->setText(classPath);
        importFilled = true;
        dialog->accept();
    });
    ASSERT_TRUE(trigger("PointCloudDatasetImport") && importFilled &&
                importConfirmed);
    confirmation.stop();
    ASSERT_TRUE(objects->count() == 1 && classText(51).contains("Truck"));
    ASSERT_TRUE(loadPointCloudFrame(path, &labeledFrame, &error) &&
                labeledFrame.labels[0] == (9u | (12u << 16)) &&
                labeledFrame.cuboids[0].classId == 51);
    QVector<PointCloudCuboid> untouched;
    ASSERT_TRUE(loadPointCloudCuboids(unmatchedBoxes, unmatchedPath, &untouched,
                                      &error) &&
                untouched == QVector<PointCloudCuboid>{reserved});
    task->setCurrentIndex(1);
    ASSERT_TRUE(classRow(51) < 0 && classText(9).contains("Road"));
    task->setCurrentIndex(0);
    ASSERT_TRUE(groupedFile.open(QIODevice::ReadOnly));
    grouped = QJsonDocument::fromJson(groupedFile.readAll()).object();
    groupedFile.close();
    ASSERT_TRUE(grouped["segmentation"].toObject()["classes"].toArray() ==
                segmentationClasses);
    ASSERT_TRUE(window.loadClassDefinitions(classPath, &error) &&
                classRow(51) >= 0);
}

// Upstream test_toolbar_exports_all_frames_and_current_unsaved_boxes: the
// toolbar export takes the boxes of the current frame from memory without
// saving them and the other frames from disk; a hidden box is exported too.
TEST_F(PointCloudWorkspaceTest, ToolbarExportsAllFramesAndUnsavedBoxes) {
    auto& window = *workspace;
    const QString secondPath = temporary.filePath("zz.bin");
    QFile second(secondPath);
    ASSERT_TRUE(second.open(QIODevice::WriteOnly) &&
                second.write(data) == data.size());
    second.close();
    PointCloudCuboid saved = seed;
    saved.classId = 7;
    const QString secondBoxes = temporary.filePath("zz.cuboids.json");
    ASSERT_TRUE(
            savePointCloudCuboids(secondBoxes, secondPath, {saved}, &error));
    ASSERT_TRUE(window.openFile(path));
    QApplication::processEvents();
    ASSERT_TRUE(objects && objects->count() == 1);
    objects->setCurrentRow(0);
    ASSERT_TRUE(triggerAction(&window, "CuboidDuplicate"));
    ASSERT_TRUE(objects->count() == 2);
    ASSERT_TRUE(window.windowTitle().contains(QStringLiteral(" *")));
    clickControl(objects, rowControls(objects, 0, true).eye);
    ASSERT_TRUE(objects->item(0)->checkState() == Qt::Unchecked);
    const QString archive = temporary.filePath("export.zip");
    bool dialogFilled = false;
    QTimer::singleShot(0, &window, [&]() {
        auto* dialog = window.findChild<QDialog*>("PointCloudDatasetDialog");
        if (!dialog) return;
        auto* field = dialog->findChild<QLineEdit*>("PointCloudDatasetPath");
        auto* payload =
                dialog->findChild<QCheckBox*>("PointCloudDatasetPayload");
        if (!field || !payload) return;
        field->setText(archive);
        payload->setChecked(false);
        dialogFilled = true;
        dialog->accept();
    });
    ASSERT_TRUE(triggerAction(&window, "PointCloudDatasetExport") &&
                dialogFilled);
    PointCloudDatasetImportResult exported;
    ASSERT_TRUE(importPointCloudDataset(archive, "datumaro", &exported, {},
                                        &error));
    ASSERT_TRUE(exported.frames.size() == 2);
    EXPECT_EQ(exported.frames[0].name, QStringLiteral("sample"));
    EXPECT_EQ(exported.frames[1].name, QStringLiteral("zz"));
    EXPECT_TRUE(exported.frames[0].cuboids.size() == 2);
    EXPECT_TRUE(exported.frames[1].cuboids.size() == 1);
    // The export neither saves the unsaved box nor clears the dirty state.
    QVector<PointCloudCuboid> onDisk;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &onDisk, &error));
    EXPECT_TRUE(onDisk.size() == 1);
    EXPECT_TRUE(window.windowTitle().contains(QStringLiteral(" *")));
}

// Upstream test_invalid_path_and_worker_error_allow_retry, path half: a path
// that is not a ZIP file keeps the dialog open with a warning, and a path
// without a suffix gets .zip.
TEST_F(PointCloudWorkspaceTest, InvalidExportPathKeepsTheDialogOpen) {
    auto& window = *workspace;
    const QString bad = temporary.filePath("bad.label");
    ModalDriver driver(&window);
    int step = 0;
    bool stayedOpen = false;
    driver.onTick = [&]() {
        auto* dialog = window.findChild<QDialog*>("PointCloudDatasetDialog");
        if (!dialog || !dialog->isVisible()) return;
        auto* field = dialog->findChild<QLineEdit*>("PointCloudDatasetPath");
        auto* buttons = dialog->findChild<QDialogButtonBox*>();
        if (!field || !buttons || step > 1) return;
        if (step == 0) {
            field->setText(bad);
            step = 1;
        } else {
            // Reached after the warning was dismissed: the dialog is back.
            stayedOpen = true;
            field->setText(temporary.filePath("export"));
            step = 2;
        }
        buttons->button(QDialogButtonBox::Ok)->click();
    };
    driver.start();
    ASSERT_TRUE(triggerAction(&window, "PointCloudDatasetExport"));
    ASSERT_TRUE(driver.warnings.size() == 1);
    EXPECT_EQ(driver.warnings.first(),
              QStringLiteral("Choose a ZIP file in an existing directory."));
    EXPECT_TRUE(stayedOpen);
    EXPECT_FALSE(QFile::exists(bad));
    EXPECT_FALSE(QFile::exists(temporary.filePath("bad.label.zip")));
    EXPECT_TRUE(QFile::exists(temporary.filePath("export.zip")));
}

// Upstream test_invalid_path_and_worker_error_allow_retry, retry half: a
// failed export reports the error and leaves the dialog ready for another
// attempt with the same path.
TEST_F(PointCloudWorkspaceTest, FailedExportAllowsRetry) {
    auto& window = *workspace;
    const QString secondPath = temporary.filePath("zz.bin");
    QFile second(secondPath);
    ASSERT_TRUE(second.open(QIODevice::WriteOnly) &&
                second.write(data) == data.size());
    second.close();
    ASSERT_TRUE(window.openFile(path));
    const QString archive = temporary.filePath("retry.zip");
    ModalDriver driver(&window);
    int step = 0;
    bool reopened = false;
    driver.onTick = [&]() {
        auto* dialog = window.findChild<QDialog*>("PointCloudDatasetDialog");
        if (!dialog || !dialog->isVisible()) return;
        auto* field = dialog->findChild<QLineEdit*>("PointCloudDatasetPath");
        auto* buttons = dialog->findChild<QDialogButtonBox*>();
        if (!field || !buttons || step > 1) return;
        if (step == 0) {
            // The other frame is read from disk by the export.
            QFile broken(secondPath);
            ASSERT_TRUE(broken.open(QIODevice::WriteOnly) &&
                        broken.write("broken") == 6);
            broken.close();
            field->setText(archive);
            step = 1;
        } else {
            reopened = true;
            EXPECT_EQ(field->text(), archive);
            ASSERT_TRUE(QFile::remove(secondPath));
            ASSERT_TRUE(QFile::copy(path, secondPath));
            step = 2;
        }
        buttons->button(QDialogButtonBox::Ok)->click();
    };
    driver.start();
    ASSERT_TRUE(triggerAction(&window, "PointCloudDatasetExport"));
    ASSERT_TRUE(driver.warnings.size() == 1);
    EXPECT_TRUE(driver.warnings.first().contains(QStringLiteral("zz.bin")))
            << driver.warnings.first().toStdString();
    EXPECT_TRUE(reopened);
    EXPECT_TRUE(QFile::exists(archive));
    EXPECT_TRUE(window.statusBar()->currentMessage().contains(
            QStringLiteral("exported")));
}

// Upstream test_cancel_waits_for_worker_and_does_not_accept: a cancelled
// export reports neither success nor an error and leaves no archive. The
// local export runs inside the progress dialog instead of a worker thread.
TEST_F(PointCloudWorkspaceTest,
       CancelledExportCreatesNoArchiveAndReportsNothing) {
    auto& window = *workspace;
    const QString archive = temporary.filePath("cancel.zip");
    ModalDriver driver(&window, 0);
    bool cancelled = false;
    driver.onTick = [&]() {
        auto* progress = window.findChild<QProgressDialog*>();
        if (progress && progress->isVisible()) {
            cancelled = true;
            progress->cancel();
            return;
        }
        auto* dialog = window.findChild<QDialog*>("PointCloudDatasetDialog");
        if (dialog && dialog->isVisible())
            dialog->findChild<QLineEdit*>("PointCloudDatasetPath")
                    ->setText(archive);
        if (dialog && dialog->isVisible()) dialog->accept();
    };
    driver.start();
    ASSERT_TRUE(triggerAction(&window, "PointCloudDatasetExport"));
    EXPECT_TRUE(cancelled);
    EXPECT_TRUE(driver.warnings.isEmpty());
    EXPECT_FALSE(QFile::exists(archive));
    EXPECT_FALSE(window.statusBar()->currentMessage().contains(
            QStringLiteral("exported")));
}

TEST_F(PointCloudWorkspaceTest, CancelledImportFinishesValidationBeforeReturn) {
    const QString archive = temporary.filePath("annotations.zip");
    QString error;
    ASSERT_TRUE(workspace->exportDataset(archive, "sly_pointcloud", false, {},
                                         &error));
    const auto before = workspace->frame().cuboids;
    const QString config = temporary.filePath("import-classes.json");
    ModalDriver driver(workspace.get(), 0);
    bool cancelled = false;
    QPointer<QProgressDialog> progress;
    driver.onTick = [&] {
        progress = workspace->findChild<QProgressDialog*>();
        if (progress && progress->isVisible()) {
            cancelled = true;
            progress->cancel();
            return;
        }
        auto* dialog =
                workspace->findChild<QDialog*>("PointCloudDatasetDialog");
        if (!dialog || !dialog->isVisible()) return;
        dialog->findChild<QLineEdit*>("PointCloudDatasetPath")
                ->setText(archive);
        dialog->findChild<QLineEdit*>("PointCloudDatasetClasses")
                ->setText(config);
        dialog->findChild<QComboBox*>("PointCloudDatasetFormat")
                ->setCurrentIndex(2);
        dialog->accept();
    };
    driver.start();
    ASSERT_TRUE(triggerAction(workspace.get(), "PointCloudDatasetImport"));
    EXPECT_TRUE(cancelled);
    EXPECT_TRUE(progress.isNull());
    EXPECT_TRUE(workspace->findChildren<QProgressDialog*>().isEmpty());
    EXPECT_TRUE(driver.warnings.isEmpty());
    EXPECT_TRUE(driver.confirmations.isEmpty());
    EXPECT_EQ(workspace->frame().cuboids, before);
    EXPECT_FALSE(QFile::exists(config));
    EXPECT_FALSE(workspace->statusBar()->currentMessage().contains("imported"));
}

TEST_F(PointCloudWorkspaceTest,
       CameraProjectionSourcesConfigurationAndViewportState) {
    auto& window = *workspace;
    auto trigger = [&window](const QString& name) {
        auto* action = window.findChild<QAction*>(name);
        if (!action || !action->isEnabled()) return false;
        action->trigger();
        return true;
    };
    auto* cameraPanel = window.findChild<PointCloudCameraPanel*>();
    ASSERT_NE(cameraPanel, nullptr);
    // The camera panel follows the upstream basename contract and overlays
    // projected point/cuboid geometry on the matched image.
    const QString cameraImagePath = temporary.filePath("sample.png");
    QImage cameraImage(64, 64, QImage::Format_RGB32);
    cameraImage.fill(Qt::black);
    ASSERT_TRUE(cameraImage.save(cameraImagePath));
    PointCloudCameraSource cameraSource;
    cameraSource.directory = temporary.path();
    cameraSource.imagePaths.insert(QStringLiteral("sample"), cameraImagePath);
    cameraSource.hasCalibration = true;
    cameraSource.calibration.imageSize = QSize(64, 64);
    cameraSource.calibration.cameraMatrix = {{32, 0, 32, 0, 32, 32, 0, 0, 1}};
    cameraSource.calibration.pointCloudToCamera = {
            {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
    PointCloudFrame cameraFrame;
    cameraFrame.path = path;
    cameraFrame.points = {QVector4D(0, 0, 5, 1), QVector4D(1, 0, 5, 1)};
    PointCloudCuboid cameraCuboid;
    cameraCuboid.center = {{0, 0, 5}};
    cameraCuboid.size = {{1, 1, 1}};
    cameraFrame.cuboids = {cameraCuboid};
    ASSERT_TRUE(cameraPanel && cameraPanel->parentWidget() ==
                                       window.findChild<QOpenGLWidget*>());
    cameraPanel->setSource(cameraSource);
    cameraPanel->setFrame(&cameraFrame);
    cameraPanel->show();
    cameraPanel->resizeImageRegion(QSize(320, 240));
    QApplication::processEvents();
    ASSERT_TRUE(cameraPanel->hasImage());
    ASSERT_TRUE(cameraPanel->imagePath() == cameraImagePath);
    ASSERT_TRUE(cameraPanel->projectionEnabled());
    ASSERT_TRUE(cameraPanel->statusMessage().isEmpty());
    {
        // Source panel formulas on a square image: minimum size, retained
        // user request, small viewport clamp, and lower-left handle drag.
        QWidget* originalHost = cameraPanel->parentWidget();
        QWidget host;
        host.resize(640, 480);
        cameraPanel->attachToViewport(&host);
        host.show();
        cameraPanel->show();
        cameraPanel->resizeImageRegion(QSize());
        QApplication::processEvents();
        ASSERT_TRUE(cameraPanel->geometry() == QRect(364, 8, 268, 240));
        cameraPanel->resizeImageRegion(QSize(400, 300));
        ASSERT_TRUE(cameraPanel->geometry() == QRect(232, 8, 400, 300));
        host.resize(200, 120);
        QApplication::processEvents();
        ASSERT_TRUE(cameraPanel->geometry() == QRect(8, 8, 184, 104));
        host.resize(640, 480);
        QApplication::processEvents();
        ASSERT_TRUE(cameraPanel->geometry() == QRect(232, 8, 400, 300));
        auto* handle = cameraPanel->findChild<QWidget*>(
                "PointCloudCameraResizeHandle");
        ASSERT_TRUE(handle && handle->isVisible() &&
                    handle->geometry() == QRect(0, 284, 16, 16));
        const QPointF screen = handle->mapToGlobal(QPoint(8, 8));
        QMouseEvent press(QEvent::MouseButtonPress, QPointF(8, 8), screen,
                          Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
        const auto pressScreen = qtCompatMouseEventGlobalPos(&press);
        QApplication::sendEvent(handle, &press);
        QMouseEvent move(QEvent::MouseMove, QPointF(-16, 24),
                         screen + QPointF(-24, 16), Qt::NoButton,
                         Qt::LeftButton, Qt::NoModifier);
        const auto moveScreen = qtCompatMouseEventGlobalPos(&move);
        QApplication::sendEvent(handle, &move);
        QMouseEvent release(QEvent::MouseButtonRelease, QPointF(8, 8),
                            screen + QPointF(-24, 16), Qt::LeftButton,
                            Qt::NoButton, Qt::NoModifier);
        QApplication::sendEvent(handle, &release);
        if (cameraPanel->geometry() != QRect(208, 8, 424, 316)) {
            const auto geometry = cameraPanel->geometry();
            std::fprintf(stderr,
                         "Camera drag: %d,%d %dx%d; screen delta %.3f,%.3f\n",
                         geometry.x(), geometry.y(), geometry.width(),
                         geometry.height(), moveScreen.x() - pressScreen.x(),
                         moveScreen.y() - pressScreen.y());
        }
        ASSERT_TRUE(cameraPanel->geometry() == QRect(208, 8, 424, 316));
        ASSERT_TRUE(handle->pos() == QPoint(0, 300));
        cameraPanel->attachToViewport(originalHost);
        cameraPanel->show();
        cameraPanel->resizeImageRegion(QSize(320, 240));
        QApplication::processEvents();
    }
    const QImage cameraOverlay = cameraPanel->grab().toImage();
    int overlayPixels = 0;
    for (int y = 0; y < cameraOverlay.height() - 28; ++y)
        for (int x = 0; x < cameraOverlay.width(); ++x) {
            const QColor color = cameraOverlay.pixelColor(x, y);
            overlayPixels +=
                    std::max({color.red(), color.green(), color.blue()}) > 50;
        }
    ASSERT_TRUE(overlayPixels > 10);
    // The header "Projected points" toggle owns the point overlay.
    auto* overlayPoints =
            cameraPanel->findChild<QToolButton*>("PointCloudCameraPoints");
    ASSERT_TRUE(overlayPoints && overlayPoints->isEnabled());
    // Detection is the default tab, so the panel projects the 3D boxes too.
    auto* overlayBoxes =
            cameraPanel->findChild<QToolButton*>("PointCloudCameraCuboids");
    ASSERT_TRUE(overlayBoxes && overlayBoxes->isEnabled());
    overlayBoxes->setChecked(false);
    overlayPoints->setChecked(false);
    QApplication::processEvents();
    const QImage cameraWithoutOverlay = cameraPanel->grab().toImage();
    int residualPixels = 0;
    for (int y = 0; y < cameraWithoutOverlay.height() - 28; ++y)
        for (int x = 0; x < cameraWithoutOverlay.width(); ++x) {
            const QColor color = cameraWithoutOverlay.pixelColor(x, y);
            residualPixels +=
                    std::max({color.red(), color.green(), color.blue()}) > 50;
        }
    ASSERT_TRUE(residualPixels < overlayPixels / 2);
    overlayPoints->setChecked(true);
    cameraSource.calibration.imageSize = QSize(32, 32);
    cameraPanel->setSource(cameraSource);
    cameraPanel->setFrame(&cameraFrame);
    ASSERT_TRUE(cameraPanel->hasImage());
    ASSERT_TRUE(!cameraPanel->projectionEnabled());
    ASSERT_TRUE(cameraPanel->statusMessage().contains(
            QStringLiteral("does not match")));
    cameraFrame.path = temporary.filePath("missing.bin");
    cameraPanel->setFrame(&cameraFrame);
    ASSERT_TRUE(!cameraPanel->hasImage());

    // Each camera has its own images/calibration; navigation wraps and stale
    // projections are discarded when switching to an unmatched source/frame.
    const QString secondDirectory = temporary.filePath("camera_right/data");
    ASSERT_TRUE(QDir().mkpath(secondDirectory));
    const QString secondImagePath =
            QDir(secondDirectory).filePath("sample.png");
    cameraImage.fill(QColor(20, 30, 40));
    ASSERT_TRUE(cameraImage.save(secondImagePath));
    PointCloudCameraSource secondSource;
    ASSERT_TRUE(loadPointCloudCameraSource(secondDirectory, QString(),
                                           &secondSource, &error));
    cameraSource.calibration.imageSize = QSize(64, 64);
    cameraFrame.path = path;
    cameraPanel->setFrame(&cameraFrame);
    cameraPanel->setSources({cameraSource, secondSource});
    ASSERT_TRUE(cameraPanel->sources().size() == 2 &&
                cameraPanel->activeCameraIndex() == 0 &&
                cameraPanel->projectionEnabled());
    auto* cameraName = cameraPanel->findChild<QLabel*>("PointCloudCameraName");
    auto* navigationView =
            cameraPanel->findChild<QGraphicsView*>("PointCloudCameraView");
    auto* hoverNext = cameraPanel->findChild<QToolButton*>(
            "PointCloudCameraNavigateNext");
    auto* hoverPrevious = cameraPanel->findChild<QToolButton*>(
            "PointCloudCameraNavigatePrevious");
    auto* cameraNext = hoverNext;
    auto* cameraPrevious = hoverPrevious;
    ASSERT_TRUE(cameraName && !cameraName->text().isEmpty());
    ASSERT_TRUE(navigationView && hoverNext && hoverPrevious);
    QEvent enterCamera(QEvent::Enter);
    QEvent leaveCamera(QEvent::Leave);
    QApplication::sendEvent(navigationView, &enterCamera);
    ASSERT_TRUE(hoverNext->isVisible() && hoverPrevious->isVisible() &&
                hoverNext->size() == QSize(32, 32));
    hoverNext->click();
    ASSERT_TRUE(cameraPanel->activeCameraIndex() == 1 &&
                cameraPanel->imagePath() == secondImagePath);
    hoverPrevious->click();
    ASSERT_TRUE(cameraPanel->activeCameraIndex() == 0 &&
                cameraPanel->projectionEnabled());
    QApplication::sendEvent(navigationView, &leaveCamera);
    ASSERT_TRUE(!hoverNext->isVisible() && !hoverPrevious->isVisible());
    cameraPanel->setSources({cameraSource});
    QApplication::sendEvent(navigationView, &enterCamera);
    ASSERT_TRUE(!hoverNext->isVisible() && !hoverPrevious->isVisible());
    cameraPanel->setSources({cameraSource, secondSource});
    ASSERT_TRUE(hoverNext->isVisible() && hoverPrevious->isVisible());
    QApplication::sendEvent(navigationView, &leaveCamera);
    cameraNext->click();
    ASSERT_TRUE(cameraPanel->activeCameraIndex() == 1 &&
                cameraPanel->imagePath() == secondImagePath &&
                !cameraPanel->projectionEnabled());
    cameraNext->click();
    ASSERT_TRUE(cameraPanel->activeCameraIndex() == 0 &&
                cameraPanel->projectionEnabled());
    cameraPrevious->click();
    ASSERT_TRUE(cameraPanel->activeCameraIndex() == 1);
    cameraPanel->setActiveCameraIndex(9);
    ASSERT_TRUE(cameraPanel->activeCameraIndex() == 1);
    cameraPanel->setSources({secondSource, cameraSource});
    ASSERT_TRUE(cameraPanel->activeCameraIndex() == 0 &&
                cameraPanel->imagePath() == secondImagePath);
    cameraPanel->setActiveCameraIndex(1);
    ASSERT_TRUE(cameraName->text() == QFileInfo(temporary.path()).fileName());
    ASSERT_TRUE(cameraPanel->projectionEnabled());
    cameraFrame.path = temporary.filePath("missing.bin");
    cameraPanel->setFrame(&cameraFrame);
    ASSERT_TRUE(!cameraPanel->hasImage() && !cameraPanel->projectionEnabled());
    cameraPrevious->click();
    ASSERT_TRUE(!cameraPanel->hasImage());
    cameraFrame.path = path;
    cameraPanel->setFrame(&cameraFrame);
    ASSERT_TRUE(cameraPanel->imagePath() == secondImagePath);
    cameraPanel->setActiveCameraIndex(1);
    cameraFrame.rgb = {QColor(240, 10, 20), QColor(20, 230, 40)};
    cameraFrame.labels = {1, 2};
    cameraPanel->setPointColorStyle(PointCloudColorMode::Rgb, {});
    cameraPanel->setFrame(&cameraFrame);
    auto* pointsToggle =
            cameraPanel->findChild<QToolButton*>("PointCloudCameraPoints");
    auto* boxesToggle =
            cameraPanel->findChild<QToolButton*>("PointCloudCameraCuboids");
    auto* overlayColor =
            cameraPanel->findChild<QButtonGroup*>("PointCloudCameraColor");
    auto* overlaySize =
            cameraPanel->findChild<QSlider*>("PointCloudCameraPointSize");
    auto* overlayOpacity =
            cameraPanel->findChild<QSlider*>("PointCloudCameraOpacity");
    ASSERT_TRUE(pointsToggle && boxesToggle && overlayColor && overlaySize &&
                overlayOpacity);
    ASSERT_TRUE(overlaySize->value() == 1 && overlayOpacity->value() == 65 &&
                overlayColor->checkedId() == 0);
    auto* depthLegend =
            cameraPanel->findChild<QLabel*>("PointCloudCameraDepthLegend");
    auto* sizeValue =
            cameraPanel->findChild<QLabel*>("PointCloudCameraPointSizeValue");
    auto* opacityValue =
            cameraPanel->findChild<QLabel*>("PointCloudCameraOpacityValue");
    auto* sizeReset = cameraPanel->findChild<QToolButton*>(
            "PointCloudCameraPointSizeReset");
    auto* opacityReset = cameraPanel->findChild<QToolButton*>(
            "PointCloudCameraOpacityReset");
    ASSERT_TRUE(depthLegend && sizeValue && opacityValue && sizeReset &&
                opacityReset);
    ASSERT_TRUE(depthLegend->isEnabled() &&
                depthLegend->text().startsWith("Near ") &&
                depthLegend->text().contains(" → Far ") &&
                !depthLegend->toolTip().isEmpty());
    ASSERT_TRUE(sizeValue->text() == "1 px" && opacityValue->text() == "65%");
    boxesToggle->setChecked(false);
    overlayOpacity->setValue(100);
    overlayColor->button(1)->setChecked(true);
    ASSERT_TRUE(!depthLegend->isEnabled() && opacityValue->text() == "100%");
    auto* cameraView =
            cameraPanel->findChild<QGraphicsView*>("PointCloudCameraView");
    ASSERT_TRUE(cameraView);
    const auto projectedPixel = [&](int imageX, int imageY) {
        QApplication::processEvents();
        const auto image = cameraPanel->grab().toImage();
        const QPoint pixel = cameraView->viewport()->mapTo(
                cameraPanel,
                cameraView->mapFromScene(imageX + .5, imageY + .5));
        return image.pixelColor(pixel);
    };
    ASSERT_TRUE(projectedPixel(32, 32) == cameraFrame.rgb[0] &&
                projectedPixel(38, 32) == cameraFrame.rgb[1]);
    ASSERT_TRUE(!cameraView->renderHints().testFlag(
            QPainter::SmoothPixmapTransform));
    // The source takes the viewport's current colors, not the file's RGB.
    cameraPanel->setPointColorStyle(PointCloudColorMode::Semantic,
                                    {{1, Qt::red}, {2, Qt::green}});
    ASSERT_TRUE(projectedPixel(32, 32) == QColor(Qt::red) &&
                projectedPixel(38, 32) == QColor(Qt::green));
    cameraFrame.points[0].setW(0);
    cameraFrame.points[1].setW(1);
    cameraPanel->setFrame(&cameraFrame);
    cameraPanel->setPointColorStyle(PointCloudColorMode::Intensity, {});
    ASSERT_TRUE(projectedPixel(32, 32) == QColor(0, 63, 255) &&
                projectedPixel(38, 32) == QColor(255, 229, 50));
    cameraFrame.labels[0] = (9u << 16) | 1;
    cameraPanel->setFrame(&cameraFrame);
    cameraPanel->setPointColorStyle(PointCloudColorMode::Instance,
                                    {{1, Qt::red}, {2, Qt::green}});
    const quint32 instanceCode = cameraFrame.labels[0];
    const QColor instanceColor((instanceCode * 37ull + 83) % 191 + 64,
                               (instanceCode * 73ull + 41) % 191 + 64,
                               (instanceCode * 109ull + 19) % 191 + 64);
    ASSERT_TRUE(projectedPixel(32, 32) == instanceColor &&
                projectedPixel(38, 32) == QColor(0, 102, 0));
    cameraPanel->setVisibility({}, {instanceCode}, {});
    ASSERT_TRUE(projectedPixel(32, 32) == QColor(Qt::black) &&
                projectedPixel(38, 32) == QColor(0, 102, 0));
    cameraPanel->setVisibility({}, {}, {});
    cameraFrame.labels[0] = 1;
    cameraPanel->setFrame(&cameraFrame);
    cameraPanel->setPointColorStyle(PointCloudColorMode::Rgb, {});
    const double fittedScale = cameraView->transform().m11();
    const QPointF cameraMouse(40, 40);
    QWheelEvent zoom = wheelEvent(
            cameraMouse,
            cameraView->viewport()->mapToGlobal(cameraMouse.toPoint()), 120);
    QApplication::sendEvent(cameraView->viewport(), &zoom);
    ASSERT_TRUE(std::abs(cameraView->transform().m11() / fittedScale - 1.2) <
                1e-8);
    ASSERT_TRUE(projectedPixel(32, 32) == cameraFrame.rgb[0]);
    QMouseEvent fitImage(QEvent::MouseButtonDblClick, cameraMouse,
                         Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(cameraView->viewport(), &fitImage);
    ASSERT_TRUE(std::abs(cameraView->transform().m11() - fittedScale) < 1e-8);
    const auto wheelCamera = [&](int delta) {
        QWheelEvent event = wheelEvent(
                cameraMouse,
                cameraView->viewport()->mapToGlobal(cameraMouse.toPoint()),
                delta);
        QApplication::sendEvent(cameraView->viewport(), &event);
    };
    for (int i = 0; i < 60; ++i) wheelCamera(120);
    ASSERT_TRUE(cameraView->transform().m11() <= 32.0 &&
                cameraView->transform().m11() > 32.0 / 1.2);
    const QPointF beforePan = cameraView->mapToScene(QPoint(50, 50));
    QMouseEvent panPress(QEvent::MouseButtonPress, QPointF(50, 50),
                         Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QMouseEvent panMove(QEvent::MouseMove, QPointF(90, 80), Qt::NoButton,
                        Qt::LeftButton, Qt::NoModifier);
    QMouseEvent panRelease(QEvent::MouseButtonRelease, QPointF(90, 80),
                           Qt::LeftButton, Qt::NoButton, Qt::NoModifier);
    QApplication::sendEvent(cameraView->viewport(), &panPress);
    QApplication::sendEvent(cameraView->viewport(), &panMove);
    QApplication::sendEvent(cameraView->viewport(), &panRelease);
    ASSERT_TRUE(
            QLineF(beforePan, cameraView->mapToScene(QPoint(50, 50))).length() >
            .1);
    const double manualScale = cameraView->transform().m11();
    const QPointF manualCenter = cameraView->mapToScene(QPoint(50, 50));
    cameraFrame.labels[0] = 7;
    cameraFrame.cuboids[0].center[0] += .25;
    cameraPanel->setFrame(&cameraFrame);
    ASSERT_TRUE(cameraView->transform().m11() == manualScale &&
                cameraView->mapToScene(QPoint(50, 50)) == manualCenter);
    cameraFrame.labels[0] = 1;
    cameraFrame.cuboids[0].center[0] -= .25;
    cameraPanel->setFrame(&cameraFrame);
    ASSERT_TRUE(cameraView->transform().m11() == manualScale);
    cameraView->resize(cameraView->width() + 8, cameraView->height() + 8);
    ASSERT_TRUE(cameraView->transform().m11() == manualScale);
    for (int i = 0; i < 100; ++i) wheelCamera(-120);
    ASSERT_TRUE(cameraView->transform().m11() >= .02 &&
                cameraView->transform().m11() < .02 * 1.2);
    auto* cameraFit =
            cameraPanel->findChild<QToolButton*>("PointCloudCameraFit");
    ASSERT_TRUE(cameraFit);
    cameraFit->click();
    ASSERT_TRUE(cameraView->transform().m11() > .02 * 1.2);
    cameraPanel->setVisibility({1}, {}, {});
    ASSERT_TRUE(projectedPixel(32, 32) == QColor(Qt::black) &&
                projectedPixel(38, 32) == cameraFrame.rgb[1]);
    cameraPanel->setVisibility({}, {0}, {});
    ASSERT_TRUE(projectedPixel(38, 32) == cameraFrame.rgb[1]);
    cameraPanel->setVisibility({}, {}, {});
    overlayOpacity->setValue(0);
    ASSERT_TRUE(projectedPixel(38, 32) == QColor(Qt::black));
    overlayOpacity->setValue(100);
    pointsToggle->setChecked(false);
    ASSERT_TRUE(projectedPixel(38, 32) == QColor(Qt::black));
    pointsToggle->setChecked(true);
    overlaySize->setValue(3);
    ASSERT_TRUE(projectedPixel(39, 33) == cameraFrame.rgb[1]);
    ASSERT_TRUE(sizeValue->text() == "3 px");
    {
        PointCloudCameraPanel restored;
        ASSERT_TRUE(restored.findChild<QButtonGroup*>("PointCloudCameraColor")
                            ->checkedId() == 1);
        ASSERT_TRUE(restored.findChild<QSlider*>("PointCloudCameraPointSize")
                            ->value() == 3);
        ASSERT_TRUE(restored.findChild<QSlider*>("PointCloudCameraOpacity")
                            ->value() == 100);
    }
    overlayColor->button(0)->setChecked(true);
    sizeReset->click();
    ASSERT_TRUE(overlaySize->value() == 1 && sizeValue->text() == "1 px" &&
                depthLegend->isEnabled());
    ASSERT_TRUE(projectedPixel(32, 32) == QColor(255, 100, 65));
    opacityReset->click();
    ASSERT_TRUE(overlayOpacity->value() == 65 && opacityValue->text() == "65%");
    auto* settingsButton =
            cameraPanel->findChild<QToolButton*>("PointCloudCameraSettings");
    auto* settingsMenu =
            cameraPanel->findChild<QMenu*>("PointCloudCameraSettingsMenu");
    ASSERT_TRUE(settingsButton && settingsMenu);
    settingsButton->click();
    QApplication::processEvents();
    ASSERT_TRUE(settingsMenu->isVisible());
    cameraPanel->hide();
    ASSERT_TRUE(!settingsMenu->isVisible());
    cameraPanel->show();
    boxesToggle->setChecked(true);
    cameraPanel->clearSource();
    ASSERT_TRUE(cameraPanel->sources().isEmpty() &&
                cameraPanel->activeCameraIndex() == -1 &&
                !cameraPanel->hasImage());
    ASSERT_TRUE(depthLegend->text() == "Near → Far" &&
                depthLegend->toolTip().isEmpty());
    QApplication::processEvents();
    auto* cameraMessage =
            cameraPanel->findChild<QLabel*>("PointCloudCameraMessage");
    ASSERT_TRUE(cameraMessage && cameraMessage->isVisible() &&
                !cameraMessage->text().isEmpty());
    {
        // The source retains four decoded camera images with LRU eviction.
        PointCloudCameraPanel cachedPanel;
        PointCloudCameraSource cachedSource;
        cachedSource.directory = temporary.path();
        QStringList images;
        for (int index = 0; index < 5; ++index) {
            const QString stem = QStringLiteral("camera-cache-%1").arg(index);
            const QString image = temporary.filePath(stem + ".png");
            ASSERT_TRUE(cameraImage.save(image));
            cachedSource.imagePaths.insert(stem, image);
            images.append(image);
        }
        cachedPanel.setSource(cachedSource);
        PointCloudFrame cachedFrame;
        const auto selectCachedFrame = [&](int index) {
            cachedFrame.path =
                    QFileInfo(images[index]).completeBaseName() + ".bin";
            cachedPanel.setFrame(&cachedFrame);
        };
        for (int index = 0; index < 4; ++index) {
            selectCachedFrame(index);
            ASSERT_TRUE(cachedPanel.hasImage());
        }
        ASSERT_TRUE(QFile::remove(images[0]));
        selectCachedFrame(0);
        ASSERT_TRUE(cachedPanel.hasImage());
        selectCachedFrame(4);
        ASSERT_TRUE(cachedPanel.hasImage());
        ASSERT_TRUE(QFile::remove(images[1]));
        selectCachedFrame(1);
        ASSERT_TRUE(!cachedPanel.hasImage());
        selectCachedFrame(0);
        ASSERT_TRUE(cachedPanel.hasImage());
        cachedPanel.setSources({cachedSource});
        ASSERT_TRUE(!cachedPanel.hasImage());
    }

    // Configure/add/remove sources through the real dialog. An invalid entry
    // keeps the dialog open and leaves the draft list unchanged; the preview
    // follows the directory text, is titled by camera_name and the wheel steps
    // it one camera at a time. Upstream reaches this page from the Create task
    // wizard only, so the dialog is driven standalone and its result feeds the
    // panel the way the wizard does.
    bool cameraConfigurationAccepted = false;
    QVector<PointCloudCameraSource> configuredSources;
    {
        PointCloudCameraConfigurationDialog dialog(&window,
                                                   cameraPanel->sources());
        QTimer::singleShot(0, &dialog, [&] {
            auto* first =
                    dialog.findChild<QLineEdit*>("PointCloudCameraDirectory");
            auto* ok = dialog.findChild<QPushButton*>("PointCloudCameraOk");
            auto* add = dialog.findChild<QPushButton*>("PointCloudCameraAdd");
            if (!first || !ok || !add) {
                dialog.reject();
                return;
            }
            const auto waitForPreview = [&] {
                QEventLoop loop;
                QTimer::singleShot(250, &loop, &QEventLoop::quit);
                loop.exec();
            };
            first->setText(temporary.filePath("missing-camera"));
            // The preview refresh is debounced (upstream
            // _schedule_preview_refresh).
            waitForPreview();
            ok->click();
            auto* validation = dialog.findChild<QLabel*>(
                    "PointCloudCameraConfigurationError");
            if (!dialog.isVisible() || !validation ||
                !validation->isVisible() || validation->text().isEmpty() ||
                !dialog.configuration().isEmpty() ||
                dialog.previewCount() != 0) {
                dialog.reject();
                return;
            }
            first->setText(temporary.path());
            add->click();
            const auto fields = dialog.findChildren<QLineEdit*>(
                    "PointCloudCameraDirectory");
            if (fields.size() != 2) {
                dialog.reject();
                return;
            }
            fields[1]->setText(secondDirectory);
            add->click();
            // Preview follows source directory order and switches independently
            // of the live workspace, even with an invalid draft calibration.
            auto* calibration =
                    dialog.findChild<QLineEdit*>("PointCloudCameraCalibration");
            calibration->setText(
                    temporary.filePath("missing-calibration.json"));
            waitForPreview();
            if (dialog.previewCount() != 2 ||
                dialog.previewDirectory() != temporary.path() ||
                dialog.previewCaption() !=
                        QFileInfo(temporary.path()).fileName() ||
                !dialog.configuration().isEmpty()) {
                dialog.reject();
                return;
            }
            // A "data" directory is titled after its parent.
            QGraphicsView* previewView = dialog.previewView();
            const QPointF previewCenter =
                    previewView->viewport()->rect().center();
            QWheelEvent step = wheelEvent(previewCenter,
                                          previewView->viewport()->mapToGlobal(
                                                  previewCenter.toPoint()),
                                          -120);
            QApplication::sendEvent(previewView->viewport(), &step);
            if (dialog.previewDirectory() != secondDirectory ||
                dialog.previewCaption() != "camera_right") {
                dialog.reject();
                return;
            }
            calibration->clear();
            const auto remove =
                    dialog.findChildren<QToolButton*>("PointCloudCameraRemove");
            if (remove.size() != 3) {
                dialog.reject();
                return;
            }
            // Removing a camera renumbers the empty entries after it and keeps
            // the preview on the remaining cameras (the removed widget awaits
            // deleteLater, so match the remaining directory by title).
            remove[1]->click();
            bool renumbered = false;
            QString remainingDirectory;
            for (auto* title :
                 dialog.findChildren<QLabel*>("PointCloudCameraTitle")) {
                renumbered |= title->text() ==
                              QCoreApplication::translate(
                                      "PointCloudCameraConfigurationDialog",
                                      "Camera %1")
                                      .arg(2);
                if (title->text() ==
                    QFileInfo(temporary.path()).fileName() + ":")
                    remainingDirectory = title->toolTip();
            }
            if (dialog.previewCount() != 1 ||
                dialog.previewDirectory() != temporary.path() || !renumbered ||
                remainingDirectory != temporary.path()) {
                dialog.reject();
                return;
            }
            // Refill the renumbered empty entry; it becomes the second camera.
            auto* renumberedInput =
                    dialog.findChildren<QLineEdit*>("PointCloudCameraDirectory")
                            .last();
            if (renumberedInput->text() != "") {
                dialog.reject();
                return;
            }
            renumberedInput->setText(secondDirectory);
            waitForPreview();
            ok->click();
            cameraConfigurationAccepted = !dialog.isVisible();
        });
        dialog.exec();
        configuredSources = dialog.configuration();
    }
    ASSERT_TRUE(cameraConfigurationAccepted && configuredSources.size() == 2);
    cameraPanel->setSources(configuredSources);
    ASSERT_TRUE(cameraPanel->sources().size() == 2 &&
                cameraPanel->imagePath() == cameraImagePath);
    cameraNext->click();
    ASSERT_TRUE(cameraPanel->imagePath() == secondImagePath);
    // A cancelled dialog keeps its draft preview and never touches the panel.
    bool previewCancelled = false;
    {
        PointCloudCameraConfigurationDialog dialog(&window,
                                                   cameraPanel->sources());
        QTimer::singleShot(0, &dialog, [&] {
            const auto fields = dialog.findChildren<QLineEdit*>(
                    "PointCloudCameraDirectory");
            if (fields.size() != 2) {
                dialog.reject();
                return;
            }
            fields[0]->setText(temporary.filePath("missing-draft"));
            fields[1]->setText(temporary.path());
            QEventLoop loop;
            QTimer::singleShot(250, &loop, &QEventLoop::quit);
            loop.exec();
            previewCancelled = dialog.previewCount() == 1 &&
                               dialog.previewDirectory() == temporary.path();
            dialog.reject();
        });
        dialog.exec();
    }
    ASSERT_TRUE(previewCancelled);
    ASSERT_TRUE(cameraPanel->sources().size() == 2 &&
                cameraPanel->activeCameraIndex() == 1 &&
                cameraPanel->imagePath() == secondImagePath);
    cameraPanel->hide();
}

TEST_F(PointCloudWorkspaceTest,
       VisibleSurfacePickingMatchesOcclusionAndCreationPreview) {
    const QString cameraImagePath = temporary.filePath("sample.png");
    QImage cameraImage(64, 64, QImage::Format_RGB32);
    cameraImage.fill(Qt::black);
    ASSERT_TRUE(cameraImage.save(cameraImagePath));
    PointCloudCameraSource cameraSource;
    cameraSource.directory = temporary.path();
    cameraSource.imagePaths.insert(QStringLiteral("sample"), cameraImagePath);
    cameraSource.hasCalibration = true;
    cameraSource.calibration.imageSize = QSize(64, 64);
    cameraSource.calibration.cameraMatrix = {{32, 0, 32, 0, 32, 32, 0, 0, 1}};
    cameraSource.calibration.pointCloudToCamera = {
            {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
    // Actual OpenGL occlusion, equal-depth ties, point footprints and through
    // selection must agree with what the user sees, including after repaint.
    {
        const QString cloud = temporary.filePath("occlusion.bin");
        QFile raw(cloud);
        ASSERT_TRUE(raw.open(QIODevice::WriteOnly));
        const QVector<QVector4D> points{
                {0, 0, 2, 0}, {0, 0, -2, 0}, {0, 0, 2, 0}, {-4, -4, 0, 0},
                {4, 4, 0, 0}, {-4, 4, 0, 0}, {4, -4, 0, 0}};
        for (const auto& point : points)
            for (int axis = 0; axis < 4; ++axis) {
                const float value = point[axis];
                quint32 bits;
                std::memcpy(&bits, &value, 4);
                char bytes[4];
                qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(bytes));
                ASSERT_TRUE(raw.write(bytes, 4) == 4);
            }
        raw.close();
        const QString configPath = temporary.filePath("occlusion-classes.json");
        QFile configFile(configPath);
        ASSERT_TRUE(configFile.open(QIODevice::WriteOnly));
        configFile.write(
                R"({"version":1,"classes":[{"id":0,"name":"Background","color":"#808080"},{"id":5,"name":"Selected","color":"#ff0000"}]})");
        configFile.close();
        PointCloudWindow picking;
        picking.show();
        picking.openFile(cloud);
        ASSERT_TRUE(picking.loadClassDefinitions(configPath, &error));
        // Brush tools live on the segmentation tab; the main viewport keeps
        // the upstream CuboidViewport perspective projection.
        picking.findChild<QTabWidget*>("pointcloudTabs")->setCurrentIndex(1);
        auto* viewport = picking.findChild<QOpenGLWidget*>();
        ASSERT_TRUE(viewport);
        auto* through = picking.findChild<QAction*>("PointCloudThrough");
        ASSERT_TRUE(through);
        picking.findChild<QAction*>("PointCloudViewTop")->trigger();
        picking.findChild<QAction*>("PointCloudToolBrush")->trigger();
        picking.findChild<QSlider*>("PointCloudPointSize")->setValue(10);
        // Upstream resizes the brush with Ctrl+wheel only (14 -> 2).
        for (int i = 0; i < 6; ++i) {
            QWheelEvent shrink =
                    wheelEvent(QPointF(), QPointF(), -120, Qt::ControlModifier);
            QApplication::sendEvent(viewport, &shrink);
        }
        auto* classes = picking.findChild<QListWidget*>("pointcloudList");
        classes->setCurrentRow(classListRow(classes, 5));
        QApplication::processEvents();
        viewport->repaint();
        auto stroke = [&](QPointF start, QPointF end) {
            QMouseEvent down(QEvent::MouseButtonPress, start, Qt::LeftButton,
                             Qt::LeftButton, Qt::NoModifier);
            QApplication::sendEvent(viewport, &down);
            if (start != end) {
                QMouseEvent move(QEvent::MouseMove, end, Qt::NoButton,
                                 Qt::LeftButton, Qt::NoModifier);
                QApplication::sendEvent(viewport, &move);
            }
            QMouseEvent up(QEvent::MouseButtonRelease, end, Qt::LeftButton,
                           Qt::NoButton, Qt::NoModifier);
            QApplication::sendEvent(viewport, &up);
            QApplication::processEvents();
        };
        auto action = [&](const QKeySequence& shortcut) {
            for (auto* a : picking.findChildren<QAction*>())
                if (a->shortcut() == shortcut) {
                    a->trigger();
                    return true;
                }
            return false;
        };
        auto labels = [&]() {
            PointCloudFrame frame;
            QString error;
            if (!loadPointCloudFrame(cloud, &frame, &error))
                return QVector<quint32>();
            return frame.labels;
        };
        // Upstream has no Save shortcut; save_work stands in for it.
        auto save = [&] { picking.saveWork(); };
        ASSERT_TRUE(!action(QKeySequence::Save));
        const QPointF center(viewport->width() / 2., viewport->height() / 2.);
        // The first brush event builds the projection/tile cache. A move in
        // the same physical tile must reuse it while still selecting the
        // same visible footprint.
        const int buildsBefore =
                viewport->property("selectionProjectionBuilds").toInt();
        QMouseEvent cachedDown(QEvent::MouseButtonPress, center, Qt::LeftButton,
                               Qt::LeftButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &cachedDown);
        const int buildsAfterDown =
                viewport->property("selectionProjectionBuilds").toInt();
        QMouseEvent cachedMove(QEvent::MouseMove, center + QPointF(1, 0),
                               Qt::NoButton, Qt::LeftButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &cachedMove);
        const int buildsAfterMove =
                viewport->property("selectionProjectionBuilds").toInt();
        QMouseEvent cachedUp(QEvent::MouseButtonRelease, center + QPointF(1, 0),
                             Qt::LeftButton, Qt::NoButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &cachedUp);
        QApplication::processEvents();
        ASSERT_TRUE(buildsAfterDown == buildsBefore + 1 &&
                    buildsAfterMove == buildsAfterDown);
        ASSERT_TRUE(viewport->property("selectionCandidateCount").toInt() <=
                    points.size());
        ASSERT_TRUE(viewport->property("surfacePickingAvailable").toBool());
        save();
        ASSERT_TRUE(labels() == QVector<quint32>({5, 0, 5, 0, 0, 0, 0}));
        ASSERT_TRUE(action(QKeySequence::Undo));
        through->setChecked(true);
        stroke(center, center);
        save();
        ASSERT_TRUE(labels() == QVector<quint32>({5, 5, 5, 0, 0, 0, 0}));
        ASSERT_TRUE(action(QKeySequence::Undo));
        through->setChecked(false);
        // The brush intersects the near points' outer footprint without
        // their center; the concentric far point stays occluded there.
        stroke(center + QPointF(4, 0), center + QPointF(4, 0));
        save();
        ASSERT_TRUE(labels() == QVector<quint32>({5, 0, 5, 0, 0, 0, 0}));
        ASSERT_TRUE(action(QKeySequence::Undo));
        // Fast movement must include the entire segment between events.
        stroke(center - QPointF(20, 0), center + QPointF(20, 0));
        save();
        ASSERT_TRUE(labels() == QVector<quint32>({5, 0, 5, 0, 0, 0, 0}));
        // Main-view creation follows the nearest visible point along the ray;
        // cancelling must leave the document unchanged and exit every view.
        auto* mode = picking.findChild<QTabWidget*>("pointcloudTabs");
        auto* boxes = picking.findChild<QListWidget*>("PointCloudCuboids");
        ASSERT_TRUE(mode && boxes);
        mode->setCurrentIndex(0);
        classes->setCurrentRow(classListRow(classes, 5));
        // Exercise the real window wiring: rendering mode and creation
        // preview must reach the floating camera without reopening its image.
        const QString pickingImage = temporary.filePath("occlusion.png");
        cameraImage.fill(Qt::black);
        ASSERT_TRUE(cameraImage.save(pickingImage));
        PointCloudCameraSource pickingSource = cameraSource;
        pickingSource.imagePaths.clear();
        pickingSource.imagePaths.insert("occlusion", pickingImage);
        auto* pickingCamera = picking.findChild<PointCloudCameraPanel*>();
        ASSERT_TRUE(pickingCamera);
        pickingCamera->setSource(pickingSource);
        pickingCamera->show();
        pickingCamera->findChild<QButtonGroup*>("PointCloudCameraColor")
                ->button(1)
                ->setChecked(true);
        pickingCamera->findChild<QSlider*>("PointCloudCameraOpacity")
                ->setValue(100);
        auto* pickingMode =
                picking.findChild<QComboBox*>("PointCloudColorMode");
        auto* pickingCameraView = pickingCamera->findChild<QGraphicsView*>(
                "PointCloudCameraView");
        ASSERT_TRUE(pickingMode && pickingCameraView);
        const auto pickingColor = [&] {
            QApplication::processEvents();
            return pickingCameraView->viewport()->grab().toImage().pixelColor(
                    pickingCameraView->mapFromScene(32.5, 32.5));
        };
        pickingMode->setCurrentIndex(0);
        ASSERT_TRUE(pickingColor() == QColor(Qt::red));
        const auto pickingScale = pickingCameraView->transform();
        pickingMode->setCurrentIndex(2);
        ASSERT_TRUE(pickingColor() == QColor(Qt::white) &&
                    pickingCameraView->transform() == pickingScale);
        pickingCamera->findChild<QToolButton*>("PointCloudCameraPoints")
                ->setChecked(false);
        const auto goldPixels = [&] {
            QApplication::processEvents();
            const QImage image =
                    pickingCameraView->viewport()->grab().toImage();
            int count = 0;
            for (int y = 0; y < image.height(); ++y)
                for (int x = 0; x < image.width(); ++x) {
                    const QColor c = image.pixelColor(x, y);
                    count += c.red() > 150 && c.green() > 100 && c.blue() < 100;
                }
            return count;
        };
        ASSERT_TRUE(pickingCamera->hasImage() && goldPixels() == 0);
        picking.findChild<QAction*>("CuboidDraw")->trigger();
        QApplication::processEvents();
        const QPointF mainCenter(viewport->width() / 2.,
                                 viewport->height() / 2.);
        QMouseEvent preview(QEvent::MouseMove, mainCenter, Qt::NoButton,
                            Qt::NoButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &preview);
        ASSERT_TRUE(goldPixels() > 50);
        QEvent leavePreview(QEvent::Leave);
        QApplication::sendEvent(viewport, &leavePreview);
        ASSERT_TRUE(goldPixels() == 0);
        QWheelEvent previewZoom = wheelEvent(
                mainCenter, viewport->mapToGlobal(mainCenter.toPoint()), 120);
        QApplication::sendEvent(viewport, &previewZoom);
        ASSERT_TRUE(goldPixels() > 50);
        QApplication::sendEvent(viewport, &preview);
        ASSERT_TRUE(goldPixels() > 50);
        QMouseEvent outsidePreview(QEvent::MouseMove, QPointF(-1, -1),
                                   Qt::NoButton, Qt::NoButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &outsidePreview);
        ASSERT_TRUE(goldPixels() == 0);
        QApplication::sendEvent(viewport, &preview);
        ASSERT_TRUE(goldPixels() > 50);
        QKeyEvent cancel(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
        QApplication::sendEvent(viewport, &cancel);
        ASSERT_TRUE(goldPixels() == 0);
        QMouseEvent doubleClick(QEvent::MouseButtonDblClick, mainCenter,
                                Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &doubleClick);
        ASSERT_TRUE(boxes->count() == 0);
        // Empty-space double click fits the cloud; restore the top direction.
        picking.findChild<QAction*>("PointCloudViewTop")->trigger();
        picking.findChild<QAction*>("CuboidDraw")->trigger();
        QApplication::sendEvent(viewport, &doubleClick);
        QApplication::processEvents();
        ASSERT_TRUE(boxes->count() == 1);
        save();
        QVector<PointCloudCuboid> created;
        ASSERT_TRUE(loadPointCloudCuboids(
                temporary.filePath("occlusion.cuboids.json"), cloud, &created,
                &error));
        ASSERT_TRUE(created.size() == 1 &&
                    std::abs(created[0].center[0]) < 1e-10 &&
                    std::abs(created[0].center[1]) < 1e-10 &&
                    std::abs(created[0].center[2] - 2) < 1e-10);
        ASSERT_TRUE(created[0].size == CuboidVector({1, 1, 1}));
        ASSERT_TRUE(action(QKeySequence::Undo) && boxes->count() == 0);
        save();
        picking.close();
    }
}

TEST_F(PointCloudWorkspaceTest,
       NativeFixtureAndCompositedScreenshotRetainProjectedGeometry) {
    auto& window = *workspace;
    auto trigger = [&window](const QString& name) {
        auto* action = window.findChild<QAction*>(name);
        if (!action || !action->isEnabled()) return false;
        action->trigger();
        return true;
    };
    if (screenshotPath.isEmpty() && fixturePath.isEmpty())
        GTEST_SKIP() << "Pass screenshot path and optional fixture directory "
                        "for native evidence";
    auto* cameraPanel = window.findChild<PointCloudCameraPanel*>();
    ASSERT_NE(cameraPanel, nullptr);
    if (!fixturePath.isEmpty()) {
        const QDir fixture(fixturePath);
        window.openFile(fixture.filePath("velodyne/000008.bin"));
        ASSERT_TRUE(window.loadClassDefinitions(
                fixture.filePath("../pointcloud_classes.json"), &error));
        objects->setCurrentRow(0);
        ASSERT_TRUE(trigger("CuboidFocus"));
        PointCloudCameraSource fixtureCamera;
        ASSERT_TRUE(loadPointCloudCameraSource(
                fixture.filePath("image_02"),
                fixture.filePath("calibration.json"), &fixtureCamera, &error));
        cameraPanel->setSource(fixtureCamera);
        cameraPanel->show();
        ASSERT_TRUE(cameraPanel->hasImage() &&
                    cameraPanel->projectionEnabled());
    }
    view->update();
    QEventLoop repaintLoop;
    QTimer::singleShot(100, &repaintLoop, &QEventLoop::quit);
    repaintLoop.exec();
    // Only the view-owned focus animations determine the captured geometry.
    // Qt style animations may delete themselves while processing events.
    auto focusAnimations = window.findChildren<QVariantAnimation*>(
            "CuboidPerspectiveFocusAnimation");
    focusAnimations.append(window.findChildren<QVariantAnimation*>(
            "CuboidOrthographicFocusAnimation"));
    ASSERT_EQ(focusAnimations.size(), 4);
    for (auto* animation : focusAnimations) {
        const QDeadlineTimer deadline(
                std::max(0, animation->totalDuration() -
                                    animation->currentTime()) +
                1000);
        while (animation->state() == QAbstractAnimation::Running &&
               !deadline.hasExpired())
            QApplication::processEvents(QEventLoop::AllEvents, 50);
        ASSERT_NE(animation->state(), QAbstractAnimation::Running)
                << animation->objectName().toStdString();
    }
    if (!fixturePath.isEmpty()) {
        const auto rendered = view->grabFramebuffer();
        int blue = 0;
        for (int y = 0; y < rendered.height(); ++y)
            for (int x = 0; x < rendered.width(); ++x) {
                const auto c = rendered.pixelColor(x, y);
                blue += c.blue() > 120 && c.blue() > c.red() + 40 &&
                        c.green() > 50;
            }
        ASSERT_TRUE(blue > 50);
    }
    const auto screenshot = screenshotPath;
    if (!screenshot.isEmpty()) {
        QApplication::processEvents();
        // QWidget::grab re-renders the parent and omits QPainter content in
        // the QOpenGLWidget on Qt 5. Capture the composited window instead.
        const auto captured =
                window.windowHandle()->screen()->grabWindow(window.winId());
        ASSERT_TRUE(!captured.isNull() && captured.save(screenshot));
        if (!fixturePath.isEmpty()) {
            const auto origin = view->mapTo(&window, QPoint());
            const double ratio = captured.devicePixelRatioF();
            const auto mainView = captured.toImage().copy(QRect(
                    qRound(origin.x() * ratio), qRound(origin.y() * ratio),
                    qRound(view->width() * ratio),
                    qRound(view->height() * ratio)));
            int blue = 0;
            for (int y = 0; y < mainView.height(); ++y)
                for (int x = 0; x < mainView.width(); ++x) {
                    const auto c = mainView.pixelColor(x, y);
                    blue += c.blue() > 120 && c.blue() > c.red() + 40 &&
                            c.green() > 50;
                }
            ASSERT_TRUE(blue > 50);
        }
    }
}

TEST_F(PointCloudWorkspaceTest, ObjectRowControlsFollowUpstream) {
    auto& window = *workspace;
    auto* classes = classList();
    ASSERT_TRUE(classes && objects && objects->count() == 1);
    QApplication::processEvents();
    const int classId = objects->item(0)->data(Qt::UserRole + 1).toInt();
    const int row = classRow(classId);
    ASSERT_GE(row, 0);
    const auto role = [](const QListWidget* list, int index, int which) {
        return list->item(index)->data(which);
    };
    // The object eye toggles its visibility, as upstream _visibility_changed.
    for (int i = 0; i < 2; ++i) {
        const Qt::CheckState before = objects->item(0)->checkState();
        clickControl(objects, rowControls(objects, 0, true).eye);
        ASSERT_TRUE(objects->item(0)->checkState() != before);
    }
    ASSERT_TRUE(objects->item(0)->checkState() == Qt::Checked);
    // Upstream _lock_label: the label row locks every object of its class.
    clickControl(classes, rowControls(classes, row, false).lock);
    ASSERT_TRUE(role(classes, row, PointCloudListWidget::LockedRole).toBool());
    ASSERT_TRUE(role(objects, 0, PointCloudListWidget::LockedRole).toBool());
    // Upstream _delete_object ignores a locked object.
    clickControl(objects, rowControls(objects, 0, true).remove);
    ASSERT_TRUE(objects->count() == 1);
    clickControl(classes, rowControls(classes, row, false).lock);
    ASSERT_FALSE(role(classes, row, PointCloudListWidget::LockedRole).toBool());
    ASSERT_FALSE(role(objects, 0, PointCloudListWidget::LockedRole).toBool());
    clickControl(objects, rowControls(objects, 0, true).remove);
    ASSERT_TRUE(objects->count() == 0);
}

TEST_F(PointCloudWorkspaceTest, SegmentationRowLocksFollowUpstream) {
    const QString cloud = temporary.filePath("locks.bin");
    {
        QFile raw(cloud);
        ASSERT_TRUE(raw.open(QIODevice::WriteOnly));
        const QVector<QVector4D> points{
                {0, 0, 2, 0}, {0, 0, -2, 0}, {0, 0, 2, 0}, {-4, -4, 0, 0},
                {4, 4, 0, 0}, {-4, 4, 0, 0}, {4, -4, 0, 0}};
        for (const auto& point : points)
            for (int axis = 0; axis < 4; ++axis) {
                const float value = point[axis];
                quint32 bits;
                std::memcpy(&bits, &value, 4);
                char bytes[4];
                qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(bytes));
                ASSERT_TRUE(raw.write(bytes, 4) == 4);
            }
    }
    const QString configPath = temporary.filePath("locks-classes.json");
    QFile configFile(configPath);
    ASSERT_TRUE(configFile.open(QIODevice::WriteOnly));
    configFile.write(
            R"({"version":1,"classes":[{"id":0,"name":"Background","color":"#808080"},{"id":5,"name":"Selected","color":"#ff0000"}]})");
    configFile.close();
    PointCloudWindow window;
    window.show();
    window.openFile(cloud);
    ASSERT_TRUE(window.loadClassDefinitions(configPath, &error));
    window.findChild<QTabWidget*>("pointcloudTabs")->setCurrentIndex(1);
    auto* viewport = window.findChild<QOpenGLWidget*>();
    auto* classes = window.findChild<QListWidget*>("pointcloudList");
    auto* instances = window.findChild<QListWidget*>("pointcloudInstanceList");
    ASSERT_TRUE(viewport && classes && instances);
    window.findChild<QAction*>("PointCloudViewTop")->trigger();
    window.findChild<QAction*>("PointCloudToolBrush")->trigger();
    window.findChild<QSlider*>("PointCloudPointSize")->setValue(10);
    for (int i = 0; i < 6; ++i) {
        QWheelEvent shrink =
                wheelEvent(QPointF(), QPointF(), -120, Qt::ControlModifier);
        QApplication::sendEvent(viewport, &shrink);
    }
    QApplication::processEvents();
    viewport->repaint();
    auto stroke = [&](QPointF start, QPointF end) {
        QMouseEvent down(QEvent::MouseButtonPress, start, Qt::LeftButton,
                         Qt::LeftButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &down);
        if (start != end) {
            QMouseEvent move(QEvent::MouseMove, end, Qt::NoButton,
                             Qt::LeftButton, Qt::NoModifier);
            QApplication::sendEvent(viewport, &move);
        }
        QMouseEvent up(QEvent::MouseButtonRelease, end, Qt::LeftButton,
                       Qt::NoButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &up);
        QApplication::processEvents();
    };
    auto labels = [&]() {
        PointCloudFrame frame;
        QString error;
        if (!loadPointCloudFrame(cloud, &frame, &error))
            return QVector<quint32>();
        return frame.labels;
    };
    auto status = [&] { return window.statusBar()->currentMessage(); };
    // Labels are read back from disk; upstream has no Save shortcut, so
    // save_work stands in for it.
    auto save = [&] { window.saveWork(); };
    auto classLocked = [&](int id) {
        return classes->item(classListRow(classes, id))
                ->data(PointCloudListWidget::LockedRole)
                .toBool();
    };
    auto lockClass = [&](int id) {
        clickControl(
                classes,
                rowControls(classes, classListRow(classes, id), false).lock);
    };
    const QPointF center(viewport->width() / 2., viewport->height() / 2.);
    const QVector<quint32> selected{5, 0, 5, 0, 0, 0, 0};
    // The same brush stroke edits the points until its class is locked.
    classes->setCurrentRow(classListRow(classes, 5));
    QApplication::processEvents();
    stroke(center, center);
    save();
    ASSERT_TRUE(labels() == selected) << status().toStdString();
    lockClass(5);
    ASSERT_TRUE(classLocked(5));
    stroke(center, center);
    ASSERT_TRUE(status().contains("No editable points selected."));
    save();
    ASSERT_TRUE(labels() == selected);
    lockClass(5);
    // Upstream _toggle_all_class_locks: lock the rest, then unlock every one.
    ASSERT_TRUE(triggerText(&window, "Lock all classes"));
    ASSERT_TRUE(classLocked(0) && classLocked(5));
    ASSERT_TRUE(triggerText(&window, "Unlock all classes"));
    ASSERT_FALSE(classLocked(0) || classLocked(5));
    auto* create = window.findChild<QAction*>("PointCloudOperationCreate");
    ASSERT_TRUE(create && create->isEnabled());
    create->trigger();
    // The painted points become the new instance 1 of class 5.
    stroke(center, center);
    ASSERT_TRUE(instances->count() == 1);
    ASSERT_TRUE(instances->item(0)->data(Qt::UserRole).toInt() == 1 &&
                instances->item(0)->data(Qt::UserRole + 1).toInt() == 5);
    auto instanceLocked = [&] {
        return instances->item(0)
                ->data(PointCloudListWidget::LockedRole)
                .toBool();
    };
    auto lockInstance = [&] {
        clickControl(instances, rowControls(instances, 0, true).lock);
    };
    // Upstream _toggle_seg_lock and _delete_instance on a locked instance.
    lockInstance();
    ASSERT_TRUE(instances->count() == 1 && instanceLocked());
    ASSERT_FALSE(instances->item(0)
                         ->data(PointCloudListWidget::RemovableRole)
                         .toBool());
    stroke(center, center);
    ASSERT_TRUE(status().contains("No editable points selected."));
    save();
    ASSERT_TRUE(labels() ==
                (QVector<quint32>{0x00010005, 0, 0x00010005, 0, 0, 0, 0}));
    // Upstream: the trash control of a locked row emits nothing.
    clickControl(instances, rowControls(instances, 0, true).remove);
    ASSERT_TRUE(instances->count() == 1 && instanceLocked());
    // A class lock wins over its instance locks.
    lockClass(5);
    lockInstance();
    ASSERT_TRUE(status().contains(
            "Unlock the class before unlocking its instances."));
    ASSERT_TRUE(instanceLocked());
    lockClass(5);
    lockInstance();
    ASSERT_FALSE(instanceLocked());
    // Deleting an unlocked instance keeps the semantic labels.
    QTimer confirmation;
    confirmation.setInterval(10);
    QObject::connect(&confirmation, &QTimer::timeout, &window, [&]() {
        auto* box =
                qobject_cast<QMessageBox*>(QApplication::activeModalWidget());
        if (box && box->text().startsWith("Delete instance"))
            box->button(QMessageBox::Yes)->click();
    });
    confirmation.start();
    clickControl(instances, rowControls(instances, 0, true).remove);
    ASSERT_TRUE(instances->count() == 0);
    save();
    ASSERT_TRUE(labels() == selected);
}

// Upstream test_newly_appeared_cuboid_output_is_not_overwritten_without_
// confirmation: a cuboid file that appeared since the load is replaced only
// after confirmation, and a refusal keeps the work dirty.
TEST_F(PointCloudWorkspaceTest,
       NewlyAppearedCuboidOutputIsNotOverwrittenWithoutConfirmation) {
    auto& window = *workspace;
    auto text = [](const QString& path) {
        QFile file(path);
        return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
    };
    objects->setCurrentRow(0);
    ASSERT_TRUE(triggerAction(&window, "CuboidCopy"));
    // A frame without any cuboid file yet.
    const QString next = temporary.filePath("zz.bin");
    QFile nextFile(next);
    ASSERT_TRUE(nextFile.open(QIODevice::WriteOnly) &&
                nextFile.write(data) == data.size());
    nextFile.close();
    window.openFile(next);
    ASSERT_TRUE(objects->count() == 0);
    ASSERT_TRUE(triggerAction(&window, "CuboidPaste"));
    ASSERT_TRUE(objects->count() == 1);
    const QString target = temporary.filePath("zz.cuboids.json");
    QFile other(target);
    ASSERT_TRUE(other.open(QIODevice::WriteOnly) &&
                other.write("another result") == 14);
    other.close();
    ModalDriver driver(&window);
    driver.answer = QMessageBox::Cancel;
    driver.start();
    ASSERT_FALSE(window.saveWork(true));
    EXPECT_TRUE(text(target) == "another result");
    EXPECT_TRUE(window.windowTitle().endsWith(" *"));
    driver.answer = QMessageBox::Ok;
    ASSERT_TRUE(window.saveWork(true));
    EXPECT_FALSE(window.windowTitle().endsWith(" *"));
    QVector<PointCloudCuboid> saved;
    ASSERT_TRUE(loadPointCloudCuboids(target, next, &saved, &error));
    EXPECT_TRUE(saved.size() == 1 && saved.first().classId == seed.classId &&
                saved.first().center == seed.center &&
                saved.first().size == seed.size);
}

// Upstream test_save_failure_retains_cuboid_dirty_state: a failed cuboid save
// is reported with its destination and keeps the work dirty for a retry.
TEST_F(PointCloudWorkspaceTest, SaveFailureRetainsCuboidDirtyState) {
    auto& window = *workspace;
    ModalDriver driver(&window);
    driver.start();
    objects->setCurrentRow(0);
    ASSERT_TRUE(triggerAction(&window, "CuboidDuplicate"));
    ASSERT_TRUE(objects->count() == 2);
    const QByteArray before = [&] {
        QFile file(boxesPath);
        return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
    }();
    // Nothing can be written into a read-only folder, as on a full disk.
    const QFileDevice::Permissions permissions =
            QFile::permissions(temporary.path());
    const QFileDevice::Permissions readOnly =
            QFileDevice::ReadOwner | QFileDevice::ExeOwner |
            QFileDevice::ReadGroup | QFileDevice::ExeGroup |
            QFileDevice::ReadOther | QFileDevice::ExeOther;
    ASSERT_TRUE(QFile::setPermissions(temporary.path(), readOnly));
    QFile probe(temporary.filePath("probe"));
    const bool writable = probe.open(QIODevice::WriteOnly);
    probe.remove();
    const bool attempted = window.saveWork(true);
    QFile::setPermissions(temporary.path(), permissions);
    if (writable) GTEST_SKIP() << "Folder permissions are not enforced";
    ASSERT_FALSE(attempted);
    EXPECT_FALSE(driver.warnings.isEmpty());
    for (const QString& warning : driver.warnings)
        EXPECT_TRUE(warning.contains(boxesPath)) << warning.toStdString();
    EXPECT_TRUE(window.windowTitle().endsWith(" *"));
    QFile kept(boxesPath);
    ASSERT_TRUE(kept.open(QIODevice::ReadOnly));
    EXPECT_TRUE(kept.readAll() == before);
    ASSERT_TRUE(window.saveWork(true));
    EXPECT_FALSE(window.windowTitle().endsWith(" *"));
    QVector<PointCloudCuboid> saved;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &saved, &error));
    EXPECT_TRUE(saved.size() == 2);
}

// Upstream test_create_box_from_instance_preserves_labels: the detection box
// made from the current instance takes the class of that instance, encloses
// its points and leaves the point labels alone.
TEST_F(PointCloudWorkspaceTest, CreateBoxFromInstancePreservesLabels) {
    auto& window = *workspace;
    const QString cloud = temporary.filePath("instances.bin");
    const QString label = temporary.filePath("instances.label");
    const QVector<QVector4D> points{{0, 0, 0, 0}, {2, 0, 0, 0},
                                    {0, 3, 0, 0}, {0, 0, 4, 0},
                                    {9, 9, 9, 0}, {-9, -9, -9, 0}};
    // Class 10, instance 1, on the first four points.
    const quint32 instance = (quint32(1) << 16) | 10;
    const QVector<quint32> labels{instance, instance, instance, instance, 0, 0};
    QByteArray bytes;
    for (const auto& point : points)
        for (int axis = 0; axis < 4; ++axis) {
            const float value = float(point[axis]);
            quint32 bits;
            std::memcpy(&bits, &value, 4);
            char raw[4];
            qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(raw));
            bytes.append(raw, 4);
        }
    QByteArray labelData;
    for (quint32 value : labels) {
        char raw[4];
        qToLittleEndian<quint32>(value, reinterpret_cast<uchar*>(raw));
        labelData.append(raw, 4);
    }
    QFile cloudFile(cloud), labelFile(label);
    ASSERT_TRUE(cloudFile.open(QIODevice::WriteOnly) &&
                cloudFile.write(bytes) == bytes.size());
    ASSERT_TRUE(labelFile.open(QIODevice::WriteOnly) &&
                labelFile.write(labelData) == labelData.size());
    cloudFile.close();
    labelFile.close();
    window.openFile(cloud);
    ASSERT_TRUE(objects->count() == 0);
    auto* instances = window.findChild<QListWidget*>("pointcloudInstanceList");
    ASSERT_TRUE(instances && instances->count() == 1);
    // The instance is picked in the Segmentation task, as upstream
    // _refresh(selected_instance=...) does; the box is a detection.
    task->setCurrentIndex(1);
    QApplication::processEvents();
    instances->setCurrentRow(0);
    QApplication::processEvents();
    task->setCurrentIndex(0);
    QApplication::processEvents();
    ASSERT_TRUE(instances->currentRow() == 0 &&
                instances->selectedItems().size() == 1);
    auto* create = window.findChild<QAction*>("CuboidFromInstance");
    ASSERT_TRUE(create && create->isEnabled());
    create->trigger();
    ASSERT_TRUE(objects->count() == 1);
    EXPECT_TRUE(objects->item(0)->data(Qt::UserRole + 1).toInt() == 10);
    // The point labels stay as loaded.
    ASSERT_TRUE(instances->count() == 1);
    EXPECT_TRUE(instances->item(0)->text().endsWith("4"));
    ASSERT_TRUE(window.saveWork(true));
    QFile kept(label);
    ASSERT_TRUE(kept.open(QIODevice::ReadOnly));
    EXPECT_TRUE(kept.readAll() == labelData);
    QVector<PointCloudCuboid> saved;
    ASSERT_TRUE(
            loadPointCloudCuboids(temporary.filePath("instances.cuboids.json"),
                                  cloud, &saved, &error));
    ASSERT_TRUE(saved.size() == 1);
    EXPECT_TRUE(saved.first().classId == 10);
    EXPECT_EQ(saved.first().center, (CuboidVector{{1, 1.5, 2}}));
    EXPECT_EQ(saved.first().size, (CuboidVector{{2, 3, 4}}));
}

TEST_F(PointCloudWorkspaceTest, UpstreamAutosaveAndClassFileInterop) {
    auto& window = *workspace;
    auto trigger = [&window](const QString& name) {
        auto* action = window.findChild<QAction*>(name);
        if (!action || !action->isEnabled()) return false;
        action->trigger();
        return true;
    };
    // Upstream has no Save shortcut and no Configure camera entry.
    for (auto* action : window.findChildren<QAction*>()) {
        ASSERT_TRUE(action->shortcut() != QKeySequence::Save);
        ASSERT_TRUE(action->objectName() != "PointCloudCameraConfigure");
    }
    // Upstream _autosave_timer: an edit reaches disk 350 ms later without any
    // save command.
    objects->setCurrentRow(0);
    ASSERT_TRUE(trigger("CuboidDuplicate"));
    {
        QEventLoop loop;
        QTimer::singleShot(600, &loop, &QEventLoop::quit);
        loop.exec();
    }
    QVector<PointCloudCuboid> saved;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &saved, &error) &&
                saved.size() == 2);
    // A clean frame switches without the unsaved-work prompt.
    QDir temporaryDirectory(temporary.path());
    ASSERT_TRUE(temporaryDirectory.mkdir("second"));
    const QString second = temporary.filePath("second/next.bin");
    QFile next(second);
    ASSERT_TRUE(next.open(QIODevice::WriteOnly) &&
                next.write(data) == data.size());
    next.close();
    bool prompted = false;
    QTimer dismiss;
    dismiss.setInterval(10);
    QObject::connect(&dismiss, &QTimer::timeout, &window, [&] {
        if (auto* box = window.findChild<QMessageBox*>()) {
            prompted = true;
            box->accept();
        }
    });
    dismiss.start();
    window.openFile(second);
    dismiss.stop();
    ASSERT_FALSE(prompted);
    ASSERT_TRUE(window.findChild<QListWidget*>("FileList")->count() == 1);

    // The Create task wizard writes the upstream version 1 class file, which
    // the window reads back; a bare array is no longer accepted.
    const QString wizardClasses = temporary.filePath("wizard-classes.json");
    ASSERT_TRUE(
            savePointCloudClassConfig(wizardClasses, true,
                                      {{1, "Object", QColor("#112233")},
                                       {7, "Traffic cone", QColor("#abcdef")}},
                                      &error))
            << error.toStdString();
    QFile wizardFile(wizardClasses);
    ASSERT_TRUE(wizardFile.open(QIODevice::ReadOnly));
    const QJsonObject wizardRoot =
            QJsonDocument::fromJson(wizardFile.readAll()).object();
    wizardFile.close();
    ASSERT_TRUE(
            wizardRoot["version"].toInt() == 1 &&
            wizardRoot["detection"].toObject()["classes"].toArray().size() ==
                    2 &&
            !wizardRoot.contains("segmentation"));
    ASSERT_TRUE(window.loadClassDefinitions(wizardClasses, &error))
            << error.toStdString();
    ASSERT_TRUE(classRow(1) >= 0 && classRow(7) >= 0);
    QVector<PointCloudTaskClass> classes;
    ASSERT_TRUE(
            readPointCloudClassConfig(wizardClasses, true, &classes, &error) ==
            PointCloudClassRead::Loaded);
    ASSERT_TRUE(classes.size() == 2 && classes[1].id == 7 &&
                classes[1].name == "Traffic cone" &&
                classes[1].color == QColor("#abcdef"));
    // A segmentation save validates the whole section like upstream
    // class_config_data: the wizard prepends the unlabeled class.
    const QString segmentationClasses =
            temporary.filePath("wizard-segmentation-classes.json");
    ASSERT_TRUE(savePointCloudClassConfig(segmentationClasses, false,
                                          {{0, "Unlabeled", QColor("#808080")},
                                           {3, "Road", QColor("#00ff00")}},
                                          &error))
            << error.toStdString();
    ASSERT_TRUE(readPointCloudClassConfig(segmentationClasses, false, &classes,
                                          &error) ==
                PointCloudClassRead::Loaded);
    ASSERT_TRUE(classes.size() == 2 && classes[0].id == 0 &&
                classes[0].name == "Unlabeled" && classes[1].id == 3);
    ASSERT_TRUE(readPointCloudClassConfig(segmentationClasses, true, &classes,
                                          &error) ==
                PointCloudClassRead::NoTaskSection);
    ASSERT_FALSE(savePointCloudClassConfig(
            temporary.filePath("no-unlabeled.json"), false,
            {{3, "Road", QColor("#00ff00")}}, &error));
    ASSERT_TRUE(window.loadClassDefinitions(segmentationClasses, &error))
            << error.toStdString();
    const QString bareClasses = temporary.filePath("bare-classes.json");
    QFile bare(bareClasses);
    ASSERT_TRUE(bare.open(QIODevice::WriteOnly));
    bare.write(R"([{"id":1,"name":"Object","color":"#112233"}])");
    bare.close();
    ASSERT_TRUE(
            readPointCloudClassConfig(bareClasses, true, &classes, &error) ==
            PointCloudClassRead::Failed);
    ASSERT_TRUE(error.contains("version 1"));
    ASSERT_FALSE(window.loadClassDefinitions(bareClasses, &error));
    ASSERT_FALSE(savePointCloudClassConfig(temporary.filePath("classes.txt"),
                                           true, {}, &error));
    ASSERT_TRUE(error.contains(".json"));
}

TEST_F(PointCloudWorkspaceTest,
       OverviewClickSelectsOnReleaseButDragDoesNotSelect) {
    auto& window = *workspace;
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    QVector<PointCloudCuboid> boxes;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &boxes, &error));
    ASSERT_TRUE(boxes.size() == 1);
    const QPointF center = perspectiveProject(perspective->camera(),
                                              view->size(), boxes[0].center);
    ASSERT_TRUE(view->rect().contains(center.toPoint()));
    // A click on empty space clears the selection.
    const QPointF blank(5, 5);
    sendMouse(view, QEvent::MouseButtonPress, blank, Qt::LeftButton,
              Qt::LeftButton);
    sendMouse(view, QEvent::MouseButtonRelease, blank, Qt::LeftButton,
              Qt::NoButton);
    ASSERT_TRUE(!window.selectedCuboid());
    const QMatrix4x4 matrix = perspective->camera().matrix(view->size());
    // Selection happens on release; a sub-threshold move is still a click
    // and does not move the camera.
    sendMouse(view, QEvent::MouseButtonPress, center, Qt::LeftButton,
              Qt::LeftButton);
    ASSERT_TRUE(!window.selectedCuboid());
    sendMouse(view, QEvent::MouseMove, center + QPointF(1, 1), Qt::NoButton,
              Qt::LeftButton);
    sendMouse(view, QEvent::MouseButtonRelease, center + QPointF(1, 1),
              Qt::LeftButton, Qt::NoButton);
    ASSERT_TRUE(window.selectedCuboid());
    EXPECT_TRUE(window.selectedCuboid()->size == boxes[0].size);
    EXPECT_TRUE(perspective->camera().matrix(view->size()) == matrix);
    // A drag follows the pointer up to the releasing position and selects
    // nothing.
    sendMouse(view, QEvent::MouseButtonPress, blank, Qt::LeftButton,
              Qt::LeftButton);
    sendMouse(view, QEvent::MouseButtonRelease, blank, Qt::LeftButton,
              Qt::NoButton);
    ASSERT_TRUE(!window.selectedCuboid());
    sendMouse(view, QEvent::MouseButtonPress, center, Qt::LeftButton,
              Qt::LeftButton);
    sendMouse(view, QEvent::MouseMove, center + QPointF(40, 20), Qt::NoButton,
              Qt::LeftButton);
    const QMatrix4x4 dragged = perspective->camera().matrix(view->size());
    ASSERT_TRUE(dragged != matrix);
    sendMouse(view, QEvent::MouseButtonRelease, center, Qt::LeftButton,
              Qt::NoButton);
    EXPECT_TRUE(!window.selectedCuboid());
    EXPECT_TRUE(perspective->camera().matrix(view->size()) != dragged);
    ASSERT_TRUE(window.saveWork());
    QVector<PointCloudCuboid> saved;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &saved, &error));
    EXPECT_TRUE(saved == boxes);
}

TEST_F(PointCloudWorkspaceTest, ExplicitPanDoesNotChangeBox) {
    auto& window = *workspace;
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    QVector<PointCloudCuboid> boxes;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &boxes, &error));
    ASSERT_TRUE(boxes.size() == 1);
    // A Ctrl-left or middle drag pans every view without rotating, zooming
    // or editing the box, even when the release carries the whole motion.
    const std::pair<Qt::MouseButton, Qt::KeyboardModifiers> gestures[] = {
            {Qt::LeftButton, Qt::ControlModifier},
            {Qt::MiddleButton, Qt::NoModifier}};
    const QPointF center = perspectiveProject(perspective->camera(),
                                              view->size(), boxes[0].center);
    sendMouse(view, QEvent::MouseButtonPress, center, Qt::LeftButton,
              Qt::LeftButton);
    sendMouse(view, QEvent::MouseButtonRelease, center, Qt::LeftButton,
              Qt::NoButton);
    ASSERT_TRUE(window.selectedCuboid());
    QVector<PointCloudCuboidView*> sides;
    for (const auto* name :
         {"CuboidView_0_1", "CuboidView_0_2", "CuboidView_1_2"}) {
        auto* side = static_cast<PointCloudCuboidView*>(
                window.findChild<QWidget*>(name));
        ASSERT_TRUE(side);
        side->focusCuboid();
        sides.append(side);
    }
    for (const auto& gesture : gestures) {
        SCOPED_TRACE(int(gesture.first));
        const auto before = perspective->camera();
        const QPointF start(view->width() / 2.0, view->height() / 2.0);
        sendMouse(view, QEvent::MouseButtonPress, start, gesture.first,
                  gesture.first, gesture.second);
        sendMouse(view, QEvent::MouseButtonRelease, start + QPointF(30, 20),
                  gesture.first, Qt::NoButton, gesture.second);
        EXPECT_TRUE(perspective->camera().center != before.center);
        EXPECT_TRUE(perspective->camera().yaw == before.yaw &&
                    perspective->camera().pitch == before.pitch);
        EXPECT_TRUE(perspective->camera().scale == before.scale);
        for (auto* side : sides) {
            const QPointF pan = side->pan();
            const double scale = side->scale();
            const QPointF origin(side->width() / 2.0, side->height() / 2.0);
            sendMouse(side, QEvent::MouseButtonPress, origin, gesture.first,
                      gesture.first, gesture.second);
            sendMouse(side, QEvent::MouseButtonRelease,
                      origin + QPointF(30, 20), gesture.first, Qt::NoButton,
                      gesture.second);
            EXPECT_TRUE(side->pan() == pan + QPointF(30, 20));
            EXPECT_TRUE(side->scale() == scale);
        }
    }
    ASSERT_TRUE(window.saveWork());
    QVector<PointCloudCuboid> saved;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &saved, &error));
    EXPECT_TRUE(saved == boxes);
}

TEST_F(PointCloudWorkspaceTest, SharedCameraButtons) {
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    // The left button orbits and the right button pans the main view.
    for (const auto button : {Qt::LeftButton, Qt::RightButton}) {
        SCOPED_TRACE(int(button));
        const auto before = perspective->camera();
        const QPointF start(view->width() / 2.0, view->height() / 2.0);
        sendMouse(view, QEvent::MouseButtonPress, start, button, button);
        sendMouse(view, QEvent::MouseMove, start + QPointF(30, 20),
                  Qt::NoButton, button);
        sendMouse(view, QEvent::MouseButtonRelease, start + QPointF(30, 20),
                  button, Qt::NoButton);
        if (button == Qt::LeftButton) {
            EXPECT_TRUE(perspective->camera().center == before.center);
            EXPECT_TRUE(perspective->camera().yaw != before.yaw ||
                        perspective->camera().pitch != before.pitch);
        } else {
            EXPECT_TRUE(perspective->camera().center != before.center);
            EXPECT_TRUE(perspective->camera().yaw == before.yaw &&
                        perspective->camera().pitch == before.pitch);
        }
    }
}

TEST_F(PointCloudWorkspaceTest, MainFocusEnlargesDistantBoxWithoutAVisualJump) {
    auto& window = *workspace;
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    for (const double size : {0.5, 4.0}) {
        SCOPED_TRACE(size);
        PointCloudCuboid box;
        box.center = {{2, 1, 0}};
        box.size = {{size, size, size}};
        ASSERT_TRUE(savePointCloudCuboids(boxesPath, path, {box}, &error));
        window.openFile(path);
        ASSERT_TRUE(objects->count() == 1);
        QVector<PointCloudCuboid> boxes;
        ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &boxes, &error));
        ASSERT_TRUE(boxes.size() == 1);
        // Zoomed out to the limit, as upstream _set_scale(_scale_limits[1]).
        const QPointF center(view->width() / 2.0, view->height() / 2.0);
        for (int i = 0;
             i < 100 &&
             perspective->camera().scale <
                     PointCloudViewTransform::perspectiveMaximumScale();
             ++i) {
            QWheelEvent event = wheelEvent(
                    center, view->mapToGlobal(center.toPoint()), -120);
            QApplication::sendEvent(view, &event);
        }
        ASSERT_TRUE(perspective->camera().scale ==
                    PointCloudViewTransform::perspectiveMaximumScale());
        const QByteArray file = fileBytes(boxesPath);
        sendMouse(view, QEvent::MouseButtonDblClick,
                  perspectiveProject(perspective->camera(), view->size(),
                                     boxes[0].center),
                  Qt::LeftButton, Qt::LeftButton);
        auto* animation = view->findChild<QVariantAnimation*>(
                "CuboidPerspectiveFocusAnimation");
        ASSERT_TRUE(animation && animation->duration() > 0);
        ASSERT_TRUE(animation->state() == QAbstractAnimation::Running);
        ASSERT_TRUE(window.selectedCuboid() &&
                    *window.selectedCuboid() == boxes[0]);
        // Sampled at 8, 16 and 33 ms the box only grows, never in a jump, and
        // the camera lands on its center without editing the document.
        for (const int frameMs : {8, 16, 33}) {
            SCOPED_TRACE(frameMs);
            animation->start();
            QVector<double> heights;
            for (int elapsed = 0; elapsed < animation->duration();
                 elapsed += frameMs) {
                animation->setCurrentTime(elapsed);
                heights.append(projectedHeight(*perspective, boxes[0]));
            }
            animation->setCurrentTime(animation->duration());
            heights.append(projectedHeight(*perspective, boxes[0]));
            ASSERT_TRUE(heights.size() >= 2);
            double largest = 0;
            for (int i = 1; i < heights.size(); ++i) {
                const double change = heights[i] - heights[i - 1];
                EXPECT_TRUE(change >= 0) << change;
                largest = std::max(largest, change);
            }
            EXPECT_TRUE(largest / heights.last() < 0.03 * frameMs / 16)
                    << largest / heights.last();
            EXPECT_TRUE(heights.last() - heights[heights.size() - 2] < 0.01);
            EXPECT_TRUE(perspective->camera().center == boxes[0].center);
            EXPECT_TRUE(animation->state() == QAbstractAnimation::Stopped);
        }
        EXPECT_TRUE(fileBytes(boxesPath) == file);
    }
}

TEST_F(PointCloudWorkspaceTest, SegmentationFiltersDoNotHideDetectionPoints) {
    auto& window = *workspace;
    // Points 0 and 1 carry semantic class 10. The plugin keeps one class list
    // for both tasks, so the filter is checked on the segmentation task.
    QByteArray labelData;
    for (int i = 0; i < 100; ++i) {
        char raw[4];
        qToLittleEndian<quint32>(i < 2 ? 10 : 0, reinterpret_cast<uchar*>(raw));
        labelData.append(raw, 4);
    }
    QFile labelFile(temporary.filePath("sample.label"));
    ASSERT_TRUE(labelFile.open(QIODevice::WriteOnly) &&
                labelFile.write(labelData) == labelData.size());
    labelFile.close();
    const QString classes = temporary.filePath("task-classes.json");
    QFile classesFile(classes);
    ASSERT_TRUE(classesFile.open(QIODevice::WriteOnly));
    const QByteArray classData =
            QJsonDocument(
                    QJsonObject{
                            {QStringLiteral("version"), 1},
                            {QStringLiteral("detection"),
                             QJsonObject{
                                     {QStringLiteral("classes"),
                                      QJsonArray{QJsonObject{
                                              {QStringLiteral("id"), 1},
                                              {QStringLiteral("name"),
                                               QStringLiteral("Object")},
                                              {QStringLiteral("color"),
                                               QStringLiteral("#112233")}}}}}},
                            {QStringLiteral("segmentation"),
                             QJsonObject{
                                     {QStringLiteral("classes"),
                                      QJsonArray{
                                              QJsonObject{
                                                      {QStringLiteral("id"), 0},
                                                      {QStringLiteral("name"),
                                                       QStringLiteral(
                                                               "Unlabeled")},
                                                      {QStringLiteral("color"),
                                                       QStringLiteral(
                                                               "#D92D20")}},
                                              QJsonObject{
                                                      {QStringLiteral("id"),
                                                       10},
                                                      {QStringLiteral("name"),
                                                       QStringLiteral("Car")},
                                                      {QStringLiteral("color"),
                                                       QStringLiteral(
                                                               "#22446"
                                                               "6")}}}}}}})
                    .toJson();
    ASSERT_TRUE(classesFile.write(classData) == classData.size());
    classesFile.close();
    window.openFile(path);
    ASSERT_TRUE(window.loadClassDefinitions(classes, &error))
            << error.toStdString();
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    task->setCurrentIndex(1);
    QApplication::processEvents();
    const int row = classRow(10);
    ASSERT_TRUE(row >= 0);
    classList()->item(row)->setCheckState(Qt::Unchecked);
    ASSERT_TRUE(perspective->visibleIndices().size() == 98);
    EXPECT_TRUE(!perspective->visibleIndices().contains(0) &&
                !perspective->visibleIndices().contains(1));
    task->setCurrentIndex(0);
    QApplication::processEvents();
    EXPECT_TRUE(perspective->visibleIndices().size() == 100);
    task->setCurrentIndex(1);
    QApplication::processEvents();
    EXPECT_TRUE(perspective->visibleIndices().size() == 98);
}

TEST_F(PointCloudWorkspaceTest,
       SwitchingTargetsRestartsFocusFromCurrentCamera) {
    auto& window = *workspace;
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    PointCloudCuboid second;
    second.center = {{8, 0, 0}};
    second.size = {{2, 2, 2}};
    second.id = seed.id + 1;
    ASSERT_TRUE(savePointCloudCuboids(boxesPath, path, {seed, second}, &error));
    window.openFile(path);
    ASSERT_TRUE(objects->count() == 2);
    QVector<PointCloudCuboid> boxes;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &boxes, &error));
    auto click = [&](const PointCloudCuboid& box) {
        sendMouse(view, QEvent::MouseButtonPress,
                  perspectiveProject(perspective->camera(), view->size(),
                                     box.center),
                  Qt::LeftButton, Qt::LeftButton);
        sendMouse(view, QEvent::MouseButtonRelease,
                  perspectiveProject(perspective->camera(), view->size(),
                                     box.center),
                  Qt::LeftButton, Qt::NoButton);
    };
    click(boxes[0]);
    ASSERT_TRUE(window.selectedCuboid() &&
                window.selectedCuboid()->center == boxes[0].center);
    QVector<PointCloudCuboidView*> sides;
    QVector<CuboidVector> origins;
    QVector<double> scales;
    for (const auto* name :
         {"CuboidView_0_1", "CuboidView_0_2", "CuboidView_1_2"}) {
        auto* side = static_cast<PointCloudCuboidView*>(
                window.findChild<QWidget*>(name));
        ASSERT_TRUE(side);
        sides.append(side);
        origins.append(side->origin());
        scales.append(side->scale());
    }
    click(boxes[1]);
    ASSERT_TRUE(window.selectedCuboid() &&
                window.selectedCuboid()->center == boxes[1].center);
    for (int i = 0; i < sides.size(); ++i) {
        // The new focus starts from the camera the view had, not from the
        // previous target.
        ASSERT_TRUE(sides[i]->origin() == origins[i]);
        ASSERT_TRUE(sides[i]->scale() == scales[i]);
        auto* animation = sides[i]->findChild<QVariantAnimation*>(
                "CuboidOrthographicFocusAnimation");
        ASSERT_TRUE(animation &&
                    animation->state() == QAbstractAnimation::Running);
        animation->setCurrentTime(animation->duration());
        EXPECT_TRUE(sides[i]->origin() == boxes[1].center);
    }
}

TEST_F(PointCloudWorkspaceTest, SideViewBlankClickPreservesSelectionAndFocus) {
    auto& window = *workspace;
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    QVector<PointCloudCuboid> boxes;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &boxes, &error));
    ASSERT_TRUE(boxes.size() == 1);
    const QPointF center = perspectiveProject(perspective->camera(),
                                              view->size(), boxes[0].center);
    sendMouse(view, QEvent::MouseButtonPress, center, Qt::LeftButton,
              Qt::LeftButton);
    sendMouse(view, QEvent::MouseButtonRelease, center, Qt::LeftButton,
              Qt::NoButton);
    ASSERT_TRUE(window.selectedCuboid());
    const QByteArray file = fileBytes(boxesPath);
    for (const auto* name :
         {"CuboidView_0_1", "CuboidView_0_2", "CuboidView_1_2"})
        for (const bool animating : {false, true})
            for (const auto button : {Qt::LeftButton, Qt::RightButton}) {
                SCOPED_TRACE(std::string(name) +
                             " button=" + std::to_string(int(button)) +
                             " animating=" + std::to_string(animating));
                QVector<PointCloudCuboidView*> sides;
                QVector<CuboidVector> origins;
                QVector<QPointF> pans;
                QVector<double> scales;
                QVector<int> states;
                for (const auto* other :
                     {"CuboidView_0_1", "CuboidView_0_2", "CuboidView_1_2"}) {
                    auto* side = static_cast<PointCloudCuboidView*>(
                            window.findChild<QWidget*>(other));
                    ASSERT_TRUE(side);
                    sides.append(side);
                    auto* animation = side->findChild<QVariantAnimation*>(
                            "CuboidOrthographicFocusAnimation");
                    ASSERT_TRUE(animation);
                    animation->setCurrentTime(animating ? 125 : 250);
                    origins.append(side->origin());
                    pans.append(side->pan());
                    scales.append(side->scale());
                    states.append(int(animation->state()));
                }
                auto* side = static_cast<PointCloudCuboidView*>(
                        window.findChild<QWidget*>(name));
                const QPointF blank(0, 0);
                sendMouse(side, QEvent::MouseButtonPress, blank, button,
                          button);
                sendMouse(side, QEvent::MouseButtonRelease, blank, button,
                          Qt::NoButton);
                ASSERT_TRUE(window.selectedCuboid() &&
                            window.selectedCuboid()->center == boxes[0].center);
                for (int i = 0; i < sides.size(); ++i) {
                    EXPECT_TRUE(sides[i]->origin() == origins[i]);
                    EXPECT_TRUE(sides[i]->pan() == pans[i]);
                    EXPECT_TRUE(sides[i]->scale() == scales[i]);
                    auto* animation = sides[i]->findChild<QVariantAnimation*>(
                            "CuboidOrthographicFocusAnimation");
                    EXPECT_TRUE(int(animation->state()) == states[i]);
                }
            }
    EXPECT_TRUE(fileBytes(boxesPath) == file);
}

TEST_F(PointCloudWorkspaceTest, SideBlankDoubleClickDoesNotResetCamera) {
    auto& window = *workspace;
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    QVector<PointCloudCuboid> boxes;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &boxes, &error));
    ASSERT_TRUE(boxes.size() == 1);
    const QPointF center = perspectiveProject(perspective->camera(),
                                              view->size(), boxes[0].center);
    sendMouse(view, QEvent::MouseButtonPress, center, Qt::LeftButton,
              Qt::LeftButton);
    sendMouse(view, QEvent::MouseButtonRelease, center, Qt::LeftButton,
              Qt::NoButton);
    ASSERT_TRUE(window.selectedCuboid());
    for (const auto* name :
         {"CuboidView_0_1", "CuboidView_0_2", "CuboidView_1_2"}) {
        auto* side = static_cast<PointCloudCuboidView*>(
                window.findChild<QWidget*>(name));
        ASSERT_TRUE(side);
        side->focusCuboid();
        const CuboidVector origin = side->origin();
        const QPointF pan = side->pan();
        const double scale = side->scale();
        const QPointF blank(0, 0);
        sendMouse(side, QEvent::MouseButtonDblClick, blank, Qt::LeftButton,
                  Qt::LeftButton);
        sendMouse(side, QEvent::MouseButtonRelease, blank, Qt::LeftButton,
                  Qt::NoButton);
        ASSERT_TRUE(window.selectedCuboid() &&
                    window.selectedCuboid()->center == boxes[0].center);
        EXPECT_TRUE(side->origin() == origin);
        EXPECT_TRUE(side->pan() == pan);
        EXPECT_TRUE(side->scale() == scale);
    }
}

// Upstream test_cuboids.py: a rotation preview follows the box orientation in
// every side view, so the boxes stay put while the cloud turns around them.
TEST_F(PointCloudWorkspaceTest,
       RotationPreviewKeepsSideBoxesFixedAndRotatesCloud) {
    auto& window = *workspace;
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    PointCloudCuboid seedBox;
    seedBox.size = {{4, 2, 1}};
    seedBox.rotation = {{0.2, -0.3, 0.4}};
    ASSERT_TRUE(savePointCloudCuboids(boxesPath, path, {seedBox}, &error));
    window.openFile(path);
    ASSERT_TRUE(objects->count() == 1);
    QVector<PointCloudCuboid> boxes;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &boxes, &error));
    ASSERT_TRUE(boxes.size() == 1);
    const auto& before = boxes[0];
    sendMouse(view, QEvent::MouseButtonPress,
              perspectiveProject(perspective->camera(), view->size(),
                                 before.center),
              Qt::LeftButton, Qt::LeftButton);
    sendMouse(view, QEvent::MouseButtonRelease,
              perspectiveProject(perspective->camera(), view->size(),
                                 before.center),
              Qt::LeftButton, Qt::NoButton);
    ASSERT_TRUE(window.selectedCuboid() && *window.selectedCuboid() == before);
    const auto sides = sideViews(&window);
    ASSERT_TRUE(sides.size() == 3);
    const auto points = fixturePoints(data);
    QVector<QVector<QPointF>> handles, clouds;
    QVector<CuboidVector> centers;
    QVector<double> scales;
    for (auto* side : sides) {
        side->focusCuboid();
        handles.append(sideHandles(side));
        centers.append(side->origin());
        clouds.append(sideCloud(side, points));
        scales.append(side->scale());
    }
    const QMatrix4x4 matrix = perspective->camera().matrix(view->size());
    for (int index = 0; index < sides.size(); ++index)
        for (const auto button : {Qt::LeftButton, Qt::RightButton})
            for (const bool commit : {false, true}) {
                SCOPED_TRACE(std::to_string(index) +
                             " button=" + std::to_string(int(button)) +
                             " commit=" + std::to_string(commit));
                auto* side = sides[index];
                const QPointF center = side->project(before.center);
                const QPointF vector = side->handlePosition(8) - center;
                sendMouse(side, QEvent::MouseButtonPress, center + vector,
                          button, button);
                QPointF destination;
                for (const double angle : {0.3, 0.7}) {
                    destination = center + rotated(vector, angle);
                    sendMouse(side, QEvent::MouseMove, destination,
                              Qt::NoButton, button);
                    ASSERT_TRUE(window.selectedCuboid() &&
                                *window.selectedCuboid() == before);
                    for (int i = 0; i < sides.size(); ++i) {
                        EXPECT_TRUE(
                                near(sideHandles(sides[i]), handles[i], 1e-4));
                        EXPECT_TRUE(sides[i]->scale() == scales[i]);
                    }
                    EXPECT_FALSE(
                            near(sideCloud(side, points), clouds[index], 1e-4));
                    EXPECT_TRUE(perspective->camera().matrix(view->size()) ==
                                matrix);
                }
                if (commit) {
                    sendMouse(side, QEvent::MouseButtonRelease, destination,
                              button, Qt::NoButton);
                    ASSERT_TRUE(window.selectedCuboid());
                    EXPECT_FALSE(near(window.selectedCuboid()->rotation,
                                      before.rotation, 1e-6));
                    for (int i = 0; i < sides.size(); ++i)
                        EXPECT_TRUE(
                                near(sideHandles(sides[i]), handles[i], 1e-4));
                    EXPECT_TRUE(triggerText(&window, "Undo"));
                } else {
                    escape(side);
                }
                ASSERT_TRUE(window.selectedCuboid() &&
                            *window.selectedCuboid() == before);
                // A cancelled or undone preview leaves every view on the box it
                // had, with the cloud registered as before.
                for (int i = 0; i < sides.size(); ++i) {
                    EXPECT_TRUE(near(sides[i]->origin(), centers[i], 1e-6));
                    EXPECT_TRUE(near(sides[i]->orientation(), before.rotation,
                                     1e-6));
                    EXPECT_TRUE(
                            near(sideCloud(sides[i], points), clouds[i], 1e-4));
                }
            }
}

// Upstream test_cuboids.py: translating in one side view keeps the box of the
// other side views where it is, and the cloud follows the preview instead.
TEST_F(PointCloudWorkspaceTest, TranslationKeepsOtherSideBoxesFixed) {
    auto& window = *workspace;
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    PointCloudCuboid seedBox;
    seedBox.size = {{4, 2, 1}};
    seedBox.rotation = {{0.2, -0.3, 0.4}};
    ASSERT_TRUE(savePointCloudCuboids(boxesPath, path, {seedBox}, &error));
    window.openFile(path);
    ASSERT_TRUE(objects->count() == 1);
    QVector<PointCloudCuboid> boxes;
    ASSERT_TRUE(loadPointCloudCuboids(boxesPath, path, &boxes, &error));
    ASSERT_TRUE(boxes.size() == 1);
    const auto& before = boxes[0];
    sendMouse(view, QEvent::MouseButtonPress,
              perspectiveProject(perspective->camera(), view->size(),
                                 before.center),
              Qt::LeftButton, Qt::LeftButton);
    sendMouse(view, QEvent::MouseButtonRelease,
              perspectiveProject(perspective->camera(), view->size(),
                                 before.center),
              Qt::LeftButton, Qt::NoButton);
    ASSERT_TRUE(window.selectedCuboid() && *window.selectedCuboid() == before);
    const auto sides = sideViews(&window);
    ASSERT_TRUE(sides.size() == 3);
    const auto points = fixturePoints(data);
    QVector<QVector<QPointF>> handles, clouds;
    QVector<CuboidVector> centers;
    QVector<double> scales;
    for (auto* side : sides) {
        side->focusCuboid();
        handles.append(sideHandles(side));
        centers.append(side->origin());
        clouds.append(sideCloud(side, points));
        scales.append(side->scale());
    }
    const QMatrix4x4 matrix = perspective->camera().matrix(view->size());
    for (int index = 0; index < sides.size(); ++index)
        for (const auto button : {Qt::LeftButton, Qt::RightButton})
            for (const bool commit : {false, true}) {
                SCOPED_TRACE(std::to_string(index) +
                             " button=" + std::to_string(int(button)) +
                             " commit=" + std::to_string(commit));
                auto* side = sides[index];
                const QPointF start = side->project(before.center);
                sendMouse(side, QEvent::MouseButtonPress, start, button,
                          button);
                QPointF offset;
                for (const auto step : {QPointF(12, 9), QPointF(30, 24)}) {
                    offset = step;
                    sendMouse(side, QEvent::MouseMove, start + offset,
                              Qt::NoButton, button);
                    ASSERT_TRUE(window.selectedCuboid() &&
                                *window.selectedCuboid() == before);
                    for (int i = 0; i < sides.size(); ++i) {
                        auto* other = sides[i];
                        EXPECT_TRUE(other->scale() == scales[i]);
                        if (other == side) {
                            EXPECT_TRUE(near(sideHandles(other),
                                             shifted(handles[i], offset),
                                             1e-4));
                            EXPECT_TRUE(near(sideCloud(other, points),
                                             clouds[i], 1e-10));
                        } else {
                            EXPECT_TRUE(
                                    near(sideHandles(other), handles[i], 1e-4));
                            EXPECT_FALSE(near(sideCloud(other, points),
                                              clouds[i], 1e-4));
                        }
                    }
                    EXPECT_TRUE(perspective->camera().matrix(view->size()) ==
                                matrix);
                }
                if (commit) {
                    sendMouse(side, QEvent::MouseButtonRelease, start + offset,
                              button, Qt::NoButton);
                    const auto world = cuboidTransform(
                            cuboidRotationMatrix(before.rotation),
                            side->localDelta(offset));
                    CuboidVector expected = before.center;
                    for (int axis = 0; axis < 3; ++axis)
                        expected[axis] += world[axis];
                    ASSERT_TRUE(window.selectedCuboid());
                    EXPECT_TRUE(near(window.selectedCuboid()->center, expected,
                                     1e-6));
                    for (int i = 0; i < sides.size(); ++i)
                        EXPECT_TRUE(
                                near(sideHandles(sides[i]), handles[i], 1e-4));
                    EXPECT_TRUE(triggerText(&window, "Undo"));
                } else {
                    escape(side);
                }
                ASSERT_TRUE(window.selectedCuboid() &&
                            *window.selectedCuboid() == before);
                for (int i = 0; i < sides.size(); ++i) {
                    EXPECT_TRUE(near(sides[i]->origin(), centers[i], 1e-6));
                    EXPECT_TRUE(
                            near(sideCloud(sides[i], points), clouds[i], 1e-4));
                }
            }
}

// Upstream test_cuboids.py: refresh() ends with align_cuboid(box), so a
// committed edit leaves the box at the view center and zooming scales the box
// around it; undo and redo move the views with the box.
TEST_F(PointCloudWorkspaceTest, EditThenZoomKeepsBoxAtViewCenter) {
    auto& window = *workspace;
    PointCloudCuboid seedBox;
    seedBox.center = {{8, -5, 2}};
    seedBox.size = {{4, 2, 1}};
    seedBox.rotation = {{0.2, -0.3, 0.4}};
    ASSERT_TRUE(savePointCloudCuboids(boxesPath, path, {seedBox}, &error));
    window.openFile(path);
    ASSERT_TRUE(objects->count() == 1);
    // openFile keeps the selection, as upstream create() selects the new box.
    if (!window.selectedCuboid()) objects->setCurrentRow(0);
    ASSERT_TRUE(window.selectedCuboid());
    const auto sides = sideViews(&window);
    ASSERT_TRUE(sides.size() == 3);
    for (auto* side : sides) side->focusCuboid();
    for (int index = 0; index < sides.size(); ++index)
        for (const bool resize : {false, true}) {
            SCOPED_TRACE(std::to_string(index) +
                         " resize=" + std::to_string(resize));
            auto* side = sides[index];
            const auto before = *window.selectedCuboid();
            const QPointF start = resize ? side->handlePosition(4)
                                         : side->project(before.center);
            sendMouse(side, QEvent::MouseButtonPress, start, Qt::LeftButton,
                      Qt::LeftButton);
            sendMouse(side, QEvent::MouseButtonRelease, start + QPointF(35, 20),
                      Qt::LeftButton, Qt::NoButton);
            const auto box = *window.selectedCuboid();
            ASSERT_TRUE(box != before);
            for (auto* other : sides) {
                const QPointF center = viewCenter(other);
                EXPECT_TRUE(
                        QLineF(other->project(box.center), center).length() <
                        1e-4);
                for (const int delta : {120, -120}) {
                    const auto corners = sideCorners(other, box);
                    const double scale = other->scale();
                    QWheelEvent event = wheelEvent(
                            center, other->mapToGlobal(center.toPoint()),
                            delta);
                    QApplication::sendEvent(other, &event);
                    for (int i = 0; i < corners.size(); ++i) {
                        const QPointF expected =
                                center +
                                (corners[i] - center) * scale / other->scale();
                        const QPointF actual = other->project(box.corners()[i]);
                        EXPECT_TRUE(QLineF(actual, expected).length() < 1e-4);
                    }
                }
            }
            ASSERT_TRUE(triggerText(&window, "Undo"));
            ASSERT_TRUE(window.selectedCuboid() &&
                        *window.selectedCuboid() == before);
            for (auto* other : sides)
                EXPECT_TRUE(other->origin() == window.selectedCuboid()->center);
            ASSERT_TRUE(triggerText(&window, "Redo"));
            ASSERT_TRUE(window.selectedCuboid() &&
                        *window.selectedCuboid() == box);
            for (auto* other : sides)
                EXPECT_TRUE(other->origin() == box.center);
            ASSERT_TRUE(triggerText(&window, "Undo"));
            ASSERT_TRUE(window.selectedCuboid() &&
                        *window.selectedCuboid() == before);
        }
}

// Upstream test_cuboids.py: moving and turning the box in every side view in
// turn keeps it registered in the main view and centred in the side views.
TEST_F(PointCloudWorkspaceTest,
       RepeatedMovesAndRotationsKeepCuboidRegistration) {
    auto& window = *workspace;
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    PointCloudCuboid seedBox;
    seedBox.center = {{8, -5, 2}};
    seedBox.size = {{4, 2, 1}};
    seedBox.rotation = {{0.2, -0.3, 0.4}};
    ASSERT_TRUE(savePointCloudCuboids(boxesPath, path, {seedBox}, &error));
    window.openFile(path);
    ASSERT_TRUE(objects->count() == 1);
    if (!window.selectedCuboid()) objects->setCurrentRow(0);
    ASSERT_TRUE(window.selectedCuboid());
    const auto sides = sideViews(&window);
    ASSERT_TRUE(sides.size() == 3);
    for (auto* side : sides) side->focusCuboid();
    const QMatrix4x4 matrix = perspective->camera().matrix(view->size());
    for (const int index : {0, 1, 2, 0, 2, 1}) {
        SCOPED_TRACE(index);
        auto* side = sides[index];
        const auto before = *window.selectedCuboid();
        const QPointF start = side->project(before.center);
        const QPointF move = start + QPointF(15, -10);
        sendMouse(side, QEvent::MouseButtonPress, start, Qt::LeftButton,
                  Qt::LeftButton);
        sendMouse(side, QEvent::MouseButtonRelease, move, Qt::LeftButton,
                  Qt::NoButton);
        const auto moved = *window.selectedCuboid();
        const auto world =
                cuboidTransform(cuboidRotationMatrix(before.rotation),
                                side->localDelta(move - start));
        CuboidVector expected = before.center;
        for (int axis = 0; axis < 3; ++axis) expected[axis] += world[axis];
        EXPECT_TRUE(near(moved.center, expected, 1e-5));
        const QPointF center = side->project(moved.center);
        const QPointF vector = side->handlePosition(8) - center;
        sendMouse(side, QEvent::MouseButtonPress, center + vector,
                  Qt::LeftButton, Qt::LeftButton);
        QPointF end;
        for (const double angle : {0.1, 0.3, 0.7}) {
            end = center + rotated(vector, angle);
            sendMouse(side, QEvent::MouseMove, end, Qt::NoButton,
                      Qt::LeftButton);
            QApplication::processEvents();
            EXPECT_TRUE(perspective->camera().matrix(view->size()) == matrix);
            for (auto* other : sides)
                EXPECT_TRUE(
                        QLineF(other->project(moved.center), viewCenter(other))
                                .length() < 1e-4);
        }
        sendMouse(side, QEvent::MouseButtonRelease, end, Qt::LeftButton,
                  Qt::NoButton);
        ASSERT_TRUE(window.selectedCuboid());
        EXPECT_TRUE(window.selectedCuboid()->center == moved.center);
        EXPECT_TRUE(window.selectedCuboid()->size == moved.size);
        for (auto* other : sides)
            EXPECT_TRUE(QLineF(other->project(moved.center), viewCenter(other))
                                .length() < 1e-4);
    }
}

// ---------------------------------------------------------------------------
// Upstream test_autosave.py: the output-directory session, the autosave
// deferral and the overwrite confirmations around the frame label path.
// ---------------------------------------------------------------------------
namespace {
QByteArray uint32Bytes(const QVector<quint32>& values) {
    QByteArray bytes;
    for (quint32 value : values) {
        char raw[4];
        qToLittleEndian<quint32>(value, reinterpret_cast<uchar*>(raw));
        bytes.append(raw, 4);
    }
    return bytes;
}
QVector<quint32> uint32Values(const QString& path) {
    QFile file(path);
    QVector<quint32> values;
    if (!file.open(QIODevice::ReadOnly)) return values;
    const QByteArray bytes = file.readAll();
    if (bytes.size() % 4) return values;
    for (int i = 0; i + 4 <= bytes.size(); i += 4)
        values.append(qFromLittleEndian<quint32>(
                reinterpret_cast<const uchar*>(bytes.constData() + i)));
    return values;
}
bool writeFile(const QString& path, const QByteArray& bytes) {
    QFile file(path);
    return file.open(QIODevice::WriteOnly) && file.write(bytes) == bytes.size();
}
// Upstream _cloud: four float32 x/y/z/intensity points; the labels live in
// the separate .label sidecar, never inside the frame file.
QByteArray cloudBytes() {
    QByteArray bytes;
    for (int index = 0; index < 4; ++index)
        for (float value : {float(index) * 8, 0.0f, 0.0f, 0.5f}) {
            quint32 bits;
            std::memcpy(&bits, &value, 4);
            char raw[4];
            qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(raw));
            bytes.append(raw, 4);
        }
    return bytes;
}
QString canonicalPath(const QString& path) {
    const QFileInfo info(path);
    return info.canonicalFilePath().isEmpty() ? info.absoluteFilePath()
                                              : info.canonicalFilePath();
}
bool samePath(const QString& left, const QString& right) {
    return canonicalPath(left) == canonicalPath(right);
}
bool unsaved(const PointCloudWindow& window) {
    return window.windowTitle().endsWith(" *");
}
// Upstream document.can_undo: the undo action's enabled state is the window's
// history observable.
bool canUndo(const PointCloudWindow& window) {
    for (auto* action : window.findChildren<QAction*>())
        if (action->text() == "Undo") return action->isEnabled();
    return false;
}
// Upstream class_definitions: the class list rows carry the definition name
// before the ID, so the names survive a frame switch even when counts change.
QMap<int, QString> definedClassNames(QListWidget* list) {
    QMap<int, QString> names;
    if (!list) return names;
    for (int row = 0; row < list->count(); ++row) {
        auto* item = list->item(row);
        names.insert(item->data(Qt::UserRole).toInt(),
                     item->text().section(QStringLiteral(" ("), 0, 0));
    }
    return names;
}
// Upstream _wait_for: pumps events until the condition holds.
bool waitFor(const std::function<bool()>& done) {
    QDeadlineTimer deadline(3000);
    while (!done() && !deadline.hasExpired())
        QCoreApplication::processEvents(QEventLoop::AllEvents, 5);
    return done();
}
void waitMillis(int milliseconds) {
    QEventLoop loop;
    QTimer::singleShot(milliseconds, &loop, &QEventLoop::quit);
    loop.exec();
}
// Restores the permissions of a folder made read-only for a failure probe.
struct PermissionRestore {
    QString path;
    QFileDevice::Permissions permissions;
    explicit PermissionRestore(const QString& folder,
                               QFileDevice::Permissions limited)
        : path(folder), permissions(QFile::permissions(folder)) {
        QFile::setPermissions(path, limited);
    }
    ~PermissionRestore() { QFile::setPermissions(path, permissions); }
    // Whether the owner is really denied a new file in the folder.
    bool enforced() const {
        QFile probe(QDir(path).filePath("probe"));
        const bool writable = probe.open(QIODevice::WriteOnly);
        probe.remove();
        return !writable;
    }
};
// Answers the next modal file dialog: selects a path, or rejects the dialog
// when the path is empty.
struct FileDialogDriver {
    QTimer timer;
    QString path;
    FileDialogDriver(QWidget* parent, const QString& selected)
        : path(selected) {
        timer.setInterval(10);
        QObject::connect(&timer, &QTimer::timeout, parent, [this] {
            for (QWidget* widget : QApplication::topLevelWidgets()) {
                auto* dialog = qobject_cast<QFileDialog*>(widget);
                if (!dialog || !dialog->isVisible()) continue;
                timer.stop();
                if (path.isEmpty())
                    dialog->reject();
                else
                    qtCompatFileDialogSelectAndAccept(dialog, path);
                return;
            }
        });
        timer.start();
    }
    ~FileDialogDriver() { timer.stop(); }
};
// Upstream autosave_window over the sequence fixture: 1.bin labelled
// 10/30/40/70 and 2.bin with an instance and an unlabeled instance, in the
// segmentation task with the class 10 "Car" in #6496F5.
struct AutosaveSession {
    QTemporaryDir temporary;
    QString dataset, output, alternate, first, second, classesPath, error;
    QVector<quint32> firstLabels, secondLabels;
    PointCloudWindow window;
    QOpenGLWidget* view = nullptr;
    PointCloudView* perspective = nullptr;
    QListWidget *classes = nullptr, *files = nullptr;
    bool ok = false;
    AutosaveSession(const QVector<quint32>& first = {10, 30, 40, 70},
                    const QVector<quint32>& second = {(quint32(7) << 16) | 10,
                                                      0xFFFFEA60, 30, 0})
        : dataset(temporary.filePath("dataset")),
          output(temporary.filePath("output")),
          alternate(temporary.filePath("alternate")),
          firstLabels(first),
          secondLabels(second) {
        // The remembered output directory must not reach the user's profile.
        QSettings::setDefaultFormat(QSettings::IniFormat);
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                           temporary.path());
        QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                           temporary.path());
        QDir().mkpath(dataset);
        QDir().mkpath(alternate);
        this->first = dataset + QStringLiteral("/1.bin");
        this->second = dataset + QStringLiteral("/2.bin");
        classesPath = temporary.filePath("classes.json");
        const bool written =
                writeFile(this->first, cloudBytes()) &&
                writeFile(dataset + QStringLiteral("/1.label"),
                          uint32Bytes(firstLabels)) &&
                writeFile(this->second, cloudBytes()) &&
                writeFile(dataset + QStringLiteral("/2.label"),
                          uint32Bytes(secondLabels)) &&
                writeFile(classesPath,
                          R"({"version":1,"classes":[)"
                          R"({"id":0,"name":"Unlabeled","color":"#808080"},)"
                          R"({"id":10,"name":"Car","color":"#6496F5"},)"
                          R"({"id":30,"name":"Pedestrian","color":"#f59664"},)"
                          R"({"id":40,"name":"Cyclist","color":"#64f596"},)"
                          R"({"id":70,"name":"Misc","color":"#96f564"}]})");
        if (!written) {
            error = QStringLiteral("fixture files");
            return;
        }
        window.show();
        if (!window.openFile(this->first)) {
            error = QStringLiteral("openFile");
            return;
        }
        if (!window.loadClassDefinitions(classesPath, &error)) return;
        view = window.findChild<QOpenGLWidget*>();
        perspective = dynamic_cast<PointCloudView*>(view);
        classes = window.findChild<QListWidget*>("pointcloudList");
        files = window.findChild<QListWidget*>("FileList");
        window.findChild<QTabWidget*>("pointcloudTabs")->setCurrentIndex(1);
        window.findChild<QAction*>("PointCloudViewTop")->trigger();
        QApplication::processEvents();
        ok = view && perspective && classes && files &&
             files->count() == (secondLabels.isEmpty() ? 1 : 2) &&
             samePath(window.frame().path, this->first);
        if (!ok) error = QStringLiteral("session widgets");
    }
    // Upstream _edit: the brush assigns the class to one point.
    bool paint(int index, int semantic) {
        const int row = classListRow(classes, semantic);
        if (row < 0 || index < 0) return false;
        classes->setCurrentRow(row);
        QApplication::processEvents();
        if (!triggerAction(&window, "PointCloudToolBrush")) return false;
        const QPointF at =
                perspectiveProject(perspective->camera(), view->size(),
                                   CuboidVector{{double(index) * 8, 0, 0}});
        sendMouse(view, QEvent::MouseButtonPress, at, Qt::LeftButton,
                  Qt::LeftButton);
        sendMouse(view, QEvent::MouseButtonRelease, at, Qt::LeftButton,
                  Qt::NoButton);
        QApplication::processEvents();
        return index < window.frame().labels.size() &&
               window.frame().labels[index] == quint32(semantic);
    }
    // Upstream _change_output with the directory chooser patched.
    void changeOutput() {
        QDir().mkpath(output);
        FileDialogDriver chooser(&window, output);
        window.changeOutputDirectory();
    }
    // Upstream save_as with the file dialog patched.
    bool saveAs(const QString& path) {
        FileDialogDriver chooser(&window, path);
        return triggerText(&window, "Save as");
    }
};
bool triggerShortcut(QWidget* window, const QKeySequence& shortcut) {
    for (auto* action : window->findChildren<QAction*>())
        if (action->isEnabled() && action->shortcut() == shortcut) {
            action->trigger();
            return true;
        }
    return false;
}
const QFileDevice::Permissions kReadOnlyFolder =
        QFileDevice::ReadOwner | QFileDevice::ExeOwner |
        QFileDevice::ReadGroup | QFileDevice::ExeGroup |
        QFileDevice::ReadOther | QFileDevice::ExeOther;
}  // namespace

// Upstream test_annotation_tool_displays_committed_semantic_color: the brush
// works in the semantic color mode and a committed stroke shows its class.
TEST(PointCloudAutosaveTest, CommittedBrushStrokeShowsSemanticColor) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    EXPECT_TRUE(triggerAction(&window, "PointCloudToolBrush"));
    EXPECT_TRUE(window.findChild<QComboBox*>("PointCloudColorMode")
                        ->currentIndex() == int(PointCloudColorMode::Semantic));
    const QColor car(100, 150, 245);
    const auto isCar = [&](int index) {
        const QColor color = session.perspective->pointColorAt(index);
        return qAbs(color.red() - car.red()) <= 1 &&
               qAbs(color.green() - car.green()) <= 1 &&
               qAbs(color.blue() - car.blue()) <= 1;
    };
    EXPECT_FALSE(isCar(1) || isCar(2) || isCar(3));
    EXPECT_TRUE(isCar(0));
    ASSERT_TRUE(session.paint(1, 10));
    ASSERT_TRUE(session.paint(2, 10));
    EXPECT_TRUE(isCar(1) && isCar(2));
    EXPECT_FALSE(isCar(3));
    // The autosave does not disturb the committed colors.
    ASSERT_TRUE(waitFor([&] { return !unsaved(window); }));
    EXPECT_TRUE(isCar(1) && isCar(2) && isCar(0));
    EXPECT_TRUE(uint32Values(session.dataset + QStringLiteral("/1.label")) ==
                QVector<quint32>({10, 10, 10, 70}));
}

// Upstream test_output_directory_is_reused_when_reopening_dataset.
TEST(PointCloudAutosaveTest, OutputDirectoryIsReusedWhenReopeningDataset) {
    AutosaveSession session({10, 30, 40, 0}, {10, 30, 40, 0});
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    session.changeOutput();
    ASSERT_TRUE(samePath(session.window.outputDirectory(), session.output));
    ASSERT_TRUE(session.paint(3, 70));
    ASSERT_TRUE(waitFor([&] { return !unsaved(session.window); }));
    const QVector<quint32> expected{10, 30, 40, 70};
    EXPECT_TRUE(uint32Values(session.dataset + QStringLiteral("/1.label")) ==
                QVector<quint32>({10, 30, 40, 0}));
    // A new session reads the directory back from the settings.
    PointCloudWindow reopened;
    reopened.show();
    ASSERT_TRUE(reopened.openFile(session.first));
    EXPECT_TRUE(samePath(reopened.outputDirectory(), session.output));
    EXPECT_TRUE(samePath(reopened.frame().labelPath,
                         session.output + QStringLiteral("/1.label")));
    EXPECT_TRUE(reopened.frame().labels == expected);
}

// Upstream test_active_selection_defers_autosave_without_cancelling_it.
TEST(PointCloudAutosaveTest, ActiveSelectionDefersAutosave) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    ASSERT_TRUE(session.paint(0, 70));
    ASSERT_TRUE(unsaved(window));
    // A brush stroke that is held down keeps the selection active.
    const QPointF blank(5, 5);
    sendMouse(session.view, QEvent::MouseButtonPress, blank, Qt::LeftButton,
              Qt::LeftButton);
    ASSERT_TRUE(session.perspective->selectionActive());
    waitMillis(600);
    EXPECT_TRUE(session.perspective->selectionActive());
    EXPECT_TRUE(unsaved(window));
    EXPECT_TRUE(uint32Values(session.dataset + QStringLiteral("/1.label")) ==
                session.firstLabels);
    sendMouse(session.view, QEvent::MouseButtonRelease, blank, Qt::LeftButton,
              Qt::NoButton);
    ASSERT_TRUE(waitFor([&] { return !unsaved(window); }));
    EXPECT_TRUE(uint32Values(session.dataset + QStringLiteral("/1.label")) ==
                QVector<quint32>({70, 30, 40, 70}));
}

// Upstream test_undo_and_redo_automatically_save_restored_labels.
TEST(PointCloudAutosaveTest, UndoAndRedoSaveRestoredLabels) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    const QString label = session.dataset + QStringLiteral("/1.label");
    const QVector<quint32> edited{70, 30, 40, 70};
    const auto settled = [&] {
        return waitFor([&] { return !unsaved(window); });
    };
    ASSERT_TRUE(session.paint(0, 70));
    ASSERT_TRUE(settled());
    EXPECT_TRUE(uint32Values(label) == edited);
    ASSERT_TRUE(triggerShortcut(&window, QKeySequence::Undo));
    ASSERT_TRUE(settled());
    EXPECT_TRUE(uint32Values(label) == session.firstLabels);
    ASSERT_TRUE(triggerShortcut(&window, QKeySequence::Redo));
    ASSERT_TRUE(settled());
    EXPECT_TRUE(uint32Values(label) == edited);
}

// Upstream test_leaving_flushes_pending_autosave_without_save_prompt.
TEST(PointCloudAutosaveTest, LeavingFlushesPendingAutosaveWithoutPrompt) {
    AutosaveSession session({10, 30, 40, 0}, {10, 30, 40, 0});
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    const QString other = session.temporary.filePath("other/other.bin");
    ASSERT_TRUE(QDir().mkpath(QFileInfo(other).absolutePath()) &&
                writeFile(other, cloudBytes()));
    ASSERT_TRUE(session.paint(0, 70));
    ASSERT_TRUE(unsaved(window));
    bool prompted = false;
    QTimer dismiss;
    dismiss.setInterval(10);
    QObject::connect(&dismiss, &QTimer::timeout, &window, [&] {
        if (auto* box = window.findChild<QMessageBox*>()) {
            prompted = true;
            box->accept();
        }
    });
    dismiss.start();
    window.openFile(other);
    dismiss.stop();
    EXPECT_FALSE(prompted);
    EXPECT_TRUE(samePath(window.frame().path, other));
    EXPECT_FALSE(unsaved(window));
    EXPECT_TRUE(uint32Values(session.dataset + QStringLiteral("/1.label")) ==
                QVector<quint32>({70, 30, 40, 0}));
}

// Upstream test_failed_autosave_retains_labels_and_original_leave_protection:
// a frame that cannot be written keeps its edits, and leaving still asks.
TEST(PointCloudAutosaveTest, FailedAutosaveKeepsLeaveProtection) {
    for (QMessageBox::StandardButton answer :
         {QMessageBox::Cancel, QMessageBox::Discard, QMessageBox::Save}) {
        SCOPED_TRACE(answer);
        AutosaveSession session({10, 30, 40, 0}, {10, 30, 40, 0});
        ASSERT_TRUE(session.ok) << session.error.toStdString();
        auto& window = session.window;
        const QString label = session.dataset + QStringLiteral("/1.label");
        const QString other = session.temporary.filePath("other/other.bin");
        ASSERT_TRUE(QDir().mkpath(QFileInfo(other).absolutePath()) &&
                    writeFile(other, cloudBytes()));
        ASSERT_TRUE(session.paint(0, 70));
        const QVector<quint32> edited{70, 30, 40, 0};
        // Nothing can be written into a read-only folder, as on a full disk.
        PermissionRestore guard(session.dataset, kReadOnlyFolder);
        if (!guard.enforced())
            GTEST_SKIP() << "Folder permissions are not enforced";
        ModalDriver driver(&window);
        driver.start();
        waitMillis(600);
        ASSERT_TRUE(driver.warnings.size() == 1);
        EXPECT_TRUE(driver.warnings.first().contains("1.label"))
                << driver.warnings.first().toStdString();
        EXPECT_TRUE(uint32Values(label) == session.firstLabels);
        EXPECT_TRUE(window.frame().labels == edited);
        EXPECT_TRUE(unsaved(window));
        // The timer stays off until the next edit.
        waitMillis(400);
        EXPECT_TRUE(driver.warnings.size() == 1);
        // Cancel and a failed Save keep the frame; Discard leaves it.
        const bool leaves = answer == QMessageBox::Discard;
        driver.answer = answer;
        window.openFile(other);
        EXPECT_TRUE(
                samePath(window.frame().path, leaves ? other : session.first));
        // Upstream _leave_decision runs _autosave() before asking, so the
        // failed periodic save, the failed leave save and (for Save) the
        // explicit retry each report once; the decision box itself is not an
        // error report.
        EXPECT_TRUE(driver.warnings.size() ==
                    (answer == QMessageBox::Save ? 3 : 2));
        if (!leaves) {
            EXPECT_TRUE(unsaved(window));
            EXPECT_TRUE(window.frame().labels == edited);
        }
        EXPECT_TRUE(uint32Values(label) == session.firstLabels);
    }
}

// Upstream test_output_directory_preserves_source_labels_and_
// missing_output_reload.
TEST(PointCloudAutosaveTest,
     OutputDirectoryPreservesSourceAndReloadsMissingOutput) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    const QString source = session.dataset + QStringLiteral("/1.label");
    ASSERT_TRUE(session.paint(0, 70));
    session.changeOutput();
    const QVector<quint32> current{70, 30, 40, 70};
    const QString firstOutput = session.output + QStringLiteral("/1.label");
    const QString secondOutput = session.output + QStringLiteral("/2.label");
    EXPECT_TRUE(samePath(window.outputDirectory(), session.output));
    EXPECT_TRUE(samePath(window.frame().labelPath, firstOutput));
    EXPECT_TRUE(window.frame().labelExists);
    EXPECT_FALSE(unsaved(window));
    EXPECT_TRUE(uint32Values(firstOutput) == current);
    EXPECT_TRUE(uint32Values(source) == session.firstLabels);
    // The next frame targets its absent output label and reads the source.
    session.files->setCurrentRow(1);
    EXPECT_TRUE(samePath(window.frame().path, session.second));
    EXPECT_TRUE(samePath(window.frame().labelPath, secondOutput));
    EXPECT_FALSE(window.frame().labelExists);
    EXPECT_FALSE(QFileInfo::exists(secondOutput));
    EXPECT_TRUE(window.frame().labels == session.secondLabels);
    session.files->setCurrentRow(0);
    EXPECT_TRUE(samePath(window.frame().labelPath, firstOutput));
    EXPECT_TRUE(window.frame().labelExists);
    EXPECT_TRUE(window.frame().labels == current);
    session.files->setCurrentRow(1);
    EXPECT_TRUE(window.frame().labels == session.secondLabels);
    ASSERT_TRUE(session.paint(2, 70));
    ASSERT_TRUE(waitFor([&] { return !unsaved(window); }));
    QVector<quint32> saved = session.secondLabels;
    saved[2] = 70;
    EXPECT_TRUE(uint32Values(secondOutput) == saved);
    EXPECT_TRUE(uint32Values(session.dataset + QStringLiteral("/2.label")) ==
                session.secondLabels);
    session.files->setCurrentRow(0);
    EXPECT_TRUE(window.frame().labels == current);
}

// Upstream test_existing_output_labels_take_priority_over_source.
TEST(PointCloudAutosaveTest, ExistingOutputLabelsTakePriorityOverSource) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    session.changeOutput();
    const QVector<quint32> external{70, 70, 70, 70};
    ASSERT_TRUE(writeFile(session.output + QStringLiteral("/2.label"),
                          uint32Bytes(external)));
    session.files->setCurrentRow(1);
    EXPECT_TRUE(samePath(window.frame().labelPath,
                         session.output + QStringLiteral("/2.label")));
    EXPECT_TRUE(window.frame().labelExists);
    EXPECT_TRUE(window.frame().labels == external);
}

// Upstream test_failed_output_directory_change_retains_original_session.
TEST(PointCloudAutosaveTest, FailedOutputDirectoryChangeKeepsSession) {
    for (bool failWrite : {false, true}) {
        SCOPED_TRACE(failWrite);
        AutosaveSession session;
        ASSERT_TRUE(session.ok) << session.error.toStdString();
        auto& window = session.window;
        ASSERT_TRUE(session.paint(0, 70));
        QDir().mkpath(session.output);
        const QString source = session.dataset + QStringLiteral("/1.label");
        const QString target = session.output + QStringLiteral("/1.label");
        ASSERT_TRUE(writeFile(target, uint32Bytes({30, 30, 30, 30})));
        const QByteArray sourceBefore = fileBytes(source);
        const QByteArray targetBefore = fileBytes(target);
        const QMap<QString, QString> overrides = window.labelOverrides();
        // A declined overwrite, or a target that cannot be written.
        std::unique_ptr<PermissionRestore> guard;
        if (failWrite) {
            guard = std::make_unique<PermissionRestore>(session.output,
                                                        kReadOnlyFolder);
            if (!guard->enforced())
                GTEST_SKIP() << "Folder permissions are not enforced";
        }
        ModalDriver driver(&window);
        driver.answer = failWrite ? QMessageBox::Ok : QMessageBox::Cancel;
        driver.start();
        session.changeOutput();
        EXPECT_TRUE(window.outputDirectory().isEmpty());
        EXPECT_TRUE(window.labelOverrides() == overrides);
        EXPECT_TRUE(samePath(window.frame().labelPath, source));
        EXPECT_TRUE(unsaved(window));
        EXPECT_TRUE(fileBytes(source) == sourceBefore);
        EXPECT_TRUE(fileBytes(target) == targetBefore);
        EXPECT_TRUE(driver.warnings.size() == (failWrite ? 1 : 0));
    }
}

// Upstream test_existing_invalid_output_never_falls_back_to_source.
TEST(PointCloudAutosaveTest, InvalidOutputNeverFallsBackToSource) {
    for (bool symlink : {false, true}) {
        SCOPED_TRACE(symlink);
        AutosaveSession session;
        ASSERT_TRUE(session.ok) << session.error.toStdString();
        auto& window = session.window;
        session.changeOutput();
        const QString target = session.output + QStringLiteral("/2.label");
        if (symlink)
            ASSERT_TRUE(QFile::link(session.temporary.filePath("missing.label"),
                                    target));
        else
            ASSERT_TRUE(writeFile(target, "invalid"));
        ModalDriver driver(&window);
        driver.start();
        session.files->setCurrentRow(1);
        ASSERT_TRUE(driver.warnings.size() == 1);
        EXPECT_TRUE(driver.warnings.first().contains("2.label"))
                << driver.warnings.first().toStdString();
        EXPECT_TRUE(samePath(window.frame().path, session.first));
        EXPECT_TRUE(session.files->currentRow() == 0);
    }
}

// Upstream test_source_discovery_failure_during_output_fallback_
// preserves_frame: an unreadable labels folder is reported, not skipped.
TEST(PointCloudAutosaveTest, SourceDiscoveryFailureKeepsFrame) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    ASSERT_TRUE(session.paint(0, 70));
    session.changeOutput();
    ASSERT_TRUE(QDir(session.dataset).mkpath("labels"));
    PermissionRestore guard(session.dataset + QStringLiteral("/labels"),
                            QFileDevice::Permissions());
    if (!guard.enforced())
        GTEST_SKIP() << "Folder permissions are not enforced";
    ModalDriver driver(&window);
    driver.start();
    session.files->setCurrentRow(1);
    ASSERT_TRUE(driver.warnings.size() == 1);
    EXPECT_TRUE(driver.warnings.first().contains("labels/2.label"))
            << driver.warnings.first().toStdString();
    EXPECT_TRUE(samePath(window.frame().path, session.first));
    EXPECT_TRUE(session.files->currentRow() == 0);
}

// Upstream test_output_created_during_fallback_load_requires_overwrite_
// confirmation.
TEST(PointCloudAutosaveTest, OutputCreatedDuringFallbackNeedsConfirmation) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    session.changeOutput();
    session.files->setCurrentRow(1);
    ASSERT_FALSE(window.frame().labelExists);
    const QString target = session.output + QStringLiteral("/2.label");
    const QVector<quint32> external{70, 70, 70, 70};
    ASSERT_TRUE(writeFile(target, uint32Bytes(external)));
    ModalDriver driver(&window);
    driver.answer = QMessageBox::Cancel;
    driver.start();
    ASSERT_TRUE(session.paint(2, 40));
    EXPECT_FALSE(window.saveWork(true));
    ASSERT_TRUE(driver.confirmations.size() == 1);
    EXPECT_TRUE(driver.confirmations.first().contains(
            "Replace the existing label file"))
            << driver.confirmations.first().toStdString();
    EXPECT_TRUE(unsaved(window));
    EXPECT_TRUE(uint32Values(target) == external);
}

// Upstream test_cancelled_save_as_resumes_pending_autosave.
TEST(PointCloudAutosaveTest, CancelledSaveAsResumesAutosave) {
    for (bool renamed : {false, true}) {
        SCOPED_TRACE(renamed);
        AutosaveSession session;
        ASSERT_TRUE(session.ok) << session.error.toStdString();
        auto& window = session.window;
        const QString renamedPath =
                session.alternate + QStringLiteral("/renamed.label");
        ASSERT_TRUE(session.paint(0, 70));
        {
            ModalDriver driver(&window);
            driver.answer = QMessageBox::Cancel;
            if (renamed) driver.start();
            ASSERT_TRUE(session.saveAs(renamed ? renamedPath : QString()));
        }
        EXPECT_FALSE(QFileInfo::exists(renamedPath));
        EXPECT_TRUE(unsaved(window));
        // The pending autosave resumes and reaches the source label.
        ASSERT_TRUE(waitFor([&] { return !unsaved(window); }));
        EXPECT_TRUE(
                uint32Values(session.dataset + QStringLiteral("/1.label")) ==
                QVector<quint32>({70, 30, 40, 70}));
        EXPECT_FALSE(QFileInfo::exists(renamedPath));
    }
}

// Upstream test_save_as_keeps_global_output_directory_and_only_binds_
// current_frame.
TEST(PointCloudAutosaveTest, SaveAsKeepsOutputDirectoryAndBindsFrame) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    ASSERT_TRUE(session.paint(0, 70));
    session.changeOutput();
    const QVector<quint32> inOutput{70, 30, 40, 70};
    ASSERT_TRUE(session.paint(1, 70));
    const QVector<quint32> current{70, 70, 40, 70};
    const QString alternate = session.alternate + QStringLiteral("/1.label");
    ASSERT_TRUE(session.saveAs(alternate));
    QAction* saveAs = nullptr;
    for (auto* action : window.findChildren<QAction*>())
        if (action->text() == "Save as") saveAs = action;
    ASSERT_TRUE(saveAs);
    EXPECT_TRUE(saveAs->shortcut().isEmpty());
    EXPECT_TRUE(samePath(window.outputDirectory(), session.output));
    EXPECT_TRUE(samePath(window.frame().labelPath, alternate));
    EXPECT_FALSE(unsaved(window));
    // The other frames keep the output directory; this frame stays bound.
    session.files->setCurrentRow(1);
    EXPECT_TRUE(samePath(window.frame().labelPath,
                         session.output + QStringLiteral("/2.label")));
    session.files->setCurrentRow(0);
    EXPECT_TRUE(samePath(window.frame().labelPath, alternate));
    EXPECT_TRUE(window.frame().labels == current);
    EXPECT_TRUE(uint32Values(session.output + QStringLiteral("/1.label")) ==
                inOutput);
}

// Upstream test_discard_then_failed_replacement_retains_both_dirty_states:
// after Discard, a replacement that cannot load keeps the dirty frame, its
// history and the class definitions, and the frame list stays on its row.
TEST(PointCloudDialogTest, FailedReplacementKeepsDirtyFrameAndHistory) {
    for (const char* operation : {"navigate", "list", "open"}) {
        SCOPED_TRACE(operation);
        AutosaveSession session;
        ASSERT_TRUE(session.ok) << session.error.toStdString();
        auto& window = session.window;
        // The replacement target exists in the sequence but cannot be parsed.
        ASSERT_TRUE(writeFile(session.second, "broken"));
        ASSERT_TRUE(session.paint(0, 70));
        const QVector<quint32> edited{70, 30, 40, 70};
        QStringList classTexts;
        for (int row = 0; row < session.classes->count(); ++row)
            classTexts.append(session.classes->item(row)->text());
        PermissionRestore guard(session.dataset, kReadOnlyFolder);
        if (!guard.enforced())
            GTEST_SKIP() << "Folder permissions are not enforced";
        ModalDriver driver(&window);
        driver.answer = QMessageBox::Discard;
        driver.start();
        waitMillis(600);
        ASSERT_TRUE(driver.warnings.size() == 1);
        if (qstrcmp(operation, "navigate") == 0) {
            // Upstream _navigate_shortcut only acts while the focus is in the
            // workspace, the frame list or the task panel.
            window.activateWindow();
            session.files->setFocus();
            QApplication::processEvents();
            EXPECT_TRUE(QApplication::focusWidget() != nullptr);
            EXPECT_TRUE(triggerText(&window, "Next frame"));
        } else if (qstrcmp(operation, "list") == 0) {
            session.files->setCurrentRow(1);
        } else {
            EXPECT_FALSE(window.openFile(session.second));
        }
        EXPECT_TRUE(samePath(window.frame().path, session.first));
        EXPECT_TRUE(window.frame().labels == edited);
        EXPECT_TRUE(unsaved(window));
        EXPECT_TRUE(canUndo(window));
        EXPECT_TRUE(session.files->currentRow() == 0);
        QStringList after;
        for (int row = 0; row < session.classes->count(); ++row)
            after.append(session.classes->item(row)->text());
        EXPECT_TRUE(after == classTexts);
        // The periodic save, the leave save and the replacement each report
        // once; the leave decision itself is not an error report.
        EXPECT_TRUE(driver.warnings.size() == 3);
        EXPECT_TRUE(driver.confirmations.size() == 1);
        EXPECT_TRUE(
                uint32Values(session.dataset + QStringLiteral("/1.label")) ==
                session.firstLabels);
    }
}

// Upstream test_successful_discard_restores_config_baseline_and_clears_history.
TEST(PointCloudDialogTest, DiscardSwitchesFrameAndClearsHistory) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    ASSERT_TRUE(session.paint(0, 70));
    const QMap<int, QString> definitions = definedClassNames(session.classes);
    ASSERT_TRUE(definitions.size() == 5);
    PermissionRestore guard(session.dataset, kReadOnlyFolder);
    if (!guard.enforced())
        GTEST_SKIP() << "Folder permissions are not enforced";
    ModalDriver driver(&window);
    driver.answer = QMessageBox::Discard;
    driver.start();
    waitMillis(600);
    ASSERT_TRUE(driver.warnings.size() == 1);
    session.files->setCurrentRow(1);
    EXPECT_TRUE(samePath(window.frame().path, session.second));
    EXPECT_TRUE(window.frame().labels == session.secondLabels);
    EXPECT_FALSE(unsaved(window));
    EXPECT_FALSE(canUndo(window));
    EXPECT_TRUE(session.files->currentRow() == 1);
    // The definitions are unchanged; only the per-frame counts differ.
    const QMap<int, QString> after = definedClassNames(session.classes);
    for (auto it = definitions.cbegin(); it != definitions.cend(); ++it)
        EXPECT_TRUE(after.value(it.key()) == it.value())
                << it.key() << " " << after.value(it.key()).toStdString();
}

// Upstream test_discard_close_approval_does_not_destroy_or_mutate_pending_work:
// granting the leave approval neither saves nor drops the pending work, and the
// window itself keeps the session alive for its owner.
TEST(PointCloudDialogTest, DiscardCloseKeepsPendingWork) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    ASSERT_TRUE(session.paint(0, 70));
    const QVector<quint32> edited{70, 30, 40, 70};
    PermissionRestore guard(session.dataset, kReadOnlyFolder);
    if (!guard.enforced())
        GTEST_SKIP() << "Folder permissions are not enforced";
    ModalDriver driver(&window);
    driver.answer = QMessageBox::Discard;
    driver.start();
    waitMillis(600);
    ASSERT_TRUE(driver.warnings.size() == 1);
    EXPECT_TRUE(window.confirmSaved());
    EXPECT_TRUE(window.close());
    EXPECT_TRUE(samePath(window.frame().path, session.first));
    EXPECT_TRUE(window.frame().labels == edited);
    EXPECT_TRUE(unsaved(window));
    EXPECT_TRUE(canUndo(window));
    EXPECT_FALSE(window.isVisible());
    EXPECT_TRUE(window.findChild<QListWidget*>("FileList") != nullptr);
    EXPECT_TRUE(driver.warnings.size() == 2);
    EXPECT_TRUE(driver.confirmations.size() == 1);
    EXPECT_TRUE(uint32Values(session.dataset + QStringLiteral("/1.label")) ==
                session.firstLabels);
}

// Upstream test_failed_save_as_preserves_previous_association_and_file.
TEST(PointCloudDialogTest, FailedSaveAsKeepsAssociationAndFile) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    ASSERT_TRUE(session.paint(0, 70));
    ASSERT_TRUE(window.saveWork());
    const QString previous = window.frame().labelPath;
    const QByteArray content = fileBytes(previous);
    ASSERT_TRUE(!content.isEmpty());
    ASSERT_TRUE(session.paint(1, 70));
    const QString target = session.alternate + QStringLiteral("/1.label");
    PermissionRestore guard(session.alternate, kReadOnlyFolder);
    if (!guard.enforced())
        GTEST_SKIP() << "Folder permissions are not enforced";
    ModalDriver driver(&window);
    driver.start();
    session.saveAs(target);
    EXPECT_TRUE(samePath(window.frame().labelPath, previous));
    EXPECT_TRUE(fileBytes(previous) == content);
    EXPECT_FALSE(QFileInfo::exists(target));
    EXPECT_TRUE(unsaved(window));
    ASSERT_TRUE(driver.warnings.size() == 1);
    EXPECT_TRUE(driver.warnings.first().contains("1.label"))
            << driver.warnings.first().toStdString();
    EXPECT_TRUE(driver.confirmations.isEmpty());
}

// Upstream test_dataset_config_is_loaded_and_unknown_ids_survive_definition_
// changes: the dataset config names an out-of-range-looking ID, its points and
// instance survive, and a later config without the ID keeps the labels while
// the class list falls back to a derived name (upstream calls it "Unknown").
TEST(PointCloudDialogTest, DatasetConfigLoadsAndUnknownIdsSurvive) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       temporary.path());
    QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                       temporary.path());
    const QString dataset = temporary.filePath("dataset");
    ASSERT_TRUE(QDir().mkpath(dataset));
    const QString cloud = dataset + QStringLiteral("/1.bin");
    const QVector<quint32> labels{0, (quint32(7) << 16) | 60000u, 0, 0};
    ASSERT_TRUE(writeFile(cloud, cloudBytes()));
    ASSERT_TRUE(writeFile(dataset + QStringLiteral("/1.label"),
                          uint32Bytes(labels)));
    const QString config = temporary.filePath("classes.json");
    ASSERT_TRUE(writeFile(
            config, R"({"version":1,"segmentation":{"classes":[)"
                    R"({"id":0,"name":"Unlabeled","color":"#808080"},)"
                    R"({"id":60000,"name":"Custom","color":"#ABCDEF"}]}})"));
    PointCloudWindow window;
    window.show();
    ASSERT_TRUE(window.openFile(cloud));
    QString error;
    ASSERT_TRUE(window.loadClassDefinitions(config, &error))
            << error.toStdString();
    auto* classes = window.findChild<QListWidget*>("pointcloudList");
    auto* instances = window.findChild<QListWidget*>("pointcloudInstanceList");
    ASSERT_TRUE(classes && instances);
    window.findChild<QTabWidget*>("pointcloudTabs")->setCurrentIndex(1);
    QApplication::processEvents();
    const int row = classListRow(classes, 60000);
    ASSERT_TRUE(row >= 0);
    EXPECT_TRUE(classes->item(row)->text().contains("Custom"))
            << classes->item(row)->text().toStdString();
    EXPECT_TRUE(window.frame().labels == labels);
    bool instance = false;
    for (int index = 0; index < instances->count(); ++index)
        if (instances->item(index)->data(Qt::UserRole).toInt() == 7 &&
            instances->item(index)->data(Qt::UserRole + 1).toInt() == 60000)
            instance = true;
    EXPECT_TRUE(instance);
    const QString reduced = temporary.filePath("reduced.json");
    ASSERT_TRUE(writeFile(
            reduced, R"({"version":1,"segmentation":{"classes":[)"
                     R"({"id":0,"name":"Unlabeled","color":"#808080"}]}})"));
    ASSERT_TRUE(window.loadClassDefinitions(reduced, &error))
            << error.toStdString();
    EXPECT_TRUE(window.frame().labels == labels);
    const int fallback = classListRow(classes, 60000);
    ASSERT_TRUE(fallback >= 0);
    EXPECT_TRUE(classes->item(fallback)->text().contains("Unknown (60000)"))
            << classes->item(fallback)->text().toStdString();
}

// Upstream test_leaving_with_only_config_changes_does_not_rewrite_labels: a
// frame whose labels are clean never reaches the label writer on leave or
// close, and no label file appears. The plugin has no config-dirty state.
TEST(PointCloudDialogTest, LeavingCleanFrameDoesNotWriteLabels) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       temporary.path());
    QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                       temporary.path());
    const QString dataset = temporary.filePath("dataset");
    ASSERT_TRUE(QDir().mkpath(dataset));
    const QString first = dataset + QStringLiteral("/1.bin");
    const QString second = dataset + QStringLiteral("/2.bin");
    ASSERT_TRUE(writeFile(first, cloudBytes()) &&
                writeFile(second, cloudBytes()));
    PointCloudWindow window;
    window.show();
    ASSERT_TRUE(window.openFile(first));
    EXPECT_FALSE(window.frame().labelExists);
    EXPECT_FALSE(unsaved(window));
    auto* files = window.findChild<QListWidget*>("FileList");
    ASSERT_TRUE(files);
    ModalDriver driver(&window);
    driver.start();
    files->setCurrentRow(1);
    EXPECT_TRUE(driver.warnings.isEmpty());
    EXPECT_TRUE(driver.confirmations.isEmpty());
    EXPECT_TRUE(samePath(window.frame().path, second));
    EXPECT_FALSE(QFileInfo::exists(dataset + QStringLiteral("/1.label")));
    EXPECT_TRUE(window.close());
    EXPECT_FALSE(QFileInfo::exists(dataset + QStringLiteral("/1.label")));
    EXPECT_FALSE(QFileInfo::exists(dataset + QStringLiteral("/2.label")));
}

// The wizard's error label is the only one carrying the error stylesheet.
QLabel* taskDialogError(QDialog* dialog) {
    for (auto* label : dialog->findChildren<QLabel*>())
        if (label->styleSheet().contains(QStringLiteral("#e03e3e")))
            return label;
    return nullptr;
}
// Rows die through deleteLater; flush the pending deletes before counting.
void flushTaskRows() {
    QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    QApplication::processEvents();
}
// The class rows own the wizard's unnamed spin boxes and edits; the data page
// and the camera page name theirs.
QList<QSpinBox*> taskDialogRowIds(QDialog* dialog) {
    return dialog->findChildren<QSpinBox*>();
}
QList<QLineEdit*> taskDialogRowEdits(QDialog* dialog) {
    // Each class row pairs one spin box with one name edit; a spin box also
    // owns an internal unnamed line edit that must not be mistaken for a row.
    // A removed row is out of its layout at once even though the widget still
    // awaits deleteLater, so the layout membership decides the count.
    QList<QLineEdit*> edits;
    for (auto* spin : dialog->findChildren<QSpinBox*>()) {
        QWidget* row = spin->parentWidget();
        if (!row || !row->parentWidget() || !row->parentWidget()->layout() ||
            row->parentWidget()->layout()->indexOf(row) < 0)
            continue;
        for (auto* edit : row->findChildren<QLineEdit*>())
            if (edit->parentWidget() == row) edits.append(edit);
    }
    return edits;
}
QPushButton* taskDialogButton(QDialog* dialog, const QString& text) {
    for (auto* button : dialog->findChildren<QPushButton*>())
        if (button->text() == text) return button;
    return nullptr;
}
// Upstream configure: the task radio, one class, the point cloud directory and
// the optional output directory, ending on the camera page.
void configureTaskDialog(QDialog* dialog,
                         const QString& directory,
                         bool detection,
                         const QString& output = QString(),
                         const QString& cameraDirectory = QString()) {
    auto* pages = dialog->findChild<QStackedWidget*>();
    auto* next = dialog->findChild<QPushButton*>("pointcloudConfirmButton");
    ASSERT_TRUE(pages && next);
    if (detection) {
        dialog->findChild<QRadioButton*>("PointCloudTaskDetection")
                ->setChecked(true);
        const QList<QLineEdit*> edits = taskDialogRowEdits(dialog);
        ASSERT_TRUE(edits.size() == 1);
        edits.first()->setText("Vehicle");
    } else {
        dialog->findChild<QRadioButton*>("PointCloudTaskSegmentation")
                ->setChecked(true);
        flushTaskRows();
        ASSERT_TRUE(taskDialogRowEdits(dialog).isEmpty());
        taskDialogButton(dialog, "New class")->click();
        flushTaskRows();
        const QList<QLineEdit*> edits = taskDialogRowEdits(dialog);
        ASSERT_TRUE(edits.size() == 1);
        edits.first()->setText("Road");
        taskDialogRowIds(dialog).first()->setValue(2);
    }
    next->click();
    ASSERT_TRUE(pages->currentIndex() == 1)
            << taskDialogError(dialog)->text().toStdString();
    dialog->findChild<QLineEdit*>("PointCloudTaskDirectory")
            ->setText(directory);
    if (!output.isEmpty())
        dialog->findChild<QLineEdit*>("PointCloudTaskOutput")->setText(output);
    next->click();
    ASSERT_TRUE(pages->currentIndex() == 2)
            << taskDialogError(dialog)->text().toStdString();
    if (!cameraDirectory.isEmpty())
        dialog->findChild<QLineEdit*>("PointCloudCameraDirectory")
                ->setText(cameraDirectory);
}

// Upstream tests drive CreateTaskDialog through a patched exec while the
// window blocks in create_task. The wizard is modal here, so a timer reacts
// once it appears; a step that fails midway must not leave the wizard open and
// block the window forever.
void driveTaskDialog(PointCloudWindow* window,
                     const std::function<void(QDialog*)>& step) {
    QTimer::singleShot(0, window, [window, step] {
        auto* dialog = window->findChild<QDialog*>("PointCloudTaskDialog");
        if (!dialog) return;
        step(dialog);
        if (dialog->isVisible()) dialog->reject();
        QApplication::processEvents();
    });
}

// Upstream test_toolbar_has_one_task_entry: the file toolbar opens with the
// task entry alone and none of the standalone-dialog entries.
TEST(PointCloudTaskDialogTest, ToolbarHasOneTaskEntry) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto* toolbar = session.window.findChild<QToolBar*>("pointcloudFileTools");
    ASSERT_TRUE(toolbar);
    QStringList names;
    for (QAction* action : toolbar->actions()) names.append(action->text());
    ASSERT_TRUE(!names.isEmpty());
    EXPECT_TRUE(names.first() == "Create task") << names.first().toStdString();
    for (const char* absent :
         {"Open file", "Open dir", "Output dir", "Camera image"})
        EXPECT_FALSE(names.contains(QLatin1String(absent))) << absent;
}

// Upstream test_class_edits_validation_and_task_drafts.
TEST(PointCloudTaskDialogTest, ClassValidationAndTaskDrafts) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    const QMap<int, QString> windowClasses = definedClassNames(session.classes);
    PointCloudTaskDialog dialog(&window);
    auto* pages = dialog.findChild<QStackedWidget*>();
    auto* next = dialog.findChild<QPushButton*>("pointcloudConfirmButton");
    ASSERT_TRUE(pages && next);
    QLabel* error = taskDialogError(&dialog);
    ASSERT_TRUE(error);
    // An empty setup cannot advance and reports the reason. Rows die through
    // deleteLater, so the deferred deletes are flushed before counting.
    const auto removeRows = [&] {
        const QList<QPushButton*> removes =
                dialog.findChildren<QPushButton*>("pointcloudIconButton");
        for (auto* remove : removes) remove->click();
        flushTaskRows();
        return removes.size();
    };
    removeRows();
    EXPECT_TRUE(taskDialogRowEdits(&dialog).isEmpty());
    next->click();
    EXPECT_TRUE(pages->currentIndex() == 0);
    EXPECT_FALSE(error->isHidden());
    // A single named class advances.
    taskDialogButton(&dialog, "New class")->click();
    QApplication::processEvents();
    ASSERT_TRUE(taskDialogRowEdits(&dialog).size() == 1);
    taskDialogRowEdits(&dialog).first()->setText("Vehicle");
    next->click();
    EXPECT_TRUE(pages->currentIndex() == 1);
    taskDialogButton(&dialog, "Back")->click();
    EXPECT_TRUE(pages->currentIndex() == 0);
    // Neither an unnamed row nor a duplicate ID can advance.
    taskDialogButton(&dialog, "New class")->click();
    QApplication::processEvents();
    const QList<QLineEdit*> edits = taskDialogRowEdits(&dialog);
    ASSERT_TRUE(edits.size() == 2);
    edits.last()->setText("Person");
    taskDialogRowIds(&dialog).last()->setValue(1);
    next->click();
    EXPECT_TRUE(pages->currentIndex() == 0);
    EXPECT_FALSE(error->isHidden());
    // Upstream removes the duplicate row and keeps the first definition.
    const QList<QPushButton*> removes =
            dialog.findChildren<QPushButton*>("pointcloudIconButton");
    ASSERT_TRUE(removes.size() == 2);
    removes.last()->click();
    flushTaskRows();
    ASSERT_TRUE(taskDialogRowEdits(&dialog).size() == 1);
    // Each task keeps its own draft; the rows never hold the unlabeled class.
    dialog.findChild<QRadioButton*>("PointCloudTaskSegmentation")
            ->setChecked(true);
    flushTaskRows();
    EXPECT_TRUE(taskDialogRowEdits(&dialog).isEmpty());
    taskDialogButton(&dialog, "New class")->click();
    flushTaskRows();
    ASSERT_TRUE(taskDialogRowEdits(&dialog).size() == 1);
    taskDialogRowEdits(&dialog).first()->setText("Road");
    taskDialogRowIds(&dialog).first()->setValue(2);
    dialog.findChild<QRadioButton*>("PointCloudTaskDetection")
            ->setChecked(true);
    flushTaskRows();
    EXPECT_TRUE(taskDialogRowEdits(&dialog).first()->text() == "Vehicle");
    dialog.findChild<QRadioButton*>("PointCloudTaskSegmentation")
            ->setChecked(true);
    flushTaskRows();
    EXPECT_TRUE(taskDialogRowEdits(&dialog).first()->text() == "Road");
    next->click();
    EXPECT_TRUE(pages->currentIndex() == 1);
    EXPECT_TRUE(dialog.result().detection == false);
    ASSERT_TRUE(dialog.result().classes.size() == 2);
    EXPECT_TRUE(dialog.result().classes.first().id == 0 &&
                dialog.result().classes.first().name == "Unlabeled");
    EXPECT_TRUE(dialog.result().classes.last().id == 2 &&
                dialog.result().classes.last().name == "Road");
    dialog.reject();
    EXPECT_TRUE(definedClassNames(session.classes) == windowClasses);
}

// Upstream test_upload_requires_confirmation_and_matching_task.
TEST(PointCloudTaskDialogTest, LoadClassesRequiresConfirmationAndTaskMatch) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    const QString path = temporary.filePath("classes.json");
    ASSERT_TRUE(writeFile(path,
                          R"({"version":1,"detection":{"classes":[)"
                          R"({"id":1,"name":"Vehicle","color":"#6496F5"}]}})"));
    PointCloudTaskDialog dialog(&window);
    for (auto* remove :
         dialog.findChildren<QPushButton*>("pointcloudIconButton"))
        remove->click();
    QApplication::processEvents();
    taskDialogButton(&dialog, "New class")->click();
    flushTaskRows();
    ASSERT_TRUE(taskDialogRowEdits(&dialog).size() == 1);
    taskDialogRowEdits(&dialog).first()->setText("Road");
    taskDialogRowIds(&dialog).first()->setValue(2);
    // The next file dialog is answered by the shared driver; the question is
    // answered by the modal driver.
    {
        FileDialogDriver chooser(&dialog, path);
        ModalDriver driver(&dialog);
        driver.answer = QMessageBox::Cancel;
        driver.start();
        taskDialogButton(&dialog, "Load classes")->click();
        flushTaskRows();
        EXPECT_TRUE(taskDialogRowEdits(&dialog).size() == 1);
        EXPECT_TRUE(taskDialogRowEdits(&dialog).first()->text() == "Road");
    }
    {
        FileDialogDriver chooser(&dialog, path);
        ModalDriver driver(&dialog);
        driver.answer = QMessageBox::Ok;
        driver.start();
        taskDialogButton(&dialog, "Load classes")->click();
        flushTaskRows();
        const QList<QLineEdit*> edits = taskDialogRowEdits(&dialog);
        ASSERT_TRUE(edits.size() == 1);
        EXPECT_TRUE(edits.first()->text() == "Vehicle");
        EXPECT_TRUE(taskDialogRowIds(&dialog).first()->value() == 1);
    }
    // A file without a section for the selected task is reported.
    dialog.findChild<QRadioButton*>("PointCloudTaskSegmentation")
            ->setChecked(true);
    QApplication::processEvents();
    EXPECT_TRUE(taskDialogRowEdits(&dialog).isEmpty());
    {
        FileDialogDriver chooser(&dialog, path);
        ModalDriver driver(&dialog);
        driver.start();
        taskDialogButton(&dialog, "Load classes")->click();
        QLabel* error = taskDialogError(&dialog);
        ASSERT_TRUE(error);
        EXPECT_FALSE(error->isHidden()) << error->text().toStdString();
        EXPECT_TRUE(error->text().contains("does not contain"))
                << error->text().toStdString();
    }
    EXPECT_TRUE(taskDialogRowEdits(&dialog).isEmpty());
    dialog.reject();
}

// Upstream test_back_preserves_paths_classes_and_camera_settings.
TEST(PointCloudTaskDialogTest, BackPreservesPathsClassesAndCameras) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    const QString dataset = temporary.filePath("dataset");
    ASSERT_TRUE(QDir().mkpath(dataset) &&
                writeFile(dataset + QStringLiteral("/0000.bin"), cloudBytes()));
    const QString cameraDirectory = temporary.filePath("image_00/data");
    ASSERT_TRUE(QDir().mkpath(cameraDirectory));
    QImage image(8, 8, QImage::Format_RGB32);
    image.fill(Qt::gray);
    ASSERT_TRUE(image.save(cameraDirectory + QStringLiteral("/0000.png")));
    const QString calibration = temporary.filePath("calibration.json");
    ASSERT_TRUE(writeFile(calibration,
                          R"({"schema_version":1,"image_size":[8,8],)"
                          R"("camera_model":"pinhole",)"
                          R"("camera_matrix":[[50,0,50],[0,50,40],[0,0,1]],)"
                          R"("T_pointcloud_to_camera":)"
                          R"([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],)"
                          R"("distortion_model":"none",)"
                          R"("distortion_coefficients":[]})"));
    PointCloudWindow window;
    window.show();
    PointCloudTaskDialog dialog(&window);
    configureTaskDialog(&dialog, dataset, true, QString(), cameraDirectory);
    auto* pages = dialog.findChild<QStackedWidget*>();
    auto* next = dialog.findChild<QPushButton*>("pointcloudConfirmButton");
    auto* back = taskDialogButton(&dialog, "Back");
    ASSERT_TRUE(pages && next && back);
    dialog.findChild<QLineEdit*>("PointCloudCameraCalibration")
            ->setText(calibration);
    back->click();
    EXPECT_TRUE(pages->currentIndex() == 1);
    EXPECT_TRUE(
            dialog.findChild<QLineEdit*>("PointCloudTaskDirectory")->text() ==
            dataset);
    back->click();
    EXPECT_TRUE(pages->currentIndex() == 0);
    ASSERT_TRUE(taskDialogRowEdits(&dialog).size() == 1);
    EXPECT_TRUE(taskDialogRowEdits(&dialog).first()->text() == "Vehicle");
    next->click();
    next->click();
    next->click();
    EXPECT_TRUE(dialog.QDialog::result() == QDialog::Accepted);
    EXPECT_TRUE(samePath(dialog.result().outputDirectory, dataset));
    ASSERT_TRUE(dialog.result().cameras.size() == 1);
    EXPECT_TRUE(samePath(dialog.result().cameras.first().directory,
                         cameraDirectory));
    EXPECT_TRUE(dialog.result().cameras.first().hasCalibration);
    // The wizard alone never touches the session.
    EXPECT_TRUE(window.frame().path.isEmpty());
    dialog.reject();
}

// Upstream test_camera_page_keyboard_finishes_or_cancels_wizard.
TEST(PointCloudTaskDialogTest, CameraPageKeyboardFinishesOrCancels) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    const QString dataset = temporary.filePath("dataset");
    ASSERT_TRUE(QDir().mkpath(dataset) &&
                writeFile(dataset + QStringLiteral("/0000.bin"), cloudBytes()));
    PointCloudWindow window;
    window.show();
    for (bool accept : {true, false}) {
        SCOPED_TRACE(accept);
        PointCloudTaskDialog dialog(&window);
        configureTaskDialog(&dialog, dataset, true);
        dialog.show();
        QApplication::processEvents();
        // The camera page is on the wizard's last step; the Return and Escape
        // keys are owned by the dialog's key handler (the default button and
        // reject), the way upstream's focused field reaches them.
        QKeyEvent press(QEvent::KeyPress,
                        accept ? Qt::Key_Return : Qt::Key_Escape,
                        Qt::NoModifier);
        QKeyEvent release(QEvent::KeyRelease,
                          accept ? Qt::Key_Return : Qt::Key_Escape,
                          Qt::NoModifier);
        QApplication::sendEvent(&dialog, &press);
        QApplication::sendEvent(&dialog, &release);
        QApplication::processEvents();
        EXPECT_FALSE(dialog.isVisible());
        EXPECT_TRUE((dialog.QDialog::result() == QDialog::Accepted) == accept);
        dialog.deleteLater();
        QApplication::processEvents();
    }
}

// Upstream test_camera_browse_buttons_align_with_wizard_footer: every camera
// row's browse buttons share the wizard footer's right edge. The plugin's
// wizard keeps an adaptive height instead of the upstream fixed size, so the
// scroll-bar precondition of the upstream case does not apply; the alignment
// through the reserved scrollbar gutter is asserted instead.
TEST(PointCloudTaskDialogTest, CameraBrowseButtonsAlignWithWizardFooter) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    const QString dataset = temporary.filePath("dataset");
    ASSERT_TRUE(QDir().mkpath(dataset) &&
                writeFile(dataset + QStringLiteral("/0000.bin"), cloudBytes()));
    PointCloudWindow window;
    window.show();
    PointCloudTaskDialog dialog(&window);
    auto* pages = dialog.findChild<QStackedWidget*>();
    auto* next = dialog.findChild<QPushButton*>("pointcloudConfirmButton");
    ASSERT_TRUE(pages && next);
    ASSERT_TRUE(taskDialogRowEdits(&dialog).size() == 1);
    taskDialogRowEdits(&dialog).first()->setText("Vehicle");
    next->click();
    ASSERT_TRUE(pages->currentIndex() == 1);
    dialog.findChild<QLineEdit*>("PointCloudTaskDirectory")->setText(dataset);
    next->click();
    ASSERT_TRUE(pages->currentIndex() == 2);
    dialog.show();
    QApplication::processEvents();
    const auto right = [&dialog](QWidget* widget) {
        return widget->mapTo(&dialog, QPoint()).x() + widget->width();
    };
    for (int count = 1; count <= 4; ++count) {
        if (count > 1) {
            ASSERT_TRUE(taskDialogButton(&dialog, "Add camera") &&
                        taskDialogButton(&dialog, "Add camera")->isVisible());
            taskDialogButton(&dialog, "Add camera")->click();
            // Upstream qWaits after every row: the scrollbar and the row
            // margins settle through the event loop, not synchronously.
            waitMillis(10);
        }
        const QList<QLineEdit*> directories =
                dialog.findChildren<QLineEdit*>("PointCloudCameraDirectory");
        ASSERT_TRUE(directories.size() == count);
        for (auto* directory : directories) {
            auto* grid = static_cast<QGridLayout*>(
                    directory->parentWidget()->layout());
            ASSERT_TRUE(grid);
            // The two rows are the image directory and the calibration.
            for (int row = 1; row <= 2; ++row)
                EXPECT_TRUE(right(grid->itemAtPosition(row, 1)->widget()) ==
                            right(next))
                        << right(grid->itemAtPosition(row, 1)->widget())
                        << " vs " << right(next);
        }
    }
    dialog.reject();
    QApplication::processEvents();
}

// Upstream test_invalid_directories_and_calibration_keep_current_step.
TEST(PointCloudTaskDialogTest, InvalidDataAndCalibrationKeepCurrentStep) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    const QString empty = temporary.filePath("empty");
    ASSERT_TRUE(QDir().mkpath(empty));
    const QString dataset = temporary.filePath("dataset");
    ASSERT_TRUE(QDir().mkpath(dataset) &&
                writeFile(dataset + QStringLiteral("/0000.bin"), cloudBytes()));
    PointCloudWindow window;
    window.show();
    PointCloudTaskDialog dialog(&window);
    auto* pages = dialog.findChild<QStackedWidget*>();
    auto* next = dialog.findChild<QPushButton*>("pointcloudConfirmButton");
    QLabel* error = taskDialogError(&dialog);
    ASSERT_TRUE(pages && next && error);
    next->click();
    ASSERT_TRUE(pages->currentIndex() == 1);
    // A directory without frames keeps the step and reports the directory.
    dialog.findChild<QLineEdit*>("PointCloudTaskDirectory")->setText(empty);
    next->click();
    EXPECT_TRUE(pages->currentIndex() == 1);
    EXPECT_FALSE(error->isHidden());
    // An output path pointing at a file keeps the step.
    dialog.findChild<QLineEdit*>("PointCloudTaskDirectory")->setText(dataset);
    dialog.findChild<QLineEdit*>("PointCloudTaskOutput")
            ->setText(dataset + QStringLiteral("/0000.bin"));
    next->click();
    EXPECT_TRUE(pages->currentIndex() == 1);
    EXPECT_FALSE(error->isHidden());
    dialog.findChild<QLineEdit*>("PointCloudTaskOutput")->clear();
    next->click();
    ASSERT_TRUE(pages->currentIndex() == 2);
    // A missing calibration file rejects the wizard without a configuration.
    dialog.findChild<QLineEdit*>("PointCloudCameraDirectory")->setText(dataset);
    dialog.findChild<QLineEdit*>("PointCloudCameraCalibration")
            ->setText(temporary.filePath("missing.json"));
    next->click();
    // The wizard never accepted: the failed step keeps the setup open.
    EXPECT_TRUE(dialog.QDialog::result() == QDialog::Rejected);
    EXPECT_FALSE(error->isHidden());
    EXPECT_TRUE(pages->currentIndex() == 2);
    dialog.reject();
}

// Upstream test_create_loads_task_without_saving_classes: the wizard's classes
// live in the session only, the output directory becomes the sequence's, and
// the autosave and navigation keep them.
TEST(PointCloudTaskDialogTest, CreateLoadsTaskWithoutSavingClasses) {
    for (bool detection : {true, false}) {
        for (bool customOutput : {false, true}) {
            SCOPED_TRACE(detection);
            SCOPED_TRACE(customOutput);
            QTemporaryDir temporary;
            ASSERT_TRUE(temporary.isValid());
            QSettings::setDefaultFormat(QSettings::IniFormat);
            QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                               temporary.path());
            QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                               temporary.path());
            const QString dataset = temporary.filePath("dataset");
            ASSERT_TRUE(QDir().mkpath(dataset));
            const QString first = dataset + QStringLiteral("/0000.bin");
            const QString second = dataset + QStringLiteral("/0001.bin");
            ASSERT_TRUE(writeFile(first, cloudBytes()) &&
                        writeFile(second, cloudBytes()));
            // The dataset's own class file must not be rewritten by the task.
            const QString existing =
                    dataset + QStringLiteral("/pointcloud_classes.json");
            const QByteArray existingBytes =
                    R"({"version":1,"segmentation":{"classes":[)"
                    R"({"id":0,"name":"Unlabeled","color":"#808080"}]}})";
            ASSERT_TRUE(writeFile(existing, existingBytes));
            const QString output = temporary.filePath("results");
            if (customOutput) ASSERT_TRUE(QDir().mkpath(output));
            AutosaveSession session;
            ASSERT_TRUE(session.ok) << session.error.toStdString();
            auto& window = session.window;
            const QString destination = customOutput ? output : dataset;
            driveTaskDialog(&window, [&](QDialog* dialog) {
                configureTaskDialog(dialog, dataset, detection,
                                    customOutput ? output : QString());
                dialog->findChild<QPushButton*>("pointcloudConfirmButton")
                        ->click();
            });
            ASSERT_TRUE(triggerText(&window, "Create task"));
            EXPECT_TRUE(samePath(window.frame().path, first));
            EXPECT_TRUE(session.files->count() == 2);
            EXPECT_TRUE(samePath(window.outputDirectory(), destination));
            EXPECT_TRUE(samePath(window.frame().labelPath,
                                 destination + QStringLiteral("/0000.label")));
            // The task's class list lives in the session, not on disk.
            EXPECT_TRUE(fileBytes(existing) == existingBytes);
            if (customOutput)
                EXPECT_FALSE(QFileInfo::exists(
                        destination + QStringLiteral("/pointcloud_classes."
                                                     "json")));
            const int expectedRow = detection ? 1 : 2;
            EXPECT_TRUE(classListRow(session.classes, expectedRow) >= 0);
            EXPECT_TRUE(session.classes->count() == (detection ? 1 : 2));
            // The task type locks its tab and the point-colour mode.
            auto* tabs = window.findChild<QTabWidget*>("pointcloudTabs");
            ASSERT_TRUE(tabs);
            EXPECT_TRUE(tabs->currentIndex() == (detection ? 0 : 1));
            EXPECT_FALSE(tabs->isTabEnabled(detection ? 1 : 0));
            tabs->setCurrentIndex(detection ? 1 : 0);
            QApplication::processEvents();
            EXPECT_TRUE(tabs->currentIndex() == (detection ? 0 : 1));
            EXPECT_TRUE(window.findChild<QComboBox*>("PointCloudColorMode")
                                ->currentIndex() ==
                        (detection ? int(PointCloudColorMode::Rgb)
                                   : int(PointCloudColorMode::Semantic)));
            // The autosave machinery works from the task's label directory;
            // the brush is a segmentation tool, so the label write is
            // exercised through it and the clean path through saveWork.
            EXPECT_TRUE(window.saveWork(true));
            if (!detection) {
                ASSERT_TRUE(session.paint(0, 2));
                ASSERT_TRUE(waitFor([&] { return !unsaved(window); }));
                // The fresh task starts unlabeled; the brush only set point 0.
                EXPECT_TRUE(uint32Values(destination +
                                         QStringLiteral("/0000.label")) ==
                            QVector<quint32>({2, 0, 0, 0}));
            }
            session.files->setCurrentRow(1);
            EXPECT_TRUE(samePath(window.frame().labelPath,
                                 destination + QStringLiteral("/0001.label")));
            EXPECT_TRUE(classListRow(session.classes, expectedRow) >= 0);
        }
    }
}

// Upstream test_save_labels_exports_current_classes_and_keeps_setup.
TEST(PointCloudTaskDialogTest, SaveLabelsExportsCurrentClassesAndKeepsSetup) {
    for (bool detection : {true, false}) {
        SCOPED_TRACE(detection);
        AutosaveSession session;
        ASSERT_TRUE(session.ok) << session.error.toStdString();
        QTemporaryDir temporary;
        ASSERT_TRUE(temporary.isValid());
        QDir().mkpath(temporary.filePath("custom"));
        const QString target = temporary.filePath("custom/labels.json");
        PointCloudTaskDialog dialog(&session.window);
        auto* pages = dialog.findChild<QStackedWidget*>();
        ASSERT_TRUE(pages);
        if (detection)
            dialog.findChild<QRadioButton*>("PointCloudTaskDetection")
                    ->setChecked(true);
        else {
            dialog.findChild<QRadioButton*>("PointCloudTaskSegmentation")
                    ->setChecked(true);
            flushTaskRows();
        }
        if (detection)
            taskDialogRowEdits(&dialog).first()->setText("Vehicle");
        else {
            taskDialogButton(&dialog, "New class")->click();
            flushTaskRows();
            ASSERT_TRUE(taskDialogRowEdits(&dialog).size() == 1);
            taskDialogRowEdits(&dialog).first()->setText("Road");
            taskDialogRowIds(&dialog).first()->setValue(2);
        }
        {
            FileDialogDriver chooser(&dialog, target);
            taskDialogButton(&dialog, "Save labels")->click();
        }
        QFile file(target);
        ASSERT_TRUE(file.open(QIODevice::ReadOnly));
        const QJsonDocument document = QJsonDocument::fromJson(file.readAll());
        ASSERT_TRUE(document.isObject());
        const QJsonObject root = document.object();
        EXPECT_TRUE(root.value("version").toDouble() == 1);
        const QString section = detection ? "detection" : "segmentation";
        ASSERT_TRUE(root.contains(section));
        const QJsonArray classes =
                root.value(section).toObject().value("classes").toArray();
        if (detection) {
            ASSERT_TRUE(classes.size() == 1);
            EXPECT_TRUE(classes.first().toObject().value("id").toInt() == 1);
        } else {
            ASSERT_TRUE(classes.size() == 2);
            EXPECT_TRUE(classes.first().toObject().value("id").toInt() == 0);
            EXPECT_TRUE(classes.last().toObject().value("id").toInt() == 2);
        }
        EXPECT_TRUE(root.contains(detection ? "segmentation" : "detection") ==
                    false);
        // The save button follows the classes page.
        EXPECT_TRUE(pages->currentIndex() == 0);
        EXPECT_FALSE(taskDialogButton(&dialog, "Save labels")->isHidden());
        dialog.findChild<QPushButton*>("pointcloudConfirmButton")->click();
        EXPECT_TRUE(pages->currentIndex() == 1);
        EXPECT_TRUE(taskDialogButton(&dialog, "Save labels")->isHidden());
        taskDialogButton(&dialog, "Back")->click();
        EXPECT_TRUE(pages->currentIndex() == 0);
        EXPECT_FALSE(taskDialogButton(&dialog, "Save labels")->isHidden());
        dialog.reject();
    }
}

// Upstream test_save_labels_validation_cancel_and_write_failure.
TEST(PointCloudTaskDialogTest, SaveLabelsValidationCancelAndFailure) {
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    PointCloudTaskDialog dialog(&session.window);
    auto* pages = dialog.findChild<QStackedWidget*>();
    QLabel* error = taskDialogError(&dialog);
    ASSERT_TRUE(pages && error);
    // An empty setup reports the reason without opening the file dialog.
    const QList<QPushButton*> initial =
            dialog.findChildren<QPushButton*>("pointcloudIconButton");
    for (auto* remove : initial) remove->click();
    QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    QApplication::processEvents();
    ASSERT_TRUE(taskDialogRowEdits(&dialog).isEmpty());
    bool opened = false;
    FileDialogDriver chooser(&dialog, temporary.filePath("labels.json"));
    QObject::connect(&chooser.timer, &QTimer::timeout, &dialog,
                     [&opened] { opened = true; });
    taskDialogButton(&dialog, "Save labels")->click();
    EXPECT_FALSE(opened);
    EXPECT_TRUE(pages->currentIndex() == 0);
    EXPECT_FALSE(error->isHidden());
    // A cancelled file dialog writes nothing.
    taskDialogButton(&dialog, "New class")->click();
    flushTaskRows();
    ASSERT_TRUE(taskDialogRowEdits(&dialog).size() == 1);
    taskDialogRowEdits(&dialog).first()->setText("Vehicle");
    {
        FileDialogDriver cancelled(&dialog, QString());
        taskDialogButton(&dialog, "Save labels")->click();
    }
    EXPECT_FALSE(QFileInfo::exists(temporary.filePath("labels.json")));
    EXPECT_TRUE(taskDialogRowEdits(&dialog).first()->text() == "Vehicle");
    // A write failure names the path and keeps the rows and the step.
    PermissionRestore guard(temporary.path(), kReadOnlyFolder);
    if (!guard.enforced())
        GTEST_SKIP() << "Folder permissions are not enforced";
    {
        FileDialogDriver failing(&dialog, temporary.filePath("labels.json"));
        taskDialogButton(&dialog, "Save labels")->click();
    }
    EXPECT_FALSE(QFileInfo::exists(temporary.filePath("labels.json")));
    EXPECT_TRUE(taskDialogRowEdits(&dialog).size() == 1);
    EXPECT_TRUE(taskDialogRowEdits(&dialog).first()->text() == "Vehicle");
    EXPECT_TRUE(pages->currentIndex() == 0);
    EXPECT_FALSE(error->isHidden());
    dialog.reject();
}

// Upstream test_created_task_classes_cannot_be_edited_or_deleted: the task's
// class list offers no editing entry, and the definitions survive navigation.
TEST(PointCloudTaskDialogTest, CreatedTaskClassesAreImmutable) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       temporary.path());
    QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                       temporary.path());
    const QString dataset = temporary.filePath("dataset");
    ASSERT_TRUE(QDir().mkpath(dataset));
    ASSERT_TRUE(writeFile(dataset + QStringLiteral("/0000.bin"), cloudBytes()));
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    driveTaskDialog(&window, [&](QDialog* dialog) {
        configureTaskDialog(dialog, dataset, true);
        dialog->findChild<QPushButton*>("pointcloudConfirmButton")->click();
    });
    ASSERT_TRUE(triggerText(&window, "Create task"));
    ASSERT_TRUE(samePath(window.frame().path,
                         dataset + QStringLiteral("/0000.bin")));
    // The task class has no remove control and no rename editor; the only
    // surface that changes definitions is a class file load.
    auto* classes = session.classes;
    ASSERT_TRUE(classListRow(classes, 1) >= 0);
    EXPECT_TRUE(classes->item(classListRow(classes, 1))->flags() &
                Qt::ItemIsUserCheckable);
    EXPECT_FALSE(classes->item(classListRow(classes, 1))->flags() &
                 Qt::ItemIsEditable);
    EXPECT_TRUE(window.findChild<QAction*>("PointCloudDatasetImport") &&
                !window.findChild<QAction*>("PointCloudDatasetImport")
                         ->text()
                         .isEmpty());
    // Navigation keeps the task's classes and its output directory.
    session.files->setCurrentRow(0);
    EXPECT_TRUE(samePath(window.frame().path,
                         dataset + QStringLiteral("/0000.bin")));
    EXPECT_TRUE(samePath(window.outputDirectory(), dataset));
    ASSERT_TRUE(classListRow(classes, 1) >= 0);
    EXPECT_TRUE(classes->item(classListRow(classes, 1))
                        ->text()
                        .contains("Vehicle"));
}

// Upstream test_cancel_or_failed_creation_preserves_previous_task: the task
// configuration commits only after the frame loads, so a rejected setup or a
// failed load keeps the whole previous task. A cancelled load returns false
// through the same guarded branch.
TEST(PointCloudTaskDialogTest, CancelledOrFailedCreationPreservesTask) {
    for (const char* failure : {"cancel", "invalid_frame"}) {
        SCOPED_TRACE(failure);
        AutosaveSession session;
        ASSERT_TRUE(session.ok) << session.error.toStdString();
        auto& window = session.window;
        const QString previousPath = session.first;
        const QMap<int, QString> previousClasses =
                definedClassNames(session.classes);
        ASSERT_TRUE(session.files->count() == 2);
        auto* tabs = window.findChild<QTabWidget*>("pointcloudTabs");
        ASSERT_TRUE(tabs);
        EXPECT_TRUE(tabs->currentIndex() == 1);
        QTemporaryDir temporary;
        ASSERT_TRUE(temporary.isValid());
        const QString dataset = temporary.filePath("new");
        ASSERT_TRUE(QDir().mkpath(dataset));
        const bool broken = qstrcmp(failure, "invalid_frame") == 0;
        ASSERT_TRUE(writeFile(dataset + QStringLiteral("/0000.bin"),
                              broken ? QByteArray("invalid") : cloudBytes()));
        driveTaskDialog(&window, [&](QDialog* dialog) {
            configureTaskDialog(dialog, dataset, true);
            if (!broken) {
                // The wizard stays open; the shared driver rejects it and the
                // window keeps the previous task untouched.
                return;
            }
            // The last step accepts; the load then fails and reports the file.
            // Upstream's third failure (an interrupted load) fails the load
            // through the same guarded branch that this rejection exercises.
            dialog->findChild<QPushButton*>("pointcloudConfirmButton")->click();
        });
        {
            ModalDriver driver(&window);
            driver.start();
            ASSERT_TRUE(triggerText(&window, "Create task"));
            if (!broken)
                EXPECT_TRUE(driver.warnings.isEmpty() &&
                            driver.confirmations.isEmpty());
        }
        EXPECT_TRUE(samePath(window.frame().path, previousPath));
        EXPECT_TRUE(definedClassNames(session.classes) == previousClasses);
        EXPECT_TRUE(session.files->count() == 2);
        EXPECT_TRUE(session.files->currentRow() == 0);
        EXPECT_TRUE(tabs->currentIndex() == 1);
        // The previous session carries no locked task and the attempt keeps it.
        EXPECT_TRUE(tabs->isTabEnabled(0));
        EXPECT_TRUE(window.outputDirectory().isEmpty());
        EXPECT_TRUE(unsaved(window) == false);
        EXPECT_FALSE(
                QFileInfo::exists(dataset + QStringLiteral("/0000.label")));
    }
}

// Upstream test_create_calibrated_task_initializes_point_display: the camera
// panel shows the calibrated source for the loaded frame and the viewport
// colours are initialised.
TEST(PointCloudTaskDialogTest, CreateCalibratedTaskInitializesDisplay) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       temporary.path());
    QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                       temporary.path());
    const QString dataset = temporary.filePath("dataset");
    ASSERT_TRUE(QDir().mkpath(dataset));
    ASSERT_TRUE(writeFile(dataset + QStringLiteral("/0000.bin"), cloudBytes()));
    const QString cameraDirectory = temporary.filePath("image_00/data");
    ASSERT_TRUE(QDir().mkpath(cameraDirectory));
    QImage image(64, 64, QImage::Format_RGB32);
    image.fill(Qt::black);
    ASSERT_TRUE(image.save(cameraDirectory + QStringLiteral("/0000.png")));
    AutosaveSession session;
    ASSERT_TRUE(session.ok) << session.error.toStdString();
    auto& window = session.window;
    driveTaskDialog(&window, [&](QDialog* dialog) {
        configureTaskDialog(dialog, dataset, true, QString(), cameraDirectory);
        dialog->findChild<QPushButton*>("pointcloudConfirmButton")->click();
    });
    ASSERT_TRUE(triggerText(&window, "Create task"));
    ASSERT_TRUE(samePath(window.frame().path,
                         dataset + QStringLiteral("/0000.bin")));
    auto* panel = window.findChild<PointCloudCameraPanel*>();
    ASSERT_TRUE(panel);
    EXPECT_TRUE(panel->sources().size() == 1);
    EXPECT_TRUE(samePath(panel->sources().first().directory, cameraDirectory));
    EXPECT_TRUE(panel->hasImage());
    EXPECT_TRUE(panel->imagePath().endsWith(QStringLiteral("0000.png")));
    EXPECT_TRUE(
            window.findChild<QAction*>("PointCloudCameraToggle")->isEnabled());
    // Every point of the new frame has an initialised colour.
    auto* view = window.findChild<QOpenGLWidget*>();
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    ASSERT_TRUE(window.frame().labels.size() == 4);
    for (int index = 0; index < 4; ++index) {
        const QColor color = perspective->pointColorAt(index);
        EXPECT_TRUE(color.isValid() && color.alpha() == 255) << index;
    }
    // A second task without cameras replaces the panel sources.
    driveTaskDialog(&window, [&](QDialog* dialog) {
        configureTaskDialog(dialog, dataset, false);
        dialog->findChild<QPushButton*>("pointcloudConfirmButton")->click();
    });
    ASSERT_TRUE(triggerText(&window, "Create task"));
    EXPECT_TRUE(panel->sources().isEmpty());
    EXPECT_TRUE(!panel->hasImage());
}

// Upstream test_controls.py drives PointCloudListWidget (toggle_selection,
// hover remove) and ClassDefinitionDialog directly.
namespace {

QPoint controlsRowPoint(QListWidget* widget, int row) {
    return widget->visualItemRect(widget->item(row)).center();
}

QModelIndex controlsItemIndex(QListWidget* widget, int row) {
    return widget->model()->index(row, 0);
}

// Stands in for the patched QtWidgets.QColorDialog.getColor.
class PickerClassDialog : public PointCloudClassDialog {
public:
    using PointCloudClassDialog::PointCloudClassDialog;
    QColor pickColor(const QColor&) override {
        return QColor(QStringLiteral("#123456"));
    }
};

// Upstream ClassDefinitionDialog geometry: the three fields share one grid
// column, the labels center on their buddies and the save/cancel row spans
// the same column; the color preview is embedded in the color input.
void checkClassDialogAlignment(bool editing) {
    PointCloudTaskClass original;
    original.id = 10;
    original.name = QStringLiteral("Vehicle");
    original.color = QColor(QStringLiteral("#6496F5"));
    PointCloudClassDialog dialog(editing ? &original : nullptr, QSet<int>(), 1,
                                 false, nullptr);
    dialog.show();
    waitMillis(10);
    auto* id = dialog.findChild<QSpinBox*>(QStringLiteral("classDefinitionId"));
    auto* name =
            dialog.findChild<QLineEdit*>(QStringLiteral("classDefinitionName"));
    auto* color = dialog.findChild<QLineEdit*>(
            QStringLiteral("classDefinitionColor"));
    auto* save = dialog.findChild<QPushButton*>(
            QStringLiteral("classDefinitionSave"));
    auto* cancel = dialog.findChild<QPushButton*>(
            QStringLiteral("classDefinitionCancel"));
    auto* button =
            dialog.findChild<QPushButton*>(QStringLiteral("classColorPreview"));
    ASSERT_NE(id, nullptr);
    ASSERT_NE(name, nullptr);
    ASSERT_NE(color, nullptr);
    ASSERT_NE(save, nullptr);
    ASSERT_NE(cancel, nullptr);
    ASSERT_NE(button, nullptr);
    const QVector<QWidget*> inputs{id, name, color};
    QVector<QLabel*> labels;
    for (auto* label : dialog.findChildren<QLabel*>())
        if (inputs.contains(label->buddy())) labels.append(label);
    ASSERT_EQ(labels.size(), 3);
    EXPECT_TRUE(dialog.findChild<QLabel*>(
                        QStringLiteral("classDefinitionTitle")) == nullptr);
    for (int width : {400, 560}) {
        dialog.resize(width, dialog.height());
        waitMillis(10);
        const QRect first = id->geometry();
        EXPECT_EQ(first.left(), name->geometry().left());
        EXPECT_EQ(first.left(), color->geometry().left());
        EXPECT_EQ(first.right(), name->geometry().right());
        EXPECT_EQ(first.right(), color->geometry().right());
        for (auto* label : labels)
            EXPECT_LE(qAbs(label->geometry().center().y() -
                           label->buddy()->geometry().center().y()),
                      1);
        EXPECT_EQ(save->geometry().left(), first.left());
        EXPECT_EQ(cancel->geometry().right(), first.right());
        EXPECT_TRUE(button->parentWidget() == color);
        EXPECT_EQ(button->size(), QSize(22, 22));
        EXPECT_TRUE(color->rect().contains(button->geometry()));
        EXPECT_LE(qAbs(button->geometry().center().y() -
                       color->rect().center().y()),
                  1);
        EXPECT_GE(color->textMargins().right(), button->width());
    }
}

}  // namespace

class PointCloudControlsTest : public ::testing::Test {
protected:
    void SetUp() override {
        list = new PointCloudListWidget(true, true,
                                        QStringLiteral("Delete instance"));
        list->setObjectName(QStringLiteral("pointcloudList"));
        list->resize(300, 160);
        for (int index = 0; index < 3; ++index) {
            auto* item = new QListWidgetItem(
                    QStringLiteral("Instance %1").arg(index), list);
            item->setSizeHint(QSize(200, 32));
        }
        list->show();
        waitMillis(10);
    }
    void TearDown() override {
        delete list;
        waitMillis(10);
    }
    PointCloudListWidget* list = nullptr;
};

// Upstream test_repeat_click_clears_selection_and_current.
TEST_F(PointCloudControlsTest, RepeatClickClearsSelectionAndCurrent) {
    QStringList changes;
    QObject::connect(
            list, &QListWidget::itemSelectionChanged, list, [&changes, this] {
                changes.append(QString::number(list->selectedItems().size()));
            });
    const QPoint point = controlsRowPoint(list, 0);
    testMouseClick(list->viewport(), Qt::LeftButton, Qt::NoModifier, point);
    EXPECT_TRUE(list->currentItem() == list->item(0));
    ASSERT_EQ(list->selectedItems().size(), 1);
    EXPECT_TRUE(list->selectedItems().first() == list->item(0));
    testMouseClick(list->viewport(), Qt::LeftButton, Qt::NoModifier, point);
    EXPECT_TRUE(list->selectedItems().isEmpty());
    EXPECT_TRUE(list->currentItem() == nullptr);
    ASSERT_GE(changes.size(), 2);
    EXPECT_TRUE(changes[changes.size() - 2] == QStringLiteral("1"));
    EXPECT_TRUE(changes.last() == QStringLiteral("0"));
}

// Upstream test_modifier_multiselection_and_last_ctrl_deselection.
TEST_F(PointCloudControlsTest, ModifierMultiselectionAndLastCtrlDeselection) {
    testMouseClick(list->viewport(), Qt::LeftButton, Qt::NoModifier,
                   controlsRowPoint(list, 0));
    testMouseClick(list->viewport(), Qt::LeftButton, Qt::ControlModifier,
                   controlsRowPoint(list, 1));
    EXPECT_EQ(list->selectedItems().size(), 2);
    testMouseClick(list->viewport(), Qt::LeftButton, Qt::ShiftModifier,
                   controlsRowPoint(list, 2));
    EXPECT_TRUE(list->item(1)->isSelected());
    EXPECT_TRUE(list->item(2)->isSelected());
    list->clearSelection();
    list->setCurrentItem(nullptr);
    testMouseClick(list->viewport(), Qt::LeftButton, Qt::NoModifier,
                   controlsRowPoint(list, 0));
    testMouseClick(list->viewport(), Qt::LeftButton, Qt::ControlModifier,
                   controlsRowPoint(list, 0));
    EXPECT_TRUE(list->selectedItems().isEmpty());
    EXPECT_TRUE(list->currentItem() == nullptr);
}

// Upstream
// test_hover_delete_does_not_select_target_and_release_outside_cancels.
TEST_F(PointCloudControlsTest,
       HoverDeleteDoesNotSelectTargetAndReleaseOutsideCancels) {
    list->setCurrentRow(0);
    QVector<QListWidgetItem*> requests;
    QObject::connect(
            list, &PointCloudListWidget::removeRequested, list,
            [&requests](QListWidgetItem* item) { requests.append(item); });
    auto* target = list->item(1);
    const QPoint point = list->removeRect(controlsItemIndex(list, 1)).center();
    testMouseMove(list->viewport(), point);
    testMouseClick(list->viewport(), Qt::LeftButton, Qt::NoModifier, point);
    ASSERT_EQ(requests.size(), 1);
    EXPECT_TRUE(requests.first() == target);
    EXPECT_TRUE(list->currentItem() == list->item(0));
    ASSERT_EQ(list->selectedItems().size(), 1);
    EXPECT_TRUE(list->selectedItems().first() == list->item(0));
    testMousePress(list->viewport(), Qt::LeftButton, Qt::NoModifier, point);
    testMouseRelease(list->viewport(), Qt::LeftButton, Qt::NoModifier,
                     controlsRowPoint(list, 1));
    EXPECT_EQ(requests.size(), 1);
    list->item(2)->setData(PointCloudListWidget::RemovableRole, false);
    const QPoint disabled =
            list->removeRect(controlsItemIndex(list, 2)).center();
    testMouseClick(list->viewport(), Qt::LeftButton, Qt::NoModifier, disabled);
    EXPECT_EQ(requests.size(), 1);
}

// Upstream test_only_remove_button_has_tooltip.
TEST_F(PointCloudControlsTest, OnlyRemoveButtonHasTooltip) {
    list->item(0)->setToolTip(QStringLiteral("Redundant row tooltip"));
    const QPoint buttonPoint =
            list->removeRect(controlsItemIndex(list, 0)).center();
    QHelpEvent show(QEvent::ToolTip, buttonPoint,
                    list->viewport()->mapToGlobal(buttonPoint));
    QApplication::sendEvent(list->viewport(), &show);
    EXPECT_EQ(QToolTip::text(), QStringLiteral("Delete instance"));
    const QPoint rowPoint = controlsRowPoint(list, 0);
    QHelpEvent hide(QEvent::ToolTip, rowPoint,
                    list->viewport()->mapToGlobal(rowPoint));
    QApplication::sendEvent(list->viewport(), &hide);
    testWait(400);
    EXPECT_FALSE(QToolTip::isVisible());
}

// Upstream test_class_double_click_preserves_edit_signal_and_selection.
TEST_F(PointCloudControlsTest,
       ClassDoubleClickPreservesEditSignalAndSelection) {
    auto* widget = new PointCloudListWidget(
            false, false, QStringLiteral("Remove definition"));
    widget->resize(300, 100);
    widget->addItem(QStringLiteral("Road"));
    widget->show();
    waitMillis(10);
    QVector<QListWidgetItem*> edits;
    QObject::connect(widget, &QListWidget::itemDoubleClicked, widget,
                     [&edits](QListWidgetItem* item) { edits.append(item); });
    const QPoint point = controlsRowPoint(widget, 0);
    testMouseClick(widget->viewport(), Qt::LeftButton, Qt::NoModifier, point);
    testMouseDClick(widget->viewport(), Qt::LeftButton, Qt::NoModifier, point);
    ASSERT_EQ(edits.size(), 1);
    EXPECT_TRUE(edits.first() == widget->item(0));
    EXPECT_TRUE(widget->currentItem() == widget->item(0));
    delete widget;
    waitMillis(10);
}

// Upstream test_class_dialog_validates_inline_then_accepts_unique_definition.
TEST_F(PointCloudControlsTest,
       ClassDialogValidatesInlineThenAcceptsUniqueDefinition) {
    PointCloudClassDialog dialog(nullptr, QSet<int>{0, 10}, 10, false, nullptr);
    dialog.show();
    waitMillis(10);
    dialog.accept();
    EXPECT_EQ(dialog.result(), static_cast<int>(QDialog::Rejected));
    auto* error =
            dialog.findChild<QLabel*>(QStringLiteral("classDefinitionError"));
    auto* name =
            dialog.findChild<QLineEdit*>(QStringLiteral("classDefinitionName"));
    auto* color = dialog.findChild<QLineEdit*>(
            QStringLiteral("classDefinitionColor"));
    auto* id = dialog.findChild<QSpinBox*>(QStringLiteral("classDefinitionId"));
    auto* save = dialog.findChild<QPushButton*>(
            QStringLiteral("classDefinitionSave"));
    ASSERT_NE(error, nullptr);
    EXPECT_TRUE(error->text().contains(QStringLiteral("name")));
    name->setText(QStringLiteral("  Road  "));
    color->setText(QStringLiteral("#12345g"));
    dialog.accept();
    EXPECT_TRUE(error->text().contains(QStringLiteral("#RRGGBB")));
    color->setText(QStringLiteral("#abc123"));
    dialog.accept();
    EXPECT_TRUE(error->text().contains(QStringLiteral("already")));
    id->setValue(40);
    testMouseClick(save, Qt::LeftButton, Qt::NoModifier, save->rect().center());
    EXPECT_EQ(dialog.result(), static_cast<int>(QDialog::Accepted));
    const PointCloudTaskClass definition = dialog.definition();
    EXPECT_EQ(definition.id, 40);
    EXPECT_EQ(definition.name, QStringLiteral("Road"));
    EXPECT_TRUE(definition.color == QColor(QStringLiteral("#ABC123")));
}

// Upstream test_edit_dialog_locks_id_and_color_picker_updates_preview.
TEST_F(PointCloudControlsTest, EditDialogLocksIdAndColorPickerUpdatesPreview) {
    PointCloudTaskClass original;
    original.id = 0;
    original.name = QStringLiteral("Unlabeled");
    original.color = QColor(QStringLiteral("#808080"));
    PickerClassDialog dialog(&original, QSet<int>{0, 10}, 1, false, nullptr);
    dialog.show();
    waitMillis(10);
    auto* id = dialog.findChild<QSpinBox*>(QStringLiteral("classDefinitionId"));
    auto* button =
            dialog.findChild<QPushButton*>(QStringLiteral("classColorPreview"));
    auto* name =
            dialog.findChild<QLineEdit*>(QStringLiteral("classDefinitionName"));
    ASSERT_NE(id, nullptr);
    EXPECT_FALSE(id->isEnabled());
    ASSERT_NE(button, nullptr);
    const qint64 previous = button->icon().cacheKey();
    testMouseClick(button, Qt::LeftButton, Qt::NoModifier,
                   button->rect().center());
    auto* color = dialog.findChild<QLineEdit*>(
            QStringLiteral("classDefinitionColor"));
    ASSERT_NE(color, nullptr);
    EXPECT_EQ(color->text(), QStringLiteral("#123456"));
    EXPECT_NE(button->icon().cacheKey(), previous);
    name->setText(QStringLiteral("Unknown"));
    dialog.accept();
    EXPECT_EQ(dialog.result(), static_cast<int>(QDialog::Accepted));
    const PointCloudTaskClass definition = dialog.definition();
    EXPECT_EQ(definition.id, 0);
    EXPECT_EQ(definition.name, QStringLiteral("Unknown"));
    EXPECT_TRUE(definition.color == QColor(QStringLiteral("#123456")));
}

// Upstream test_class_dialog_fields_buttons_and_embedded_color_stay_aligned.
TEST_F(PointCloudControlsTest,
       NewDialogFieldsButtonsAndEmbeddedColorStayAligned) {
    checkClassDialogAlignment(false);
}

TEST_F(PointCloudControlsTest,
       EditDialogFieldsButtonsAndEmbeddedColorStayAligned) {
    checkClassDialogAlignment(true);
}

// Upstream test_class_dialog_cancel_rejects_and_enter_saves.
TEST_F(PointCloudControlsTest, ClassDialogEnterSaves) {
    PointCloudClassDialog dialog(nullptr, QSet<int>(), 40, false, nullptr);
    auto* name =
            dialog.findChild<QLineEdit*>(QStringLiteral("classDefinitionName"));
    ASSERT_NE(name, nullptr);
    name->setText(QStringLiteral("Road"));
    dialog.show();
    waitMillis(10);
    testKeyClick(name, Qt::Key_Return);
    EXPECT_EQ(dialog.result(), static_cast<int>(QDialog::Accepted));
    EXPECT_EQ(dialog.definition().name, QStringLiteral("Road"));
    EXPECT_FALSE(dialog.isVisible());
}

TEST_F(PointCloudControlsTest, ClassDialogCancelRejects) {
    PointCloudClassDialog dialog(nullptr, QSet<int>(), 40, false, nullptr);
    auto* name =
            dialog.findChild<QLineEdit*>(QStringLiteral("classDefinitionName"));
    auto* cancel = dialog.findChild<QPushButton*>(
            QStringLiteral("classDefinitionCancel"));
    ASSERT_NE(name, nullptr);
    ASSERT_NE(cancel, nullptr);
    name->setText(QStringLiteral("Road"));
    dialog.show();
    waitMillis(10);
    testMouseClick(cancel, Qt::LeftButton, Qt::NoModifier,
                   cancel->rect().center());
    EXPECT_EQ(dialog.result(), static_cast<int>(QDialog::Rejected));
    EXPECT_FALSE(dialog.isVisible());
}

// Upstream test_upload_icon_uses_one_theme_color.
TEST_F(PointCloudControlsTest, UploadIconUsesOneThemeColor) {
    const QImage image = pointCloudIcon(QStringLiteral("upload"),
                                        QColor(QStringLiteral("#636363")),
                                        QColor(QStringLiteral("#0071E3")))
                                 .pixmap(18, 18)
                                 .toImage();
    bool painted = false;
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            const QColor pixel = image.pixelColor(x, y);
            if (pixel.alpha()) {
                painted = true;
                EXPECT_EQ(pixel.red(), pixel.green());
                EXPECT_EQ(pixel.green(), pixel.blue());
            }
        }
    }
    EXPECT_TRUE(painted);
}

// Upstream test_workspace_controls.py: the window behaviors around the
// class/instance/file-list controls — the operation target class, the
// loading bracket, the frame-list save semantics and the leave decision.
namespace {

constexpr int kControlsPoints = 8;

// Upstream test_dialog.cloud: eight points along the z axis; index 6 sits at
// the origin where the polygon tests can reach it.
bool writeControlsCloud(const QString& path) {
    QFile raw(path);
    if (!raw.open(QIODevice::WriteOnly)) return false;
    const QVector<QVector4D> points{
            {0, 0, 2, 0},  {0.5, 0, 2, 0}, {0, 0, -2, 0}, {0.5, 0, -2, 0},
            {1, 0, -2, 0}, {0, 0, 4, 0},   {0, 0, 0, 0},  {0, 0, -4, 0}};
    for (const auto& point : points)
        for (int axis = 0; axis < 4; ++axis) {
            const float value = point[axis];
            quint32 bits;
            std::memcpy(&bits, &value, 4);
            char bytes[4];
            qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(bytes));
            if (raw.write(bytes, 4) != 4) return false;
        }
    return true;
}

bool writeLabelsFile(const QString& path, const QVector<quint32>& labels) {
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly)) return false;
    for (quint32 label : labels) {
        char bytes[4];
        qToLittleEndian<quint32>(label, reinterpret_cast<uchar*>(bytes));
        if (file.write(bytes, 4) != 4) return false;
    }
    return true;
}

QVector<quint32> readLabelsFile(const QString& path) {
    QFile file(path);
    QVector<quint32> labels;
    if (!file.open(QIODevice::ReadOnly)) return labels;
    const QByteArray raw = file.readAll();
    for (int i = 0; i + 4 <= raw.size(); i += 4)
        labels.append(qFromLittleEndian<quint32>(
                reinterpret_cast<const uchar*>(raw.constData() + i)));
    return labels;
}

}  // namespace

// Upstream controls_window fixture: an eight-point frame whose labels sidecar
// mixes classes, instances and unlabeled points.
class PointCloudWorkspaceControlsTest : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(temporary.isValid());
        QCoreApplication::setOrganizationName("qAnyLabelingTests");
        QCoreApplication::setApplicationName("PointCloudCamera");
        QSettings::setDefaultFormat(QSettings::IniFormat);
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                           temporary.path());
        QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                           temporary.path());
        ASSERT_TRUE(writeControlsCloud(cloud(0)));
        ASSERT_TRUE(writeLabelsFile(
                labelPath(0), {10, 30, pack(30, 7), pack(30, 7), pack(30, 8),
                               pack(10, 1), 0, 40}));
        const QString classesPath = temporary.filePath("controls-classes.json");
        QFile config(classesPath);
        ASSERT_TRUE(config.open(QIODevice::WriteOnly));
        config.write(R"({"version":1,"classes":[)"
                     R"({"id":0,"name":"Unlabeled","color":"#808080"},)"
                     R"({"id":10,"name":"Vehicle","color":"#6496f5"},)"
                     R"({"id":30,"name":"Pedestrian","color":"#3fbf3f"},)"
                     R"({"id":40,"name":"Cyclist","color":"#3f6fbf"}]})");
        config.close();
        workspace = std::make_unique<PointCloudWindow>();
        workspace->show();
        ASSERT_TRUE(workspace->openFile(cloud(0)));
        ASSERT_TRUE(workspace->loadClassDefinitions(classesPath, &error));
        tabs = workspace->findChild<QTabWidget*>("pointcloudTabs");
        ASSERT_TRUE(tabs);
        tabs->setCurrentIndex(1);
        QApplication::processEvents();
        classes = workspace->findChild<QListWidget*>("pointcloudList");
        instances = workspace->findChild<PointCloudListWidget*>(
                "pointcloudInstanceList");
        files = workspace->findChild<QListWidget*>("FileList");
        ASSERT_TRUE(classes && instances && files);
    }

    static quint32 pack(int semantic, int instance) {
        return quint32((instance << 16) | semantic);
    }
    QString cloud(int index) const {
        return temporary.filePath(QStringLiteral("controls%1.bin").arg(index));
    }
    QString labelPath(int index) const {
        return temporary.filePath(
                QStringLiteral("controls%1.label").arg(index));
    }
    const QVector<quint32>& labels() const { return workspace->frame().labels; }
    // Upstream select_class: the class row becomes current.
    void selectClass(int id) {
        classes->setCurrentRow(classListRow(classes, id));
        QApplication::processEvents();
    }
    // Upstream select_instance: the row is current and selected; upstream
    // _current_instance needs both.
    void selectInstance(int semantic, int instance) {
        for (int row = 0; row < instances->count(); ++row) {
            auto* item = instances->item(row);
            if (item->data(Qt::UserRole).toInt() == instance &&
                item->data(Qt::UserRole + 1).toInt() == semantic) {
                instances->setCurrentRow(row);
                item->setSelected(true);
                QApplication::processEvents();
                return;
            }
        }
        FAIL() << "instance row (" << semantic << ", " << instance
               << ") is not listed";
    }
    void setOperation(const QString& name) {
        auto* action =
                workspace->findChild<QAction*>("PointCloudOperation" + name);
        ASSERT_TRUE(action);
        action->setChecked(true);
    }
    void undo() {
        ASSERT_TRUE(triggerText(workspace.get(), "Undo"));
        QApplication::processEvents();
    }

    QTemporaryDir temporary;
    std::unique_ptr<PointCloudWindow> workspace;
    QString error;
    QTabWidget* tabs = nullptr;
    QListWidget* classes = nullptr;
    PointCloudListWidget* instances = nullptr;
    QListWidget* files = nullptr;
};

// Upstream test_instance_actions_show_and_edit_the_actual_target_class (add):
// the add joins the class of the selected instance, not the class list
// target.
TEST_F(PointCloudWorkspaceControlsTest,
       InstanceActionsTargetTheSelectedInstanceClassAdd) {
    selectClass(10);
    selectInstance(30, 7);
    setOperation("Add");
    EXPECT_EQ(classes->currentItem()->data(Qt::UserRole).toInt(), 10);
    EXPECT_EQ(instances->currentItem()->data(Qt::UserRole).toInt(), 7);
    const QVector<quint32> before = labels();

    workspace->applySelection({0, 1});

    EXPECT_EQ(labels()[1], pack(30, 7));
    EXPECT_EQ(labels()[0], 10u);
    undo();
    EXPECT_EQ(labels(), before);
}

// Upstream (remove): the member of the selected instance loses its instance
// ID and keeps its class.
TEST_F(PointCloudWorkspaceControlsTest,
       InstanceActionsTargetTheSelectedInstanceClassRemove) {
    selectClass(10);
    selectInstance(30, 7);
    setOperation("Remove");

    workspace->applySelection({0, 2});

    EXPECT_EQ(labels()[2], 30u);
    EXPECT_EQ(labels()[0], 10u);
    undo();
    EXPECT_EQ(labels()[2], pack(30, 7));
}

// Upstream (split): the new instance keeps the instance's class and gets an
// ID the class does not use yet.
TEST_F(PointCloudWorkspaceControlsTest,
       InstanceActionsTargetTheSelectedInstanceClassSplit) {
    selectClass(10);
    selectInstance(30, 7);
    setOperation("Split");
    const QVector<quint32> before = labels();

    workspace->applySelection({0, 2});

    EXPECT_EQ(quint16(labels()[2] & 0xffffu), 30u);
    const quint16 instance = quint16(labels()[2] >> 16);
    EXPECT_NE(instance, 7);
    EXPECT_NE(instance, 8);
    undo();
    EXPECT_EQ(labels(), before);
}

// Upstream test_clear_removes_both_labels_and_restores_them_with_undo: the
// assign operation with class 0 clears both halfwords.
TEST_F(PointCloudWorkspaceControlsTest,
       ClearRemovesBothLabelsAndRestoresThemWithUndo) {
    selectClass(10);
    selectInstance(30, 7);
    selectClass(0);
    setOperation("Assign");
    const QVector<quint32> before = labels();

    workspace->applySelection({2});

    EXPECT_EQ(labels()[2], 0u);
    undo();
    EXPECT_EQ(labels(), before);
    setOperation("Assign");
    EXPECT_EQ(classes->currentItem()->data(Qt::UserRole).toInt(), 0);
}

// Upstream test_frame_list_selection_saves_only_the_edited_frame: the dirty
// frame autosaves on the switch, the untouched frames keep their files.
TEST_F(PointCloudWorkspaceControlsTest,
       FrameListSelectionSavesOnlyTheEditedFrame) {
    ASSERT_TRUE(writeControlsCloud(cloud(1)));
    ASSERT_TRUE(writeControlsCloud(cloud(2)));
    const QVector<quint32> thirdLabels(kControlsPoints, pack(40, 9));
    ASSERT_TRUE(writeLabelsFile(labelPath(2), thirdLabels));
    ASSERT_TRUE(workspace->openFile(cloud(0)));
    QApplication::processEvents();
    ASSERT_EQ(files->count(), 3);
    selectClass(10);
    workspace->applySelection({6});
    const QVector<quint32> expectedFirst = labels();

    files->setCurrentRow(2);
    QApplication::processEvents();

    EXPECT_EQ(workspace->frame().path, cloud(2));
    EXPECT_EQ(labels(), thirdLabels);
    EXPECT_EQ(readLabelsFile(labelPath(0)), expectedFirst);
    EXPECT_FALSE(QFileInfo::exists(labelPath(1)));

    files->setCurrentRow(0);
    QApplication::processEvents();

    EXPECT_EQ(labels(), expectedFirst);
    EXPECT_EQ(readLabelsFile(labelPath(2)), thirdLabels);
}

// Upstream test_cancelled_frame_list_selection_restores_current_frame: the
// leave decision's cancel keeps the frame, its row and its labels.
TEST_F(PointCloudWorkspaceControlsTest,
       CancelledFrameListSelectionRestoresCurrentFrame) {
    ASSERT_TRUE(writeControlsCloud(cloud(1)));
    ASSERT_TRUE(workspace->openFile(cloud(0)));
    QApplication::processEvents();
    ASSERT_EQ(files->count(), 2);
    const QVector<quint32> original = labels();
    selectClass(10);
    workspace->applySelection({6});
    EXPECT_EQ(labels()[6], 10u);
    // The deferred autosave asks before switching; the user cancels
    // (upstream _leave_decision → "cancel"). The edited labels stay in
    // memory: the cancelled switch leaves the whole scene untouched.
    auto* polygonTool = workspace->findChild<QAction*>("PointCloudToolPolygon");
    ASSERT_TRUE(polygonTool);
    polygonTool->trigger();
    auto* viewport = workspace->findChild<QOpenGLWidget*>();
    ASSERT_TRUE(viewport);
    testMousePress(viewport, Qt::LeftButton, Qt::NoModifier);
    QApplication::processEvents();
    {
        ModalDriver driver(workspace.get());
        driver.answer = QMessageBox::Cancel;
        driver.start();
        files->setCurrentRow(1);
        QApplication::processEvents();
    }
    QApplication::processEvents();
    EXPECT_EQ(files->currentRow(), 0);
    EXPECT_EQ(labels()[6], 10u);
    for (int i = 0; i < original.size(); ++i)
        if (i != 6) EXPECT_EQ(labels()[i], original[i]);
}

// Upstream test_class_and_instance_controls_follow_valid_selections: the
// merge and locate actions follow the selected instance rows.
TEST_F(PointCloudWorkspaceControlsTest,
       ClassAndInstanceControlsFollowValidSelections) {
    QAction* locate = nullptr;
    QAction* merge = nullptr;
    for (auto* action : workspace->findChildren<QAction*>()) {
        if (action->text() == "Locate instance") locate = action;
        if (action->text() == "Merge into current instance") merge = action;
    }
    ASSERT_TRUE(locate && merge);
    selectClass(0);
    EXPECT_FALSE(classes->item(classListRow(classes, 0))
                         ->data(PointCloudListWidget::RemovableRole)
                         .toBool());
    selectClass(10);
    EXPECT_TRUE(classes->item(classListRow(classes, 10))
                        ->data(PointCloudListWidget::RemovableRole)
                        .toBool());
    classes->setCurrentRow(-1);
    QApplication::processEvents();
    EXPECT_FALSE(locate->isEnabled());
    EXPECT_FALSE(merge->isEnabled());

    selectInstance(30, 7);
    EXPECT_TRUE(locate->isEnabled());
    EXPECT_FALSE(merge->isEnabled());
    for (int row = 0; row < instances->count(); ++row) {
        auto* item = instances->item(row);
        if (item->data(Qt::UserRole).toInt() == 8 &&
            item->data(Qt::UserRole + 1).toInt() == 30)
            item->setSelected(true);
    }
    QApplication::processEvents();
    EXPECT_TRUE(merge->isEnabled());
    {
        // The merge confirm is a Yes/No question; Ok would accept-reject it.
        ModalDriver driver(workspace.get());
        driver.answer = QMessageBox::Yes;
        driver.start();
        merge->trigger();
        QApplication::processEvents();
    }
    QApplication::processEvents();
    ASSERT_TRUE(instances->currentItem());
    EXPECT_EQ(instances->currentItem()->data(Qt::UserRole).toInt(), 7);
    int count30_7 = 0;
    int count10_1 = 0;
    for (quint32 label : labels()) {
        if (label == pack(30, 7)) ++count30_7;
        if (label == pack(10, 1)) ++count10_1;
    }
    EXPECT_EQ(count30_7, 3);
    EXPECT_EQ(count10_1, 1);
    EXPECT_FALSE(merge->isEnabled());
    EXPECT_TRUE(locate->isEnabled());

    {
        ModalDriver driver(workspace.get());
        driver.answer = QMessageBox::Yes;
        driver.start();
        instances->removeRequested(instances->currentItem());
        QApplication::processEvents();
    }
    QApplication::processEvents();
    EXPECT_FALSE(instances->currentItem());
    EXPECT_FALSE(locate->isEnabled());
    EXPECT_FALSE(merge->isEnabled());
    undo();
    // The undo reverts the deletion, restoring the merged frame state.
    count30_7 = 0;
    count10_1 = 0;
    for (quint32 label : labels()) {
        if (label == pack(30, 7)) ++count30_7;
        if (label == pack(10, 1)) ++count10_1;
    }
    EXPECT_EQ(count30_7, 3);
    EXPECT_EQ(count10_1, 1);
    selectInstance(30, 7);
    EXPECT_TRUE(locate->isEnabled());
}

// Upstream test_polygon_actions_follow_start_invalid_finish_cancel_and_commit:
// the finish and cancel actions track the polygon, an invalid finish keeps
// the contour, a commit paints the class and the undo restores it.
TEST_F(PointCloudWorkspaceControlsTest,
       PolygonActionsFollowInvalidFinishCancelAndCommit) {
    auto* view = static_cast<PointCloudView*>(
            workspace->findChild<QOpenGLWidget*>("PointCloudMainView"));
    ASSERT_TRUE(view);
    QAction* finish = nullptr;
    QAction* cancel = nullptr;
    for (auto* action : workspace->findChildren<QAction*>()) {
        if (action->text() == "Finish polygon selection") finish = action;
        if (action->text() == "Cancel unfinished selection") cancel = action;
    }
    ASSERT_TRUE(finish && cancel);
    selectClass(10);
    workspace->findChild<QAction*>("PointCloudToolPolygon")->trigger();
    QApplication::processEvents();
    const QPointF center = perspectiveProject(view->camera(), view->size(),
                                              CuboidVector{0, 0, 0});
    const QVector<QPointF> vertices{
            center + QPointF(-5, -5), center + QPointF(5, -5),
            center + QPointF(5, 5), center + QPointF(-5, 5)};
    const auto clickVertex = [&](const QPointF& vertex) {
        sendMouse(view, QEvent::MouseButtonPress, vertex, Qt::LeftButton,
                  Qt::LeftButton);
        QApplication::processEvents();
    };
    const QVector<quint32> before = labels();
    EXPECT_FALSE(finish->isEnabled());
    EXPECT_FALSE(cancel->isEnabled());

    clickVertex(vertices[0]);
    clickVertex(vertices[1]);
    EXPECT_TRUE(finish->isEnabled());
    EXPECT_TRUE(cancel->isEnabled());
    finish->trigger();
    QApplication::processEvents();
    EXPECT_TRUE(view->selectionActive());
    EXPECT_EQ(labels(), before);
    EXPECT_FALSE(canUndo(*workspace));
    cancel->trigger();
    QApplication::processEvents();
    EXPECT_FALSE(view->selectionActive());
    EXPECT_FALSE(finish->isEnabled());
    EXPECT_FALSE(cancel->isEnabled());
    EXPECT_FALSE(canUndo(*workspace));

    for (const auto& vertex : vertices) clickVertex(vertex);
    finish->trigger();
    QApplication::processEvents();
    EXPECT_FALSE(view->selectionActive());
    EXPECT_FALSE(finish->isEnabled());
    EXPECT_FALSE(cancel->isEnabled());
    EXPECT_EQ(labels()[6], 10u);
    EXPECT_TRUE(canUndo(*workspace));
    undo();
    EXPECT_EQ(labels(), before);
}

// Upstream test_file_toolbar_exports_labels_and_preserves_edit_shortcut_scope:
// the file toolbar owns the save-as flow and the viewport keeps the edit
// shortcuts.
TEST_F(PointCloudWorkspaceControlsTest,
       FileToolbarExportsLabelsAndPreservesEditShortcutScope) {
    auto* toolbar = workspace->findChild<QToolBar*>("pointcloudFileTools");
    ASSERT_TRUE(toolbar);
    QAction* saveAs = nullptr;
    QAction* createTask = nullptr;
    QAction* undoAction = nullptr;
    QAction* redoAction = nullptr;
    QAction* finish = nullptr;
    QAction* cancel = nullptr;
    for (auto* action : workspace->findChildren<QAction*>()) {
        if (action->text() == "Save as") saveAs = action;
        if (action->text() == "Create task") createTask = action;
        if (action->text() == "Undo") undoAction = action;
        if (action->text() == "Redo") redoAction = action;
        if (action->text() == "Finish polygon selection") finish = action;
        if (action->text() == "Cancel unfinished selection") cancel = action;
    }
    ASSERT_TRUE(saveAs && createTask && undoAction && redoAction && finish &&
                cancel);
    EXPECT_TRUE(toolbar->actions().contains(saveAs));
    EXPECT_TRUE(toolbar->actions().contains(createTask));
    EXPECT_TRUE(saveAs->shortcut().isEmpty());
    auto* viewport = workspace->findChild<QOpenGLWidget*>();
    ASSERT_TRUE(viewport);
    for (auto* action : {undoAction, redoAction, finish, cancel}) {
        EXPECT_TRUE(viewport->actions().contains(action));
        EXPECT_EQ(action->shortcutContext(), Qt::WidgetWithChildrenShortcut);
    }
    // The second frame joins the sequence for the output-directory part.
    ASSERT_TRUE(writeControlsCloud(cloud(1)));
    ASSERT_TRUE(workspace->openFile(cloud(0)));
    QApplication::processEvents();

    selectClass(10);
    workspace->applySelection({6});
    QVector<quint32> expected = labels();
    const QString destination = temporary.filePath("results/controls0.label");
    ASSERT_TRUE(QDir().mkpath(QFileInfo(destination).absolutePath()));
    {
        FileDialogDriver chooser(workspace.get(), destination);
        saveAs->trigger();
        QApplication::processEvents();
    }
    QApplication::processEvents();
    ASSERT_TRUE(QFileInfo::exists(destination));
    EXPECT_EQ(workspace->frame().labelPath, destination);
    EXPECT_FALSE(workspace->dirty());

    selectClass(0);
    setOperation("Assign");
    workspace->applySelection({0});
    expected[0] = 0;
    ASSERT_TRUE(workspace->autosave());
    EXPECT_EQ(readLabelsFile(destination), expected);

    ASSERT_TRUE(workspace->openFile(cloud(0)));
    QApplication::processEvents();
    EXPECT_EQ(labels(), expected);
    EXPECT_EQ(workspace->frame().labelPath, destination);
    for (auto* action : workspace->findChildren<QAction*>())
        if (action->text() == "Undo")
            std::fprintf(stderr, "PROBE-UNDO %p enabled=%d\n", (void*)action,
                         action->isEnabled());
    EXPECT_FALSE(canUndo(*workspace));

    const QString outputDirectory = temporary.filePath("automatic");
    ASSERT_TRUE(QDir().mkpath(outputDirectory));
    {
        FileDialogDriver chooser(workspace.get(), outputDirectory);
        workspace->changeOutputDirectory();
        QApplication::processEvents();
    }
    QApplication::processEvents();
    EXPECT_EQ(workspace->outputDirectory(), outputDirectory);
    EXPECT_EQ(workspace->frame().labelPath,
              outputDirectory + QStringLiteral("/controls0.label"));
    EXPECT_EQ(readLabelsFile(outputDirectory +
                             QStringLiteral("/controls0.label")),
              expected);
    const QByteArray previousExport = fileBytes(destination);
    files->setCurrentRow(1);
    QApplication::processEvents();
    selectClass(10);
    workspace->applySelection({1});
    ASSERT_TRUE(workspace->autosave());
    QVector<quint32> secondExpected(kControlsPoints, 0);
    secondExpected[1] = 10;
    EXPECT_EQ(readLabelsFile(outputDirectory +
                             QStringLiteral("/controls1.label")),
              secondExpected);
    EXPECT_EQ(fileBytes(destination), previousExport);
}

// Upstream test_loading_blocks_file_actions_and_restores_edit_controls: the
// loading bracket disables the file and edit actions and their slots stay
// inert; the bracket restores everything including the undo/redo pair.
TEST_F(PointCloudWorkspaceControlsTest,
       LoadingBlocksFileActionsAndRestoresEditControls) {
    QAction* saveAs = nullptr;
    QAction* createTask = nullptr;
    QAction* undoAction = nullptr;
    QAction* redoAction = nullptr;
    QAction* locate = nullptr;
    for (auto* action : workspace->findChildren<QAction*>()) {
        if (action->text() == "Save as") saveAs = action;
        if (action->text() == "Create task") createTask = action;
        if (action->text() == "Undo") undoAction = action;
        if (action->text() == "Redo") redoAction = action;
        if (action->text() == "Locate instance") locate = action;
    }
    ASSERT_TRUE(saveAs && createTask && undoAction && redoAction && locate);
    selectClass(10);
    workspace->applySelection({6});
    selectInstance(30, 7);
    EXPECT_TRUE(undoAction->isEnabled());
    EXPECT_TRUE(locate->isEnabled());
    const QVector<quint32> before = labels();

    workspace->setLoading(true);
    QApplication::processEvents();

    EXPECT_FALSE(workspace->centralWidget()->isEnabled());
    for (auto* action : {createTask, saveAs, undoAction, redoAction})
        EXPECT_FALSE(action->isEnabled());
    saveAs->trigger();
    createTask->trigger();
    undoAction->trigger();
    QApplication::processEvents();
    EXPECT_EQ(labels(), before);
    EXPECT_TRUE(workspace->dirty());

    workspace->setLoading(false);
    workspace->refresh();
    QApplication::processEvents();

    EXPECT_TRUE(workspace->centralWidget()->isEnabled());
    EXPECT_TRUE(saveAs->isEnabled());
    EXPECT_TRUE(createTask->isEnabled());
    EXPECT_TRUE(undoAction->isEnabled());
    EXPECT_TRUE(locate->isEnabled());
    EXPECT_FALSE(redoAction->isEnabled());
    undoAction->trigger();
    QApplication::processEvents();
    EXPECT_FALSE(workspace->dirty());
    EXPECT_TRUE(redoAction->isEnabled());
}

// Upstream test_instance_second_click_clears_target_and_restores_point_colors:
// a second click on the current instance row clears the target and restores
// the semantic colors without touching the eye filters.
TEST_F(PointCloudWorkspaceControlsTest,
       InstanceSecondClickClearsTargetAndRestoresPointColors) {
    auto* colorMode = workspace->findChild<QComboBox*>("PointCloudColorMode");
    ASSERT_TRUE(colorMode);
    colorMode->setCurrentIndex(colorMode->findData(QStringLiteral("semantic")));
    QApplication::processEvents();
    int row = -1;
    for (int candidate = 0; candidate < instances->count(); ++candidate) {
        auto* item = instances->item(candidate);
        if (item->data(Qt::UserRole).toInt() == 7 &&
            item->data(Qt::UserRole + 1).toInt() == 30) {
            row = candidate;
            break;
        }
    }
    ASSERT_GE(row, 0);
    const QPoint position =
            instances->visualItemRect(instances->item(row)).center();
    QAction* locate = nullptr;
    for (auto* action : workspace->findChildren<QAction*>())
        if (action->text() == "Locate instance") locate = action;
    ASSERT_TRUE(locate);
    auto* view = static_cast<PointCloudView*>(
            workspace->findChild<QOpenGLWidget*>("PointCloudMainView"));
    ASSERT_TRUE(view);
    const QColor originalColor = view->pointColorAt(2);
    const QColor originalNeighbor = view->pointColorAt(1);

    testMouseClick(instances->viewport(), Qt::LeftButton, Qt::NoModifier,
                   position);
    QApplication::processEvents();

    ASSERT_TRUE(instances->currentItem());
    EXPECT_EQ(instances->currentItem()->data(Qt::UserRole).toInt(), 7);
    EXPECT_TRUE(locate->isEnabled());
    EXPECT_NE(view->pointColorAt(2), originalColor);
    EXPECT_EQ(view->pointColorAt(1), originalNeighbor);

    testMouseClick(instances->viewport(), Qt::LeftButton, Qt::NoModifier,
                   position);
    QApplication::processEvents();

    EXPECT_FALSE(instances->currentItem());
    EXPECT_TRUE(instances->selectedItems().isEmpty());
    EXPECT_EQ(view->pointColorAt(2), originalColor);
    const auto& frameLabels = labels();
    EXPECT_EQ(frameLabels[2], pack(30, 7));
}

// Upstream test_frame_navigation_shortcuts: the A/D keys navigate the
// sequence while the workspace viewport or the frame list holds the focus.
TEST_F(PointCloudWorkspaceControlsTest, FrameNavigationShortcutsFollowFocus) {
    ASSERT_TRUE(writeControlsCloud(cloud(1)));
    ASSERT_TRUE(workspace->openFile(cloud(0)));
    QApplication::processEvents();
    ASSERT_EQ(files->count(), 2);
    workspace->show();
    workspace->activateWindow();
    QApplication::processEvents();
    auto* viewport = workspace->findChild<QOpenGLWidget*>();
    ASSERT_TRUE(viewport);
    const auto navigate = [&](QWidget* widget) {
        for (const auto& [key, index] : {std::pair{Qt::Key_A, 0},
                                         {Qt::Key_D, 1},
                                         {Qt::Key_D, 1},
                                         {Qt::Key_A, 0}}) {
            workspace->activateWindow();
            widget->setFocus();
            QApplication::processEvents();
            QTest::keyClick(widget, key);
            QApplication::processEvents();
            ASSERT_EQ(workspace->frame().path, cloud(index));
        }
    };
    navigate(viewport);
    navigate(files);
}

// Upstream test_file_checkboxes_and_review_dots_track_saved_labels: the
// checkbox mirrors the label file state and is not user-checkable; the
// reviewed dot follows toggleReviewed and the saved labels.
TEST_F(PointCloudWorkspaceControlsTest,
       FileCheckboxesAndReviewDotsTrackSavedLabels) {
    ASSERT_TRUE(writeControlsCloud(cloud(1)));
    ASSERT_TRUE(workspace->openFile(cloud(0)));
    QApplication::processEvents();
    ASSERT_EQ(files->count(), 2);
    auto* labeledItem = files->item(0);
    auto* unlabeledItem = files->item(1);
    const QVector<quint32> original = labels();
    ASSERT_EQ(labeledItem->text(), QFileInfo(cloud(0)).fileName());
    ASSERT_EQ(unlabeledItem->text(), QFileInfo(cloud(1)).fileName());
    EXPECT_EQ(labeledItem->checkState(), Qt::Checked);
    EXPECT_EQ(unlabeledItem->checkState(), Qt::Unchecked);
    for (auto* item : {labeledItem, unlabeledItem}) {
        EXPECT_FALSE(item->flags() & Qt::ItemIsUserCheckable);
        EXPECT_FALSE(item->data(Qt::UserRole).toBool());
        const QImage image = item->icon().pixmap(24, 24).toImage();
        EXPECT_EQ(image.pixelColor(image.rect().center()).alpha(), 0);
    }

    // A click on the checkbox column and the Space key change nothing.
    workspace->show();
    QApplication::processEvents();
    QPoint position = files->visualItemRect(labeledItem).center();
    position.setX(14);
    QTest::mouseClick(files->viewport(), Qt::LeftButton, Qt::NoModifier,
                      position);
    QTest::keyClick(files, ' ');
    QApplication::processEvents();
    EXPECT_EQ(labeledItem->checkState(), Qt::Checked);
    EXPECT_EQ(labels(), original);

    // The unlabeled frame cannot become reviewed; the current one can.
    workspace->toggleReviewed(1);
    QApplication::processEvents();
    EXPECT_FALSE(unlabeledItem->data(Qt::UserRole).toBool());
    EXPECT_FALSE(QFileInfo::exists(labelPath(1)));

    workspace->toggleReviewed(0);
    QApplication::processEvents();
    EXPECT_TRUE(labeledItem->data(Qt::UserRole).toBool());
    const QImage reviewed = labeledItem->icon().pixmap(24, 24).toImage();
    EXPECT_GT(reviewed.pixelColor(reviewed.rect().center()).alpha(), 0);
    EXPECT_TRUE(labeledItem->toolTip().contains("Reviewed"));
    EXPECT_EQ(labels(), original);
    EXPECT_EQ(readLabelsFile(labelPath(0)), original);

    // An edit clears the current frame's reviewed mark until the save.
    selectClass(0);
    setOperation("Assign");
    workspace->applySelection({0});
    workspace->refresh();
    EXPECT_FALSE(labeledItem->data(Qt::UserRole).toBool());
    EXPECT_EQ(labeledItem->checkState(), Qt::Checked);
    ASSERT_TRUE(workspace->autosave());
    EXPECT_FALSE(labeledItem->data(Qt::UserRole).toBool());
    workspace->toggleReviewed(0);
    QApplication::processEvents();
    EXPECT_TRUE(labeledItem->data(Qt::UserRole).toBool());
    workspace->toggleReviewed(0);
    QApplication::processEvents();
    EXPECT_FALSE(labeledItem->data(Qt::UserRole).toBool());

    // The second frame becomes checked once its labels are saved.
    files->setCurrentRow(1);
    QApplication::processEvents();
    selectClass(30);
    workspace->applySelection({1});
    ASSERT_TRUE(workspace->autosave());
    EXPECT_EQ(unlabeledItem->checkState(), Qt::Checked);
    EXPECT_FALSE(unlabeledItem->data(Qt::UserRole).toBool());
    QVector<quint32> expectedSecond(kControlsPoints, 0);
    expectedSecond[1] = 30;
    EXPECT_EQ(readLabelsFile(labelPath(1)), expectedSecond);
}

namespace {
// Upstream test_selection.py feeds SelectionSnapshot.create explicit screen
// positions, depths and a visibility mask. The plugin owns no such value type:
// PointCloudView derives the projection from world points through the live
// camera and reads surface owners from a real GL render. This fixture places
// points by inverting that camera, verifies the measured pixel, and drives the
// real brush/polygon gestures.
class PointCloudSelectionTest : public ::testing::Test {
protected:
    void SetUp() override {
        view.onSelection = [this](const QVector<int>& indices) {
            selected = indices;
            ++selections;
        };
        view.onSelectionError = [this](const QString& message) {
            errors.append(message);
        };
        reshape(QSize(256, 194));
    }
    void reshape(const QSize& size) {
        view.resize(size);
        view.show();
        QApplication::processEvents();
        // A symmetric scaffold fixes the fitted camera; replacing the points
        // afterwards keeps it, so the inverse projection stays valid.
        frame.points.clear();
        for (int i = 0; i < 8; ++i)
            frame.points.append(QVector4D(i & 1 ? 5 : -5, i & 2 ? 5 : -5,
                                          i & 4 ? 5 : -5, 0));
        frame.labels.fill(0, 8);
        view.setFrame(&frame);
        view.setView(0);
        view.setPointSize(pointSize);
        camera = view.camera();
        viewport = view.size();
        ASSERT_EQ(viewport, size);
    }
    // World point whose perspective top-view projection lands on a pixel
    // center at the given height above the camera center plane.
    QVector4D worldAt(double sx, double sy, double height) const {
        const double tangent = PointCloudViewTransform::tangent();
        const double w = camera.scale / tangent - (height - camera.center[2]);
        const double aspect =
                double(viewport.width()) / std::max(1, viewport.height());
        return QVector4D(
                float(camera.center[0] +
                      (2 * sx / viewport.width() - 1) * tangent * aspect * w),
                float(camera.center[1] +
                      (1 - 2 * sy / viewport.height()) * tangent * w),
                float(height), 0);
    }
    // The rendered square footprint, from the same formula as the shader.
    int footprintPixels(double height) const {
        const double w = camera.scale / PointCloudViewTransform::tangent() -
                         (height - camera.center[2]);
        const double pointScale = .05 * (pointSize / 2.0) * viewport.height() *
                                  view.devicePixelRatioF() / 2.0;
        return int(
                std::floor(std::max(1.0, pointScale / std::max(w, .1)) + .5));
    }
    void placeWorld(const QVector<QVector4D>& points) {
        frame.points = points;
        frame.labels.fill(0, points.size());
        view.setFrame(&frame);
        const_cast<PointCloudViewTransform&>(view.camera()) = camera;
        view.setVisibility({}, {});
        QApplication::processEvents();
    }
    void place(const QVector<QPoint>& pixels, const QVector<double>& heights) {
        ASSERT_EQ(pixels.size(), heights.size());
        QVector<QVector4D> points;
        for (int i = 0; i < pixels.size(); ++i) {
            points.append(worldAt(pixels[i].x() + .5, pixels[i].y() + .5,
                                  heights[i]));
            const CuboidVector world{points.last().x(), points.last().y(),
                                     points.last().z()};
            const QPointF measured =
                    perspectiveProject(camera, viewport, world);
            ASSERT_EQ(int(std::floor(measured.x())), pixels[i].x()) << i;
            ASSERT_EQ(int(std::floor(measured.y())), pixels[i].y()) << i;
        }
        placeWorld(points);
    }
    void reset() {
        selected.clear();
        selections = 0;
        errors.clear();
    }
    void brush(const QPointF& start, const QPointF& end, int radius) {
        reset();
        view.setTool(PointCloudView::Brush);
        view.setBrushSize(radius);
        sendMouse(&view, QEvent::MouseButtonPress, start, Qt::LeftButton,
                  Qt::LeftButton);
        if (start != end)
            sendMouse(&view, QEvent::MouseMove, end, Qt::NoButton,
                      Qt::LeftButton);
        sendMouse(&view, QEvent::MouseButtonRelease, end, Qt::LeftButton,
                  Qt::NoButton);
        QApplication::processEvents();
    }
    void polygon(const QPolygonF& contour) {
        reset();
        view.setTool(PointCloudView::Polygon);
        for (const QPointF& vertex : contour)
            sendMouse(&view, QEvent::MouseButtonPress, vertex, Qt::LeftButton,
                      Qt::LeftButton);
        QKeyEvent enter(QEvent::KeyPress, Qt::Key_Return, Qt::NoModifier);
        QApplication::sendEvent(&view, &enter);
        QApplication::processEvents();
    }
    QPolygonF rectangle(double left, double top, double right, double bottom) {
        return QPolygonF() << QPointF(left, top) << QPointF(right, top)
                           << QPointF(right, bottom) << QPointF(left, bottom);
    }
    PointCloudFrame frame;
    PointCloudView view;
    PointCloudViewTransform camera;
    QSize viewport;
    int pointSize = 18;
    QVector<int> selected;
    int selections = 0;
    QStringList errors;
};
QVector<int> sorted(QVector<int> indices) {
    std::sort(indices.begin(), indices.end());
    return indices;
}
}  // namespace

TEST_F(PointCloudSelectionTest, ThroughStillExcludesHiddenAndClippedPoints) {
    place({{10, 10}, {10, 10}, {10, 10}, {11, 10}, {25, 10}, {300, 10}},
          {0, 0, 0, 0, 0, 0});
    // A point behind the camera has a negative clip w.
    QVector<QVector4D> points = frame.points;
    points.append(QVector4D(
            0, 0, float(camera.scale / PointCloudViewTransform::tangent() + 5),
            0));
    placeWorld(points);
    frame.labels[2] = 7;
    view.setVisibility({7}, {});
    view.setThrough(true);
    brush(QPointF(10.5, 10.5), QPointF(25.5, 10.5), 20);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 1, 3, 4}));
    EXPECT_TRUE(errors.isEmpty());
}

TEST_F(PointCloudSelectionTest, VisibilityChangeInvalidatesTheProjection) {
    place({{10, 10}, {10, 10}, {11, 10}}, {1, -1, 0});
    frame.labels[0] = 1;
    frame.labels[1] = 2;
    view.setVisibility({}, {});
    brush(QPointF(10.5, 10.5), QPointF(10.5, 10.5), 3);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 2}));
    const int builds = view.property("selectionProjectionBuilds").toInt();
    // Upstream freezes the mask inside one snapshot; the plugin cache stores
    // local indices into the visible list, so a new filter must rebuild it.
    view.setVisibility({1}, {});
    EXPECT_EQ(view.visibleIndices(), QVector<int>({1, 2}));
    brush(QPointF(10.5, 10.5), QPointF(10.5, 10.5), 3);
    EXPECT_EQ(sorted(selected), QVector<int>({1, 2}));
    EXPECT_GT(view.property("selectionProjectionBuilds").toInt(), builds);
}

TEST_F(PointCloudSelectionTest, PolygonObeysSurfaceAndPixelCenterBoundary) {
    place({{10, 10}, {10, 10}, {10, 10}, {11, 10}, {9, 10}, {25, 10}},
          {0, -1, 0, -1, 1, 1});
    ASSERT_EQ(footprintPixels(0), 2);
    // The left edge runs through pixel center 9.5 and the right edge through
    // 25.5, so the outer points are only reachable via the boundary rule.
    polygon(rectangle(9.5, 9.5, 25.5, 25.5));
    EXPECT_EQ(sorted(selected), QVector<int>({0, 2, 3, 4, 5}));
    EXPECT_TRUE(view.polygon().isEmpty());
    polygon(rectangle(10.0, 9.5, 24.0, 25.5));
    EXPECT_EQ(sorted(selected), QVector<int>({0, 2, 3}));
    view.setThrough(true);
    polygon(rectangle(9.5, 9.5, 25.5, 25.5));
    EXPECT_EQ(sorted(selected), QVector<int>({0, 1, 2, 3, 4, 5}));
}

TEST_F(PointCloudSelectionTest, InvalidPolygonsAreRejected) {
    EXPECT_FALSE(pointCloudPolygonError(QPolygonF()).isEmpty());
    EXPECT_FALSE(pointCloudPolygonError(QPolygonF()
                                        << QPointF(1, 1) << QPointF(2, 2))
                         .isEmpty());
    EXPECT_FALSE(pointCloudPolygonError(QPolygonF()
                                        << QPointF(1, 1) << QPointF(2, 2)
                                        << QPointF(3, 3))
                         .isEmpty());
    EXPECT_FALSE(pointCloudPolygonError(QPolygonF()
                                        << QPointF(0, 0) << QPointF(4, 4)
                                        << QPointF(0, 4) << QPointF(3, 0))
                         .isEmpty());
    EXPECT_FALSE(pointCloudPolygonError(QPolygonF()
                                        << QPointF(0, 0) << QPointF(4, 0)
                                        << QPointF(4, 4) << QPointF(4, 0)
                                        << QPointF(0, 4))
                         .isEmpty());
    EXPECT_TRUE(pointCloudPolygonError(rectangle(0, 0, 4, 4)).isEmpty());
    place({{10, 10}, {20, 20}, {30, 30}}, {0, 0, 0});
    polygon(QPolygonF() << QPointF(10, 10) << QPointF(20, 20)
                        << QPointF(30, 30));
    // Upstream keeps the invalid contour active and reports the reason.
    EXPECT_EQ(selections, 0);
    EXPECT_EQ(view.polygon().size(), 3);
    ASSERT_EQ(errors.size(), 1);
    EXPECT_EQ(errors.first(),
              PointCloudWindow::tr("The polygon must have a nonzero area."));
}

TEST_F(PointCloudSelectionTest, EmptyFilterProducesNoSelection) {
    place({{10, 10}, {11, 10}, {25, 10}}, {0, 0, 0});
    frame.labels.fill(3, frame.points.size());
    view.setVisibility({3}, {});
    EXPECT_TRUE(view.visibleIndices().isEmpty());
    brush(QPointF(10.5, 10.5), QPointF(10.5, 10.5), 30);
    EXPECT_EQ(selections, 0);
    EXPECT_TRUE(selected.isEmpty());
}

TEST_F(PointCloudSelectionTest, SurfaceOwnerQueryExpandsExactDepthTies) {
    place({{10, 10}, {10, 10}, {10, 10}, {11, 10}}, {0, -1, 0, -1});
    ASSERT_EQ(footprintPixels(0), 2);
    brush(QPointF(10.5, 10.5), QPointF(10.5, 10.5), 3);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 2, 3}));
    brush(QPointF(10.5, 10.5), QPointF(10.5, 10.5), 0);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 2}));
    brush(QPointF(11.5, 10.5), QPointF(11.5, 10.5), 0);
    EXPECT_EQ(sorted(selected), QVector<int>({3}));
}

TEST_F(PointCloudSelectionTest, StaleGlErrorDoesNotPoisonSurfaceCapture) {
    place({{10, 10}, {10, 10}, {11, 10}}, {0, -1, -1});
    view.grabFramebuffer();
    view.makeCurrent();
    view.context()->functions()->glEnable(0xffffffffu);
    view.doneCurrent();
    brush({10.5, 10.5}, {10.5, 10.5}, 3);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 2}));
    EXPECT_TRUE(errors.isEmpty());
    view.makeCurrent();
    EXPECT_EQ(view.context()->functions()->glGetError(), GLenum(GL_NO_ERROR));
    view.doneCurrent();
}

TEST_F(PointCloudSelectionTest, BrushWheelBoundsKeepFiniteQueries) {
    place({{100, 50}, {101, 50}, {105, 50}, {199, 50}, {205, 50}},
          {0, 0, 0, 0, 0});
    view.setThrough(true);
    view.setTool(PointCloudView::Brush);
    const QPointF at(100.5, 50.5);
    auto resizeAndSelect = [&](int delta) {
        reset();
        QWheelEvent event = wheelEvent(at, at, delta, Qt::ControlModifier);
        QApplication::sendEvent(&view, &event);
        sendMouse(&view, QEvent::MouseButtonPress, at, Qt::LeftButton,
                  Qt::LeftButton);
        sendMouse(&view, QEvent::MouseButtonRelease, at, Qt::LeftButton,
                  Qt::NoButton);
        QApplication::processEvents();
    };
    // The native UI accepts an integer radius. Exercise its actual bounds
    // instead of adding Python's unreachable NaN/infinity query interface.
    resizeAndSelect(-12000);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 1}));
    EXPECT_TRUE(errors.isEmpty());
    resizeAndSelect(12000);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 1, 2, 3}));
    EXPECT_TRUE(errors.isEmpty());
}

TEST_F(PointCloudSelectionTest, DerivedIndexesPreserveFrameAndQueries) {
    QVector<QVector4D> points(5000, worldAt(10.5, 10.5, 0));
    placeWorld(points);
    const auto labels = frame.labels;
    QVector<int> expected;
    for (int i = 0; i < 5000; ++i) expected.append(i);
    for (bool through : {true, false}) {
        view.setThrough(through);
        brush({10.5, 10.5}, {10.5, 10.5}, 0);
        EXPECT_EQ(sorted(selected), expected);
        const int builds = view.property("selectionProjectionBuilds").toInt();
        const int uploads = view.property("positionUploads").toInt();
        brush({10.5, 10.5}, {10.5, 10.5}, 0);
        EXPECT_EQ(sorted(selected), expected);
        EXPECT_EQ(view.property("selectionProjectionBuilds").toInt(), builds);
        EXPECT_EQ(view.property("positionUploads").toInt(), uploads);
        EXPECT_EQ(frame.points, points);
        EXPECT_EQ(frame.labels, labels);
    }
}

TEST_F(PointCloudSelectionTest, DepthBinDoesNotAdmitTwoBinsBehindSurface) {
    camera.perspective = false;
    camera.extent = 1;
    camera.scale = 10;
    const double maximum = (1u << 24) - 1;
    const double depths[] = {.25, .25 + .1 / maximum, .25 + 2 / maximum};
    QVector<QVector4D> points;
    for (double depth : depths)
        points.append({float((20.5 / viewport.width() * 2 - 1) * camera.scale *
                             viewport.width() / viewport.height()),
                       float((1 - 20.5 / viewport.height() * 2) * camera.scale),
                       float(1 - depth * 2), 0});
    placeWorld(points);
    brush({20.5, 20.5}, {20.5, 20.5}, 3);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 1}));
}

TEST(PointCloudPerspectiveTest, CuboidsCrossNearPlaneAndHitNearestSurface) {
    PointCloudViewTransform camera;
    camera.perspective = true;
    camera.yaw = camera.pitch = 0;
    camera.scale = 5 * PointCloudViewTransform::tangent();
    PointCloudCuboid crossing;
    crossing.id = 1;
    crossing.classId = 10;
    crossing.center = {{0, -5, 0}};
    crossing.size = {{2, 2, 2}};
    EXPECT_EQ(camera.hit({200, 150}, {400, 300}, {crossing}), 1);
    auto near = crossing, far = crossing;
    near.center = {{0, -2, 0}};
    near.size = {{4, 1, 4}};
    far.id = 2;
    far.center = {{0, 2, 0}};
    far.size = {{1, 1, 1}};
    EXPECT_EQ(camera.hit({200, 150}, {400, 300}, {far, near}), 1);
    EXPECT_EQ(camera.hit({200, 150}, {400, 300}, {near, far}), 1);
}

TEST_F(PointCloudSelectionTest, DollyAndVariableFootprintsPreserveTarget) {
    pointSize = 10;
    camera.scale = 5 * PointCloudViewTransform::tangent();
    view.setPointSize(pointSize);
    const_cast<PointCloudViewTransform&>(view.camera()) = camera;
    const auto center = camera.center;
    const int beforeNear = footprintPixels(2), beforeFar = footprintPixels(-2);
    EXPECT_GT(beforeNear, beforeFar);
    camera.scale /= 2;
    EXPECT_GT(footprintPixels(2), beforeNear);
    EXPECT_GT(footprintPixels(-2), beforeFar);
    EXPECT_EQ(camera.center, center);
    camera.scale = 5 * PointCloudViewTransform::tangent();
    pointSize = 18;
    view.setPointSize(pointSize);
    place({{20, 20}, {40, 20}}, {2, -2});
    const int nearPixels = footprintPixels(2), farPixels = footprintPixels(-2);
    ASSERT_GT(nearPixels, farPixels);
    for (bool through : {true, false}) {
        view.setThrough(through);
        brush({20.5 - nearPixels / 2, 20.5}, {20.5 - nearPixels / 2, 20.5}, 0);
        EXPECT_EQ(selected, QVector<int>({0}));
        brush({40.5 - nearPixels / 2, 20.5}, {40.5 - nearPixels / 2, 20.5}, 0);
        EXPECT_TRUE(selected.isEmpty());
    }
}

TEST_F(PointCloudSelectionTest, MixedDepthsAtOneOriginKeepOnlyTheFrontTies) {
    place({{10, 10}, {10, 10}, {10, 10}}, {0, -1, 0});
    // A real renderer writes one owner per footprint, so the strictly farther
    // point at the same origin is occluded even though upstream's fabricated
    // owner buffer can name it in a neighbouring column.
    brush(QPointF(10.5, 10.5), QPointF(10.5, 10.5), 3);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 2}));
    view.setThrough(true);
    brush(QPointF(10.5, 10.5), QPointF(10.5, 10.5), 3);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 1, 2}));
}

TEST_F(PointCloudSelectionTest, LargeSurfaceRegionPreservesFootprintsAndTies) {
    // The footprint formula scales with the viewport height, so a smaller
    // point size keeps the upstream two-pixel footprint on the large region.
    pointSize = 6;
    reshape(QSize(800, 600));
    place({{10, 10}, {10, 10}, {10, 10}, {11, 10}}, {0, -1, 0, -1});
    ASSERT_EQ(footprintPixels(0), 2);
    polygon(rectangle(0, 0, 800, 600));
    EXPECT_EQ(sorted(selected), QVector<int>({0, 2, 3}));
    EXPECT_TRUE(view.property("surfacePickingAvailable").toBool());
}

TEST_F(PointCloudSelectionTest, PackedIndexPreservesTiesAndClippedCorners) {
    QVector<QPoint> pixels{{10, 10}, {10, 10}, {10, 10},   {11, 10},
                           {0, 0},   {0, 0},   {255, 193}, {255, 193}};
    QVector<double> heights{0, -1, 0, -1, 0, 0, 0, 0};
    for (int i = 0; i < 4992; ++i) {
        pixels.append(QPoint(100, 100));
        heights.append(-2);
    }
    place(pixels, heights);
    ASSERT_EQ(footprintPixels(0), 2);
    brush(QPointF(10.5, 10.5), QPointF(10.5, 10.5), 3);
    EXPECT_EQ(sorted(selected), QVector<int>({0, 2, 3}));
    brush(QPointF(0.5, 0.5), QPointF(0.5, 0.5), 3);
    EXPECT_EQ(sorted(selected), QVector<int>({4, 5}));
    brush(QPointF(255.5, 193.5), QPointF(255.5, 193.5), 3);
    EXPECT_EQ(sorted(selected), QVector<int>({6, 7}));
    polygon(rectangle(0, 0, 256, 194));
    // Every point is rendered, so the dense pack selects too; only the
    // strictly farther tie at the shared origin stays occluded.
    QVector<int> all;
    for (int i = 0; i < pixels.size(); ++i)
        if (i != 1) all.append(i);
    EXPECT_EQ(sorted(selected), all);
}

TEST_F(PointCloudSelectionTest, IndexedQueriesMatchCompleteFootprintScan) {
    std::mt19937 generator(31270);
    std::uniform_real_distribution<double> x(-3, 259), y(-3, 197),
            height(-1, 1);
    QVector<QPoint> pixels;
    QVector<double> heights;
    for (int i = 0; i < 1200; ++i) {
        pixels.append(QPoint(int(std::floor(x(generator))),
                             int(std::floor(y(generator)))));
        heights.append(height(generator));
    }
    // Duplicate the first 100 points as exact ties.
    for (int i = 0; i < 100; ++i) {
        pixels.append(pixels[i]);
        heights.append(heights[i]);
    }
    for (const int size : {8, 18, 37}) {
        pointSize = size;
        view.setPointSize(size);
        place(pixels, heights);
        const int pixelsWide = footprintPixels(0);
        ASSERT_GE(pixelsWide, 1);
        for (const bool through : {false, true}) {
            view.setThrough(through);
            polygon(rectangle(0, 0, viewport.width(), viewport.height()));
            const QVector<int> complete = sorted(selected);
            ASSERT_FALSE(complete.isEmpty());
            // A partition of the viewport into overlapping 32-pixel cells
            // must select exactly the same points as the complete scan, both
            // aligned and misaligned with the 16-pixel selection tiles.
            for (const int step : {32, 17}) {
                QSet<int> unioned;
                for (int top = 0; top < viewport.height(); top += step)
                    for (int left = 0; left < viewport.width(); left += step) {
                        const int y = std::min(top, viewport.height() - 32);
                        const int x0 = std::min(left, viewport.width() - 32);
                        polygon(rectangle(x0, y, x0 + 32, y + 32));
                        for (int index : selected) unioned.insert(index);
                    }
                QVector<int> gathered;
                for (int index : unioned) gathered.append(index);
                EXPECT_EQ(sorted(gathered), complete)
                        << "size " << size << " through " << through << " step "
                        << step;
            }
        }
    }
}

TEST_F(PointCloudSelectionTest, ProjectionPreservesPixelBoundaries) {
    place({{0, 0}, {255, 193}, {0, 193}, {255, 0}, {256, 10}, {-1, 10}},
          {0, 0, 0, 0, 0, 0});
    QVector<QVector4D> points = frame.points;
    points.append(QVector4D(
            0, 0, float(camera.scale / PointCloudViewTransform::tangent() + 5),
            0));
    placeWorld(points);
    polygon(rectangle(0, 0, viewport.width(), viewport.height()));
    // The first and last pixel rows/columns are inside; a center outside the
    // viewport or behind the camera is culled before any query.
    EXPECT_EQ(sorted(selected), QVector<int>({0, 1, 2, 3}));
}

namespace {
// Upstream test_viewport.py drives PointCloudViewport with its three-point
// front-view fixture and asserts what a gesture changed: the contour, the
// camera, the emitted view label and the committed indices. The plugin view
// owns the same facts, so the fixture records the three callbacks and reads
// the camera back instead of reaching into private state.
class PointCloudViewportTest : public ::testing::Test {
protected:
    void SetUp() override {
        view.onSelection = [this](const QVector<int>& indices) {
            completions.append(indices);
        };
        view.onSelectionError = [this](const QString& message) {
            errors.append(message);
        };
        view.onViewChanged = [this](const QString& name) {
            views.append(name);
        };
        frame.points = {QVector4D(0, 0, 0, .2f), QVector4D(1, 0, 0, .8f),
                        QVector4D(0, 0, 1, .5f)};
        frame.labels.fill(0, 3);
        view.resize(400, 300);
        view.show();
        QApplication::processEvents();
        view.setFrame(&frame);
        view.setThrough(true);
        view.setTool(PointCloudView::Polygon);
        view.setView(1);
        views.clear();
        QApplication::processEvents();
    }
    void press(const QPointF& at,
               Qt::MouseButton button = Qt::LeftButton,
               Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
        sendMouse(&view, QEvent::MouseButtonPress, at, button, button,
                  modifiers);
    }
    void drag(const QPointF& from,
              const QPointF& to,
              Qt::MouseButton button,
              Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
        press(from, button, modifiers);
        sendMouse(&view, QEvent::MouseMove, to, Qt::NoButton, button,
                  modifiers);
        sendMouse(&view, QEvent::MouseButtonRelease, to, button, Qt::NoButton,
                  modifiers);
        QApplication::processEvents();
    }
    void wheel(const QPointF& at, int delta) {
        QWheelEvent event = wheelEvent(at, at, delta);
        QApplication::sendEvent(&view, &event);
        QApplication::processEvents();
    }
    void contour(const QPolygonF& vertices) {
        for (const QPointF& vertex : vertices) press(vertex);
    }
    QPolygonF rectangle(double left, double top, double right, double bottom) {
        return QPolygonF() << QPointF(left, top) << QPointF(right, top)
                           << QPointF(right, bottom) << QPointF(left, bottom);
    }
    QPointF screenOf(int index) const {
        const auto& point = frame.points[index];
        return perspectiveProject(view.camera(), view.size(),
                                  {point.x(), point.y(), point.z()});
    }
    PointCloudFrame frame;
    PointCloudView view;
    QVector<QVector<int>> completions;
    QStringList errors;
    QStringList views;
};
}  // namespace

TEST_F(PointCloudViewportTest, PolygonClosesNearStartAndOnDoubleClick) {
    for (const bool doubleClick : {false, true}) {
        view.setTool(PointCloudView::Polygon);
        completions.clear();
        contour(rectangle(20, 20, 380, 280));
        EXPECT_TRUE(view.nearPolygonStart(QPointF(24, 24)));
        EXPECT_FALSE(view.nearPolygonStart(QPointF(31, 20)));
        if (doubleClick)
            sendMouse(&view, QEvent::MouseButtonDblClick, QPointF(20, 280),
                      Qt::LeftButton, Qt::LeftButton);
        else
            press(QPointF(24, 24));
        QApplication::processEvents();
        ASSERT_EQ(completions.size(), 1) << doubleClick;
        EXPECT_EQ(sorted(completions.first()), QVector<int>({0, 1, 2}));
        EXPECT_FALSE(view.selectionActive());
        EXPECT_TRUE(view.polygon().isEmpty());
    }
}

TEST_F(PointCloudViewportTest, PolygonSurvivesZoomAndControlPan) {
    const QPolygonF vertices = rectangle(80, 60, 320, 240);
    contour(vertices);
    view.finishPolygon();
    ASSERT_EQ(completions.size(), 1);
    const QVector<int> expected = completions.first();
    // The same contour again, now carried through a zoom and a control pan.
    contour(vertices);
    const QPolygonF drawn = view.polygon();
    const double previous = view.camera().scale;
    wheel(QPointF(200, 150), 120);
    const QPointF center(200, 150);
    const double factor = previous / view.camera().scale;
    ASSERT_NE(factor, 1.0);
    QPolygonF transformed;
    for (const QPointF& vertex : drawn)
        transformed << center + (vertex - center) * factor;
    ASSERT_EQ(view.polygon().size(), transformed.size());
    for (int i = 0; i < transformed.size(); ++i) {
        EXPECT_NEAR(view.polygon()[i].x(), transformed[i].x(), 1e-6);
        EXPECT_NEAR(view.polygon()[i].y(), transformed[i].y(), 1e-6);
    }
    EXPECT_TRUE(view.selectionActive());
    // A control-click pans; it must not append a fifth vertex.
    drag(QPointF(200, 150), QPointF(220, 160), Qt::LeftButton,
         Qt::ControlModifier);
    ASSERT_EQ(view.polygon().size(), 4);
    for (int i = 0; i < transformed.size(); ++i) {
        EXPECT_NEAR(view.polygon()[i].x(), transformed[i].x() + 20, 1e-6);
        EXPECT_NEAR(view.polygon()[i].y(), transformed[i].y() + 10, 1e-6);
    }
    EXPECT_EQ(completions.size(), 1);
    view.finishPolygon();
    ASSERT_EQ(completions.size(), 2);
    EXPECT_EQ(completions.last(), expected);
}

TEST_F(PointCloudViewportTest, PolygonRightDragPansWithoutCancelling) {
    const QPolygonF vertices = rectangle(80, 60, 320, 240);
    contour(QPolygonF() << vertices[0] << vertices[1] << vertices[2]);
    drag(QPointF(200, 150), QPointF(220, 160), Qt::RightButton);
    ASSERT_EQ(view.polygon().size(), 3);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(view.polygon()[i].x(), vertices[i].x() + 20, 1e-6);
        EXPECT_NEAR(view.polygon()[i].y(), vertices[i].y() + 10, 1e-6);
    }
    EXPECT_TRUE(view.selectionActive());
    EXPECT_TRUE(completions.isEmpty());
}

TEST_F(PointCloudViewportTest,
       DisplayChangesPreservePointsAndFitIgnoresFilter) {
    const QVector<QVector4D> original = frame.points;
    view.setVisibility({0}, {});
    EXPECT_TRUE(view.visibleIndices().isEmpty());
    view.setView(0);
    view.setPointSize(6);
    frame.rgb.fill(QColor(255, 0, 0), 3);
    view.setColorMode(PointCloudView::ColorMode::Rgb);
    view.fit();
    QApplication::processEvents();
    // fit() frames every source point, not only the filtered ones.
    for (int i = 0; i < frame.points.size(); ++i) {
        const QPointF at = screenOf(i);
        EXPECT_GT(at.x(), 0) << i;
        EXPECT_LT(at.x(), view.width()) << i;
        EXPECT_GT(at.y(), 0) << i;
        EXPECT_LT(at.y(), view.height()) << i;
    }
    EXPECT_TRUE(view.visibleIndices().isEmpty());
    EXPECT_EQ(frame.points, original);
    EXPECT_EQ(view.pointColorAt(1), QColor(255, 0, 0));
}

TEST_F(PointCloudViewportTest, FixedViewLabelSurvivesPanZoomAndClearsOnOrbit) {
    view.setTool(PointCloudView::Browse);
    for (const int preset : {0, 1, 2}) view.setView(preset);
    EXPECT_EQ(views, QStringList({"top", "front", "side"}));
    views.clear();
    for (const Qt::MouseButton button : {Qt::RightButton, Qt::MiddleButton})
        drag(QPointF(120, 140), QPointF(156, 116), button);
    wheel(QPointF(120, 140), 120);
    view.fit();
    EXPECT_TRUE(views.isEmpty());
    press(QPointF(120, 140));
    sendMouse(&view, QEvent::MouseMove, QPointF(120, 140), Qt::NoButton,
              Qt::LeftButton);
    EXPECT_TRUE(views.isEmpty());
    sendMouse(&view, QEvent::MouseMove, QPointF(156, 116), Qt::NoButton,
              Qt::LeftButton);
    EXPECT_EQ(views, QStringList({QString()}));
    view.resetView();
    EXPECT_EQ(views, QStringList({QString(), QString()}));
}

TEST_F(PointCloudViewportTest, FilterChangeCancelsUnfinishedSelection) {
    view.setTool(PointCloudView::Brush);
    view.setBrushSize(20);
    press(screenOf(0));
    EXPECT_TRUE(view.selectionActive());
    // Upstream cancels on every mask write, even one that changes nothing.
    view.setVisibility({}, {});
    EXPECT_FALSE(view.selectionActive());
    EXPECT_TRUE(completions.isEmpty());
    sendMouse(&view, QEvent::MouseButtonRelease, screenOf(0), Qt::LeftButton,
              Qt::NoButton);
    EXPECT_TRUE(completions.isEmpty());
    // A real filter change cancels too, and the stroke does not survive it.
    frame.labels[0] = 4;
    view.setVisibility({}, {});
    press(screenOf(1));
    view.setVisibility({4}, {});
    EXPECT_FALSE(view.selectionActive());
    sendMouse(&view, QEvent::MouseButtonRelease, screenOf(1), Qt::LeftButton,
              Qt::NoButton);
    EXPECT_TRUE(completions.isEmpty());
    EXPECT_EQ(view.visibleIndices(), QVector<int>({1, 2}));
}

TEST_F(PointCloudViewportTest, IndexedDisplayUpdatesPreserveOtherPoints) {
    frame.rgb.fill(QColor(0, 0, 255), 3);
    view.setColorMode(PointCloudView::ColorMode::Rgb);
    const QColor first = view.pointColorAt(0), last = view.pointColorAt(2);
    frame.rgb[1] = QColor(255, 0, 0);
    view.updateColors();
    EXPECT_EQ(view.pointColorAt(0), first);
    EXPECT_EQ(view.pointColorAt(2), last);
    EXPECT_EQ(view.pointColorAt(1), QColor(255, 0, 0));
    frame.labels[1] = 5;
    view.setVisibility({5}, {});
    EXPECT_EQ(view.visibleIndices(), QVector<int>({0, 2}));
    // The plugin has no indexed setter to reject; an out-of-range index reads
    // the neutral colour instead of touching a neighbour.
    EXPECT_EQ(view.pointColorAt(-1), QColor(QStringLiteral("#809bb0")));
    EXPECT_EQ(view.pointColorAt(3), QColor(QStringLiteral("#809bb0")));
    EXPECT_EQ(view.pointColorAt(0), first);
}

TEST_F(PointCloudViewportTest,
       PolygonRequiresValidContourAndExplicitCompletion) {
    const QMatrix4x4 camera = view.camera().matrix(view.size());
    const QPointF center = screenOf(0);
    const QPolygonF vertices = rectangle(center.x() - 6, center.y() - 6,
                                         center.x() + 6, center.y() + 6);
    contour(QPolygonF() << vertices[0] << vertices[1]);
    view.finishPolygon();
    EXPECT_TRUE(view.selectionActive());
    EXPECT_TRUE(completions.isEmpty());
    ASSERT_EQ(errors.size(), 1);
    EXPECT_EQ(errors.first(),
              PointCloudWindow::tr("A polygon needs at least three vertices."));
    contour(QPolygonF() << vertices[2] << vertices[3]);
    view.finishPolygon();
    EXPECT_FALSE(view.selectionActive());
    ASSERT_EQ(completions.size(), 1);
    EXPECT_EQ(completions.first(), QVector<int>({0}));
    EXPECT_EQ(view.camera().matrix(view.size()), camera);
    // An explicit completion with nothing drawn stays silent.
    view.finishPolygon();
    EXPECT_EQ(errors.size(), 1);
    EXPECT_EQ(completions.size(), 1);
}

TEST(PointCloudViewportUnavailableTest, MissingOpenGLReportsAndKeepsTheCloud) {
    PointCloudFrame frame;
    frame.points = {QVector4D(0, 0, 0, .2f), QVector4D(1, 0, 0, .8f),
                    QVector4D(0, 0, 1, .5f)};
    frame.labels.fill(0, 3);
    PointCloudView view;
    QStringList errors;
    int selections = 0;
    view.onSelectionError = [&errors](const QString& message) {
        errors.append(message);
    };
    view.onSelection = [&selections](const QVector<int>&) { ++selections; };
    view.setFrame(&frame);
    view.setThrough(true);
    view.setTool(PointCloudView::Brush);
    // Never shown, so the widget has no GL context: upstream reports the
    // missing renderer and keeps the cloud instead of constructing one.
    ASSERT_FALSE(view.isValid());
    sendMouse(&view, QEvent::MouseButtonPress, QPointF(200, 150),
              Qt::LeftButton, Qt::LeftButton);
    sendMouse(&view, QEvent::MouseButtonRelease, QPointF(200, 150),
              Qt::LeftButton, Qt::NoButton);
    EXPECT_EQ(selections, 0);
    ASSERT_EQ(errors.size(), 1);
    EXPECT_TRUE(errors.first().contains(QStringLiteral("OpenGL")));
    EXPECT_EQ(frame.points.size(), 3);
}

// ---------------------------------------------------------------------------
// Upstream test_ui_details.py: the eight remaining UI contracts.
namespace {

// Records every drawText call a widget render issues, the C++ stand-in for
// upstream's RecordingPainter subclass.
class TextRecordingEngine : public QPaintEngine {
public:
    QStringList texts;
    bool begin(QPaintDevice*) override { return true; }
    bool end() override { return true; }
    void updateState(const QPaintEngineState&) override {}
    void drawPath(const QPainterPath&) override {}
    void drawPoints(const QPointF*, int) override {}
    void drawLines(const QLineF*, int) override {}
    void drawRects(const QRectF*, int) override {}
    void drawEllipse(const QRectF&) override {}
    void drawPolygon(const QPointF*, int, PolygonDrawMode) override {}
    void drawPixmap(const QRectF&, const QPixmap&, const QRectF&) override {}
    void drawTextItem(const QPointF&, const QTextItem& item) override {
        texts.append(item.text());
    }
    void drawTiledPixmap(const QRectF&,
                         const QPixmap&,
                         const QPointF&) override {}
    void drawImage(const QRectF&,
                   const QImage&,
                   const QRectF&,
                   Qt::ImageConversionFlags) override {}
    Type type() const override { return User; }
};

class TextRecordingImage : public QImage {
public:
    explicit TextRecordingImage(const QSize& size)
        : QImage(size, QImage::Format_ARGB32_Premultiplied) {
        fill(Qt::transparent);
    }
    QPaintEngine* paintEngine() const override { return &engine; }
    mutable TextRecordingEngine engine;
};

// QStyledItemDelegate::initStyleOption is protected; upstream calls it freely.
struct DelegateProbe : QStyledItemDelegate {
    using QStyledItemDelegate::initStyleOption;
    explicit DelegateProbe(QObject* parent) : QStyledItemDelegate(parent) {}
};

// Upstream Probe: records the window background at the native Show event.
struct ShowPaletteProbe : QObject {
    QColor windowColor;
    bool sawShow = false;
    bool eventFilter(QObject* object, QEvent* event) override {
        if (event->type() == QEvent::Show) {
            sawShow = true;
            windowColor = static_cast<QWidget*>(object)->palette().color(
                    QPalette::Window);
        }
        return QObject::eventFilter(object, event);
    }
};

// Records the options of every modal file dialog, then rejects it.
struct FileDialogOptionsDriver {
    QTimer timer;
    QVector<QFileDialog::Options> seen;
    explicit FileDialogOptionsDriver(QWidget* parent) {
        timer.setInterval(10);
        QObject::connect(&timer, &QTimer::timeout, parent, [this] {
            for (QWidget* widget : QApplication::topLevelWidgets()) {
                auto* dialog = qobject_cast<QFileDialog*>(widget);
                if (!dialog || !dialog->isVisible()) continue;
                seen.append(dialog->options());
                dialog->reject();
                return;
            }
        });
        timer.start();
    }
    ~FileDialogOptionsDriver() { timer.stop(); }
};

}  // namespace

// Upstream test_segmentation_lock_and_eye_do_not_change_row_selection: the
// row controls act on their own row, never on the current selection, and
// neither schedules an autosave.
TEST_F(PointCloudWorkspaceTest, SegmentationLockAndEyeKeepRowSelection) {
    auto& window = *workspace;
    auto* perspective = dynamic_cast<PointCloudView*>(view);
    ASSERT_TRUE(perspective);
    task->setCurrentIndex(1);
    QApplication::processEvents();
    const QString configPath = temporary.filePath("selection-classes.json");
    QFile configFile(configPath);
    ASSERT_TRUE(configFile.open(QIODevice::WriteOnly));
    configFile.write(R"({"version":1,"classes":[)"
                     R"({"id":0,"name":"Unlabeled","color":"#808080"},)"
                     R"({"id":10,"name":"Car","color":"#6496f5"},)"
                     R"({"id":30,"name":"Person","color":"#f6b26b"}]})");
    configFile.close();
    ASSERT_TRUE(window.loadClassDefinitions(configPath, &error));
    auto* classes = classList();
    ASSERT_TRUE(classes);
    // Points 0..7 become class 10, points 8..9 class 30, as upstream assigns.
    classes->setCurrentRow(classListRow(classes, 10));
    QApplication::processEvents();
    window.applySelection({0, 1, 2, 3, 4, 5, 6, 7});
    classes->setCurrentRow(classListRow(classes, 30));
    QApplication::processEvents();
    window.applySelection({8, 9});
    ASSERT_TRUE(window.saveWork());
    const QByteArray baseline = fileBytes(window.frame().labelPath);
    const int row30 = classListRow(classes, 30);
    classes->setCurrentRow(row30);
    QApplication::processEvents();
    const int row10 = classListRow(classes, 10);
    clickControl(classes, rowControls(classes, row10, false).lock);
    EXPECT_EQ(classes->currentRow(), row30);
    EXPECT_TRUE(classes->item(row10)
                        ->data(PointCloudListWidget::LockedRole)
                        .toBool());
    EXPECT_FALSE(classes->item(row30)
                         ->data(PointCloudListWidget::LockedRole)
                         .toBool());
    clickControl(classes, rowControls(classes, row10, false).eye);
    EXPECT_EQ(classes->currentRow(), row30);
    const QVector<int> hidden = perspective->visibleIndices();
    for (int i = 0; i < 8; ++i) EXPECT_FALSE(hidden.contains(i));
    EXPECT_TRUE(hidden.contains(8) && hidden.contains(9));
    clickControl(classes, rowControls(classes, row10, false).eye);
    EXPECT_EQ(perspective->visibleIndices().size(), 100);
    // Upstream _schedule_autosave.assert_not_called(): the document stays
    // clean and the saved label file is untouched after the autosave delay.
    EXPECT_FALSE(window.dirty());
    testWait(500);
    EXPECT_EQ(fileBytes(window.frame().labelPath), baseline);
}

// Upstream test_header_icons_share_row_columns_even_with_scrollbars: the last
// header buttons sit over the last row control columns at both widths, with
// or without a vertical scrollbar.
TEST_F(PointCloudWorkspaceTest, HeaderIconsShareRowColumnsEvenWithScrollbars) {
    auto& window = *workspace;
    QJsonArray entries;
    entries.append(
            QJsonObject{{QStringLiteral("id"), 0},
                        {QStringLiteral("name"), QStringLiteral("Unlabeled")},
                        {QStringLiteral("color"), QStringLiteral("#808080")}});
    QJsonArray detectionEntries;
    for (int id = 40; id < 120; ++id) {
        const QJsonObject entry{
                {QStringLiteral("id"), id},
                {QStringLiteral("name"), QStringLiteral("Class %1").arg(id)},
                {QStringLiteral("color"), QStringLiteral("#6496F5")}};
        entries.append(entry);
        detectionEntries.append(entry);
    }
    const QString configPath = temporary.filePath("scroll-classes.json");
    QFile configFile(configPath);
    ASSERT_TRUE(configFile.open(QIODevice::WriteOnly));
    configFile.write(
            QJsonDocument(QJsonObject{{QStringLiteral("version"), 1},
                                      {QStringLiteral("detection"),
                                       QJsonObject{{QStringLiteral("classes"),
                                                    detectionEntries}}},
                                      {QStringLiteral("segmentation"),
                                       QJsonObject{{QStringLiteral("classes"),
                                                    entries}}}})
                    .toJson());
    configFile.close();
    ASSERT_TRUE(window.loadClassDefinitions(configPath, &error));
    auto* instances = window.findChild<QListWidget*>("pointcloudInstanceList");
    ASSERT_TRUE(instances && objects);
    for (int tab : {1, 0}) {
        task->setCurrentIndex(tab);
        QApplication::processEvents();
        const QVector<QListWidget*> listings =
                tab == 1 ? QVector<QListWidget*>{classList(), instances}
                         : QVector<QListWidget*>{classList(), objects};
        for (auto* listing : listings)
            if (!listing->count()) listing->addItem(QStringLiteral("Example"));
        for (int width : {1050, 1450}) {
            window.resize(width, 800);
            testWait(20);
            for (auto* listing : listings) {
                const bool allowRemove = listing != classList();
                const RowControls controls =
                        rowControls(listing, 0, allowRemove);
                QVector<int> row;
                for (const QRect& rect :
                     allowRemove ? QVector<QRect>{controls.lock, controls.eye,
                                                  controls.remove}
                                 : QVector<QRect>{controls.lock, controls.eye})
                    row.append(listing->viewport()
                                       ->mapToGlobal(rect.center())
                                       .x());
                auto buttons =
                        listing->parentWidget()->findChildren<QToolButton*>();
                std::sort(buttons.begin(), buttons.end(),
                          [](const QToolButton* a, const QToolButton* b) {
                              return a->mapToGlobal(QPoint()).x() <
                                     b->mapToGlobal(QPoint()).x();
                          });
                ASSERT_GE(buttons.size(), 2);
                QVector<int> header;
                for (auto* button : buttons) {
                    header.append(
                            button->mapToGlobal(button->rect().center()).x());
                    EXPECT_EQ(button->size(), QSize(24, 24));
                    EXPECT_EQ(button->iconSize(), QSize(16, 16));
                }
                EXPECT_NEAR(header.last(), row.last(), 1)
                        << listing->objectName().toStdString() << " width "
                        << width;
                EXPECT_NEAR(header[header.size() - 2], row[row.size() - 2], 1)
                        << listing->objectName().toStdString() << " width "
                        << width;
            }
        }
    }
}

// Upstream test_file_checkbox_aligns_with_panel_toggle: the frame result
// checkbox center sits under the panel toggle button center.
TEST_F(PointCloudWorkspaceTest, FileCheckboxAlignsWithPanelToggle) {
    auto* files = workspace->findChild<QListWidget*>("FileList");
    ASSERT_TRUE(files && files->count());
    auto* item = files->item(0);
    QStyleOptionViewItem option;
    option.initFrom(files);
    DelegateProbe delegate(files);
    delegate.initStyleOption(&option,
                             files->model()->index(files->row(item), 0));
    option.rect = files->visualItemRect(item);
    const QRect rect = files->style()->subElementRect(
            QStyle::SE_ItemViewItemCheckIndicator, &option, files);
    const int checkbox =
            files->viewport()
                    ->mapToGlobal(rect.adjusted(2, 0, 0, 0).center())
                    .x();
    auto* button = files->parentWidget()->findChild<QToolButton*>();
    ASSERT_TRUE(button);
    const int toggle = button->mapToGlobal(button->rect().center()).x();
    EXPECT_NEAR(checkbox, toggle, 1);
}

// Upstream test_resize_handle_hover_matches_hit_and_clears_after_drag: hover
// follows the hit handle, paints it white, starts the matching resize signs,
// and clears on cancel, commit and leave; a locked box offers no handle.
TEST(PointCloudUiDetails, ResizeHandleHoverMatchesHitAndClearsAfterDrag) {
    constexpr int kSigns[8][2] = {{-1, -1}, {0, -1}, {1, -1}, {1, 0},
                                  {1, 1},   {0, 1},  {-1, 1}, {-1, 0}};
    for (const auto axes : {std::pair<int, int>{0, 1}, {0, 2}, {1, 2}}) {
        PointCloudCuboid seed;
        seed.id = 1;
        seed.size = {{4, 2, 1}};
        PointCloudFrame frame;
        frame.path = "hover.bin";
        frame.points.append(QVector4D(0, 0, 0, 1));
        frame.cuboids.append(seed);
        PointCloudDocument document;
        document.setFrame(frame);
        PointCloudCuboidView view(axes.first, axes.second, "hover");
        view.resize(600, 400);
        view.setDocument(&document, seed.id);
        view.focusCuboid();
        int commits = 0;
        view.onEdited = [&](const PointCloudCuboid& box) {
            ++commits;
            document.setCuboid(box);
            view.setDocument(&document, seed.id);
        };
        const auto render = [&] {
            QImage image(view.size(), QImage::Format_ARGB32_Premultiplied);
            image.fill(Qt::transparent);
            view.render(&image);
            return image;
        };
        const QImage normal = render();
        for (int i = 0; i < 8; ++i) {
            const QPointF point = view.handlePosition(i);
            sendMouse(&view, QEvent::MouseMove, point, Qt::NoButton,
                      Qt::NoButton);
            EXPECT_EQ(view.hoverHandle(), i);
            EXPECT_NE(view.cursor().shape(), Qt::ArrowCursor);
            const QPoint pixel = point.toPoint();
            EXPECT_NE(normal.pixelColor(pixel), QColor("#ffffff"));
            EXPECT_EQ(render().pixelColor(pixel), QColor("#ffffff"));
            sendMouse(&view, QEvent::MouseButtonPress, point, Qt::LeftButton,
                      Qt::LeftButton);
            EXPECT_TRUE(view.dragging());
            EXPECT_EQ(view.dragSigns()[axes.first], kSigns[i][0]);
            EXPECT_EQ(view.dragSigns()[axes.second], kSigns[i][1]);
            EXPECT_EQ(view.dragSigns()[3 - axes.first - axes.second], 0);
            escape(&view);
            EXPECT_EQ(view.hoverHandle(), -1);
            EXPECT_FALSE(view.dragging());
        }
        // Every cancelled gesture left the document untouched.
        EXPECT_EQ(commits, 0);
        ASSERT_EQ(document.frame().cuboids.size(), 1);
        EXPECT_EQ(document.frame().cuboids.first().size, seed.size);
        // A committed drag clears the hover; a later hover clears on leave.
        QPointF point = view.handlePosition(0);
        sendMouse(&view, QEvent::MouseButtonPress, point, Qt::LeftButton,
                  Qt::LeftButton);
        sendMouse(&view, QEvent::MouseMove, point + QPointF(12, 8),
                  Qt::NoButton, Qt::LeftButton);
        EXPECT_EQ(view.hoverHandle(), 0);
        EXPECT_EQ(commits, 0);
        sendMouse(&view, QEvent::MouseButtonRelease, point + QPointF(12, 8),
                  Qt::LeftButton, Qt::NoButton);
        EXPECT_EQ(view.hoverHandle(), -1);
        EXPECT_EQ(commits, 1);
        point = view.handlePosition(0);
        sendMouse(&view, QEvent::MouseMove, point, Qt::NoButton, Qt::NoButton);
        EXPECT_NE(view.hoverHandle(), -1);
        QEvent leave(QEvent::Leave);
        QApplication::sendEvent(&view, &leave);
        EXPECT_EQ(view.hoverHandle(), -1);
        // A locked box offers no handle and keeps the arrow cursor.
        seed.locked = true;
        ASSERT_TRUE(document.setCuboid(seed));
        view.setDocument(&document, seed.id);
        sendMouse(&view, QEvent::MouseMove, view.handlePosition(0),
                  Qt::NoButton, Qt::NoButton);
        EXPECT_EQ(view.hoverHandle(), -1);
        EXPECT_EQ(view.cursor().shape(), Qt::ArrowCursor);
    }
}

// Upstream test_subviews_only_draw_view_titles: the "#id" label belongs to
// the main 3D viewport; the orthographic views draw title and extents only.
TEST(PointCloudUiDetails, SubviewsOnlyDrawViewTitles) {
    PointCloudCuboid seed;
    seed.id = 1;
    seed.classId = 1;
    seed.size = {{4, 2, 1}};
    PointCloudFrame frame;
    frame.path = "titles.bin";
    for (const auto& corner : seed.corners())
        frame.points.append(QVector4D(float(corner[0]), float(corner[1]),
                                      float(corner[2]), .5f));
    frame.labels.fill(0, frame.points.size());
    frame.cuboids.append(seed);
    PointCloudDocument document;
    document.setFrame(frame);
    for (const auto axes : {std::pair<int, int>{0, 1}, {0, 2}, {1, 2}}) {
        PointCloudCuboidView side(axes.first, axes.second, "Subview");
        side.resize(480, 360);
        TextRecordingImage empty(side.size());
        side.render(&empty);
        EXPECT_TRUE(empty.engine.texts.contains(QStringLiteral(
                "Open a BIN, PLY, or PCD point cloud to begin.")));
        PointCloudDocument emptyDocument;
        side.setDocument(&emptyDocument, 0);
        TextRecordingImage emptyFrame(side.size());
        side.render(&emptyFrame);
        EXPECT_TRUE(emptyFrame.engine.texts.contains(QStringLiteral(
                "Open a BIN, PLY, or PCD point cloud to begin.")));
        side.setDocument(&document, seed.id);
        side.focusCuboid();
        TextRecordingImage image(side.size());
        side.render(&image);
        EXPECT_TRUE(image.engine.texts.contains(QStringLiteral("Subview")));
        for (const QString& text : image.engine.texts)
            EXPECT_FALSE(text.startsWith(QLatin1Char('#')))
                    << text.toStdString();
    }
    // The main viewport keeps the class-colored label above the box top; it
    // disappears together with the hidden box (pixel proxy for the GL text).
    PointCloudView main;
    main.detection = true;
    main.classNames.insert(1, QStringLiteral("Car"));
    main.setSemanticColors({{1, QColor("#d92dbb")}});
    main.resize(640, 480);
    main.setFrame(&frame);
    main.show();
    testWait(100);
    main.fit();
    QApplication::processEvents();
    const auto countLabelPixels = [&](const QImage& image) {
        double top = std::numeric_limits<double>::infinity();
        for (const auto& corner : seed.corners())
            top = std::min(
                    top,
                    perspectiveProject(main.camera(), main.size(), corner).y());
        const int limit = int((top - 3) * main.devicePixelRatioF());
        int count = 0;
        for (int y = 0; y < std::min(limit, image.height()); ++y)
            for (int x = 0; x < image.width(); ++x) {
                const QColor c = image.pixelColor(x, y);
                count += c.red() > 100 && c.red() > c.green() + 40 &&
                         c.blue() > c.green() + 40;
            }
        return count;
    };
    const QImage before = main.grabFramebuffer();
    ASSERT_FALSE(before.isNull());
    EXPECT_GT(countLabelPixels(before), 0);
    main.hiddenCuboids.insert(seed.id);
    main.update();
    QApplication::processEvents();
    EXPECT_EQ(countLabelPixels(main.grabFramebuffer()), 0);
}

// Upstream test_draw_cuboid_icon_is_distinct_from_view_icons.
TEST(PointCloudUiDetails, DrawCuboidIconIsDistinctFromViewIcons) {
    const QImage icon = pointCloudIcon(QStringLiteral("draw-cuboid"),
                                       QColor("#000000"), QColor("#0071E3"))
                                .pixmap(32, 32)
                                .toImage();
    ASSERT_FALSE(icon.isNull());
    for (const auto* name : {"top", "front", "side"}) {
        const QImage view = pointCloudIcon(QString::fromLatin1(name),
                                           QColor("#000000"), QColor("#0071E3"))
                                    .pixmap(32, 32)
                                    .toImage();
        EXPECT_NE(icon, view) << name;
    }
}

// Upstream test_workspace_prepares_gl_before_native_show: the workspace maps
// with the theme background already set and shows a linked point renderer.
// Qt5 cannot render a hidden QOpenGLWidget offscreen (the throwaway context
// leaves stale GL pointers that crash the real initializeGL), so readiness is
// asserted once the show sequence has run rather than at the Show event.
TEST(PointCloudUiDetails, WorkspaceShowsReadyRendererAndThemeBackground) {
    PointCloudWindow window;
    auto* view = dynamic_cast<PointCloudView*>(findPointCloudView(&window));
    ASSERT_TRUE(view);
    ShowPaletteProbe probe;
    window.installEventFilter(&probe);
    window.show();
    QApplication::processEvents();
    testWait(50);
    ASSERT_TRUE(probe.sawShow);
    const QColor background =
            pointCloudThemeColor("background", pointCloudDarkTheme(&window));
    EXPECT_EQ(probe.windowColor, background);
    EXPECT_EQ(window.palette().color(QPalette::Window), background);
    EXPECT_TRUE(view->rendererReady());
}

// Upstream test_file_and_folder_choosers_use_qt_without_shell_icon_lookup:
// every point cloud file chooser disables the native dialog and the shell
// directory icon lookup.
TEST_F(PointCloudWorkspaceTest,
       FileAndFolderChoosersUseQtWithoutShellIconLookup) {
    auto& window = *workspace;
    FileDialogOptionsDriver driver(&window);
    window.changeOutputDirectory();
    EXPECT_TRUE(triggerText(&window, "Save as"));
    testWait(50);
    ASSERT_EQ(driver.seen.size(), 2);
    for (const auto options : driver.seen) {
        EXPECT_TRUE(options.testFlag(QFileDialog::DontUseNativeDialog));
        EXPECT_TRUE(options.testFlag(QFileDialog::DontUseCustomDirectoryIcons));
    }
}

namespace {
// Upstream test_detection_panel.py panel fixture: two detection classes and
// three cuboids, two of class 10 and one of class 30, on a 100-point frame.
class PointCloudDetectionPanelTest : public ::testing::Test {
protected:
    QTemporaryDir temporary;
    std::unique_ptr<PointCloudWindow> workspace;
    QString path, error;
    QTabWidget* tabs = nullptr;
    PointCloudListWidget* labels = nullptr;
    PointCloudListWidget* objects = nullptr;
    PointCloudView* view = nullptr;
    void SetUp() override {
        ASSERT_TRUE(temporary.isValid());
        QCoreApplication::setOrganizationName("qAnyLabelingTests");
        QCoreApplication::setApplicationName("PointCloudDetectionPanel");
        QSettings::setDefaultFormat(QSettings::IniFormat);
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                           temporary.path());
        QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                           temporary.path());
        QByteArray data;
        for (int i = 0; i < 100; ++i) {
            for (float value :
                 {float(i % 10) - 5, float(i / 10) - 5, 0.0f, 0.5f}) {
                quint32 bits;
                std::memcpy(&bits, &value, 4);
                char raw[4];
                qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(raw));
                data.append(raw, 4);
            }
        }
        path = temporary.filePath("panel.bin");
        QFile file(path);
        ASSERT_TRUE(file.open(QIODevice::WriteOnly));
        ASSERT_TRUE(file.write(data) == data.size());
        file.close();
        QVector<PointCloudCuboid> boxes(3);
        boxes[0].id = 1;
        boxes[0].classId = 10;
        boxes[0].size = {{4, 2, 1}};
        boxes[1].id = 2;
        boxes[1].classId = 10;
        boxes[1].center = {{5, 0, 0}};
        boxes[1].size = {{4, 2, 1}};
        boxes[2].id = 3;
        boxes[2].classId = 30;
        boxes[2].center = {{0, 5, 0}};
        boxes[2].size = {{1, 1, 2}};
        ASSERT_TRUE(savePointCloudCuboids(
                temporary.filePath("panel.cuboids.json"), path, boxes, &error))
                << error.toStdString();
        const auto entry = [](int id, const char* name, const char* color) {
            return QJsonObject{{QStringLiteral("id"), id},
                               {QStringLiteral("name"), QLatin1String(name)},
                               {QStringLiteral("color"), QLatin1String(color)}};
        };
        const QJsonArray detection{entry(10, "Car", "#1E90FF"),
                                   entry(30, "Person", "#FF1E1E")};
        const QJsonArray segmentation{entry(0, "Unlabeled", "#808080"),
                                      entry(10, "Car", "#1E90FF"),
                                      entry(30, "Person", "#FF1E1E")};
        const QString classesPath = temporary.filePath("panel-classes.json");
        QFile classesFile(classesPath);
        ASSERT_TRUE(classesFile.open(QIODevice::WriteOnly));
        const QJsonObject root{
                {QStringLiteral("version"), 1},
                {QStringLiteral("detection"),
                 QJsonObject{{QStringLiteral("classes"), detection}}},
                {QStringLiteral("segmentation"),
                 QJsonObject{{QStringLiteral("classes"), segmentation}}}};
        ASSERT_TRUE(classesFile.write(QJsonDocument(root).toJson()) > 0);
        classesFile.close();
        workspace = std::make_unique<PointCloudWindow>();
        workspace->show();
        ASSERT_TRUE(workspace->openFile(path));
        ASSERT_TRUE(workspace->loadClassDefinitions(classesPath, &error))
                << error.toStdString();
        workspace->resize(1280, 800);
        QApplication::processEvents();
        tabs = workspace->findChild<QTabWidget*>("pointcloudTabs");
        labels = workspace->findChild<PointCloudListWidget*>("pointcloudList");
        objects = workspace->findChild<PointCloudListWidget*>(
                "PointCloudCuboids");
        view = dynamic_cast<PointCloudView*>(
                findPointCloudView(workspace.get()));
        ASSERT_TRUE(tabs && labels && objects && view);
        ASSERT_EQ(objects->count(), 3);
        ASSERT_EQ(labels->count(), 2);
    }
    int objectRow(int id) const { return classListRow(objects, id); }
    int labelRow(int id) const { return classListRow(labels, id); }
    QVector<bool> lockedFlags() const {
        QVector<bool> flags;
        for (const auto& box : workspace->frame().cuboids)
            flags.append(box.locked);
        return flags;
    }
    QAction* actionByText(const QString& text) const {
        for (auto* action : workspace->findChildren<QAction*>())
            if (action->text() == text) return action;
        return nullptr;
    }
    bool undoEnabled() const {
        auto* undo = actionByText(QStringLiteral("Undo"));
        return undo && undo->isEnabled();
    }
    void undo() {
        ASSERT_TRUE(triggerText(workspace.get(), QStringLiteral("Undo")));
        QApplication::processEvents();
    }
    // The three-view toggle is the panel-header button of the center toolbar.
    QToolButton* viewsButton() const {
        for (auto* button : workspace->findChildren<QToolButton*>())
            if (button->toolTip().contains(QStringLiteral("three views")))
                return button;
        return nullptr;
    }
    QVector<QColor> pointColors() const {
        QVector<QColor> colors;
        for (int i = 0; i < workspace->frame().points.size(); ++i)
            colors.append(view->pointColorAt(i));
        return colors;
    }
};
}  // namespace

// Upstream test_task_panel_layout_and_counts: the detection page shows the
// counted headings, four header tool buttons in the upstream order, the draw
// action and the point-color mode, with the segmentation tools disabled.
TEST_F(PointCloudDetectionPanelTest, CreationStartsAtCurrentPointer) {
    workspace->resize(1200, 900);
    workspace->show();
    QApplication::processEvents();
    QCursor::setPos(view->mapToGlobal(view->rect().center()));
    QApplication::processEvents();
    ASSERT_TRUE(triggerAction(workspace.get(), "CuboidDraw"));
    ASSERT_NE(view->creationPreview(), nullptr);
    EXPECT_EQ(workspace->frame().cuboids.size(), 3);
    ASSERT_TRUE(triggerAction(workspace.get(), "CuboidDraw"));
    EXPECT_EQ(view->creationPreview(), nullptr);
    EXPECT_EQ(workspace->frame().cuboids.size(), 3);
}

TEST_F(PointCloudDetectionPanelTest, DeleteUnselectedKeepsSelectionAndCount) {
    objects->setCurrentRow(objectRow(3));
    QApplication::processEvents();
    clickControl(objects, rowControls(objects, objectRow(1), true).remove);
    ASSERT_EQ(objects->count(), 2);
    ASSERT_TRUE(workspace->selectedCuboid());
    EXPECT_EQ(workspace->selectedCuboid()->id, 3);
    undo();
    ASSERT_EQ(objects->count(), 3);
    clickControl(objects, rowControls(objects, objectRow(3), true).remove);
    EXPECT_EQ(objects->count(), 2);
    EXPECT_FALSE(workspace->selectedCuboid());
}

TEST_F(PointCloudDetectionPanelTest, TaskPanelLayoutAndCounts) {
    auto& window = *workspace;
    ASSERT_EQ(tabs->count(), 2);
    EXPECT_EQ(tabs->tabText(0), QStringLiteral("Det"));
    EXPECT_EQ(tabs->tabText(1), QStringLiteral("Seg"));
    EXPECT_EQ(tabs->currentIndex(), 0);
    EXPECT_EQ(tabs->tabToolTip(0), QStringLiteral("Detection"));
    EXPECT_EQ(tabs->tabToolTip(1), QStringLiteral("Segmentation"));
    QStringList headings;
    for (auto* heading : window.findChildren<QLabel*>("pointcloudSectionTitle"))
        headings.append(heading->text());
    EXPECT_TRUE(headings.contains(QStringLiteral("Labels (2)")))
            << headings.join(", ").toStdString();
    EXPECT_TRUE(headings.contains(QStringLiteral("Objects (3)")))
            << headings.join(", ").toStdString();
    QWidget* page = tabs->widget(0);
    ASSERT_TRUE(page);
    EXPECT_TRUE(page->findChildren<QPushButton*>().isEmpty());
    QStringList titles;
    for (auto* button : page->findChildren<QToolButton*>())
        if (button->defaultAction())
            titles.append(button->defaultAction()->text());
    EXPECT_EQ(titles, QStringList({QStringLiteral("Lock all classes"),
                                   QStringLiteral("Toggle all classes"),
                                   QStringLiteral("Lock all objects"),
                                   QStringLiteral("Toggle all objects")}))
            << titles.join(", ").toStdString();
    auto* draw = window.findChild<QAction*>("CuboidDraw");
    ASSERT_TRUE(draw);
    EXPECT_TRUE(draw->isVisible());
    auto* colorMode = window.findChild<QComboBox*>("PointCloudColorMode");
    ASSERT_TRUE(colorMode);
    EXPECT_EQ(colorMode->currentIndex(), 2);
    auto* brush = window.findChild<QAction*>("PointCloudToolBrush");
    ASSERT_TRUE(brush);
    EXPECT_FALSE(brush->isEnabled());
    auto* toolbar = window.findChild<QFrame*>("pointcloudViewTools");
    ASSERT_TRUE(toolbar);
    for (auto* button : toolbar->findChildren<QToolButton*>())
        if (button->defaultAction())
            EXPECT_EQ(button->isVisible(), button->defaultAction()->isVisible())
                    << button->defaultAction()->text().toStdString();
}

// Upstream test_switching_tasks_restores_segmentation_filters_and_tools: the
// segmentation filters, tool and color mode come back on the next visit, the
// detection visit restores every point and the box selection, and neither
// visit edits the document.
TEST_F(PointCloudDetectionPanelTest,
       SwitchingTasksRestoresSegmentationFiltersAndTools) {
    auto& window = *workspace;
    objects->setCurrentRow(objectRow(1));
    QApplication::processEvents();
    const auto originalBoxes = window.frame().cuboids;
    tabs->setCurrentIndex(1);
    QApplication::processEvents();
    labels->setCurrentRow(labelRow(10));
    QApplication::processEvents();
    window.applySelection({0, 1});
    QApplication::processEvents();
    ASSERT_EQ(window.frame().labels[0], 10u);
    auto* draw = window.findChild<QAction*>("CuboidDraw");
    auto* orthographic =
            window.findChild<QSplitter*>("PointCloudOrthographicViews");
    ASSERT_TRUE(draw && orthographic);
    EXPECT_FALSE(draw->isVisible());
    EXPECT_TRUE(orthographic->isHidden());
    // Upstream: the segmentation visit draws no cuboid in the main view.
    EXPECT_FALSE(view->detection);
    auto* views = viewsButton();
    ASSERT_TRUE(views);
    EXPECT_FALSE(views->isVisible());
    labels->item(labelRow(10))->setCheckState(Qt::Unchecked);
    QApplication::processEvents();
    ASSERT_TRUE(triggerAction(&window, "PointCloudToolBrush"));
    auto* colorMode = window.findChild<QComboBox*>("PointCloudColorMode");
    ASSERT_TRUE(colorMode);
    colorMode->setCurrentIndex(3);
    QApplication::processEvents();
    const QVector<int> visible = view->visibleIndices();
    const QVector<QColor> colors = pointColors();
    const QVector<quint32> labelsBefore = window.frame().labels;
    const bool undoBefore = undoEnabled();
    ASSERT_LT(visible.size(), 100);
    tabs->setCurrentIndex(0);
    QApplication::processEvents();
    EXPECT_EQ(view->visibleIndices().size(), 100);
    EXPECT_EQ(view->tool(), PointCloudView::Browse);
    EXPECT_EQ(colorMode->currentIndex(), 2);
    EXPECT_TRUE(view->detection);
    // Upstream: the detection visit leaves every point at its original color.
    for (const QColor& color : pointColors())
        EXPECT_EQ(color, QColor(Qt::white));
    EXPECT_EQ(objects->count(), 3);
    ASSERT_TRUE(window.selectedCuboid());
    EXPECT_EQ(window.selectedCuboid()->id, 1);
    for (auto* action : window.findChildren<QAction*>())
        if (action->objectName().startsWith("PointCloudOperation"))
            EXPECT_FALSE(action->isEnabled()) << action->text().toStdString();
    // Upstream: a detection selection never paints points.
    window.applySelection({2});
    QApplication::processEvents();
    EXPECT_EQ(window.frame().labels, labelsBefore);
    tabs->setCurrentIndex(1);
    QApplication::processEvents();
    EXPECT_EQ(view->visibleIndices(), visible);
    EXPECT_EQ(pointColors(), colors);
    EXPECT_EQ(view->tool(), PointCloudView::Brush);
    EXPECT_EQ(colorMode->currentIndex(), 3);
    EXPECT_EQ(window.frame().cuboids, originalBoxes);
    EXPECT_EQ(undoEnabled(), undoBefore);
}

// Upstream
// test_task_switch_preserves_three_view_visibility_and_exits_fullscreen: the
// hidden three-view pane stays hidden across a task switch, and an expanded
// view leaves the fullscreen layout while the pane keeps its state.
TEST_F(PointCloudDetectionPanelTest,
       TaskSwitchPreservesThreeViewVisibilityAndExitsFullscreen) {
    auto* orthographic =
            workspace->findChild<QSplitter*>("PointCloudOrthographicViews");
    auto* views = viewsButton();
    ASSERT_TRUE(orthographic && views);
    const auto sides = sideViews(workspace.get());
    ASSERT_EQ(sides.size(), 3);
    views->click();
    QApplication::processEvents();
    ASSERT_TRUE(orthographic->isHidden());
    tabs->setCurrentIndex(1);
    tabs->setCurrentIndex(0);
    QApplication::processEvents();
    EXPECT_TRUE(orthographic->isHidden());
    views->click();
    QApplication::processEvents();
    ASSERT_FALSE(orthographic->isHidden());
    ASSERT_TRUE(sides[1]->onExpandRequested);
    sides[1]->onExpandRequested();
    QApplication::processEvents();
    tabs->setCurrentIndex(1);
    QApplication::processEvents();
    EXPECT_FALSE(sides[0]->isHidden());
    EXPECT_TRUE(orthographic->isHidden());
    tabs->setCurrentIndex(0);
    QApplication::processEvents();
    EXPECT_FALSE(orthographic->isHidden());
    for (auto* side : sides) EXPECT_FALSE(side->isHidden());
}

// Upstream test_hover_lock_changes_only_target_and_preserves_selection: the
// row lock touches its own box only, keeps the selection, is one undo step,
// and blocks the remove/delete/fit edits until it is released.
TEST_F(PointCloudDetectionPanelTest,
       HoverLockChangesOnlyTargetAndPreservesSelection) {
    auto& window = *workspace;
    objects->setCurrentRow(objectRow(3));
    QApplication::processEvents();
    ASSERT_FALSE(undoEnabled());
    clickControl(objects, rowControls(objects, objectRow(1), true).lock);
    EXPECT_EQ(lockedFlags(), QVector<bool>({true, false, false}));
    ASSERT_TRUE(window.selectedCuboid());
    EXPECT_EQ(window.selectedCuboid()->id, 3);
    EXPECT_TRUE(undoEnabled());
    EXPECT_FALSE(objects->item(objectRow(1))
                         ->data(PointCloudListWidget::RemovableRole)
                         .toBool());
    clickControl(objects, rowControls(objects, objectRow(1), true).remove);
    EXPECT_EQ(objects->count(), 3);
    objects->setCurrentRow(objectRow(1));
    QApplication::processEvents();
    ASSERT_TRUE(window.selectedCuboid());
    const PointCloudCuboid before = *window.selectedCuboid();
    EXPECT_TRUE(triggerAction(&window, "CuboidDelete"));
    EXPECT_TRUE(triggerAction(&window, "CuboidFit"));
    ASSERT_TRUE(window.selectedCuboid());
    EXPECT_EQ(*window.selectedCuboid(), before);
    // Upstream model.set_cuboid refuses an edit of a locked box.
    PointCloudDocument document;
    PointCloudFrame frame;
    frame.cuboids = {before};
    document.setFrame(frame);
    PointCloudCuboid moved = before;
    moved.center = {{9, 9, 9}};
    QString refusal;
    EXPECT_FALSE(document.setCuboid(moved, &refusal));
    EXPECT_TRUE(refusal.contains(QStringLiteral("Unlock")))
            << refusal.toStdString();
    clickControl(objects, rowControls(objects, objectRow(1), true).lock);
    ASSERT_TRUE(window.selectedCuboid());
    EXPECT_FALSE(window.selectedCuboid()->locked);
}

// Upstream test_label_lock_and_global_lock_are_single_undo_steps: a class lock
// and the global lock each collapse into one undo step, and the global action
// flips its own text.
TEST_F(PointCloudDetectionPanelTest, LabelLockAndGlobalLockAreSingleUndoSteps) {
    ASSERT_FALSE(undoEnabled());
    clickControl(labels, rowControls(labels, labelRow(10), false).lock);
    EXPECT_EQ(lockedFlags(), QVector<bool>({true, true, false}));
    EXPECT_TRUE(undoEnabled());
    EXPECT_TRUE(labels->item(labelRow(10))
                        ->data(PointCloudListWidget::LockedRole)
                        .toBool());
    undo();
    EXPECT_EQ(lockedFlags(), QVector<bool>({false, false, false}));
    EXPECT_FALSE(undoEnabled());
    auto* lockAll = actionByText(QStringLiteral("Lock all objects"));
    ASSERT_TRUE(lockAll);
    lockAll->trigger();
    QApplication::processEvents();
    EXPECT_EQ(lockedFlags(), QVector<bool>({true, true, true}));
    EXPECT_EQ(lockAll->text(), QStringLiteral("Unlock all objects"));
    EXPECT_TRUE(undoEnabled());
    lockAll->trigger();
    QApplication::processEvents();
    EXPECT_EQ(lockedFlags(), QVector<bool>({false, false, false}));
    undo();
    EXPECT_EQ(lockedFlags(), QVector<bool>({true, true, true}));
}

// Upstream test_row_controls_cancel_when_released_elsewhere: a row control
// acts only when the release lands on the same control of the same row.
TEST_F(PointCloudDetectionPanelTest, RowControlsCancelWhenReleasedElsewhere) {
    const QRect lock = rowControls(objects, objectRow(1), true).lock;
    QMouseEvent press(QEvent::MouseButtonPress, lock.center(), Qt::LeftButton,
                      Qt::LeftButton, Qt::NoModifier);
    QMouseEvent release(QEvent::MouseButtonRelease, QPoint(12, 100),
                        Qt::LeftButton, Qt::NoButton, Qt::NoModifier);
    QApplication::sendEvent(objects->viewport(), &press);
    QApplication::sendEvent(objects->viewport(), &release);
    QApplication::processEvents();
    EXPECT_EQ(lockedFlags(), QVector<bool>({false, false, false}));
}

namespace {
class PointCloudCameraControlsTest : public PointCloudDetectionPanelTest {
protected:
    QVariantAnimation* animation() const {
        return view->findChild<QVariantAnimation*>(
                "CuboidPerspectiveFocusAnimation");
    }
    void finish() { animation()->setCurrentTime(animation()->duration()); }
    QToolButton* cameraButton(const QString& key) const {
        const QKeySequence shortcut((key.size() == 1 ? "Alt+" : "Shift+") +
                                    key);
        for (auto* button :
             view->findChildren<QToolButton*>("pointcloudCameraButton"))
            if (button->defaultAction()->shortcut() == shortcut) return button;
        return nullptr;
    }
    QToolButton* controlsToggle() const {
        for (auto* button : workspace->findChildren<QToolButton*>())
            if (button->property("cameraControls").toBool() &&
                button->defaultAction()->isCheckable() &&
                button->toolTip().contains("camera controls"))
                return button;
        return nullptr;
    }
};
}  // namespace

// Upstream test_camera_controls.py: buttons and real shortcuts from every
// viewport animate the main camera without editing annotations or side views.
TEST_F(PointCloudCameraControlsTest, ButtonsAndShortcutsAnimateOnlyMainCamera) {
    ASSERT_TRUE(animation() && controlsToggle());
    controlsToggle()->click();
    const auto boxes = workspace->frame().cuboids;
    const auto annotations = workspace->frame().labels;
    const bool undoBefore = undoEnabled();
    const auto sides = sideViews(workspace.get());
    ASSERT_EQ(sides.size(), 3);
    QVector<QWidget*> sources{view};
    for (auto* side : sides) sources.append(side);
    const QStringList keys{"U", "I",  "O",    "J",    "K",
                           "L", "Up", "Left", "Down", "Right"};
    for (auto* source : sources)
        for (const auto& key : keys)
            for (bool button : {true, false}) {
                SCOPED_TRACE(key.toStdString() +
                             (button ? " button" : " shortcut"));
                workspace->activateWindow();
                source->setFocus();
                QApplication::processEvents();
                view->resetView();
                const auto start = view->camera();
                const auto matrix = start.matrix(view->size());
                QVector<QPointF> sideScreens;
                for (auto* side : sides)
                    sideScreens.append(side->project({{1, 2, 3}}));
                auto expectedCenter = start.center;
                double expectedScale = start.scale, expectedYaw = start.yaw,
                       expectedPitch = start.pitch;
                if (key == "I" || key == "K")
                    expectedScale = std::clamp(
                            start.scale +
                                    (key == "I" ? -5 : 5) *
                                            PointCloudViewTransform::tangent(),
                            start.minimumScale, start.maximumScale);
                else if (key == "Left" || key == "Right")
                    expectedYaw += key == "Left" ? -20 : 20;
                else if (key == "Up" || key == "Down")
                    expectedPitch += key == "Up" ? 10 : -10;
                else {
                    const int axis = key == "U" || key == "O" ? 1 : 0;
                    const double step = key == "U" || key == "J" ? -2 : 2;
                    for (int i = 0; i < 3; ++i)
                        expectedCenter[i] += start.basis()[axis][i] * step;
                }
                if (button) {
                    ASSERT_TRUE(cameraButton(key));
                    cameraButton(key)->click();
                } else {
                    QTest::keySequence(
                            source,
                            cameraButton(key)->defaultAction()->shortcut());
                }
                ASSERT_EQ(animation()->state(), QAbstractAnimation::Running);
                EXPECT_EQ(view->camera().matrix(view->size()), matrix);
                animation()->setCurrentTime(150);
                EXPECT_NE(view->camera().matrix(view->size()), matrix);
                finish();
                for (int i = 0; i < 3; ++i)
                    EXPECT_NEAR(view->camera().center[i], expectedCenter[i],
                                1e-8);
                EXPECT_NEAR(view->camera().scale, expectedScale, 1e-8);
                EXPECT_DOUBLE_EQ(view->camera().yaw, expectedYaw);
                EXPECT_DOUBLE_EQ(view->camera().pitch, expectedPitch);
                EXPECT_EQ(workspace->frame().cuboids, boxes);
                EXPECT_EQ(workspace->frame().labels, annotations);
                EXPECT_EQ(undoEnabled(), undoBefore);
                for (int i = 0; i < sides.size(); ++i)
                    EXPECT_EQ(sides[i]->project({{1, 2, 3}}), sideScreens[i]);
            }
}

TEST_F(PointCloudCameraControlsTest, RepeatedCommandsAccumulateAndClamp) {
    const double yaw = view->camera().yaw;
    for (int i = 0; i < 12; ++i) view->moveCamera("Right");
    animation()->setCurrentTime(200);
    EXPECT_GT(view->camera().yaw, yaw);
    finish();
    EXPECT_DOUBLE_EQ(view->camera().yaw, yaw + 240);
    for (const char* key : {"I", "K"}) {
        for (int i = 0; i < 30; ++i) view->moveCamera(key);
        finish();
        EXPECT_DOUBLE_EQ(view->camera().scale,
                         key[0] == 'I' ? view->camera().minimumScale
                                       : view->camera().maximumScale);
    }
    for (const char* key : {"Up", "Down"}) {
        for (int i = 0; i < 30; ++i) view->moveCamera(key);
        finish();
        EXPECT_GT(std::abs(view->camera().pitch), 89);
        EXPECT_LT(std::abs(view->camera().pitch), 90);
        EXPECT_EQ(view->camera().pitch > 0, key[0] == 'U');
    }
}

TEST_F(PointCloudCameraControlsTest, ShortcutsPreserveTextEditing) {
    QLineEdit field(workspace.get());
    field.setText("12345");
    field.show();
    workspace->activateWindow();
    field.setFocus();
    field.setCursorPosition(5);
    QApplication::processEvents();
    const auto matrix = view->camera().matrix(view->size());
    QTest::keyClick(&field, Qt::Key_Left, Qt::ShiftModifier);
    EXPECT_TRUE(field.hasSelectedText());
    EXPECT_EQ(view->camera().matrix(view->size()), matrix);
    EXPECT_EQ(animation()->state(), QAbstractAnimation::Stopped);
}

TEST_F(PointCloudCameraControlsTest, PanelsStayAtCanvasCorners) {
    ASSERT_TRUE(controlsToggle());
    controlsToggle()->click();
    const auto panels =
            view->findChildren<QWidget*>("pointcloudCameraControls");
    ASSERT_EQ(panels.size(), 2);
    for (const QSize size : {QSize(960, 700), QSize(1400, 900)})
        for (bool expanded : {false, true}) {
            workspace->resize(size);
            if (viewsButton()->isChecked() != expanded) viewsButton()->click();
            QApplication::processEvents();
            EXPECT_EQ(panels[0]->x(), 12);
            EXPECT_EQ(panels[1]->x() + panels[1]->width(), view->width() - 12);
            for (auto* panel : panels) {
                EXPECT_EQ(panel->y() + panel->height(), view->height() - 12);
                EXPECT_TRUE(panel->isVisible());
            }
        }
    for (auto* side : sideViews(workspace.get()))
        EXPECT_TRUE(side->findChildren<QToolButton*>("pointcloudCameraButton")
                            .isEmpty());
}

TEST_F(PointCloudCameraControlsTest, HiddenControlsKeepShortcutsActive) {
    auto* toggle = controlsToggle();
    ASSERT_TRUE(toggle);
    const auto panels =
            view->findChildren<QWidget*>("pointcloudCameraControls");
    EXPECT_FALSE(toggle->isChecked());
    EXPECT_FALSE(toggle->icon().isNull());
    EXPECT_EQ(toggle->toolTip(), "Show camera controls");
    const auto matrix = view->camera().matrix(view->size());
    for (auto* panel : panels) EXPECT_TRUE(panel->isHidden());
    toggle->click();
    for (auto* panel : panels) EXPECT_TRUE(panel->isVisible());
    EXPECT_EQ(toggle->toolTip(), "Hide camera controls");
    EXPECT_EQ(view->camera().matrix(view->size()), matrix);
    toggle->click();
    for (int i = 0; i < 2; ++i) {
        viewsButton()->click();
        QApplication::processEvents();
        for (auto* panel : panels) EXPECT_TRUE(panel->isHidden());
    }
    workspace->activateWindow();
    view->setFocus();
    QApplication::processEvents();
    QTest::keyClick(view, Qt::Key_J, Qt::AltModifier);
    ASSERT_EQ(animation()->state(), QAbstractAnimation::Running);
    finish();
    EXPECT_NE(view->camera().matrix(view->size()), matrix);
    for (auto* panel : panels) EXPECT_TRUE(panel->isHidden());
}

TEST_F(PointCloudCameraControlsTest, ShortcutDialogListsEveryCameraBinding) {
    QStringList rendered;
    QTimer::singleShot(0, [&] {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if (!dialog) return;
        for (auto* label : dialog->findChildren<QLabel*>())
            rendered.append(label->text());
        dialog->accept();
    });
    ASSERT_TRUE(triggerText(workspace.get(), "Keyboard shortcuts"));
    EXPECT_TRUE(rendered.contains("3D camera"));
    for (auto* button :
         view->findChildren<QToolButton*>("pointcloudCameraButton"))
        EXPECT_TRUE(
                rendered.contains(button->defaultAction()->shortcut().toString(
                        QKeySequence::NativeText)));
    EXPECT_FALSE(rendered.contains("Shift+Arrow keys"));
}

TEST(PointCloudCameraAxesTest, BoundsAnchorStaysFixedDuringNavigationAndFocus) {
    for (bool containsOrigin : {true, false}) {
        SCOPED_TRACE(containsOrigin);
        PointCloudFrame frame;
        frame.points =
                containsOrigin
                        ? QVector<QVector4D>{{-2, -3, -4, 0}, {6, 7, 8, 0}}
                        : QVector<QVector4D>{{10, 20, 30, 0}, {20, 40, 60, 0}};
        frame.labels.fill(0, 2);
        PointCloudView view;
        view.resize(800, 600);
        view.show();
        view.setFrame(&frame);
        view.setView(0);
        const CuboidVector origin = containsOrigin ? CuboidVector{{0, 0, 0}}
                                                   : CuboidVector{{15, 30, 45}};
        auto midpoint = origin;
        midpoint[0] += 2.5;
        const auto assertRedAxis = [&] {
            const auto at =
                    perspectiveProject(view.camera(), view.size(), midpoint);
            const QImage image = view.grabFramebuffer();
            const QPoint physical = (at * view.devicePixelRatioF()).toPoint();
            bool red = false;
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx) {
                    const QPoint pixel = physical + QPoint(dx, dy);
                    if (!image.rect().contains(pixel)) continue;
                    const QColor color = image.pixelColor(pixel);
                    red |= color.red() > 60 && color.green() < 10 &&
                           color.blue() < 10;
                }
            EXPECT_TRUE(red);
        };
        QApplication::processEvents();
        assertRedAxis();
        view.moveCamera("J");
        auto* animation = view.findChild<QVariantAnimation*>(
                "CuboidPerspectiveFocusAnimation");
        ASSERT_TRUE(animation);
        animation->setCurrentTime(animation->duration());
        assertRedAxis();
        PointCloudCuboid box;
        box.center = midpoint;
        box.size = {{10, 10, 10}};
        view.focusCuboid(box);
        animation->setCurrentTime(animation->duration());
        assertRedAxis();
    }
}

// Axes participate in scene depth but never in the owner-ID picking pass.
TEST(PointCloudCameraAxesTest, DepthOcclusionAndPickingUseRealGL) {
    PointCloudFrame frame;
    frame.points = {{-3, -3, -3, 0}, {3, 3, 3, 0}, {2, -2, 0, 0}};
    frame.labels = {0, 0, 1};
    PointCloudView view;
    view.resize(640, 480);
    view.show();
    view.setFrame(&frame);
    view.setColorMode(PointCloudColorMode::Rgb);
    view.setPointSize(10);
    view.setView(1);
    QApplication::processEvents();
    ASSERT_TRUE(view.rendererReady());
    const QPoint at =
            perspectiveProject(view.camera(), view.size(), {{2, -2, 0}})
                    .toPoint();
    QImage image = view.grabFramebuffer();
    const QPoint physical = (QPointF(at) * view.devicePixelRatioF()).toPoint();
    const QColor white = image.pixelColor(physical);
    EXPECT_GT(white.red(), 240);
    EXPECT_GT(white.green(), 240);
    EXPECT_GT(white.blue(), 240);
    QVector<int> selected;
    view.onSelection = [&](const QVector<int>& ids) { selected = ids; };
    view.setTool(PointCloudView::Brush);
    view.setBrushSize(2);
    testMouseClick(&view, Qt::LeftButton, Qt::NoModifier, at);
    EXPECT_EQ(selected, QVector<int>({2}));
    view.setVisibility({1}, {});
    image = view.grabFramebuffer();
    bool red = false;
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            const QColor color = image.pixelColor(physical + QPoint(dx, dy));
            red |= color.red() > 60 && color.green() < 10 && color.blue() < 10;
        }
    EXPECT_TRUE(red);
    selected.clear();
    testMouseClick(&view, Qt::LeftButton, Qt::NoModifier, at);
    EXPECT_TRUE(selected.isEmpty());
    frame.points.clear();
    frame.labels.clear();
    view.setFrame(&frame);
    EXPECT_EQ(view.grabFramebuffer().pixelColor(physical), QColor(Qt::black));
}

namespace {
class PointCloudDisplayUpdatesTest : public PointCloudWorkspaceControlsTest {
protected:
    void SetUp() override {
        PointCloudWorkspaceControlsTest::SetUp();
        if (HasFatalFailure()) return;
        original = {0,           10,         pack(10, 1), pack(10, 1),
                    pack(30, 1), pack(0, 7), 0xffffffffu, 30,
                    pack(70, 2), 0,          pack(10, 2), 70};
        QFile raw(cloud(0));
        ASSERT_TRUE(raw.open(QIODevice::WriteOnly));
        const float intensities[] = {NAN, INFINITY, -INFINITY, 0, 4, 10,
                                     5,   6,        8,         2, 1, 3};
        for (int i = 0; i < original.size(); ++i) {
            const float point[] = {float(i * 4), float(i * 4 + 1),
                                   float(i * 4 + 2), intensities[i]};
            ASSERT_EQ(raw.write(reinterpret_cast<const char*>(point),
                                sizeof(point)),
                      sizeof(point));
        }
        raw.close();
        ASSERT_TRUE(writeLabelsFile(labelPath(0), original));
        {
            ModalDriver warnings(workspace.get());
            warnings.start();
            ASSERT_TRUE(workspace->openFile(cloud(0)));
            ASSERT_EQ(warnings.warnings.size(), 1);
            EXPECT_TRUE(warnings.warnings.first().contains(
                    "3 points have nonfinite intensity"));
        }
        view = dynamic_cast<PointCloudView*>(
                findPointCloudView(workspace.get()));
        ASSERT_TRUE(view && view->isValid());
        ASSERT_TRUE(workspace->findChild<QComboBox*>("PointCloudColorMode"));
        view->grabFramebuffer();
    }
    QListWidgetItem* instance(int semantic, int id) const {
        for (int row = 0; row < instances->count(); ++row) {
            auto* item = instances->item(row);
            if (item->data(Qt::UserRole).toInt() == id &&
                item->data(Qt::UserRole + 1).toInt() == semantic)
                return item;
        }
        return nullptr;
    }
    void expectVisible(const std::function<bool(quint32)>& predicate) {
        QVector<int> expected;
        for (int i = 0; i < labels().size(); ++i)
            if (predicate(labels()[i])) expected.append(i);
        EXPECT_EQ(view->visibleIndices(), expected);
    }
    void expectFullRefresh() {
        const auto visible = view->visibleIndices();
        const QImage incremental = view->grabFramebuffer();
        view->updateColors();
        EXPECT_EQ(view->grabFramebuffer(), incremental);
        workspace->refresh();
        EXPECT_EQ(view->visibleIndices(), visible);
        EXPECT_EQ(view->grabFramebuffer(), incremental);
    }
    PointCloudView* view = nullptr;
    QVector<quint32> original;
};
}  // namespace

TEST_F(PointCloudDisplayUpdatesTest, BulkVisibilitySurvivesRefresh) {
    ASSERT_TRUE(triggerText(workspace.get(), "Toggle all classes"));
    EXPECT_TRUE(view->visibleIndices().isEmpty());
    ASSERT_TRUE(triggerText(workspace.get(), "Toggle all classes"));
    expectVisible([](quint32) { return true; });
    ASSERT_TRUE(triggerText(workspace.get(), "Toggle all instances"));
    expectVisible([](quint32 label) { return !(label >> 16); });
    workspace->refresh();
    expectVisible([](quint32 label) { return !(label >> 16); });
    ASSERT_TRUE(triggerText(workspace.get(), "Toggle all instances"));
    expectVisible([](quint32 label) { return bool(label >> 16); });
    workspace->restoreAll();
    expectVisible([](quint32) { return true; });
    EXPECT_EQ(labels(), original);
}

TEST_F(PointCloudDisplayUpdatesTest, PairKeysPreserveSelectionAndFocus) {
    QVector<QColor> colors;
    for (int i = 0; i < labels().size(); ++i)
        colors.append(view->pointColorAt(i));
    ASSERT_TRUE(instance(10, 1) && instance(30, 1) && instance(10, 2));
    instance(10, 1)->setSelected(true);
    instance(30, 1)->setSelected(true);
    for (int i = 0; i < labels().size(); ++i) {
        const bool selected =
                labels()[i] == pack(10, 1) || labels()[i] == pack(30, 1);
        if (selected) {
            const auto tint = view->pointColorAt(i);
            EXPECT_NEAR(tint.redF(), colors[i].redF() * .4 + .6, 2e-5);
            EXPECT_NEAR(tint.greenF(), colors[i].greenF() * .4 + .51, 2e-5);
            EXPECT_NEAR(tint.blueF(), colors[i].blueF() * .4 + .12, 2e-5);
        } else
            EXPECT_EQ(view->pointColorAt(i), colors[i]);
    }
    instance(10, 1)->setCheckState(Qt::Checked);
    instance(30, 1)->setCheckState(Qt::Checked);
    expectVisible([&](quint32 label) {
        return label == pack(10, 1) || label == pack(30, 1);
    });
    workspace->refresh();
    EXPECT_EQ(instances->selectedItems().size(), 2);
    EXPECT_FALSE(instance(10, 2)->isSelected());
    classes->item(classListRow(classes, 30))->setCheckState(Qt::Unchecked);
    expectVisible([&](quint32 label) { return label == pack(10, 1); });
    expectFullRefresh();
    EXPECT_EQ(labels(), original);
}

TEST_F(PointCloudDisplayUpdatesTest, NoopsAndSaveDoNotUploadPointAttributes) {
    const int positions = view->property("positionUploads").toInt();
    const int colors = view->property("colorUploads").toInt();
    selectClass(30);
    workspace->refresh();
    selectClass(10);
    setOperation("Assign");
    workspace->applySelection({1});  // Already class 10, without an instance.
    view->grabFramebuffer();
    EXPECT_EQ(view->property("colorUploads").toInt(), colors);
    EXPECT_EQ(view->property("positionUploads").toInt(), positions);
    workspace->applySelection({0});
    view->grabFramebuffer();
    EXPECT_EQ(view->property("colorUploadPoints").toInt(), 1);
    const int editedColors = view->property("colorUploads").toInt();
    ASSERT_TRUE(workspace->saveWork());
    workspace->refresh();
    view->grabFramebuffer();
    EXPECT_EQ(view->property("colorUploads").toInt(), editedColors);
    EXPECT_EQ(view->property("positionUploads").toInt(), positions);
    expectFullRefresh();
}

TEST_F(PointCloudDisplayUpdatesTest, ModesFiltersAndHistoryMatchFullUpload) {
    auto* mode = workspace->findChild<QComboBox*>("PointCloudColorMode");
    for (int color : {0, 1, 3})
        for (int filter = 0; filter < 3; ++filter) {
            SCOPED_TRACE(std::to_string(color) + "/" + std::to_string(filter));
            workspace->restoreAll();
            mode->setCurrentIndex(color);
            instances->clearSelection();
            if (filter == 1)
                classes->item(classListRow(classes, 10))
                        ->setCheckState(Qt::Unchecked);
            if (filter == 2) instance(10, 1)->setCheckState(Qt::Checked);
            selectClass(30);
            setOperation("Assign");
            view->grabFramebuffer();
            const int positions = view->property("positionUploads").toInt();
            workspace->applySelection({0, 1, 7, 9});
            expectFullRefresh();
            undo();
            expectFullRefresh();
            ASSERT_TRUE(triggerText(workspace.get(), "Redo"));
            expectFullRefresh();
            undo();
            EXPECT_EQ(labels(), original);
            EXPECT_EQ(view->property("positionUploads").toInt(), positions);
        }
}

TEST_F(PointCloudDisplayUpdatesTest, ToolsPreserveEveryColorMode) {
    auto* mode = workspace->findChild<QComboBox*>("PointCloudColorMode");
    for (int color = 0; color < mode->count(); ++color) {
        mode->setCurrentIndex(color);
        for (const auto* tool : {"Brush", "Polygon", "Browse"}) {
            auto* action = workspace->findChild<QAction*>(
                    "PointCloudTool" + QString::fromLatin1(tool));
            ASSERT_TRUE(action);
            action->trigger();
            EXPECT_EQ(mode->currentIndex(), color);
        }
    }
    EXPECT_EQ(labels(), original);
}

TEST_F(PointCloudDisplayUpdatesTest, ReplacementResetsIntensityAtSameRevision) {
    auto* mode = workspace->findChild<QComboBox*>("PointCloudColorMode");
    mode->setCurrentIndex(mode->findText("Intensity"));
    ASSERT_TRUE(writeControlsCloud(cloud(1)));
    QFile raw(cloud(1));
    ASSERT_TRUE(raw.open(QIODevice::WriteOnly));
    for (int i = 0; i < 12; ++i) {
        const float point[] = {float(i * 4), float(i * 4 + 1), float(i * 4 + 2),
                               float(100 + i * 100 / 11.)};
        raw.write(reinterpret_cast<const char*>(point), sizeof(point));
    }
    raw.close();
    ASSERT_TRUE(workspace->openFile(cloud(1)));
    const auto first = view->pointColor(0), last = view->pointColor(11);
    EXPECT_NEAR(first.x(), 0, 1e-6);
    EXPECT_NEAR(first.y(), .25, 1e-6);
    EXPECT_NEAR(first.z(), 1, 1e-6);
    EXPECT_NEAR(last.x(), 1, 1e-6);
    EXPECT_NEAR(last.y(), .9, 1e-6);
    EXPECT_NEAR(last.z(), .2, 1e-6);
    expectFullRefresh();
}

TEST_F(PointCloudDisplayUpdatesTest, FailedRenderingRetainsDocumentAndDisplay) {
    ASSERT_TRUE(writeControlsCloud(cloud(1)));
    for (int color : {0, 1, 3}) {
        SCOPED_TRACE(color);
        workspace->restoreAll();
        workspace->findChild<QComboBox*>("PointCloudColorMode")
                ->setCurrentIndex(color);
        // Keep autosave unavailable from the edit onward, including GL events.
        PermissionRestore guard(temporary.path(), kReadOnlyFolder);
        selectClass(10);
        setOperation("Assign");
        workspace->applySelection({0});
        selectInstance(30, 1);
        classes->item(classListRow(classes, 10))->setCheckState(Qt::Unchecked);
        const auto before = labels();
        const auto visible = view->visibleIndices();
        QVector<QVector3D> colors;
        for (int i = 0; i < labels().size(); ++i)
            colors.append(view->pointColor(i));
        const QSize previous = view->size();
        view->makeCurrent();
        GLint maximum = 0;
        view->context()->functions()->glGetIntegerv(GL_MAX_RENDERBUFFER_SIZE,
                                                    &maximum);
        view->doneCurrent();
        ASSERT_GT(maximum, 0);
        // Exceed the driver's dimension limit without allocating a huge image.
        view->setFixedSize(maximum + 1, 64);
        {
            ModalDriver driver(workspace.get());
            driver.answer = QMessageBox::Discard;
            driver.start();
            EXPECT_FALSE(workspace->openFile(cloud(1)));
            ASSERT_FALSE(driver.warnings.isEmpty());
            EXPECT_TRUE(driver.warnings.last().contains("rendering failed"));
        }
        view->setMinimumSize(0, 0);
        view->setMaximumSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX);
        view->resize(previous);
        QApplication::processEvents();
        EXPECT_EQ(workspace->frame().path, cloud(0));
        EXPECT_EQ(labels(), before);
        EXPECT_TRUE(workspace->dirty());
        EXPECT_EQ(view->visibleIndices(), visible);
        for (int i = 0; i < labels().size(); ++i)
            EXPECT_EQ(view->pointColor(i), colors[i]);
        expectFullRefresh();
        undo();
        EXPECT_EQ(labels(), original);
    }
}

TEST_F(PointCloudWorkspaceControlsTest,
       NavigationKeepsRowsPendingTargetAndFocus) {
    for (int i = 1; i < 5; ++i) ASSERT_TRUE(writeControlsCloud(cloud(i)));
    ASSERT_TRUE(workspace->openFile(temporary.path()));
    ASSERT_EQ(files->count(), 5);
    auto* first = files->item(0);
    QFile changed(cloud(1));
    ASSERT_TRUE(changed.open(QIODevice::Append));
    const float extra[] = {1, 2, 3, 4};
    changed.write(reinterpret_cast<const char*>(extra), sizeof(extra));
    changed.close();
    workspace->activateWindow();
    files->setFocus();
    QApplication::processEvents();
    ASSERT_TRUE(files->hasFocus());
    QPointer<QProgressDialog> progress;
    bool observed = false;
    QTimer loading;
    QObject::connect(&loading, &QTimer::timeout, workspace.get(), [&] {
        progress = workspace->findChild<QProgressDialog*>(
                "PointCloudLoadProgress");
        if (!progress) return;
        loading.stop();
        observed = true;
        EXPECT_EQ(progress->minimumDuration(), 500);
        EXPECT_FALSE(progress->isVisible());
        EXPECT_FALSE(workspace->centralWidget()->isEnabled());
        QTest::keyClick(workspace.get(), Qt::Key_D);
        QTest::keyClick(workspace.get(), Qt::Key_D);
        QTest::keyClick(workspace.get(), Qt::Key_A);
    });
    loading.start(0);
    QTest::keyClick(files, Qt::Key_D);
    QApplication::processEvents();
    EXPECT_TRUE(observed);
    EXPECT_EQ(workspace->frame().path, cloud(2));
    EXPECT_EQ(files->currentRow(), 2);
    EXPECT_EQ(files->item(0), first);
    EXPECT_TRUE(files->hasFocus());
    EXPECT_TRUE(progress.isNull());
    EXPECT_TRUE(workspace->centralWidget()->isEnabled());
    EXPECT_TRUE(workspace->findChildren<QProgressDialog*>().isEmpty());
    loading.stop();
}

TEST_F(PointCloudWorkspaceControlsTest, FirstSaveProtectsNewlyAppearedTarget) {
    ASSERT_TRUE(QFile::remove(labelPath(0)));
    ASSERT_TRUE(workspace->openFile(cloud(0)));
    selectClass(10);
    workspace->applySelection({0});
    QVector<quint32> external(8, 30);
    ASSERT_TRUE(writeLabelsFile(labelPath(0), external));
    ModalDriver driver(workspace.get());
    driver.answer = QMessageBox::Cancel;
    driver.start();
    EXPECT_FALSE(workspace->saveWork());
    EXPECT_EQ(uint32Values(labelPath(0)), external);
    EXPECT_TRUE(workspace->dirty());
    EXPECT_EQ(driver.confirmations.size(), 1);
}

TEST_F(PointCloudWorkspaceControlsTest, ZeroSemanticMergeReportsError) {
    ASSERT_TRUE(writeLabelsFile(labelPath(0),
                                {pack(0, 1), pack(0, 2), 0, 0, 0, 0, 0, 0}));
    ModalDriver driver(workspace.get());
    driver.answer = QMessageBox::Yes;
    driver.start();
    ASSERT_TRUE(workspace->openFile(cloud(0)));
    driver.warnings.clear();
    const auto before = labels();
    ASSERT_EQ(instances->count(), 2);
    instances->setCurrentRow(0);
    for (int row = 0; row < instances->count(); ++row)
        instances->item(row)->setSelected(true);
    ASSERT_TRUE(triggerText(workspace.get(), "Merge into current instance"));
    EXPECT_EQ(driver.warnings.size(), 1);
    EXPECT_EQ(labels(), before);
    EXPECT_FALSE(workspace->dirty());
}

TEST_F(PointCloudDisplayUpdatesTest, CoalescedEditsAndNoopPreserveRedo) {
    selectClass(10);
    setOperation("Assign");
    const int positionUploads = view->property("positionUploads").toInt();
    workspace->applySelection({0});
    selectClass(30);
    workspace->applySelection({9});
    expectFullRefresh();
    undo();
    selectClass(10);
    workspace->applySelection({0});  // No-op must leave redo available.
    ASSERT_TRUE(triggerText(workspace.get(), "Redo"));
    EXPECT_EQ(labels()[0], 10u);
    EXPECT_EQ(labels()[9], 30u);
    EXPECT_EQ(view->property("positionUploads").toInt(), positionUploads);
    expectFullRefresh();
}

namespace {
QString editWorkspaceClass(PointCloudWindow& workspace,
                           bool editing,
                           const QString& name = QString(),
                           int id = -1) {
    QString initial;
    bool visited = false;
    QTimer timer;
    QObject::connect(&timer, &QTimer::timeout, [&] {
        auto* dialog = qobject_cast<PointCloudClassDialog*>(
                QApplication::activeModalWidget());
        if (!dialog) return;
        timer.stop();
        visited = true;
        auto* input = dialog->findChild<QLineEdit*>("classDefinitionName");
        initial = input->text();
        if (name.isNull()) {
            dialog->reject();
        } else {
            input->setText(name);
            if (id >= 0)
                dialog->findChild<QSpinBox*>("classDefinitionId")->setValue(id);
            dialog->accept();
        }
    });
    timer.start(5);
    workspace.editClass(editing);
    EXPECT_TRUE(visited);
    return initial;
}
}  // namespace

TEST(PointCloudConfigPersistenceTest, ClassOnlyAutosaveUsesSettingsDirectory) {
    QTemporaryDir directory;
    ASSERT_TRUE(directory.isValid());
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       directory.path());
    QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                       directory.path());
    PointCloudWindow workspace;
    workspace.findChild<QTabWidget*>("pointcloudTabs")->setCurrentIndex(1);
    editWorkspaceClass(workspace, false, "Vehicle", 10);
    ASSERT_TRUE(workspace.frame().path.isEmpty());
    ASSERT_TRUE(workspace.configDirty());
    const QString target =
            QDir(QFileInfo(QSettings("anylabeling", "pointcloud").fileName())
                         .absolutePath())
                    .filePath("pointcloud_classes.json");
    waitMillis(450);
    EXPECT_FALSE(workspace.configDirty());
    const auto root = QJsonDocument::fromJson(fileBytes(target)).object();
    const auto classes =
            root.value("segmentation").toObject().value("classes").toArray();
    ASSERT_EQ(classes.size(), 2);
    EXPECT_EQ(classes[1].toObject().value("name").toString(), "Vehicle");
    EXPECT_FALSE(workspace.findChild<QFileDialog*>());
}

TEST_F(PointCloudWorkspaceControlsTest, PartialSaveKeepsOnlyConfigDirty) {
    selectClass(10);
    editWorkspaceClass(*workspace, true, "Custom");
    ASSERT_TRUE(workspace->configDirty());
    selectClass(10);
    workspace->applySelection({6});
    ASSERT_TRUE(workspace->dirty());
    const QString config = temporary.filePath("controls-classes.json");
    ASSERT_TRUE(QFile::remove(config));
    ASSERT_TRUE(QDir().mkdir(config));
    ModalDriver driver(workspace.get());
    driver.start();
    EXPECT_FALSE(workspace->autosave());
    const auto saved = workspace->frame().labels;
    EXPECT_EQ(uint32Values(labelPath(0)), saved);
    EXPECT_TRUE(workspace->configDirty());
    EXPECT_TRUE(workspace->dirty());
    waitMillis(450);
    ASSERT_EQ(driver.warnings.size(), 1);
    EXPECT_TRUE(driver.warnings[0].contains("class definitions"));
    // A second save with the destination repaired writes only the config.
    const auto modified = QFileInfo(labelPath(0)).lastModified();
    ASSERT_TRUE(QDir().rmdir(config));
    EXPECT_TRUE(workspace->saveWork(true));
    EXPECT_FALSE(workspace->configDirty());
    EXPECT_FALSE(workspace->dirty());
    EXPECT_EQ(QFileInfo(labelPath(0)).lastModified(), modified);
}

TEST_F(PointCloudWorkspaceControlsTest,
       DiscardRestoresConfigOnlyAfterReplacementSucceeds) {
    ASSERT_TRUE(writeControlsCloud(cloud(1)));
    selectClass(10);
    const QString original = definedClassNames(classes).value(10);
    editWorkspaceClass(*workspace, true, "Unsaved");
    selectClass(10);
    workspace->applySelection({6});
    ASSERT_TRUE(triggerAction(workspace.get(), "PointCloudToolPolygon"));
    auto* view =
            dynamic_cast<PointCloudView*>(findPointCloudView(workspace.get()));
    ASSERT_TRUE(view);
    sendMouse(view, QEvent::MouseButtonPress, {100, 100}, Qt::LeftButton,
              Qt::LeftButton);
    ASSERT_TRUE(view->selectionActive());
    const auto before = labels();
    const QString broken = temporary.filePath("broken.bin");
    ASSERT_TRUE(writeFile(broken, QByteArray("broken")));
    ModalDriver driver(workspace.get());
    driver.answer = QMessageBox::Discard;
    driver.start();
    EXPECT_FALSE(workspace->openFile(broken));
    EXPECT_TRUE(workspace->configDirty());
    EXPECT_EQ(labels(), before);
    selectClass(10);
    EXPECT_TRUE(classes->currentItem()->text().contains("Unsaved"));
    EXPECT_TRUE(canUndo(*workspace));
    sendMouse(view, QEvent::MouseButtonPress, {100, 100}, Qt::LeftButton,
              Qt::LeftButton);
    ASSERT_TRUE(view->selectionActive());
    ASSERT_TRUE(workspace->openFile(cloud(1)));
    EXPECT_FALSE(workspace->dirty());
    EXPECT_FALSE(workspace->configDirty());
    selectClass(10);
    EXPECT_EQ(definedClassNames(classes).value(10), original);
    EXPECT_FALSE(canUndo(*workspace));
}

TEST_F(PointCloudWorkspaceControlsTest,
       UnknownNamesAndMissingDefinitionDeletion) {
    ASSERT_TRUE(
            writeLabelsFile(labelPath(0), {60000, 60000, 0, 0, 0, 0, 0, 0}));
    ASSERT_TRUE(workspace->openFile(cloud(0)));
    selectClass(60000);
    EXPECT_EQ(editWorkspaceClass(*workspace, true), "Unknown");
    editWorkspaceClass(*workspace, false, "Unknown", 60001);
    EXPECT_EQ(editWorkspaceClass(*workspace, false), "Unknown(1)");
    editWorkspaceClass(*workspace, false, "Unknown(1)", 60002);
    EXPECT_EQ(editWorkspaceClass(*workspace, false), "Unknown(2)");
    selectClass(60000);
    ModalDriver driver(workspace.get());
    driver.answer = QMessageBox::Yes;
    driver.start();
    workspace->removeClass();
    EXPECT_EQ(labels().count(60000), 0);
    EXPECT_EQ(classListRow(classes, 60000), -1);
    undo();
    EXPECT_EQ(labels().count(60000), 2);
}

TEST_F(PointCloudWorkspaceControlsTest, CloseHidesAndReopenPreservesSession) {
    selectClass(10);
    workspace->applySelection({6});
    auto* polygon = workspace->findChild<QAction*>("PointCloudToolPolygon");
    ASSERT_TRUE(polygon);
    polygon->trigger();
    auto* view =
            dynamic_cast<PointCloudView*>(findPointCloudView(workspace.get()));
    ASSERT_TRUE(view);
    auto& camera = const_cast<PointCloudViewTransform&>(view->camera());
    camera.center = {{1, 2, 3}};
    camera.scale = 42;
    const auto before = labels();
    const auto center = camera.center;
    bool destroyed = false;
    QObject::connect(workspace.get(), &QObject::destroyed,
                     [&] { destroyed = true; });
    ASSERT_TRUE(workspace->close());
    EXPECT_FALSE(destroyed);
    EXPECT_FALSE(workspace->isVisible());
    workspace->show();
    QApplication::processEvents();
    EXPECT_TRUE(workspace->isVisible());
    EXPECT_EQ(camera.center, center);
    EXPECT_EQ(camera.scale, 42);
    EXPECT_EQ(labels(), before);
    EXPECT_TRUE(polygon->isChecked());
    undo();
    EXPECT_EQ(labels()[6], 0u);
    // The stack capture must not outlive this test.
    QObject::disconnect(workspace.get(), &QObject::destroyed, nullptr, nullptr);
}

TEST(PointCloudDialogTest, ApprovedCloseDeletesHiddenWorkspace) {
    QPointer<PointCloudWindow> workspace = new PointCloudWindow;
    workspace->hide();
    workspace->closeAfterApproval();
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    EXPECT_TRUE(workspace.isNull());
}

TEST(PointCloudCameraTest, RejectedAndBlankConfigurationKeepPanelHidden) {
    PointCloudWindow window;
    auto* panel = window.findChild<PointCloudCameraPanel*>();
    ASSERT_TRUE(panel);
    PointCloudCameraConfigurationDialog cancelled(&window, {});
    QTimer::singleShot(0, &cancelled, &QDialog::reject);
    EXPECT_EQ(cancelled.exec(), QDialog::Rejected);
    EXPECT_TRUE(panel->isHidden());
    PointCloudCameraConfigurationDialog blank(&window, {});
    QTimer::singleShot(0, &blank, [&] {
        auto* directory =
                blank.findChild<QLineEdit*>("PointCloudCameraDirectory");
        auto* calibration =
                blank.findChild<QLineEdit*>("PointCloudCameraCalibration");
        ASSERT_TRUE(directory && calibration);
        directory->setText("   ");
        calibration->setText("/missing/invalid.json");
        blank.findChild<QPushButton*>("PointCloudCameraOk")->click();
    });
    EXPECT_EQ(blank.exec(), QDialog::Accepted);
    EXPECT_TRUE(blank.configuration().isEmpty());
    EXPECT_TRUE(panel->isHidden());
    EXPECT_TRUE(blank.findChild<QLabel*>("PointCloudCameraConfigurationError")
                        ->isHidden());
}

TEST(PointCloudCameraTest, EmptyProjectionResetsDepthLegendAndOverlay) {
    QTemporaryDir directory;
    QImage black(64, 64, QImage::Format_RGB32);
    black.fill(Qt::black);
    const QString image = directory.filePath("frame.png");
    ASSERT_TRUE(black.save(image));
    PointCloudCameraSource source;
    source.directory = directory.path();
    source.imagePaths.insert("frame", image);
    source.hasCalibration = true;
    source.calibration.imageSize = {64, 64};
    source.calibration.cameraMatrix = {{32, 0, 32, 0, 32, 32, 0, 0, 1}};
    source.calibration.pointCloudToCamera = {
            {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
    PointCloudCameraPanel panel;
    panel.setSource(source);
    PointCloudFrame frame;
    frame.path = directory.filePath("frame.bin");
    frame.points = {{0, 0, 5, 0}};
    frame.labels = {0};
    panel.setFrame(&frame);
    auto* legend = panel.findChild<QLabel*>("PointCloudCameraDepthLegend");
    ASSERT_TRUE(legend);
    EXPECT_NE(legend->text(), "Near → Far");
    frame.points = {{0, 0, -1, 0}};
    panel.setFrame(&frame);
    EXPECT_EQ(legend->text(), "Near → Far");
    auto* size = panel.findChild<QSlider*>("PointCloudCameraPointSize");
    ASSERT_TRUE(size);
    size->setValue(7);
    auto* view = panel.findChild<QGraphicsView*>("PointCloudCameraView");
    ASSERT_TRUE(view);
    QImage rendered(64, 64, QImage::Format_RGB32);
    rendered.fill(Qt::magenta);
    QPainter painter(&rendered);
    view->scene()->render(&painter, QRectF(0, 0, 64, 64), QRectF(0, 0, 64, 64));
    painter.end();
    EXPECT_EQ(rendered.pixelColor(32, 32), QColor(Qt::black));
}

int main(int argc, char** argv) {
    QTemporaryDir settings;
    if (!settings.isValid()) return 2;
    // Explicit organization/application settings use NativeFormat.
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       settings.path());
    QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope,
                       settings.path());
    QSettings::setPath(QSettings::NativeFormat, QSettings::SystemScope,
                       settings.path());
    QApplication app(argc, argv);
    if (argc == 3) {
        const QString mode = QString::fromLocal8Bit(argv[1]);
        if (mode == "--cuboid-gesture-probe" ||
            mode == "--camera-render-probe" || mode == "--render-probe")
            return runPointCloudProbe(argc, argv);
    }
    ::testing::InitGoogleTest(&argc, argv);
    if (argc > 1) screenshotPath = QString::fromLocal8Bit(argv[1]);
    if (argc > 2) fixturePath = QString::fromLocal8Bit(argv[2]);
    return RUN_ALL_TESTS();
}
