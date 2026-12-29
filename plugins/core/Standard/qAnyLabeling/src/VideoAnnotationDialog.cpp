// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "VideoAnnotationDialog.h"

#include <Shortcuts/ecvKeySequences.h>

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QColorDialog>
#include <QComboBox>
#include <QCoreApplication>
#include <QDesktopServices>
#include <QDialog>
#include <QDir>
#include <QDragEnterEvent>
#include <QDragLeaveEvent>
#include <QDragMoveEvent>
#include <QDropEvent>
#include <QEventLoop>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QFutureWatcher>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPalette>
#include <QPlainTextEdit>
#include <QProgressDialog>
#include <QPushButton>
#include <QRegularExpression>
#include <QScrollBar>
#include <QSet>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QStackedWidget>
#include <QSvgRenderer>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTemporaryDir>
#include <QTextStream>
#include <QUrl>
#include <QUuid>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <QWidgetAction>
#include <QtConcurrent>
#include <algorithm>
#include <cmath>
#include <functional>

#include "AnnotationChatConfig.h"
#include "ChatServiceClient.h"
#include "QtCompat.h"
#include "VideoDatasetExporter.h"
#include "VideoPlaybackWidget.h"

namespace {

const QStringList kVideoExtensions = {
        QStringLiteral("mp4"), QStringLiteral("mov"),  QStringLiteral("mkv"),
        QStringLiteral("avi"), QStringLiteral("webm"), QStringLiteral("m4v"),
        QStringLiteral("flv"), QStringLiteral("wmv")};
const QStringList kVideoNameFilter = {
        QStringLiteral("Video Files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v "
                       "*.flv *.wmv)"),
        QStringLiteral("All Files (*)")};
const char* const kLabelPalette[] = {
        "#EF476F", "#FFD166", "#06D6A0", "#118AB2", "#8338EC", "#FF7F50",
        "#3A86FF", "#FB5607", "#2EC4B6", "#9D4EDD", "#FF006E", "#43AA8B"};
const char* const kIconPrefix = ":/CC/plugin/qAnyLabeling/images/";
const char* const kTutorialUrl =
        "https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/en/"
        "video_classifier.md";
const char* const kDescriptionPrompt = "Describe this video.";
const char* const kSegmentationPrompt =
        "Describe the sequence of actions performed by the people in the "
        "video, "
        "and output the start time, end time, and event description in JSON "
        "format.\nReturn JSON only. Do not return Markdown or any extra "
        "explanation.\nUse HH:mm:ss timestamps.\n\nExample output:\n{\n  "
        "\"events\": [\n    {\n      \"start_time\": \"00:00:00\",\n      "
        "\"end_time\": \"00:00:05\",\n      \"event\": \"A person walks toward "
        "the "
        "table holding a cardboard box and places the box on the table.\"\n    "
        "}\n "
        " ]\n}";
constexpr qint64 kMinSegmentMs = 50;
constexpr int kMaxUndoDepth = 100;
constexpr int kAiVideoMaxBytes = 100 * 1024 * 1024;
constexpr qint64 kAiVideoMaxDurationMs = 10 * 60 * 1000;

bool acceptsVideoDrop(const QMimeData* mime) {
    if (!mime->hasUrls()) return false;
    for (const QUrl& url : mime->urls()) {
        const QFileInfo info(url.toLocalFile());
        if (info.isFile() && kVideoExtensions.contains(info.suffix().toLower()))
            return true;
    }
    return false;
}

QString supportedVideoHint() {
    QStringList extensions;
    for (const QString& extension : kVideoExtensions) extensions << extension;
    return extensions.join(QStringLiteral(", "));
}

/** Upstream utils.ms_to_timecode(ms, with_ms=False). */
QString formatTimecode(qint64 ms) {
    const qint64 totalSeconds = std::max<qint64>(0, ms) / 1000;
    QString text =
            QStringLiteral("%1:%2")
                    .arg((totalSeconds / 60) % 60, 2, 10, QLatin1Char('0'))
                    .arg(totalSeconds % 60, 2, 10, QLatin1Char('0'));
    if (totalSeconds >= 3600)
        text.prepend(QStringLiteral("%1:").arg(totalSeconds / 3600, 2, 10,
                                               QLatin1Char('0')));
    return text;
}

QString formatFrameTimecode(qint64 ms, double fps) {
    qint64 totalSeconds = 0;
    int frame = 0;
    if (fps > 0) {
        const int fpsInt = std::max(1, int(std::lround(fps)));
        const qint64 totalFrames =
                qint64(std::llround(double(ms) / 1000.0 * fps));
        totalSeconds = totalFrames / fpsInt;
        frame = int(totalFrames % fpsInt);
    } else {
        totalSeconds = std::max<qint64>(0, ms) / 1000;
    }
    return QStringLiteral("%1:%2:%3:%4")
            .arg(totalSeconds / 3600, 2, 10, QLatin1Char('0'))
            .arg((totalSeconds / 60) % 60, 2, 10, QLatin1Char('0'))
            .arg(totalSeconds % 60, 2, 10, QLatin1Char('0'))
            .arg(frame, 2, 10, QLatin1Char('0'));
}

QString colorFor(int index) {
    return QString::fromLatin1(kLabelPalette[index % 12]);
}

QString videoStem(const QString& path) {
    const QString stem = QFileInfo(path).completeBaseName();
    return stem.isEmpty() ? QStringLiteral("x-anylabeling-action") : stem;
}

QString videoId() {
    return QStringLiteral("s") +
           qtCompatUuidId128(QUuid::createUuid()).left(10);
}

QVector<QImage> videoThumbnails(const QString& path) {
    QVector<QImage> images;
#ifdef HAS_OPENCV_FACE_CAPTURE
    try {
        cv::VideoCapture capture(path.toStdString());
        if (!capture.isOpened()) return images;
        const int frameCount = int(capture.get(cv::CAP_PROP_FRAME_COUNT));
        const int count = std::min(16, frameCount);
        if (count <= 0) return images;
        images.reserve(count);
        for (int i = 0; i < count; ++i) {
            const int frameIndex =
                    count == 1 ? 0
                               : int(std::llround(double(i) * (frameCount - 1) /
                                                  (count - 1)));
            if (!capture.set(cv::CAP_PROP_POS_FRAMES, frameIndex)) continue;
            cv::Mat frame;
            if (!capture.read(frame) || frame.empty()) continue;
            const QImage image = VideoPlaybackWidget::cvMatToQImage(frame);
            if (!image.isNull())
                images.append(
                        image.scaledToWidth(160, Qt::SmoothTransformation));
        }
    } catch (const cv::Exception&) {
        images.clear();
    }
#else
    Q_UNUSED(path)
#endif
    return images;
}

QPixmap colorDot(const QColor& color, int size = 12) {
    QPixmap pixmap(size, size);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setBrush(color);
    painter.setPen(Qt::NoPen);
    painter.drawEllipse(1, 1, size - 2, size - 2);
    return pixmap;
}

// ---- dialog-scoped styles (port of video_classifier/style.py) ---------------

QString style(const QString& selector, const QString& body);
QString iconButtonStyle(const VideoClassifierTheme& t);
QString sliderStyle(const VideoClassifierTheme& t);
QString segmentListStyle(const VideoClassifierTheme& t);
QString timelineScrollBarStyle(const VideoClassifierTheme& t);
QString okButtonStyle(const VideoClassifierTheme& t);
QString cancelButtonStyle(const VideoClassifierTheme& t);

QString style(const QString& selector, const QString& body) {
    return selector + QStringLiteral(" { ") + body + QStringLiteral(" }\n");
}

QString dialogStyle(const VideoClassifierTheme& t) {
    QString css;
    css += style(QStringLiteral("QDialog"),
                 QStringLiteral("background-color: %1; color: %2")
                         .arg(t.background, t.text));
    css += style(
            QStringLiteral("QFrame#XvaPreviewPanel, QFrame#XvaTimelinePanel"),
            QStringLiteral("background-color: %1; border: 1px solid %2; "
                           "border-radius: 8px")
                    .arg(t.background, t.border));
    css += style(
            QStringLiteral("QFrame#XvaPreviewHeader, QFrame#XvaPreviewFooter, "
                           "QFrame#XvaTimelineToolbar"),
            QStringLiteral("background-color: %1; border: none")
                    .arg(t.backgroundSecondary));
    css += style(
            QStringLiteral("QWidget#XvaZoomPanel"),
            QStringLiteral("background-color: %1; border-top: 1px solid %2")
                    .arg(t.backgroundSecondary, t.border));
    css += style(QStringLiteral("QFrame#XvaPanel"),
                 QStringLiteral("background-color: %1; border: 1px solid %2; "
                                "border-radius: 8px")
                         .arg(t.background, t.border));
    css += style(QStringLiteral("QSplitter::handle"),
                 QStringLiteral("background-color: transparent"));
    css += style(QStringLiteral("QSplitter::handle:horizontal"),
                 QStringLiteral("width: 8px"));
    css += style(
            QStringLiteral("QLabel"),
            QStringLiteral("color: %1; background: transparent").arg(t.text));
    css += style(QStringLiteral("QLabel#XvaPanelTitle"),
                 QStringLiteral("color: %1; font-size: 13px; font-weight: 600")
                         .arg(t.text));
    css += style(QStringLiteral("QLabel#XvaFileTitle"),
                 QStringLiteral("color: %1; font-size: 14px; font-weight: 600")
                         .arg(t.text));
    css += style(
            QStringLiteral("QLabel#XvaMetaLabel, QLabel#XvaTimelineHint"),
            QStringLiteral("color: %1; font-size: 12px").arg(t.textSecondary));
    css += style(QStringLiteral("QLabel#XvaCurrentTimeLabel"),
                 QStringLiteral("color: %1; font-family: monospace; "
                                "font-size: 13px; font-weight: 700")
                         .arg(t.primary));
    css += style(QStringLiteral("QLabel#XvaDurationLabel"),
                 QStringLiteral("color: %1; font-family: monospace; "
                                "font-size: 13px")
                         .arg(t.text));
    css += style(QStringLiteral("QLabel#XvaDropZoneTitle"),
                 QStringLiteral("color: %1; font-size: 16px; font-weight: 600")
                         .arg(t.text));
    css += style(
            QStringLiteral("QLabel#XvaDropZoneHint"),
            QStringLiteral("color: %1; font-size: 12px").arg(t.textSecondary));
    css += style(QStringLiteral("QLabel#XvaShortcutTitle"),
                 QStringLiteral("color: %1; font-size: 13px; font-weight: 600")
                         .arg(t.text));
    css += style(QStringLiteral("QLabel#XvaShortcutHeader"),
                 QStringLiteral("color: %1; font-size: 11px; font-weight: 600")
                         .arg(t.textSecondary));
    css += style(QStringLiteral("QLabel#XvaShortcutKey"),
                 QStringLiteral("color: %1; font-family: monospace; "
                                "font-size: 12px")
                         .arg(t.text));
    css += style(
            QStringLiteral("QLabel#XvaShortcutAction"),
            QStringLiteral("color: %1; font-size: 12px").arg(t.textSecondary));
    css += style(
            QStringLiteral("QWidget#XvaShortcutPanel"),
            QStringLiteral("background-color: %1").arg(t.backgroundSecondary));
    css += style(
            QStringLiteral("QPlainTextEdit#XvaSegmentDescription"),
            QStringLiteral("background-color: %1; color: %2; border: 1px "
                           "solid %3; border-radius: 8px; padding: 7px 8px")
                    .arg(t.backgroundSecondary, t.text, t.borderLight));
    css += style(QStringLiteral("QPlainTextEdit#XvaSegmentDescription:focus"),
                 QStringLiteral("border-color: %1").arg(t.primary));
    css += style(
            QStringLiteral("QPlainTextEdit#XvaSegmentDescription:disabled"),
            QStringLiteral("background-color: %1; color: %2")
                    .arg(t.surface, t.textSecondary));
    css += style(QStringLiteral("QMenu"),
                 QStringLiteral("background-color: %1; color: %2; border: 1px "
                                "solid %3; border-radius: 6px; padding: 6px 0")
                         .arg(t.backgroundSecondary, t.text, t.border));
    css += style(
            QStringLiteral("QMenu::item"),
            QStringLiteral("padding: 7px 28px 7px 32px; min-height: 20px"));
    css += style(QStringLiteral("QMenu::item:selected"),
                 QStringLiteral("background-color: %1").arg(t.surfaceHover));
    css += style(
            QStringLiteral("QMenu::separator"),
            QStringLiteral("height: 1px; background-color: %1; margin: 4px 0")
                    .arg(t.border));
    css += style(QStringLiteral("QMenu#XvaSegmentMenu, QMenu#XvaShortcutMenu"),
                 QStringLiteral("padding: 0px"));
    css += style(QStringLiteral("QMenu#XvaSegmentMenu"),
                 QStringLiteral("border-radius: 0px"));
    css += style(QStringLiteral("QMenu#XvaShortcutMenu"),
                 QStringLiteral("border-radius: 6px"));
    css += style(QStringLiteral("QMenu#XvaSegmentMenu::separator"),
                 QStringLiteral("margin: 0px"));
    css += iconButtonStyle(t);
    css += sliderStyle(t);
    css += segmentListStyle(t);
    css += timelineScrollBarStyle(t);
    return css;
}

QString iconButtonStyle(const VideoClassifierTheme& t) {
    QString css;
    css += style(
            QStringLiteral("QPushButton[xvaIconButton=\"true\"]"),
            QStringLiteral("background: transparent; border: 1px solid "
                           "transparent; border-radius: 5px; padding: 0px; "
                           "color: %1; min-width: 24px; max-width: 24px; "
                           "min-height: 24px; max-height: 24px")
                    .arg(t.text));
    css += style(QStringLiteral("QPushButton[xvaIconButton=\"true\"]:hover"),
                 QStringLiteral("background-color: %1; border-color: %2")
                         .arg(t.surface, t.borderLight));
    css += style(QStringLiteral("QPushButton[xvaIconButton=\"true\"]:pressed, "
                                "QPushButton[xvaIconButton=\"true\"]:checked"),
                 QStringLiteral("background-color: %1").arg(t.surfaceHover));
    css += style(QStringLiteral("QPushButton[xvaIconButton=\"true\"]:checked"),
                 QStringLiteral("border-color: %1").arg(t.primary));
    css += style(QStringLiteral("QPushButton[xvaIconButton=\"true\"]:disabled"),
                 QStringLiteral("color: %1; border-color: transparent; "
                                "background: transparent")
                         .arg(t.textSecondary));
    return css;
}

QString sliderStyle(const VideoClassifierTheme& t) {
    QString css;
    css += style(QStringLiteral("QSlider#XvaSlider::groove:horizontal"),
                 QStringLiteral("height: 4px; border-radius: 2px; "
                                "background: %1")
                         .arg(t.borderLight));
    css += style(QStringLiteral("QSlider#XvaSlider::sub-page:horizontal"),
                 QStringLiteral("height: 4px; border-radius: 2px; "
                                "background: %1")
                         .arg(t.primary));
    css += style(QStringLiteral("QSlider#XvaSlider::handle:horizontal"),
                 QStringLiteral("width: 14px; height: 14px; margin: -5px 0; "
                                "border-radius: 7px; background: %1; "
                                "border: 1px solid %2")
                         .arg(t.background, t.borderLight));
    css += style(QStringLiteral("QSlider#XvaSlider::handle:horizontal:hover"),
                 QStringLiteral("border-color: %1").arg(t.primary));
    return css;
}

QString segmentListStyle(const VideoClassifierTheme& t) {
    QString css;
    css += style(QStringLiteral("QListWidget[xvaList=\"true\"]"),
                 QStringLiteral("background-color: %1; color: %2; border: 1px "
                                "solid %3; border-radius: 8px; padding: 3px; "
                                "outline: none")
                         .arg(t.backgroundSecondary, t.text, t.borderLight));
    css += style(QStringLiteral("QListWidget[xvaList=\"true\"]::item"),
                 QStringLiteral("padding: 7px 8px; border-radius: 6px"));
    css += style(QStringLiteral("QListWidget[xvaList=\"true\"]::item:hover"),
                 QStringLiteral("background-color: %1").arg(t.surfaceHover));
    css += style(QStringLiteral("QListWidget[xvaList=\"true\"]::item:selected"),
                 QStringLiteral("background-color: %1; color: white")
                         .arg(t.primary));
    css += style(
            QStringLiteral("QListWidget[xvaList=\"true\"] QScrollBar:vertical"),
            QStringLiteral("background: %1; width: 12px; margin: 12px 0; "
                           "border: none")
                    .arg(t.backgroundSecondary));
    css += style(QStringLiteral("QListWidget[xvaList=\"true\"] "
                                "QScrollBar::handle:vertical"),
                 QStringLiteral("background: %1; min-height: 34px; "
                                "border-radius: 5px")
                         .arg(t.scrollbar));
    css += style(QStringLiteral("QListWidget[xvaList=\"true\"] "
                                "QScrollBar::handle:vertical:hover"),
                 QStringLiteral("background: %1").arg(t.scrollbarHover));
    css += style(QStringLiteral("QListWidget[xvaList=\"true\"] "
                                "QScrollBar::add-line:vertical, "
                                "QListWidget#XvaList "
                                "QScrollBar::sub-line:vertical"),
                 QStringLiteral("height: 0px; background: transparent; "
                                "border: none; image: none"));
    return css;
}

QString timelineScrollBarStyle(const VideoClassifierTheme& t) {
    QString css;
    css += style(QStringLiteral("QScrollBar#XvaTimelineScrollBar:horizontal"),
                 QStringLiteral("border: none; background-color: %1; "
                                "height: 8px; margin: 0")
                         .arg(t.backgroundSecondary));
    css += style(QStringLiteral(
                         "QScrollBar#XvaTimelineScrollBar::handle:horizontal"),
                 QStringLiteral("background-color: %1; min-width: 20px; "
                                "border-radius: 4px")
                         .arg(t.scrollbar));
    css += style(
            QStringLiteral(
                    "QScrollBar#XvaTimelineScrollBar::handle:horizontal:hover"),
            QStringLiteral("background-color: %1").arg(t.scrollbarHover));
    css += style(QStringLiteral("QScrollBar#XvaTimelineScrollBar::handle:"
                                "horizontal:disabled"),
                 QStringLiteral("background: transparent"));
    css += style(
            QStringLiteral(
                    "QScrollBar#XvaTimelineScrollBar::add-line:horizontal, "
                    "QScrollBar#XvaTimelineScrollBar::sub-line:horizontal"),
            QStringLiteral("width: 0; border: none; background: transparent"));
    return css;
}

QString dropZoneStyle(const VideoClassifierTheme& t) {
    QString css;
    css += style(QStringLiteral("QFrame#XvaDropZone"),
                 QStringLiteral("background-color: %1; border: 2px dashed %2; "
                                "border-radius: 8px")
                         .arg(t.backgroundSecondary, t.border));
    css += style(QStringLiteral("QFrame#XvaDropZone[hover=\"true\"]"),
                 QStringLiteral("border-color: %1; background-color: %2")
                         .arg(t.primary, t.surface));
    return css;
}

QString okButtonStyle(const VideoClassifierTheme& t) {
    QString css;
    css += style(
            QStringLiteral("QPushButton#XvaDialogPrimaryButton"),
            QStringLiteral("background-color: %1; color: white; "
                           "border: none; border-radius: 8px; "
                           "font-weight: 500; min-width: 100px; height: 36px")
                    .arg(t.primary));
    css += style(QStringLiteral("QPushButton#XvaDialogPrimaryButton:hover"),
                 QStringLiteral("background-color: %1").arg(t.primaryHover));
    css += style(QStringLiteral("QPushButton#XvaDialogPrimaryButton:pressed"),
                 QStringLiteral("background-color: %1").arg(t.primaryPressed));
    return css;
}

QString cancelButtonStyle(const VideoClassifierTheme& t) {
    QString css;
    css += style(
            QStringLiteral("QPushButton#XvaDialogSecondaryButton, "
                           "QPushButton#ImportVideoLabels"),
            QStringLiteral("background-color: %1; color: %2; border: 1px "
                           "solid %3; border-radius: 8px; font-weight: 500; "
                           "min-width: 100px; height: 36px")
                    .arg(t.surface, t.text, t.borderLight));
    css += style(QStringLiteral("QPushButton#XvaDialogSecondaryButton:hover, "
                                "QPushButton#ImportVideoLabels:hover"),
                 QStringLiteral("background-color: %1").arg(t.surfaceHover));
    css += style(QStringLiteral("QPushButton#XvaDialogSecondaryButton:pressed, "
                                "QPushButton#ImportVideoLabels:pressed"),
                 QStringLiteral("background-color: %1").arg(t.surfacePressed));
    return css;
}

QString lineEditStyle(const VideoClassifierTheme& t) {
    QString css;
    css += style(QStringLiteral("QLineEdit"),
                 QStringLiteral("background-color: %1; color: %2; border: 1px "
                                "solid %3; border-radius: 6px; padding: 0 8px")
                         .arg(t.background, t.text, t.borderLight));
    css += style(QStringLiteral("QLineEdit:focus"),
                 QStringLiteral("border-color: %1").arg(t.primary));
    return css;
}

QString labelSettingsStyle(const VideoClassifierTheme& t) {
    QString css = dialogStyle(t) + okButtonStyle(t) + cancelButtonStyle(t) +
                  lineEditStyle(t);
    css += style(QStringLiteral("QTableWidget#XvaLabelSettingsTable"),
                 QStringLiteral("background-color: %1; color: %2; border: 1px "
                                "solid %3; border-radius: 8px; gridline-color: "
                                "transparent; outline: none")
                         .arg(t.backgroundSecondary, t.text, t.border));
    css += style(QStringLiteral("QTableWidget#XvaLabelSettingsTable::item"),
                 QStringLiteral("padding: 4px 8px; border: none"));
    css += style(QStringLiteral("QHeaderView::section"),
                 QStringLiteral("background-color: %1; color: %2; border: "
                                "none; border-bottom: 1px solid %3; "
                                "padding: 6px 8px; font-size: 11px; "
                                "font-weight: 600")
                         .arg(t.surface, t.textSecondary, t.border));
    css += style(QStringLiteral("QPushButton#XvaColorButton"),
                 QStringLiteral("background: transparent; border: 1px solid "
                                "transparent; border-radius: 6px; padding: 0"));
    css += style(QStringLiteral("QPushButton#XvaColorButton:hover"),
                 QStringLiteral("background-color: %1; border-color: %2")
                         .arg(t.surfaceHover, t.borderLight));
    return css;
}

QString exportStyle(const VideoClassifierTheme& t) {
    QString css = dialogStyle(t) + okButtonStyle(t) + cancelButtonStyle(t);
    css += style(QStringLiteral("QLabel, QCheckBox"),
                 QStringLiteral("color: %1; background: transparent; "
                                "font-size: 13px")
                         .arg(t.text));
    css += style(QStringLiteral("QLabel#XvaExportSectionTitle"),
                 QStringLiteral("font-weight: 600"));
    css += style(
            QStringLiteral("QLabel#XvaExportHint, QLabel#XvaExportFieldLabel"),
            QStringLiteral("color: %1; font-size: 11px").arg(t.textSecondary));
    css += style(QStringLiteral("QFrame#XvaExportSection"),
                 QStringLiteral("background-color: %1; border: 1px solid %2; "
                                "border-radius: 8px")
                         .arg(t.backgroundSecondary, t.border));
    css += style(
            QStringLiteral("QLineEdit, QSpinBox"),
            QStringLiteral("background-color: %1; color: %2; border: 1px "
                           "solid %3; border-radius: 4px; min-height: 30px; "
                           "padding: 0 9px")
                    .arg(t.backgroundSecondary, t.text, t.borderLight));
    css += style(QStringLiteral("QLineEdit:focus, QSpinBox:focus"),
                 QStringLiteral("border: 1px solid %1").arg(t.highlight));
    css += style(QStringLiteral("QSpinBox::up-button, QSpinBox::down-button, "
                                "QSpinBox::up-arrow, QSpinBox::down-arrow"),
                 QStringLiteral("width: 0px; height: 0px; border: none; "
                                "image: none"));
    css += style(
            QStringLiteral("QCheckBox::indicator"),
            QStringLiteral("width: 16px; height: 16px; border-radius: 4px; "
                           "border: 1px solid %1; background-color: %2")
                    .arg(t.borderLight, t.background));
    css += style(QStringLiteral("QCheckBox::indicator:checked"),
                 QStringLiteral("background-color: %1; border-color: %1")
                         .arg(t.primary));
    return css;
}

/** Upstream icons.themed_icon: SVG rendered at 2x and tinted with a role color.
 */
QIcon themedSvg(const QString& name,
                const QColor& color,
                const QColor& disabledColor,
                int size) {
    QFile svg(QString::fromLatin1(kIconPrefix) + name + QStringLiteral(".svg"));
    if (!svg.open(QIODevice::ReadOnly))
        return QIcon(QString::fromLatin1(kIconPrefix) + name +
                     QStringLiteral(".png"));
    QByteArray data = svg.readAll();
    data.replace("currentColor", "#ffffff");
    QSvgRenderer renderer(data);
    if (!renderer.isValid()) return QIcon();
    const int realSize = size * 2;
    QPixmap source(realSize, realSize);
    source.fill(Qt::transparent);
    {
        QPainter painter(&source);
        renderer.render(&painter);
    }
    const auto tinted = [&](const QColor& fill) {
        QPixmap pixmap = source.copy();
        QPainter painter(&pixmap);
        painter.setCompositionMode(QPainter::CompositionMode_SourceIn);
        painter.fillRect(pixmap.rect(), fill);
        return pixmap;
    };
    QIcon icon;
    icon.addPixmap(tinted(color), QIcon::Normal);
    icon.addPixmap(tinted(disabledColor), QIcon::Disabled);
    return icon;
}

QIcon plainSvg(const QString& name) {
    return QIcon(QString::fromLatin1(kIconPrefix) + name +
                 QStringLiteral(".svg"));
}

QLabel* panelTitle(const QString& text, QWidget* parent) {
    auto* label = new QLabel(text, parent);
    label->setObjectName(QStringLiteral("XvaPanelTitle"));
    label->setAlignment(Qt::AlignCenter);
    return label;
}

/** Grid header: min 64 | stretch | min 64, title centered, actions right. */
QGridLayout* panelHeader(const QString& title,
                         QWidget* actions,
                         QWidget* parent) {
    auto* header = new QGridLayout;
    header->setContentsMargins(0, 0, 0, 0);
    header->setColumnMinimumWidth(0, 64);
    header->setColumnStretch(1, 1);
    header->setColumnMinimumWidth(2, 64);
    header->addWidget(panelTitle(title, parent), 0, 1);
    if (actions) header->addWidget(actions, 0, 2, Qt::AlignRight);
    return header;
}

QFrame* panelFrame(QWidget* parent) {
    auto* frame = new QFrame(parent);
    frame->setObjectName(QStringLiteral("XvaPanel"));
    return frame;
}

// ---- auxiliary widgets
// -------------------------------------------------------

/** Empty-state widget: dashed border + drag/drop + click-to-load. */
class DropZone final : public QFrame {
public:
    std::function<void(const QString&)> videoSelected;
    explicit DropZone(const VideoClassifierTheme& theme, QWidget* parent)
        : QFrame(parent), m_theme(theme) {
        setObjectName(QStringLiteral("XvaDropZone"));
        setAcceptDrops(true);
        setCursor(Qt::PointingHandCursor);
        setProperty("hover", false);
        auto* layout = new QVBoxLayout(this);
        layout->setContentsMargins(40, 40, 40, 40);
        layout->setSpacing(12);
        layout->setAlignment(Qt::AlignCenter);
        auto* iconLabel = new QLabel(this);
        iconLabel->setObjectName(QStringLiteral("XvaDropZoneIcon"));
        iconLabel->setAlignment(Qt::AlignCenter);
        iconLabel->setPixmap(themedSvg(QStringLiteral("video"),
                                       QColor(m_theme.primary),
                                       QColor(Qt::gray), 64)
                                     .pixmap(64, 64));
        layout->addWidget(iconLabel, 0, Qt::AlignCenter);
        auto* titleLabel =
                new QLabel(tr("Drop a video here or click to load"), this);
        titleLabel->setObjectName(QStringLiteral("XvaDropZoneTitle"));
        titleLabel->setAlignment(Qt::AlignCenter);
        layout->addWidget(titleLabel);
        auto* hintLabel =
                new QLabel(tr("Supported: ") + supportedVideoHint(), this);
        hintLabel->setObjectName(QStringLiteral("XvaDropZoneHint"));
        hintLabel->setAlignment(Qt::AlignCenter);
        hintLabel->setWordWrap(true);
        layout->addWidget(hintLabel);
    }

protected:
    void dragEnterEvent(QDragEnterEvent* event) override {
        if (acceptsVideoDrop(event->mimeData())) {
            event->acceptProposedAction();
            setHover(true);
        } else {
            event->ignore();
        }
    }
    void dragLeaveEvent(QDragLeaveEvent* event) override {
        setHover(false);
        QFrame::dragLeaveEvent(event);
    }
    void dragMoveEvent(QDragMoveEvent* event) override {
        if (acceptsVideoDrop(event->mimeData()))
            event->acceptProposedAction();
        else
            event->ignore();
    }
    void dropEvent(QDropEvent* event) override {
        setHover(false);
        for (const QUrl& url : event->mimeData()->urls()) {
            const QString local = url.toLocalFile();
            const QFileInfo info(local);
            if (info.isFile() &&
                kVideoExtensions.contains(info.suffix().toLower())) {
                event->acceptProposedAction();
                if (videoSelected) videoSelected(local);
                return;
            }
        }
        event->ignore();
    }
    void mousePressEvent(QMouseEvent* event) override {
        if (event->button() == Qt::LeftButton) {
            const QString path = QFileDialog::getOpenFileName(
                    this, tr("Open video"), QString(),
                    kVideoNameFilter.join(QStringLiteral(";;")));
            if (!path.isEmpty() && videoSelected) videoSelected(path);
            return;
        }
        QFrame::mousePressEvent(event);
    }

private:
    void setHover(bool hover) {
        setProperty("hover", hover);
        style()->unpolish(this);
        style()->polish(this);
        update();
    }
    VideoClassifierTheme m_theme;
};

class LabelNameDialog final : public QDialog {
public:
    LabelNameDialog(const QString& title,
                    const QString& text,
                    const VideoClassifierTheme& theme,
                    QWidget* parent)
        : QDialog(parent), m_theme(theme) {
        setObjectName(QStringLiteral("XvaLabelNameDialog"));
        setWindowTitle(title);
        setModal(true);
        setFixedWidth(360);
        QString css = dialogStyle(m_theme) + lineEditStyle(m_theme) +
                      okButtonStyle(m_theme) + cancelButtonStyle(m_theme);
        setStyleSheet(css);
        auto* layout = new QVBoxLayout(this);
        layout->setContentsMargins(18, 16, 18, 16);
        layout->setSpacing(12);
        m_edit = new QLineEdit(text, this);
        m_edit->setFixedHeight(32);
        m_edit->selectAll();
        layout->addWidget(m_edit);
        auto* buttons = new QHBoxLayout;
        buttons->setSpacing(8);
        auto* cancel = new QPushButton(tr("Cancel"), this);
        cancel->setObjectName(QStringLiteral("XvaDialogSecondaryButton"));
        auto* ok = new QPushButton(tr("OK"), this);
        ok->setObjectName(QStringLiteral("XvaDialogPrimaryButton"));
        ok->setDefault(true);
        buttons->addStretch(1);
        buttons->addWidget(cancel);
        buttons->addWidget(ok);
        layout->addLayout(buttons);
        connect(cancel, &QPushButton::clicked, this, &QDialog::reject);
        connect(ok, &QPushButton::clicked, this, &QDialog::accept);
        connect(m_edit, &QLineEdit::returnPressed, this, &QDialog::accept);
    }
    QString name() const { return m_edit->text().trimmed(); }

private:
    VideoClassifierTheme m_theme;
    QLineEdit* m_edit = nullptr;
};

class LabelColorButton final : public QPushButton {
    Q_OBJECT

public:
    LabelColorButton(const QColor& color, QWidget* parent)
        : QPushButton(parent) {
        setObjectName(QStringLiteral("XvaColorButton"));
        setFixedSize(28, 28);
        setIconSize(QSize(18, 18));
        setColor(color);
    }
    QColor color() const { return m_color; }
    void setColor(const QColor& color) {
        m_color = color;
        setIcon(colorDot(color, 18));
    }

private:
    QColor m_color;
};

/** Five-column label manager: # / Category / Delete / Name / Color. */
class LabelSettingsDialog final : public QDialog {
public:
    LabelSettingsDialog(const QStringList& labels,
                        const QHash<QString, QColor>& colors,
                        const VideoClassifierTheme& theme,
                        QWidget* parent)
        : QDialog(parent), m_theme(theme) {
        setObjectName(QStringLiteral("VideoLabelSettings"));
        setWindowTitle(tr("Label Settings"));
        setModal(true);
        resize(560, 320);
        setStyleSheet(labelSettingsStyle(m_theme));
        auto* layout = new QVBoxLayout(this);
        layout->setContentsMargins(16, 16, 16, 16);
        layout->setSpacing(12);
        m_table = new QTableWidget(this);
        m_table->setObjectName(QStringLiteral("VideoLabelSettingsTable"));
        m_table->setColumnCount(5);
        m_table->setHorizontalHeaderLabels({tr("#"), tr("Category"),
                                            tr("Delete"), tr("Name"),
                                            tr("Color")});
        m_table->verticalHeader()->setDefaultSectionSize(40);
        m_table->verticalHeader()->setVisible(false);
        m_table->horizontalHeader()->setFixedHeight(34);
        m_table->horizontalHeader()->setDefaultAlignment(Qt::AlignCenter);
        m_table->setSelectionMode(QAbstractItemView::NoSelection);
        m_table->setFocusPolicy(Qt::NoFocus);
        m_table->setShowGrid(false);
        auto* header = m_table->horizontalHeader();
        header->setSectionResizeMode(0, QHeaderView::ResizeToContents);
        header->setSectionResizeMode(1, QHeaderView::Fixed);
        m_table->setColumnWidth(1, 120);
        header->setSectionResizeMode(2, QHeaderView::ResizeToContents);
        header->setSectionResizeMode(3, QHeaderView::Stretch);
        header->setSectionResizeMode(4, QHeaderView::ResizeToContents);
        layout->addWidget(m_table, 1);
        QStringList sorted = labels;
        std::sort(sorted.begin(), sorted.end(),
                  [](const QString& a, const QString& b) {
                      return a.compare(b, Qt::CaseInsensitive) < 0;
                  });
        for (const QString& name : sorted) appendRow(name, colors.value(name));
        auto* buttons = new QHBoxLayout;
        buttons->setSpacing(8);
        auto* upload = new QPushButton(tr("Upload"), this);
        // Keeps its automation name; cancelButtonStyle styles it via that id.
        upload->setObjectName(QStringLiteral("ImportVideoLabels"));
        auto* cancel = new QPushButton(tr("Cancel"), this);
        cancel->setObjectName(QStringLiteral("XvaDialogSecondaryButton"));
        auto* ok = new QPushButton(tr("OK"), this);
        ok->setObjectName(QStringLiteral("XvaDialogPrimaryButton"));
        ok->setDefault(true);
        buttons->addWidget(upload);
        buttons->addStretch(1);
        buttons->addWidget(cancel);
        buttons->addWidget(ok);
        layout->addLayout(buttons);
        connect(cancel, &QPushButton::clicked, this, &QDialog::reject);
        connect(ok, &QPushButton::clicked, this,
                &LabelSettingsDialog::acceptChanges);
        connect(upload, &QPushButton::clicked, this,
                &LabelSettingsDialog::upload);
    }

    /** Accepted rows sorted by final name (original, name, color). */
    struct Change {
        QString original;
        QString name;
        QColor color;
    };
    QVector<Change> changes() const { return m_changes; }
    /** Original names whose rows were checked for deletion. */
    QStringList deleted() const { return m_deleted; }

protected:
    void acceptChanges() {
        m_changes.clear();
        m_deleted.clear();
        QSet<QString> seen;
        for (int row = 0; row < m_table->rowCount(); ++row) {
            const QString origin = original(row);
            if (isDeleted(row)) {
                if (!origin.isEmpty()) m_deleted << origin;
                continue;
            }
            auto* nameEdit =
                    qobject_cast<QLineEdit*>(m_table->cellWidget(row, 3));
            auto* colorContainer = m_table->cellWidget(row, 4);
            auto* colorButton =
                    colorContainer
                            ? colorContainer->findChild<LabelColorButton*>()
                            : nullptr;
            const QString name =
                    (nameEdit ? nameEdit->text().trimmed() : QString());
            // An empty edit keeps the original label name.
            Change change;
            change.original = origin;
            change.name = name.isEmpty() ? origin : name;
            if (change.name.isEmpty()) {
                QMessageBox::information(this, tr("Label Settings"),
                                         tr("Label name cannot be empty."));
                return;
            }
            if (!colorButton || !colorButton->color().isValid())
                change.color = QColor(colorFor(row % 12));
            else
                change.color = colorButton->color();
            if (seen.contains(change.name)) {
                m_changes.clear();
                QMessageBox::warning(this, tr("Label Settings"),
                                     tr("Label names must be unique."));
                return;
            }
            seen.insert(change.name);
            m_changes.append(change);
        }
        std::sort(m_changes.begin(), m_changes.end(),
                  [](const Change& a, const Change& b) {
                      return a.name.compare(b.name, Qt::CaseInsensitive) < 0;
                  });
        if (!m_deleted.isEmpty() &&
            QMessageBox::warning(
                    this, tr("Delete labels"),
                    tr("Deleting these labels will also remove all associated "
                       "segments: %1\n\nContinue?")
                            .arg(m_deleted.join(QStringLiteral(", "))),
                    QMessageBox::Yes | QMessageBox::No,
                    QMessageBox::No) != QMessageBox::Yes) {
            m_changes.clear();
            m_deleted.clear();
            return;
        }
        accept();
    }
    void upload() {
        const QString path = QFileDialog::getOpenFileName(
                this, tr("Upload labels"), QString(),
                tr("Text files (*.txt);;All files (*)"));
        if (path.isEmpty()) return;
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
            QMessageBox::warning(
                    this, tr("Upload labels"),
                    tr("Failed to read labels file: %1").arg(path));
            return;
        }
        QSet<QString> existing;
        for (const QString& name : tableNames()) existing.insert(name);
        int added = 0;
        QTextStream stream(&file);
        while (!stream.atEnd()) {
            const QString name = stream.readLine().trimmed();
            if (name.isEmpty() || existing.contains(name)) continue;
            existing.insert(name);
            appendRow(QString(), QColor(), name);
            ++added;
        }
        if (added > 0) {
            sortRows();
            return;
        }
        QMessageBox::information(this, tr("Upload labels"),
                                 tr("No new labels found."));
    }

    /** Original and edited names currently present in the table. */
    QStringList tableNames() const {
        QStringList names;
        for (int row = 0; row < m_table->rowCount(); ++row) {
            if (!original(row).isEmpty()) names << original(row);
            auto* nameEdit =
                    qobject_cast<QLineEdit*>(m_table->cellWidget(row, 3));
            names << (nameEdit ? nameEdit->text().trimmed() : QString());
        }
        return names;
    }

    void sortRows() {
        struct Row {
            QString original;
            QString name;
            QColor color;
            bool deleted = false;
        };
        QVector<Row> rows;
        for (int row = 0; row < m_table->rowCount(); ++row) {
            auto* nameEdit =
                    qobject_cast<QLineEdit*>(m_table->cellWidget(row, 3));
            auto* container = m_table->cellWidget(row, 4);
            auto* colorButton =
                    container ? container->findChild<LabelColorButton*>()
                              : nullptr;
            Row entry;
            entry.original = original(row);
            entry.name = nameEdit ? nameEdit->text().trimmed() : QString();
            entry.color = colorButton ? colorButton->color() : QColor();
            entry.deleted = isDeleted(row);
            rows.append(entry);
        }
        m_table->setRowCount(0);
        std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
            const QString left = a.name.isEmpty() ? a.original : a.name;
            const QString right = b.name.isEmpty() ? b.original : b.name;
            return left.compare(right, Qt::CaseInsensitive) < 0;
        });
        for (const Row& row : rows) {
            appendRow(row.original, row.color, row.name, row.deleted);
            if (row.original.isEmpty() || row.name.isEmpty()) continue;
            qobject_cast<QLineEdit*>(
                    m_table->cellWidget(m_table->rowCount() - 1, 3))
                    ->setText(row.name);
        }
    }

private:
    void appendRow(const QString& original,
                   const QColor& color,
                   const QString& preset = QString(),
                   bool deleted = false) {
        const int row = m_table->rowCount();
        m_table->insertRow(row);
        auto* indexItem = new QTableWidgetItem(QString::number(row + 1));
        indexItem->setFlags(indexItem->flags() & ~Qt::ItemIsEditable);
        indexItem->setTextAlignment(Qt::AlignCenter);
        m_table->setItem(row, 0, indexItem);
        auto* originalItem = new QTableWidgetItem(
                original.isEmpty() ? tr("(new label)") : original);
        originalItem->setData(Qt::UserRole, original);
        originalItem->setFlags(originalItem->flags() & ~Qt::ItemIsEditable);
        m_table->setItem(row, 1, originalItem);
        auto* checkbox = new QCheckBox;
        checkbox->setEnabled(!original.isEmpty());
        checkbox->setChecked(deleted);
        auto* deleteContainer = new QWidget;
        auto* deleteLayout = new QHBoxLayout(deleteContainer);
        deleteLayout->setContentsMargins(0, 0, 0, 0);
        deleteLayout->setAlignment(Qt::AlignCenter);
        deleteLayout->addWidget(checkbox);
        m_table->setCellWidget(row, 2, deleteContainer);
        auto* nameEdit = new QLineEdit(original.isEmpty() ? preset : QString());
        nameEdit->setFixedHeight(28);
        nameEdit->setEnabled(!deleted);
        m_table->setCellWidget(row, 3, nameEdit);
        auto* colorButton = new LabelColorButton(
                color.isValid() ? color : QColor(colorFor(row % 12)), this);
        auto* colorContainer = new QWidget;
        auto* colorLayout = new QHBoxLayout(colorContainer);
        colorLayout->setContentsMargins(0, 0, 0, 0);
        colorLayout->setAlignment(Qt::AlignCenter);
        colorLayout->addWidget(colorButton);
        m_table->setCellWidget(row, 4, colorContainer);
        connect(checkbox, &QCheckBox::stateChanged, this,
                [this, row, nameEdit](int state) {
                    nameEdit->setEnabled(state != Qt::Checked);
                });
        connect(colorButton, &QPushButton::clicked, this,
                [this, colorButton]() {
                    const QColor color = QColorDialog::getColor(
                            colorButton->color(), this, tr("Pick color"));
                    if (color.isValid()) colorButton->setColor(color);
                });
    }
    bool isDeleted(int row) const {
        auto* container = m_table->cellWidget(row, 2);
        auto* checkbox =
                container ? container->findChild<QCheckBox*>() : nullptr;
        return checkbox && checkbox->isChecked();
    }
    QString original(int row) const {
        auto* item = m_table->item(row, 1);
        return item ? item->data(Qt::UserRole).toString() : QString();
    }

    VideoClassifierTheme m_theme;
    QTableWidget* m_table = nullptr;
    QVector<Change> m_changes;
    QStringList m_deleted;
};

/** Three-section export dialog: Output / Formats / Options. */
class ExportDialog final : public QDialog {
public:
    ExportDialog(const QString& defaultDirectory,
                 const VideoClassifierTheme& theme,
                 QWidget* parent)
        : QDialog(parent), m_theme(theme) {
        setObjectName(QStringLiteral("XvaExportDialog"));
        setWindowTitle(tr("Export Dataset"));
        setModal(true);
        resize(620, 400);
        setMinimumWidth(580);
        setStyleSheet(exportStyle(m_theme));
        auto* layout = new QVBoxLayout(this);
        layout->setContentsMargins(18, 18, 18, 16);
        layout->setSpacing(10);
        auto addSection = [&](const QString& title, QVBoxLayout** body) {
            auto* section = new QFrame(this);
            section->setObjectName(QStringLiteral("XvaExportSection"));
            auto* sectionLayout = new QVBoxLayout(section);
            sectionLayout->setContentsMargins(14, 10, 14, 10);
            sectionLayout->setSpacing(7);
            auto* heading = new QLabel(title, section);
            heading->setObjectName(QStringLiteral("XvaExportSectionTitle"));
            sectionLayout->addWidget(heading);
            layout->addWidget(section);
            *body = sectionLayout;
        };
        QVBoxLayout* outputBody = nullptr;
        addSection(tr("Output"), &outputBody);
        auto* outputRow = new QHBoxLayout;
        m_output = new QLineEdit(defaultDirectory, this);
        outputRow->addWidget(m_output, 1);
        auto* browse = new QPushButton(tr("Browse…"), this);
        browse->setIcon(plainSvg(QStringLiteral("folder")));
        browse->setIconSize(QSize(16, 16));
        outputRow->addWidget(browse);
        outputBody->addLayout(outputRow);
        connect(browse, &QPushButton::clicked, this, [this]() {
            const QString directory = QFileDialog::getExistingDirectory(
                    this, tr("Select output directory"), m_output->text());
            if (!directory.isEmpty()) m_output->setText(directory);
        });

        QVBoxLayout* formatsBody = nullptr;
        addSection(tr("Formats"), &formatsBody);
        m_clips = new QCheckBox(tr("Video clips  (clip mp4)"), this);
        m_clips->setChecked(true);
        m_frames =
                new QCheckBox(tr("Raw frame sequences  (img_00001.jpg)"), this);
        formatsBody->addWidget(m_clips);
        formatsBody->addWidget(m_frames);
        auto* fpsRow = new QHBoxLayout;
        fpsRow->addWidget(
                new QLabel(tr("RawFrames FPS (0 = use source):"), this));
        m_fps = new QSpinBox(this);
        m_fps->setRange(0, 240);
        m_fps->setValue(0);
        m_fps->setFixedWidth(86);
        m_fps->setAlignment(Qt::AlignCenter);
        m_fps->setEnabled(false);
        fpsRow->addWidget(m_fps);
        formatsBody->addLayout(fpsRow);
        connect(m_frames, &QCheckBox::toggled, m_fps, &QSpinBox::setEnabled);

        QVBoxLayout* optionsBody = nullptr;
        addSection(tr("Options"), &optionsBody);
        m_reencode = new QCheckBox(
                tr("Re-encode clips (slower, frame-accurate cuts, libx264)"),
                this);
        optionsBody->addWidget(m_reencode);
        auto* hint = new QLabel(
                tr("When disabled, clips are copied quickly around keyframes. "
                   "Enable this for more accurate start/end cuts."),
                this);
        hint->setObjectName(QStringLiteral("XvaExportHint"));
        hint->setWordWrap(true);
        optionsBody->addWidget(hint);
        m_zip = new QCheckBox(tr("Pack output as .zip"), this);
        m_zip->setChecked(true);
        optionsBody->addWidget(m_zip);

        layout->addStretch(1);
        auto* buttons = new QHBoxLayout;
        buttons->setSpacing(8);
        auto* cancel = new QPushButton(tr("Cancel"), this);
        cancel->setObjectName(QStringLiteral("XvaDialogSecondaryButton"));
        auto* exportButton = new QPushButton(tr("Export"), this);
        exportButton->setObjectName(QStringLiteral("XvaDialogPrimaryButton"));
        exportButton->setDefault(true);
        buttons->addStretch(1);
        buttons->addWidget(cancel);
        buttons->addWidget(exportButton);
        layout->addLayout(buttons);
        connect(cancel, &QPushButton::clicked, this, &QDialog::reject);
        connect(exportButton, &QPushButton::clicked, this, [this]() {
            if (m_output->text().trimmed().isEmpty()) {
                QMessageBox::warning(this, tr("Export Dataset"),
                                     tr("Output directory is required."));
                return;
            }
            if (!m_clips->isChecked() && !m_frames->isChecked()) {
                QMessageBox::warning(this, tr("Export Dataset"),
                                     tr("Pick at least one output format."));
                return;
            }
            accept();
        });
    }
    QString outputDirectory() const { return m_output->text().trimmed(); }
    bool includeVideo() const { return m_clips->isChecked(); }
    bool includeRawFrames() const { return m_frames->isChecked(); }
    int rawFrameFps() const { return m_fps->value(); }
    bool reEncodeVideo() const { return m_reencode->isChecked(); }
    bool zipOutput() const { return m_zip->isChecked(); }

private:
    VideoClassifierTheme m_theme;
    QLineEdit* m_output = nullptr;
    QCheckBox* m_clips = nullptr;
    QCheckBox* m_frames = nullptr;
    QCheckBox* m_reencode = nullptr;
    QCheckBox* m_zip = nullptr;
    QSpinBox* m_fps = nullptr;
};

/** Label + description editor for one segment. */
class SegmentEditDialog final : public QDialog {
public:
    SegmentEditDialog(const QStringList& labels,
                      int currentIndex,
                      const QString& description,
                      const VideoClassifierTheme& theme,
                      QWidget* parent)
        : QDialog(parent) {
        setObjectName(QStringLiteral("XvaSegmentEditDialog"));
        setWindowTitle(tr("Edit segment"));
        setModal(true);
        resize(520, 360);
        setMinimumSize(420, 260);
        QString css = dialogStyle(theme) + okButtonStyle(theme) +
                      cancelButtonStyle(theme);
        css += ::style(
                QStringLiteral("QComboBox"),
                QStringLiteral("background-color: %1; color: %2; border: "
                               "1px solid %3; border-radius: 6px; padding: "
                               "3px 8px; min-height: 32px")
                        .arg(theme.backgroundSecondary, theme.text,
                             theme.borderLight));
        setStyleSheet(css);
        auto* layout = new QVBoxLayout(this);
        layout->setContentsMargins(18, 16, 18, 16);
        layout->setSpacing(12);
        m_labels = new QComboBox(this);
        m_labels->setFixedHeight(32);
        m_labels->addItems(labels);
        if (currentIndex >= 0 && currentIndex < m_labels->count())
            m_labels->setCurrentIndex(currentIndex);
        layout->addWidget(m_labels);
        m_description = new QPlainTextEdit(description, this);
        m_description->setObjectName(QStringLiteral("XvaSegmentDescription"));
        m_description->setPlaceholderText(tr("Description"));
        m_description->setMinimumHeight(200);
        layout->addWidget(m_description, 1);
        auto* buttons = new QHBoxLayout;
        buttons->setSpacing(8);
        auto* cancel = new QPushButton(tr("Cancel"), this);
        cancel->setObjectName(QStringLiteral("XvaDialogSecondaryButton"));
        auto* ok = new QPushButton(tr("OK"), this);
        ok->setObjectName(QStringLiteral("XvaDialogPrimaryButton"));
        ok->setDefault(true);
        buttons->addStretch(1);
        buttons->addWidget(cancel);
        buttons->addWidget(ok);
        layout->addLayout(buttons);
        connect(cancel, &QPushButton::clicked, this, &QDialog::reject);
        connect(ok, &QPushButton::clicked, this, &QDialog::accept);
    }
    int labelIndex() const { return m_labels->currentIndex(); }
    QString description() const { return m_description->toPlainText(); }

private:
    QComboBox* m_labels = nullptr;
    QPlainTextEdit* m_description = nullptr;
};

/** Prompt editor for the AI video description. */
class AIDescriptionDialog final : public QDialog {
public:
    AIDescriptionDialog(const QString& modelName,
                        const QString& prompt,
                        bool allowFullVideo,
                        const VideoClassifierTheme& theme,
                        QWidget* parent)
        : QDialog(parent) {
        setObjectName(QStringLiteral("XvaAIDescriptionDialog"));
        setWindowTitle(tr("AI Description"));
        setModal(true);
        resize(560, 380);
        setMinimumSize(480, 340);
        setStyleSheet(dialogStyle(theme) + okButtonStyle(theme) +
                      cancelButtonStyle(theme));
        auto* layout = new QVBoxLayout(this);
        layout->setContentsMargins(18, 16, 18, 16);
        layout->setSpacing(10);
        auto* modelLabel =
                new QLabel(tr("Current model: %1").arg(modelName), this);
        modelLabel->setObjectName(QStringLiteral("XvaMetaLabel"));
        layout->addWidget(modelLabel);
        m_fullVideo = new QCheckBox(tr("Use full video"), this);
        m_fullVideo->setVisible(allowFullVideo);
        layout->addWidget(m_fullVideo);
        m_prompt = new QPlainTextEdit(prompt, this);
        m_prompt->setObjectName(QStringLiteral("XvaSegmentDescription"));
        m_prompt->setMinimumHeight(160);
        layout->addWidget(m_prompt, 1);
        auto* tip =
                new QLabel(tr("Tip: The AI model is configured in Chatbot.\n"
                              "Review the prompt before generating."),
                           this);
        tip->setObjectName(QStringLiteral("XvaMetaLabel"));
        layout->addWidget(tip);
        auto* buttons = new QHBoxLayout;
        buttons->setSpacing(8);
        auto* cancel = new QPushButton(tr("Cancel"), this);
        cancel->setObjectName(QStringLiteral("XvaDialogSecondaryButton"));
        auto* generate = new QPushButton(tr("Generate"), this);
        generate->setObjectName(QStringLiteral("XvaDialogPrimaryButton"));
        generate->setDefault(true);
        buttons->addStretch(1);
        buttons->addWidget(cancel);
        buttons->addWidget(generate);
        layout->addLayout(buttons);
        connect(cancel, &QPushButton::clicked, this, &QDialog::reject);
        connect(generate, &QPushButton::clicked, this, &QDialog::accept);
    }
    bool useFullVideo() const { return m_fullVideo->isChecked(); }
    QString prompt() const { return m_prompt->toPlainText(); }

private:
    QCheckBox* m_fullVideo = nullptr;
    QPlainTextEdit* m_prompt = nullptr;
};

/** Upstream _build_shortcuts_panel: a two-column key/action table in a menu. */
void showShortcutPanel(QWidget* parent,
                       QPushButton* anchor,
                       const VideoClassifierTheme& theme) {
    QMenu menu(parent);
    menu.setObjectName(QStringLiteral("XvaShortcutMenu"));
    auto* panel = new QWidget(&menu);
    panel->setObjectName(QStringLiteral("XvaShortcutPanel"));
    auto* grid = new QGridLayout(panel);
    grid->setContentsMargins(14, 12, 14, 12);
    grid->setHorizontalSpacing(18);
    grid->setVerticalSpacing(8);
    auto* title = new QLabel(QObject::tr("Shortcuts"), panel);
    title->setObjectName(QStringLiteral("XvaShortcutTitle"));
    grid->addWidget(title, 0, 0, 1, 2);
    auto* keyHeader = new QLabel(QObject::tr("Key"), panel);
    keyHeader->setObjectName(QStringLiteral("XvaShortcutHeader"));
    auto* actionHeader = new QLabel(QObject::tr("Action"), panel);
    actionHeader->setObjectName(QStringLiteral("XvaShortcutHeader"));
    grid->addWidget(keyHeader, 1, 0);
    grid->addWidget(actionHeader, 1, 1);
    const std::pair<QString, QString> rows[] = {
            {QStringLiteral("Space"), QObject::tr("Play / Pause")},
            {QStringLiteral("← / →"), QObject::tr("Previous / next frame")},
            {QStringLiteral("Shift+← / →"), QObject::tr("Back / forward 1 s")},
            {QStringLiteral(","), QObject::tr("Previous segment")},
            {QStringLiteral("."), QObject::tr("Next segment")},
            {QStringLiteral("I / O"), QObject::tr("Mark in / mark out")},
            {QStringLiteral("Enter"), QObject::tr("Commit marked range")},
            {QStringLiteral("Delete"), QObject::tr("Delete selected segment")},
            {QStringLiteral("Backspace"),
             QObject::tr("Delete selected segment")},
            {QStringLiteral("Ctrl+S"), QObject::tr("Save annotations")},
            {QStringLiteral("Ctrl+Z"), QObject::tr("Undo")},
            {QStringLiteral("Ctrl+Shift+Z"), QObject::tr("Redo")},
            {QStringLiteral("0-9"), QObject::tr("Select label slot")}};
    int row = 2;
    for (const auto& [key, action] : rows) {
        auto* keyLabel = new QLabel(key, panel);
        keyLabel->setObjectName(QStringLiteral("XvaShortcutKey"));
        auto* actionLabel = new QLabel(action, panel);
        actionLabel->setObjectName(QStringLiteral("XvaShortcutAction"));
        grid->addWidget(keyLabel, row, 0);
        grid->addWidget(actionLabel, row, 1);
        ++row;
    }
    auto* action = new QWidgetAction(&menu);
    action->setDefaultWidget(panel);
    menu.addAction(action);
    menu.setStyleSheet(
            dialogStyle(theme) +
            ::style(QStringLiteral("QMenu#XvaShortcutMenu"),
                    QStringLiteral("border: 1px solid %1; "
                                   "background-color: %2")
                            .arg(theme.border, theme.backgroundSecondary)));
    menu.adjustSize();
    QPoint position = anchor->mapToGlobal(QPoint(
            anchor->width() - menu.sizeHint().width(), anchor->height()));
    position.setY(position.y() + 4);
    menu.popup(position);
}

/** Player with center-crop preview zoom and frame callbacks. */
class AnnotationVideoPlayer final : public VideoPlaybackWidget {
public:
    using VideoPlaybackWidget::VideoPlaybackWidget;
    std::function<void(int)> frameChanged;
    std::function<void(int, int)> sizeChanged;
    int zoomPercent = 100;

    /** What the preview label currently shows (upstream label.pixmap()). */
    QPixmap displayedPixmap() const {
        return qtCompatLabelPixmap(previewLabel());
    }

    void hideSourceSelectors() {
        // Shared picker-row hiding (video_base); the annotation dialog adds
        // its own transport/timeline, so the base controls row stays hidden.
        setSourceSelectorsVisible(false);
        if (videoControlsRow()) videoControlsRow()->hide();
        if (statusLabel()) statusLabel()->hide();
        mainLayout()->setContentsMargins(0, 0, 0, 0);
        previewLabel()->setText(QString());
        previewLabel()->setMinimumSize(1, 1);
    }

protected:
#ifdef HAS_OPENCV_FACE_CAPTURE
    void onFrameDecoded(cv::Mat& frame, int) override {
        if (sizeChanged && !frame.empty()) sizeChanged(frame.cols, frame.rows);
    }
#endif
    void onDisplayFrame(QImage& display, int index) override {
        const double scale = zoomPercent / 100.0;
        if (zoomPercent != 100 && !display.isNull() && scale > 0) {
            if (scale > 1.0) {
                // Zoom in: crop the center so the fitted frame is enlarged.
                const int cropWidth = std::max(1, int(display.width() / scale));
                const int cropHeight =
                        std::max(1, int(display.height() / scale));
                display = display.copy((display.width() - cropWidth) / 2,
                                       (display.height() - cropHeight) / 2,
                                       cropWidth, cropHeight);
            } else {
                // Zoom out: pad with black so the fitted frame shrinks.
                QImage canvas(int(display.width() / scale),
                              int(display.height() / scale), display.format());
                canvas.fill(Qt::black);
                QPainter painter(&canvas);
                painter.drawImage((canvas.width() - display.width()) / 2,
                                  (canvas.height() - display.height()) / 2,
                                  display);
                display = canvas;
            }
        }
        if (frameChanged) frameChanged(index);
    }
};

}  // namespace

// ---- VideoAnnotationDialog
// ----------------------------------------------------

VideoAnnotationDialog::VideoAnnotationDialog(QWidget* parent)
    : QDialog(parent) {
    setObjectName(QStringLiteral("VideoClassifierDialog"));
    setWindowTitle(tr("Video Classifier"));
    setWindowFlags(Qt::Window | Qt::WindowMinimizeButtonHint |
                   Qt::WindowMaximizeButtonHint | Qt::WindowCloseButtonHint);
    setAcceptDrops(true);
    resize(1280, 800);
    setMinimumSize(960, 640);
    // build*() tint icons from the theme, so resolve it before any widget.
    m_theme = isDark() ? VideoClassifierTheme::dark()
                       : VideoClassifierTheme::light();

    m_player = new AnnotationVideoPlayer(this);
    m_player->setInputSource(VideoPlaybackWidget::InputSource::VideoFile);
    static_cast<AnnotationVideoPlayer*>(m_player)->hideSourceSelectors();
    m_player->installEventFilter(this);

    m_timeline = new VideoTimelineWidget(this);
    m_timeline->setObjectName(QStringLiteral("VideoSegmentTimeline"));
    m_timeline->installEventFilter(this);

    // Style children before QSplitter can polish them during insertion.
    applyTheme();

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(14, 14, 14, 14);
    root->setSpacing(12);
    auto* splitter = new QSplitter(Qt::Horizontal, this);
    splitter->setHandleWidth(8);
    splitter->setChildrenCollapsible(false);
    splitter->addWidget(buildPreviewPanel());
    splitter->addWidget(buildRightPanel());
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 0);
    splitter->setSizes({1280, 320});
    root->addWidget(splitter, 1);
    root->addWidget(buildTimelinePanel(), 0);
    m_statusLabel = new QLabel(this);
    m_statusLabel->setObjectName(QStringLiteral("XvaStatusLabel"));
    m_statusLabel->hide();

    // player
    auto* player = static_cast<AnnotationVideoPlayer*>(m_player);
    player->frameChanged = [this](int frameIndex) {
        onFrameChanged(frameIndex);
    };
    player->sizeChanged = [this](int width, int height) {
        if (m_data.width == width && m_data.height == height) return;
        m_data.width = width;
        m_data.height = height;
        refreshHeader();
    };
    connect(m_player, &VideoPlaybackWidget::streamStopped, this, [this]() {
        m_playing = false;
        m_playButton->setIcon(themedSvg(
                QStringLiteral("play"), themeColor(QStringLiteral("text")),
                themeColor(QStringLiteral("text_secondary")), 18));
        refreshActions();
    });
    connect(m_player, &VideoPlaybackWidget::streamStarted, this, [this]() {
        m_playing = true;
        m_playButton->setIcon(themedSvg(
                QStringLiteral("pause"), themeColor(QStringLiteral("text")),
                themeColor(QStringLiteral("text_secondary")), 18));
        refreshActions();
    });

    // timeline
    connect(m_timeline, &VideoTimelineWidget::seekRequested, this,
            &VideoAnnotationDialog::seek);
    connect(m_timeline, &VideoTimelineWidget::segmentRequested, this,
            [this](qint64 startMs, qint64 endMs) {
                addSegment(startMs, endMs);
            });
    connect(m_timeline, &VideoTimelineWidget::segmentCreationBlocked, this,
            [this]() {
                // Upstream _on_timeline_create_blocked.
                QMessageBox::information(this, tr("Add segment"),
                                         m_data.labels.isEmpty()
                                                 ? tr("Create a label first.")
                                                 : tr("Select a label first."));
            });
    connect(m_timeline, &VideoTimelineWidget::segmentSelected, this,
            &VideoAnnotationDialog::selectSegmentById);
    connect(m_timeline, &VideoTimelineWidget::segmentDoubleClicked, this,
            [this](const QString&) { relabelSelectedSegment(); });
    connect(m_timeline, &VideoTimelineWidget::segmentEdited, this,
            [this](const QString& id, qint64 startMs, qint64 endMs) {
                int row = -1;
                for (int i = 0; i < m_data.segments.size(); ++i)
                    if (m_data.segments[i].id == id) row = i;
                if (row < 0) return;
                if (!m_timelineUndoActive) {
                    pushUndoSnapshot();
                    m_timelineUndoActive = true;
                }
                m_updating = true;
                m_data.segments[row].startMs = startMs;
                m_data.segments[row].endMs = endMs;
                m_data.segments[row].startFrame =
                        videoFrameAt(startMs, m_data.fps);
                m_data.segments[row].endFrame = videoFrameAt(endMs, m_data.fps);
                m_updating = false;
                setDirty();
                refreshTimeline();
            });
    connect(m_timeline, &VideoTimelineWidget::segmentEditFinished, this,
            [this]() {
                m_timelineUndoActive = false;
                refreshSegments();
            });
    connect(m_timeline, &VideoTimelineWidget::viewChanged, this,
            [this](qint64 startMs, qint64 visibleMs, qint64 durationMs) {
                const qint64 maxStart =
                        std::max<qint64>(0, durationMs - visibleMs);
                m_timelineScroll->blockSignals(true);
                m_timelineScroll->setRange(0, int(maxStart));
                m_timelineScroll->setPageStep(
                        int(std::max<qint64>(1, visibleMs)));
                m_timelineScroll->setSingleStep(
                        int(std::max<qint64>(1, visibleMs / 20)));
                m_timelineScroll->setValue(int(startMs));
                m_timelineScroll->setEnabled(maxStart > 0);
                m_timelineScroll->blockSignals(false);
            });
    m_timelineScroll->blockSignals(true);
    connect(m_timelineScroll, &QScrollBar::valueChanged, this,
            [this](int value) { m_timeline->setViewStart(value); });
    m_timelineZoom->blockSignals(true);
    connect(m_timelineZoom, &QSlider::valueChanged, this, [this](int value) {
        m_timeline->setZoomFactor(
                std::pow(m_timeline->maxZoomFactor(), value / 100.0));
    });

    // preview controls
    connect(m_playButton, &QPushButton::clicked, this, [this]() {
        if (m_videoPath.isEmpty()) return;
        if (m_player->isActive()) {
            m_player->stopStream();
        } else {
            m_player->resumePlayback();
        }
    });
    const auto stepFrame = [this](int delta) {
        if (m_player->totalVideoFrames() <= 0) return;
        m_player->seekToFrame(
                std::clamp(videoFrameAt(m_currentMs, m_data.fps) + delta, 0,
                           m_player->totalVideoFrames() - 1));
    };
    connect(m_previousFrameButton, &QPushButton::clicked, this,
            [stepFrame]() { stepFrame(-1); });
    connect(m_nextFrameButton, &QPushButton::clicked, this,
            [stepFrame]() { stepFrame(1); });
    connect(m_backwardButton, &QPushButton::clicked, this,
            [this]() { seek(std::max<qint64>(0, m_currentMs - 1000)); });
    connect(m_forwardButton, &QPushButton::clicked, this,
            [this]() { seek(m_currentMs + 1000); });
    connect(m_fitButton, &QPushButton::toggled, this,
            [this](bool on) { m_zoomPanel->setVisible(on); });
    connect(m_previewZoom, &QSlider::valueChanged, this,
            &VideoAnnotationDialog::setPreviewZoom);
    connect(findChild<QPushButton*>(QStringLiteral("VideoOpenVideo")),
            &QPushButton::clicked, this, [this]() {
                const QString path = QFileDialog::getOpenFileName(
                        this, tr("Open video"), QString(),
                        kVideoNameFilter.join(QStringLiteral(";;")));
                if (!path.isEmpty()) openVideo(path);
            });
    connect(m_exportFrameButton, &QPushButton::clicked, this,
            &VideoAnnotationDialog::saveCurrentFrame);
    connect(m_exportDatasetButton, &QPushButton::clicked, this,
            &VideoAnnotationDialog::openExportDatasetDialog);
    connect(m_exportSegmentButton, &QPushButton::clicked, this,
            &VideoAnnotationDialog::exportSelectedSegmentToVideo);
    connect(m_aiSegmentButton, &QPushButton::clicked, this,
            &VideoAnnotationDialog::runAutoSegmentation);
    connect(m_aiDescriptionButton, &QPushButton::clicked, this,
            &VideoAnnotationDialog::generateDescription);
    connect(m_undoButton, &QPushButton::clicked, this,
            &VideoAnnotationDialog::undoLastEdit);
    connect(m_redoButton, &QPushButton::clicked, this,
            &VideoAnnotationDialog::redoLastEdit);
    connect(m_splitButton, &QPushButton::clicked, this,
            &VideoAnnotationDialog::splitSelectedSegment);
    connect(findChild<QPushButton*>(QStringLiteral("VideoShortcuts")),
            &QPushButton::clicked, this, [this]() {
                showShortcutPanel(this,
                                  findChild<QPushButton*>(
                                          QStringLiteral("VideoShortcuts")),
                                  m_theme);
            });
    connect(findChild<QPushButton*>(QStringLiteral("VideoTutorial")),
            &QPushButton::clicked, this, []() {
                QDesktopServices::openUrl(
                        QUrl(QString::fromLatin1(kTutorialUrl)));
            });

    // labels
    m_labels->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(m_labels, &QListWidget::currentRowChanged, this, [this](int row) {
        m_timeline->setCurrentLabelColor(
                row >= 0 && row < m_labels->count()
                        ? labelColor(m_labels->item(row)->text())
                        : QColor());
    });
    connect(m_labels, &QListWidget::itemDoubleClicked, this,
            [this](QListWidgetItem* item) {
                renameLabel(m_labels->row(item));
            });
    connect(m_labels, &QWidget::customContextMenuRequested, this,
            [this](const QPoint& position) {
                QListWidgetItem* item = m_labels->itemAt(position);
                QMenu menu(this);
                menu.setStyleSheet(dialogStyle(m_theme));
                QAction* rename = menu.addAction(tr("Rename…"));
                QAction* color = menu.addAction(tr("Change color…"));
                menu.addSeparator();
                QAction* remove = menu.addAction(tr("Delete"));
                QAction* chosen = menu.exec(m_labels->mapToGlobal(position));
                if (!item || !chosen) return;
                if (chosen == rename) renameLabel(m_labels->row(item));
                if (chosen == color) changeLabelColor(m_labels->row(item));
                if (chosen == remove) deleteLabel(m_labels->row(item));
            });

    // segments
    m_segments->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(m_segments, &QListWidget::currentRowChanged, this, [this](int row) {
        if (m_updating) return;
        selectSegmentById(row >= 0 && row < m_data.segments.size()
                                  ? m_data.segments[row].id
                                  : QString());
    });
    connect(m_segments, &QListWidget::itemDoubleClicked, this,
            [this](QListWidgetItem* item) {
                const int row = m_segments->row(item);
                if (row >= 0 && row < m_data.segments.size())
                    seek(m_data.segments[row].startMs);
            });
    connect(m_segments, &QWidget::customContextMenuRequested, this,
            [this](const QPoint& position) {
                QListWidgetItem* item = m_segments->itemAt(position);
                if (!item) return;
                m_segments->setCurrentItem(item);
                QMenu menu(this);
                menu.setObjectName(QStringLiteral("XvaSegmentMenu"));
                QString css = dialogStyle(m_theme);
                css += ::style(
                        QStringLiteral("QMenu::item"),
                        QStringLiteral("padding: 6px 28px 6px 32px; "
                                       "min-height: 16px; font-size: 13px"));
                menu.setStyleSheet(css);
                menu.addAction(plainSvg(QStringLiteral("arrow-right")),
                               tr("Jump to start"), this, [this, item]() {
                                   const int row = m_segments->row(item);
                                   if (row >= 0 && row < m_data.segments.size())
                                       seek(m_data.segments[row].startMs);
                               });
                menu.addAction(plainSvg(QStringLiteral("edit")),
                               tr("Edit segment…"), this,
                               &VideoAnnotationDialog::relabelSelectedSegment);
                menu.addSeparator();
                menu.addAction(plainSvg(QStringLiteral("trash")), tr("Delete"),
                               this,
                               &VideoAnnotationDialog::deleteSelectedSegment);
                menu.exec(m_segments->mapToGlobal(position));
            });
    connect(m_description, &QPlainTextEdit::textChanged, this, [this]() {
        if (m_updating) return;
        setDescriptionForSelected(m_description->toPlainText());
    });

    // shortcuts
    const auto command = [this](const QString& id, const QString& label,
                                const QString& category,
                                const QList<QKeySequence>& keys,
                                const std::function<void()>& callback) {
        auto* action = new QAction(label, this);
        action->setObjectName(QStringLiteral("VideoAnnotation_") + id);
        action->setShortcuts(keys);
        action->setShortcutContext(Qt::WindowShortcut);
        addAction(action);
        connect(action, &QAction::triggered, this, callback);
        ecvKeySequences::instance().registerPluginCommand(
                QStringLiteral("cvcorp.cloudviewer.plugin.qAnyLabeling"),
                "annotation/video/" + id, action,
                tr("Annotation / Video / ") + category,
                tr("X-AnyLabeling Annotation"));
    };
    command("save", tr("Save video annotations"), tr("File"),
            {QKeySequence::Save}, [this]() { save(); });
    command("mark-in", tr("Mark video in point"), tr("Timeline"),
            {QKeySequence(Qt::Key_I)}, [this]() { markIn(); });
    command("mark-out", tr("Mark video out point"), tr("Timeline"),
            {QKeySequence(Qt::Key_O)}, [this]() { markOut(); });
    command("commit-segment", tr("Commit marked video range"), tr("Segments"),
            {QKeySequence(Qt::Key_Return), QKeySequence(Qt::Key_Enter)},
            [this]() { commitMarkedRange(); });
    command("play-pause", tr("Play or pause video"), tr("Playback"),
            {QKeySequence(Qt::Key_Space)}, [this]() { m_playButton->click(); });
    command("delete-segment", tr("Delete selected segment"), tr("Segments"),
            {QKeySequence(Qt::Key_Delete), QKeySequence(Qt::Key_Backspace)},
            [this]() { deleteSelectedSegment(); });
    command("undo", tr("Undo video annotation edit"), tr("History"),
            {QKeySequence(Qt::CTRL | Qt::Key_Z)}, [this]() {
                if (m_undoButton->isEnabled()) undoLastEdit();
            });
    command("redo", tr("Redo video annotation edit"), tr("History"),
            {QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_Z)}, [this]() {
                if (m_redoButton->isEnabled()) redoLastEdit();
            });
    command("next-frame", tr("Next video frame"), tr("Playback / Frames"),
            {QKeySequence(Qt::Key_Right)}, [stepFrame]() { stepFrame(1); });
    command("previous-frame", tr("Previous video frame"),
            tr("Playback / Frames"), {QKeySequence(Qt::Key_Left)},
            [stepFrame]() { stepFrame(-1); });
    command("next-second", tr("Seek forward one second"), tr("Playback / Seek"),
            {QKeySequence(Qt::SHIFT | Qt::Key_Right)},
            [this]() { seek(m_currentMs + 1000); });
    command("previous-second", tr("Seek backward one second"),
            tr("Playback / Seek"), {QKeySequence(Qt::SHIFT | Qt::Key_Left)},
            [this]() { seek(std::max<qint64>(0, m_currentMs - 1000)); });
    command("previous-segment", tr("Select previous video segment"),
            tr("Segments"), {QKeySequence(Qt::Key_Comma)}, [this]() {
                const int row = m_segments->currentRow();
                if (row > 0) m_segments->setCurrentRow(row - 1);
            });
    command("next-segment", tr("Select next video segment"), tr("Segments"),
            {QKeySequence(Qt::Key_Period)}, [this]() {
                const int row = m_segments->currentRow();
                if (row + 1 < m_segments->count())
                    m_segments->setCurrentRow(row + 1);
            });
    for (int digit = 0; digit <= 9; ++digit)
        command(QStringLiteral("label-slot-%1").arg(digit),
                tr("Select video label slot %1").arg(digit),
                tr("Labels / Slots"), {QKeySequence(Qt::Key_0 + digit)},
                [this, digit]() {
                    if (digit < m_labels->count())
                        m_labels->setCurrentRow(digit);
                });

    refreshLabels();
    refreshSegments();
    selectSegmentById(QString());
    refreshActions();
}

VideoAnnotationDialog::~VideoAnnotationDialog() {
    // Thumbnail prewarm runs on the global QThreadPool and captures only its
    // input path, so destroying the watcher does not stop it. Wait for every
    // in-flight task before QApplication/static teardown: a worker still
    // decoding OpenCV frames during process exit segfaulted
    // test_qanylabeling_video_ui after all tests had passed.
    for (auto& future : m_thumbnailFutures) {
        if (future.isRunning()) future.waitForFinished();
    }
}

QWidget* VideoAnnotationDialog::buildPreviewPanel() {
    auto* panel = new QFrame(this);
    panel->setObjectName(QStringLiteral("XvaPreviewPanel"));
    auto* layout = new QVBoxLayout(panel);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    auto* header = new QFrame(panel);
    header->setObjectName(QStringLiteral("XvaPreviewHeader"));
    auto* headerLayout = new QHBoxLayout(header);
    headerLayout->setContentsMargins(10, 6, 8, 6);
    headerLayout->setSpacing(8);
    m_titleLabel = new QLabel(tr("(no video loaded)"), header);
    m_titleLabel->setObjectName(QStringLiteral("XvaFileTitle"));
    headerLayout->addWidget(m_titleLabel);
    m_metaLabel = new QLabel(header);
    m_metaLabel->setObjectName(QStringLiteral("XvaMetaLabel"));
    headerLayout->addWidget(m_metaLabel, 1);
    auto* actions = new QWidget(header);
    auto* actionsLayout = new QHBoxLayout(actions);
    actionsLayout->setContentsMargins(0, 0, 0, 0);
    actionsLayout->setSpacing(2);
    auto* shortcuts = iconButton(QStringLiteral("command"),
                                 tr("Show shortcuts"), QString(), 14);
    shortcuts->setObjectName(QStringLiteral("VideoShortcuts"));
    actionsLayout->addWidget(shortcuts);
    auto* tutorial = iconButton(QStringLiteral("help-circle"),
                                tr("Open tutorial"), QString(), 14);
    tutorial->setObjectName(QStringLiteral("VideoTutorial"));
    actionsLayout->addWidget(tutorial);
    headerLayout->addWidget(actions);
    layout->addWidget(header);

    m_stack = new QStackedWidget(panel);
    auto* dropZone = new DropZone(m_theme, m_stack);
    dropZone->setStyleSheet(dropZoneStyle(m_theme));
    dropZone->videoSelected = [this](const QString& path) { openVideo(path); };
    m_dropZone = dropZone;
    m_stack->addWidget(dropZone);
    m_stack->addWidget(m_player);
    m_stack->setCurrentWidget(dropZone);
    layout->addWidget(m_stack, 1);

    auto* footer = new QFrame(panel);
    footer->setObjectName(QStringLiteral("XvaPreviewFooter"));
    auto* footerLayout = new QHBoxLayout(footer);
    footerLayout->setContentsMargins(10, 6, 10, 6);
    footerLayout->setSpacing(2);
    m_currentTimeLabel = new QLabel(QStringLiteral("00:00:00:00"), footer);
    m_currentTimeLabel->setObjectName(QStringLiteral("XvaCurrentTimeLabel"));
    footerLayout->addWidget(m_currentTimeLabel);
    footerLayout->addSpacing(8);
    m_durationLabel = new QLabel(QStringLiteral("00:00:00:00"), footer);
    m_durationLabel->setObjectName(QStringLiteral("XvaDurationLabel"));
    footerLayout->addWidget(m_durationLabel);
    footerLayout->addStretch(1);
    m_backwardButton =
            iconButton(QStringLiteral("chevrons-left"), tr("Back 1s"));
    m_previousFrameButton =
            iconButton(QStringLiteral("chevron-left"), tr("Previous frame"));
    m_playButton = iconButton(QStringLiteral("play"), tr("Play/Pause"));
    m_playButton->setObjectName(QStringLiteral("VideoPlayPause"));
    m_nextFrameButton =
            iconButton(QStringLiteral("chevron-right"), tr("Next frame"));
    m_forwardButton =
            iconButton(QStringLiteral("chevrons-right"), tr("Forward 1s"));
    m_transportButtons = {m_backwardButton, m_previousFrameButton, m_playButton,
                          m_nextFrameButton, m_forwardButton};
    for (QPushButton* button : m_transportButtons)
        footerLayout->addWidget(button);
    footerLayout->addStretch(1);
    m_fitButton = iconButton(QStringLiteral("scan-search"), tr("Preview zoom"));
    m_fitButton->setCheckable(true);
    footerLayout->addWidget(m_fitButton);
    auto* open = iconButton(QStringLiteral("folder"), tr("Open video"));
    open->setObjectName(QStringLiteral("VideoOpenVideo"));
    footerLayout->addWidget(open);
    m_aiSegmentButton = iconButton(QStringLiteral("wand"),
                                   tr("Auto segment video with AI"));
    m_aiSegmentButton->setObjectName(QStringLiteral("VideoAiSegment"));
    footerLayout->addWidget(m_aiSegmentButton);
    m_exportFrameButton = iconButton(QStringLiteral("image"), tr("Save frame"));
    m_exportFrameButton->setObjectName(QStringLiteral("VideoExportFrame"));
    footerLayout->addWidget(m_exportFrameButton);
    m_exportDatasetButton =
            iconButton(QStringLiteral("upload"), tr("Export dataset"));
    m_exportDatasetButton->setObjectName(QStringLiteral("ExportVideoDataset"));
    footerLayout->addWidget(m_exportDatasetButton);
    layout->addWidget(footer);

    m_zoomPanel = new QWidget(panel);
    m_zoomPanel->setObjectName(QStringLiteral("XvaZoomPanel"));
    auto* zoomLayout = new QHBoxLayout(m_zoomPanel);
    zoomLayout->setContentsMargins(12, 8, 12, 8);
    zoomLayout->setSpacing(2);
    auto* zoomOut = iconButton(QStringLiteral("zoom-out"), tr("Zoom out"));
    connect(zoomOut, &QPushButton::clicked, this,
            [this]() { stepPreviewZoom(-10); });
    zoomLayout->addWidget(zoomOut);
    m_previewZoom = new QSlider(Qt::Horizontal, m_zoomPanel);
    m_previewZoom->setObjectName(QStringLiteral("XvaSlider"));
    m_previewZoom->setRange(0, 200);
    m_previewZoom->setValue(100);
    m_previewZoom->setTickInterval(100);
    m_previewZoom->setTickPosition(QSlider::TicksBelow);
    m_previewZoom->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    zoomLayout->addWidget(m_previewZoom, 1);
    m_zoomLabel = new QLabel(QStringLiteral("100%"), m_zoomPanel);
    m_zoomLabel->setObjectName(QStringLiteral("XvaMetaLabel"));
    zoomLayout->addWidget(m_zoomLabel);
    auto* zoomIn = iconButton(QStringLiteral("zoom-in"), tr("Zoom in"));
    connect(zoomIn, &QPushButton::clicked, this,
            [this]() { stepPreviewZoom(10); });
    zoomLayout->addWidget(zoomIn);
    m_zoomPanel->setVisible(false);
    layout->addWidget(m_zoomPanel);
    return panel;
}

QWidget* VideoAnnotationDialog::buildRightPanel() {
    auto* panel = new QWidget(this);
    panel->setMinimumWidth(320);
    auto* layout = new QVBoxLayout(panel);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(12);

    // Labels
    auto* labelsPanel = panelFrame(panel);
    auto* labelsLayout = new QVBoxLayout(labelsPanel);
    labelsLayout->setContentsMargins(12, 12, 12, 12);
    labelsLayout->setSpacing(8);
    auto* labelActions = new QWidget(labelsPanel);
    auto* labelActionsLayout = new QHBoxLayout(labelActions);
    labelActionsLayout->setContentsMargins(0, 0, 0, 0);
    labelActionsLayout->setSpacing(2);
    auto* add = iconButton(QStringLiteral("plus"), tr("Add label"));
    add->setObjectName(QStringLiteral("VideoAddLabel"));
    auto* settings =
            iconButton(QStringLiteral("settings"), tr("Manage labels"));
    settings->setObjectName(QStringLiteral("VideoLabelSettings"));
    labelActionsLayout->addWidget(add);
    labelActionsLayout->addWidget(settings);
    labelsLayout->addLayout(
            panelHeader(tr("Labels"), labelActions, labelsPanel));
    m_labels = new QListWidget(labelsPanel);
    m_labels->setObjectName(QStringLiteral("VideoLabels"));
    m_labels->setProperty("xvaList", true);
    m_labels->setIconSize(QSize(12, 12));
    m_labels->setSelectionMode(QAbstractItemView::SingleSelection);
    labelsLayout->addWidget(m_labels, 1);
    connect(add, &QPushButton::clicked, this, [this]() { addLabel(); });
    connect(settings, &QPushButton::clicked, this,
            &VideoAnnotationDialog::openLabelSettings);
    layout->addWidget(labelsPanel, 1);

    // Segments
    auto* segmentsPanel = panelFrame(panel);
    auto* segmentsLayout = new QVBoxLayout(segmentsPanel);
    segmentsLayout->setContentsMargins(12, 12, 12, 12);
    segmentsLayout->setSpacing(8);
    m_segmentCountLabel = new QLabel(tr("total: 0"), segmentsPanel);
    m_segmentCountLabel->setStyleSheet(
            QStringLiteral("color: %1; font-size: 11px")
                    .arg(m_theme.textSecondary));
    m_segmentCountLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    segmentsLayout->addLayout(
            panelHeader(tr("Segments"), m_segmentCountLabel, segmentsPanel));
    m_segments = new QListWidget(segmentsPanel);
    m_segments->setObjectName(QStringLiteral("VideoSegments"));
    m_segments->setProperty("xvaList", true);
    m_segments->setIconSize(QSize(12, 12));
    m_segments->setSelectionMode(QAbstractItemView::SingleSelection);
    segmentsLayout->addWidget(m_segments, 1);
    layout->addWidget(segmentsPanel, 1);

    // Description
    auto* descriptionPanel = panelFrame(panel);
    auto* descriptionLayout = new QVBoxLayout(descriptionPanel);
    descriptionLayout->setContentsMargins(12, 12, 12, 12);
    descriptionLayout->setSpacing(8);
    m_aiDescriptionButton = iconButton(QStringLiteral("wand"),
                                       tr("Generate description with AI"));
    m_aiDescriptionButton->setObjectName(QStringLiteral("VideoAiDescription"));
    descriptionLayout->addLayout(panelHeader(
            tr("Description"), m_aiDescriptionButton, descriptionPanel));
    m_description = new QPlainTextEdit(descriptionPanel);
    m_description->setObjectName(QStringLiteral("XvaSegmentDescription"));
    m_description->setPlaceholderText(
            tr("Select a segment to edit its description."));
    m_description->setFixedHeight(96);
    m_description->setEnabled(false);
    descriptionLayout->addWidget(m_description);
    layout->addWidget(descriptionPanel, 0);
    return panel;
}

QWidget* VideoAnnotationDialog::buildTimelinePanel() {
    auto* panel = new QFrame(this);
    panel->setObjectName(QStringLiteral("XvaTimelinePanel"));
    auto* layout = new QVBoxLayout(panel);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    auto* toolbar = new QFrame(panel);
    toolbar->setObjectName(QStringLiteral("XvaTimelineToolbar"));
    auto* toolbarLayout = new QHBoxLayout(toolbar);
    toolbarLayout->setContentsMargins(10, 6, 10, 6);
    toolbarLayout->setSpacing(2);
    m_undoButton = iconButton(QStringLiteral("undo-arc"), tr("Undo"));
    m_undoButton->setObjectName(QStringLiteral("VideoUndo"));
    m_redoButton = iconButton(QStringLiteral("redo"), tr("Redo"));
    m_redoButton->setObjectName(QStringLiteral("VideoRedo"));
    m_splitButton =
            iconButton(QStringLiteral("scissors"), tr("Split at playhead"));
    m_splitButton->setObjectName(QStringLiteral("VideoSplitSegment"));
    m_exportSegmentButton =
            iconButton(QStringLiteral("upload"), tr("Export segment"));
    m_exportSegmentButton->setObjectName(QStringLiteral("VideoExportSegment"));
    for (QPushButton* button :
         {m_undoButton, m_redoButton, m_splitButton, m_exportSegmentButton})
        toolbarLayout->addWidget(button);
    toolbarLayout->addStretch(1);
    auto* hint = new QLabel(
            tr("Right-drag on the ruler to create a segment; drag a span to "
               "move it."),
            toolbar);
    hint->setObjectName(QStringLiteral("XvaTimelineHint"));
    hint->setAttribute(Qt::WA_TransparentForMouseEvents);
    hint->hide();
    toolbarLayout->addWidget(hint);
    toolbarLayout->addStretch(1);
    auto* zoomOut =
            iconButton(QStringLiteral("zoom-out"), tr("Zoom timeline out"));
    connect(zoomOut, &QPushButton::clicked, this, [this]() {
        m_timelineZoom->setValue(m_timelineZoom->value() - 5);
    });
    toolbarLayout->addWidget(zoomOut);
    m_timelineZoom = new QSlider(Qt::Horizontal, toolbar);
    m_timelineZoom->setObjectName(QStringLiteral("XvaSlider"));
    m_timelineZoom->setRange(0, 100);
    m_timelineZoom->setValue(0);
    m_timelineZoom->setFixedWidth(150);
    m_timelineZoom->setTickPosition(QSlider::NoTicks);
    toolbarLayout->addWidget(m_timelineZoom);
    auto* zoomIn =
            iconButton(QStringLiteral("zoom-in"), tr("Zoom timeline in"));
    connect(zoomIn, &QPushButton::clicked, this, [this]() {
        m_timelineZoom->setValue(m_timelineZoom->value() + 5);
    });
    toolbarLayout->addWidget(zoomIn);
    layout->addWidget(toolbar);
    layout->addWidget(m_timeline);
    m_timelineScroll = new QScrollBar(Qt::Horizontal, panel);
    m_timelineScroll->setObjectName(QStringLiteral("XvaTimelineScrollBar"));
    m_timelineScroll->setFixedHeight(8);
    m_timelineScroll->setEnabled(false);
    layout->addWidget(m_timelineScroll);
    return panel;
}

QPushButton* VideoAnnotationDialog::iconButton(const QString& icon,
                                               const QString& tip,
                                               const QString& colorRole,
                                               int size) {
    auto* button = new QPushButton(this);
    button->setProperty("xvaIconButton", true);
    button->setFixedSize(24, 24);
    button->setIconSize(QSize(size, size));
    button->setIcon(
            themedSvg(icon,
                      colorRole.isEmpty() ? themeColor(QStringLiteral("text"))
                                          : themeColor(colorRole),
                      themeColor(QStringLiteral("text_secondary")), size));
    button->setToolTip(tip);
    return button;
}

void VideoAnnotationDialog::applyTheme() {
    m_theme = isDark() ? VideoClassifierTheme::dark()
                       : VideoClassifierTheme::light();
    setStyleSheet(dialogStyle(m_theme));
    m_timeline->setTheme(m_theme);
    if (m_dropZone) m_dropZone->setStyleSheet(dropZoneStyle(m_theme));
    if (m_segmentCountLabel)
        m_segmentCountLabel->setStyleSheet(
                QStringLiteral("color: %1; font-size: 11px")
                        .arg(m_theme.textSecondary));
}

bool VideoAnnotationDialog::isDark() const {
    const auto colors = parentWidget() ? parentWidget()->palette()
                                       : QApplication::palette();
    return colors.color(QPalette::Window).lightness() < 128;
}

QColor VideoAnnotationDialog::themeColor(const QString& role) const {
    if (role == QLatin1String("primary")) return QColor(m_theme.primary);
    if (role == QLatin1String("error")) return QColor(m_theme.error);
    if (role == QLatin1String("text_secondary"))
        return QColor(m_theme.textSecondary);
    return QColor(m_theme.text);
}

// ---- video state ----------------------------------------------------------

bool VideoAnnotationDialog::openVideo(const QString& path) {
    if (!confirmSave()) return false;
    VideoSidecar loaded;
    QString error;
    if (!loadVideoSidecar(path, &loaded, &error)) {
        QMessageBox::warning(
                this, tr("Open video"),
                tr("Unable to load %1: %2").arg(videoSidecarPath(path), error));
        return false;
    }
    if (!m_player->startVideoFile(path)) {
        QMessageBox::warning(this, tr("Open video"),
                             tr("Unable to decode %1").arg(path));
        return false;
    }
    // Upstream loads paused on the first frame; the user presses play.
    m_player->stopStream();
    m_videoPath = path;
    m_data = loaded;
    m_data.video = QFileInfo(path).fileName();
    // Refresh probe info the sidecar does not carry (upstream
    // _apply_loaded_video).
    if (m_data.fps <= 0) m_data.fps = m_player->videoFps();
    if (m_data.durationMs <= 0 && m_data.fps > 0 &&
        m_player->totalVideoFrames() > 0)
        m_data.durationMs = qint64(std::llround(
                1000.0 * m_player->totalVideoFrames() / m_data.fps));
    for (int i = 0; i < m_data.labels.size(); ++i)
        if (!m_data.labelColors.contains(m_data.labels[i]))
            m_data.labelColors.insert(m_data.labels[i], colorFor(i));
    m_currentMs = 0;
    m_markStart = -1;
    m_markEnd = -1;
    m_dirty = false;
    setWindowModified(false);
    m_undoStack.clear();
    m_redoStack.clear();
    m_descriptionUndoId.clear();
    m_timelineUndoActive = false;
    setWindowTitle(tr("Video Classifier - %1[*]").arg(m_data.video));
    m_titleLabel->setText(m_data.video);
    m_titleLabel->setToolTip(path);
    m_stack->setCurrentWidget(m_player);
    m_previewZoom->setValue(100);
    setPreviewZoom(100);
    applyLoadedVideo();
    refreshHistoryActions();

    m_thumbnailFutures.erase(
            std::remove_if(m_thumbnailFutures.begin(), m_thumbnailFutures.end(),
                           [](const QFuture<QVector<QImage>>& future) {
                               return future.isFinished();
                           }),
            m_thumbnailFutures.end());
    const quint64 request = ++m_thumbnailRequest;
    auto* watcher = new QFutureWatcher<QVector<QImage>>(this);
    connect(watcher, &QFutureWatcher<QVector<QImage>>::finished, this,
            [this, watcher, request, path]() {
                if (request == m_thumbnailRequest && path == m_videoPath)
                    setTimelineThumbnails(watcher->result());
                watcher->deleteLater();
            });
    QFuture<QVector<QImage>> future =
            QtConcurrent::run([path]() { return videoThumbnails(path); });
    watcher->setFuture(future);
    m_thumbnailFutures.append(future);
    return true;
}

void VideoAnnotationDialog::setTimelineThumbnails(
        const QVector<QImage>& images) {
    m_timeline->setThumbnails(images);
    m_timeline->setProperty("thumbnailCount", images.size());
}

void VideoAnnotationDialog::applyLoadedVideo() {
    m_timeline->setFps(m_data.fps);
    m_timeline->setDuration(m_data.durationMs);
    m_timelineZoom->setValue(0);
    m_timeline->setThumbnails({});
    m_timeline->setProperty("thumbnailCount", 0);
    m_timeline->setPlayhead(0);
    m_timeline->setViewStart(0);
    refreshLabels();
    refreshSegments();
    selectSegmentById(QString());
    refreshHeader();
    refreshActions();
}

void VideoAnnotationDialog::refreshHeader() {
    if (m_videoPath.isEmpty()) {
        m_titleLabel->setText(tr("(no video loaded)"));
        m_titleLabel->setToolTip(QString());
        m_metaLabel->setText(QString());
    } else {
        m_titleLabel->setText(m_data.video);
        m_metaLabel->setText(
                tr("FPS: %1 | Size: %2x%3")
                        .arg(m_data.fps, 0, 'f', 2)
                        .arg(m_data.width > 0 ? QString::number(m_data.width)
                                              : QStringLiteral("?"))
                        .arg(m_data.height > 0 ? QString::number(m_data.height)
                                               : QStringLiteral("?")));
    }
    m_currentTimeLabel->setText(formatFrameTimecode(m_currentMs, m_data.fps));
    m_durationLabel->setText(
            formatFrameTimecode(m_data.durationMs, m_data.fps));
}

bool VideoAnnotationDialog::canSplitAtPlayhead() const {
    if (m_videoPath.isEmpty() || m_playing) return false;
    // Upstream _split_target_segment: the selected segment wins, then any
    // segment under the playhead.
    return splitTargetRow() >= 0;
}

int VideoAnnotationDialog::splitTargetRow() const {
    // Upstream _split_target_segment: the selected segment wins only when it
    // contains the playhead, then any segment under the playhead.
    const QString selected = m_timeline->selectedId();
    for (int i = 0; i < m_data.segments.size(); ++i) {
        const VideoSegment& segment = m_data.segments[i];
        if (segment.id == selected && segment.startMs < m_currentMs &&
            m_currentMs < segment.endMs)
            return i;
    }
    for (int i = 0; i < m_data.segments.size(); ++i) {
        const VideoSegment& segment = m_data.segments[i];
        if (segment.startMs < m_currentMs && m_currentMs < segment.endMs)
            return i;
    }
    return -1;
}

void VideoAnnotationDialog::refreshActions() {
    const bool enabled = !m_videoPath.isEmpty();
    const bool edit = enabled && !m_playing;
    m_exportFrameButton->setEnabled(enabled);
    m_fitButton->setEnabled(enabled);
    m_aiSegmentButton->setEnabled(enabled);
    for (QPushButton* button : m_transportButtons) button->setEnabled(enabled);
    m_exportDatasetButton->setEnabled(enabled);
    m_undoButton->setEnabled(edit && !m_undoStack.isEmpty());
    m_redoButton->setEnabled(edit && !m_redoStack.isEmpty());
    m_splitButton->setEnabled(canSplitAtPlayhead());
    m_exportSegmentButton->setEnabled(edit &&
                                      !m_timeline->selectedId().isEmpty());
}

void VideoAnnotationDialog::refreshLabels() {
    const QString current = m_labels->currentItem()
                                    ? m_labels->currentItem()->text()
                                    : QString();
    QStringList names = m_data.labels;
    std::sort(names.begin(), names.end(),
              [](const QString& a, const QString& b) {
                  return a.compare(b, Qt::CaseInsensitive) < 0;
              });
    m_labels->blockSignals(true);
    m_labels->clear();
    for (const QString& name : names) {
        auto* item = new QListWidgetItem(name, m_labels);
        item->setIcon(QIcon(colorDot(labelColor(name))));
    }
    int row = labelRow(current);
    if (row < 0 && m_labels->count() > 0) row = 0;
    m_labels->setCurrentRow(row);
    m_labels->blockSignals(false);
    m_timeline->setCurrentLabelColor(row >= 0 ? labelColor(names[row])
                                              : QColor());
    m_timeline->setSegmentCreationEnabled(row >= 0);
}

void VideoAnnotationDialog::refreshSegments() {
    const QString selected = m_timeline->selectedId();
    m_segments->blockSignals(true);
    m_segments->clear();
    for (const VideoSegment& segment : m_data.segments) {
        auto* item = new QListWidgetItem(
                QStringLiteral("%1  |  %2 – %3  (%4)")
                        .arg(segment.label.isEmpty() ? tr("(unlabeled)")
                                                     : segment.label,
                             formatTimecode(segment.startMs),
                             formatTimecode(segment.endMs),
                             formatTimecode(std::max<qint64>(
                                     0, segment.endMs - segment.startMs))),
                m_segments);
        item->setData(Qt::UserRole, segment.id);
        item->setIcon(QIcon(colorDot(labelColor(segment.label), 14)));
        m_segments->addItem(item);
    }
    m_segmentCountLabel->setText(tr("total: %1").arg(m_segments->count()));
    int row = -1;
    for (int i = 0; i < m_data.segments.size(); ++i)
        if (m_data.segments[i].id == selected) row = i;
    m_segments->setCurrentRow(row);
    m_segments->blockSignals(false);
    refreshTimeline();
}

void VideoAnnotationDialog::refreshTimeline() {
    QHash<QString, QColor> colors;
    for (const QString& name : m_data.labels)
        colors.insert(name, labelColor(name));
    m_timeline->setSegments(m_data.segments, colors);
    const int row = m_segments->currentRow();
    m_timeline->setSelected(row >= 0 && row < m_data.segments.size()
                                    ? m_data.segments[row].id
                                    : QString());
    m_timeline->setPlayhead(m_currentMs);
}

void VideoAnnotationDialog::refreshHistoryActions() {
    const bool edit = !m_videoPath.isEmpty() && !m_playing;
    m_undoButton->setEnabled(edit && !m_undoStack.isEmpty());
    m_redoButton->setEnabled(edit && !m_redoStack.isEmpty());
}

void VideoAnnotationDialog::selectSegmentById(const QString& id) {
    int row = -1;
    for (int i = 0; i < m_data.segments.size(); ++i)
        if (!id.isEmpty() && m_data.segments[i].id == id) row = i;
    m_descriptionUndoId.clear();
    m_updating = true;
    m_segments->blockSignals(true);
    m_segments->setCurrentRow(row);
    m_segments->blockSignals(false);
    const bool valid = row >= 0;
    m_description->setEnabled(valid);
    if (valid)
        m_description->setPlainText(m_data.segments[row].description);
    else
        m_description->clear();
    m_updating = false;
    m_aiDescriptionButton->setEnabled(valid);
    refreshTimeline();
    refreshActions();
}

void VideoAnnotationDialog::selectedRow(int* row) const {
    *row = m_segments->currentRow();
    if (*row < 0 || *row >= m_data.segments.size()) *row = -1;
}

void VideoAnnotationDialog::seek(qint64 ms) {
    if (m_data.fps <= 0) return;
    const qint64 clamped =
            std::clamp(ms, qint64(0), std::max<qint64>(0, m_data.durationMs));
    int frame = videoFrameAt(clamped, m_data.fps);
    const int totalFrames = m_player->totalVideoFrames();
    if (totalFrames > 0) frame = std::clamp(frame, 0, totalFrames - 1);
    m_currentMs = qint64(std::llround(1000.0 * frame / m_data.fps));
    m_player->seekToFrame(frame);
    m_timeline->setPlayhead(m_currentMs);
    m_currentTimeLabel->setText(formatFrameTimecode(m_currentMs, m_data.fps));
    // The split/export actions depend on the playhead (upstream refreshes
    // them from player.positionChanged).
    refreshActions();
}

void VideoAnnotationDialog::onFrameChanged(int frameIndex) {
    if (m_data.fps <= 0) return;
    m_currentMs = qint64(std::llround(1000.0 * frameIndex / m_data.fps));
    m_timeline->setPlayhead(m_currentMs);
    m_currentTimeLabel->setText(formatFrameTimecode(m_currentMs, m_data.fps));
    if (!m_playing) refreshActions();
}

// ---- segment editing ------------------------------------------------------

bool VideoAnnotationDialog::hasSegmentOverlap(qint64 startMs,
                                              qint64 endMs,
                                              const QString& ignoreId) const {
    if (endMs <= startMs) return true;
    for (const VideoSegment& segment : m_data.segments) {
        if (!ignoreId.isEmpty() && segment.id == ignoreId) continue;
        if (std::max(startMs, segment.startMs) < std::min(endMs, segment.endMs))
            return true;
    }
    return false;
}

VideoSegment VideoAnnotationDialog::makeSegment(const QString& label,
                                                qint64 startMs,
                                                qint64 endMs) const {
    VideoSegment segment;
    segment.id = videoId();
    segment.label = label;
    segment.startMs = startMs;
    segment.endMs = endMs;
    segment.startFrame = videoFrameAt(startMs, m_data.fps);
    segment.endFrame = videoFrameAt(endMs, m_data.fps);
    return segment;
}

QString VideoAnnotationDialog::activeLabel() const {
    const int row = m_labels->currentRow();
    return row >= 0 && m_labels->item(row) ? m_labels->item(row)->text()
                                           : QString();
}

void VideoAnnotationDialog::appendSegment(const VideoSegment& segment,
                                          const QString& label) {
    pushUndoSnapshot();
    m_data.segments.append(segment);
    if (!m_data.labels.contains(label)) {
        m_data.labels.append(label);
        m_data.labelColors.insert(label, colorFor(m_data.labels.size() - 1));
        refreshLabels();
    }
    setDirty();
    refreshSegments();
    selectSegmentById(segment.id);
}

void VideoAnnotationDialog::addSegment(qint64 startMs, qint64 endMs) {
    const QString label = activeLabel();
    if (label.isEmpty()) {
        QMessageBox::information(this, tr("Add segment"),
                                 m_data.labels.isEmpty()
                                         ? tr("Create a label first.")
                                         : tr("Select a label first."));
        return;
    }
    if (hasSegmentOverlap(startMs, endMs)) return;
    appendSegment(makeSegment(label, startMs, endMs), label);
}

void VideoAnnotationDialog::markIn() {
    if (m_videoPath.isEmpty() || m_playing) return;
    m_markStart = m_currentMs;
}

void VideoAnnotationDialog::markOut() {
    if (m_videoPath.isEmpty() || m_playing) return;
    m_markEnd = m_currentMs;
}

void VideoAnnotationDialog::commitMarkedRange() {
    if (m_markStart < 0 || m_markEnd < 0) return;
    const qint64 start = std::min(m_markStart, m_markEnd);
    const qint64 end = std::max(m_markStart, m_markEnd);
    m_markStart = m_markEnd = -1;
    if (end - start < kMinSegmentMs) {
        QMessageBox::information(this, tr("Add segment"),
                                 tr("The marked range is too short."));
        return;
    }
    QString label = activeLabel();
    if (label.isEmpty()) {
        LabelNameDialog dialog(tr("Pick a label"), QString(), m_theme, this);
        if (dialog.exec() != QDialog::Accepted) return;
        label = dialog.name();
        if (label.isEmpty()) return;
        addLabelWithName(label);
    }
    if (hasSegmentOverlap(start, end)) return;
    appendSegment(makeSegment(label, start, end), label);
}

void VideoAnnotationDialog::deleteSelectedSegment() {
    int row = -1;
    selectedRow(&row);
    if (row < 0) return;
    pushUndoSnapshot();
    m_data.segments.remove(row);
    setDirty();
    refreshSegments();
    selectSegmentById(QString());
}

void VideoAnnotationDialog::splitSelectedSegment() {
    if (!canSplitAtPlayhead()) return;
    const int splitRow = splitTargetRow();
    if (splitRow < 0) return;
    const VideoSegment original = m_data.segments[splitRow];
    VideoSegment first =
            makeSegment(original.label, original.startMs, m_currentMs);
    VideoSegment second =
            makeSegment(original.label, m_currentMs, original.endMs);
    first.description = original.description;
    second.description = original.description;
    pushUndoSnapshot();
    m_data.segments[splitRow] = first;
    m_data.segments.insert(splitRow + 1, second);
    setDirty();
    refreshSegments();
    selectSegmentById(second.id);
}

void VideoAnnotationDialog::relabelSelectedSegment() {
    int row = -1;
    selectedRow(&row);
    if (row < 0) return;
    if (m_data.labels.isEmpty()) {
        QMessageBox::information(this, tr("Edit segment"),
                                 tr("Define some labels first."));
        return;
    }
    const VideoSegment& segment = m_data.segments[row];
    SegmentEditDialog dialog(m_data.labels,
                             m_data.labels.indexOf(segment.label),
                             segment.description, m_theme, this);
    if (dialog.exec() != QDialog::Accepted) return;
    const QString label =
            dialog.labelIndex() >= 0 &&
                            dialog.labelIndex() < m_data.labels.size()
                    ? m_data.labels[dialog.labelIndex()]
                    : QString();
    if (label.isEmpty()) return;
    if (label == segment.label && dialog.description() == segment.description)
        return;
    pushUndoSnapshot();
    m_data.segments[row].label = label;
    m_data.segments[row].description = dialog.description();
    setDirty();
    refreshSegments();
    selectSegmentById(segment.id);
}

void VideoAnnotationDialog::setDescriptionForSelected(const QString& text) {
    int row = -1;
    selectedRow(&row);
    if (row < 0 || text == m_data.segments[row].description) return;
    if (m_descriptionUndoId != m_data.segments[row].id) {
        pushUndoSnapshot();
        m_descriptionUndoId = m_data.segments[row].id;
    }
    m_data.segments[row].description = text;
    setDirty();
}

// ---- labels ---------------------------------------------------------------

void VideoAnnotationDialog::addLabel() {
    LabelNameDialog dialog(tr("Add label"), QString(), m_theme, this);
    if (dialog.exec() != QDialog::Accepted || dialog.name().isEmpty()) return;
    if (!addLabelWithName(dialog.name()))
        QMessageBox::information(this, tr("Add label"),
                                 tr("Label already exists."));
}

bool VideoAnnotationDialog::addLabelWithName(const QString& name) {
    if (name.isEmpty() || m_data.labels.contains(name)) {
        const int row = labelRow(name);
        if (row >= 0) m_labels->setCurrentRow(row);
        return false;
    }
    m_data.labels.append(name);
    m_data.labelColors.insert(name, nextAvailableColor().name());
    ensureUniqueColors();
    setDirty();
    refreshLabels();
    const int row = labelRow(name);
    if (row >= 0) m_labels->setCurrentRow(row);
    return true;
}

QColor VideoAnnotationDialog::nextAvailableColor() const {
    return colorFor(m_data.labels.size());
}

void VideoAnnotationDialog::ensureUniqueColors() {
    QStringList used;
    for (int i = 0; i < m_data.labels.size(); ++i) {
        const QString& name = m_data.labels[i];
        QColor color(m_data.labelColors.value(name).toString());
        if (!color.isValid() || used.contains(color.name()))
            color = QColor(colorFor(i));
        int step = 0;
        while (used.contains(color.name()))
            color = QColor(colorFor(i + ++step));
        m_data.labelColors.insert(name, color.name());
        used.append(color.name());
    }
}

QColor VideoAnnotationDialog::labelColor(const QString& label) const {
    QColor color(m_data.labelColors.value(label).toString());
    if (!color.isValid())
        color = QColor(colorFor(m_data.labels.indexOf(label)));
    return color;
}

int VideoAnnotationDialog::labelRow(const QString& name) const {
    for (int row = 0; row < m_labels->count(); ++row)
        if (m_labels->item(row)->text() == name) return row;
    return -1;
}

void VideoAnnotationDialog::renameLabel(int row) {
    if (row < 0) row = m_labels->currentRow();
    if (row < 0 || row >= m_labels->count()) return;
    const QString old = m_labels->item(row)->text();
    LabelNameDialog dialog(tr("Rename label"), old, m_theme, this);
    if (dialog.exec() != QDialog::Accepted) return;
    const QString name = dialog.name();
    if (name.isEmpty() || name == old) return;
    if (m_data.labels.contains(name)) {
        QMessageBox::information(this, tr("Rename label"),
                                 tr("Another label already uses that name."));
        return;
    }
    m_data.labels[m_data.labels.indexOf(old)] = name;
    m_data.labelColors.insert(name, m_data.labelColors.value(old));
    m_data.labelColors.remove(old);
    for (VideoSegment& segment : m_data.segments)
        if (segment.label == old) segment.label = name;
    setDirty();
    refreshLabels();
    refreshSegments();
}

void VideoAnnotationDialog::changeLabelColor(int row) {
    if (row < 0) row = m_labels->currentRow();
    if (row < 0 || row >= m_labels->count()) return;
    const QString name = m_labels->item(row)->text();
    const QColor color =
            QColorDialog::getColor(labelColor(name), this, tr("Pick color"));
    if (!color.isValid()) return;
    m_data.labelColors.insert(name, color.name());
    setDirty();
    refreshLabels();
    refreshSegments();
}

void VideoAnnotationDialog::deleteLabel(int row) {
    if (row < 0) row = m_labels->currentRow();
    if (row < 0 || row >= m_labels->count()) return;
    const QString name = m_labels->item(row)->text();
    if (QMessageBox::warning(
                this, tr("Delete label"),
                tr("Deleting label '%1' will also remove all associated "
                   "segments.\n\nContinue?")
                        .arg(name),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::No) != QMessageBox::Yes)
        return;
    const QString selected = m_timeline->selectedId();
    m_data.labels.removeOne(name);
    m_data.labelColors.remove(name);
    QVector<VideoSegment> kept;
    for (const VideoSegment& segment : m_data.segments)
        if (segment.label != name) kept.append(segment);
    if (kept.size() != m_data.segments.size()) {
        m_data.segments = kept;
        setDirty();
    }
    refreshLabels();
    refreshSegments();
    selectSegmentById(selected);
}

void VideoAnnotationDialog::openLabelSettings() {
    QHash<QString, QColor> colors;
    for (const QString& name : m_data.labels)
        colors.insert(name, labelColor(name));
    LabelSettingsDialog dialog(m_data.labels, colors, m_theme, this);
    if (dialog.exec() != QDialog::Accepted) return;
    const auto changes = dialog.changes();
    QStringList names;
    QJsonObject labelColors;
    for (const auto& change : changes) {
        names.append(change.name);
        labelColors.insert(change.name, change.color.name());
    }
    // Renames keep the original label's color; the dialog reports both names.
    for (const auto& change : changes) {
        if (change.original.isEmpty() || change.original == change.name)
            continue;
        for (VideoSegment& segment : m_data.segments)
            if (segment.label == change.original) segment.label = change.name;
    }
    const QStringList removed = dialog.deleted();
    if (!removed.isEmpty()) {
        QVector<VideoSegment> kept;
        for (const VideoSegment& segment : m_data.segments)
            if (!removed.contains(segment.label)) kept.append(segment);
        if (kept.size() != m_data.segments.size()) m_data.segments = kept;
    }
    m_undoStack.clear();
    m_redoStack.clear();
    m_data.labels = names;
    m_data.labelColors = labelColors;
    ensureUniqueColors();
    setDirty();
    refreshLabels();
    refreshSegments();
    refreshHistoryActions();
}

// ---- history --------------------------------------------------------------

void VideoAnnotationDialog::pushUndoSnapshot() {
    m_undoStack.append({m_data, m_timeline->selectedId()});
    if (m_undoStack.size() > kMaxUndoDepth) m_undoStack.removeFirst();
    m_redoStack.clear();
    refreshHistoryActions();
}

void VideoAnnotationDialog::restoreSnapshot(const EditSnapshot& snapshot) {
    m_data = snapshot.data;
    m_descriptionUndoId.clear();
    m_timelineUndoActive = false;
    refreshLabels();
    refreshSegments();
    selectSegmentById(snapshot.selectedId);
    refreshHistoryActions();
}

void VideoAnnotationDialog::undoLastEdit() {
    if (m_undoStack.isEmpty()) return;
    m_redoStack.append({m_data, m_timeline->selectedId()});
    restoreSnapshot(m_undoStack.takeLast());
    setDirty();
}

void VideoAnnotationDialog::redoLastEdit() {
    if (m_redoStack.isEmpty()) return;
    m_undoStack.append({m_data, m_timeline->selectedId()});
    restoreSnapshot(m_redoStack.takeLast());
    setDirty();
}

void VideoAnnotationDialog::setDirty() {
    if (m_dirty) return;
    m_dirty = true;
    setWindowModified(true);
    refreshActions();
}

// ---- export ---------------------------------------------------------------

bool VideoAnnotationDialog::exportSelectedSegmentVideo(
        const QString& outputPath, QString* error) {
    return exportSelectedSegment(VideoSegmentExportFormat::Video, outputPath,
                                 error);
}

bool VideoAnnotationDialog::exportSelectedSegmentFrames(
        const QString& outputDirectory, QString* error) {
    return exportSelectedSegment(VideoSegmentExportFormat::RawFrames,
                                 outputDirectory, error);
}

bool VideoAnnotationDialog::exportSelectedSegment(
        VideoSegmentExportFormat format,
        const QString& outputPath,
        QString* error) {
    int row = -1;
    selectedRow(&row);
    if (m_videoPath.isEmpty() || row < 0) {
        if (error) *error = tr("Select a video segment first");
        return false;
    }
    const VideoSegment segment = m_data.segments[row];
    QProgressDialog progress(format == VideoSegmentExportFormat::Video
                                     ? tr("Exporting video")
                                     : tr("Exporting frames"),
                             tr("Cancel"), 0, 100, this);
    progress.setWindowModality(Qt::WindowModal);
    progress.setAutoClose(true);
    QString localError;
    const bool ok = exportVideoSegment(
            {m_videoPath, outputPath, segment.startMs, segment.endMs,
             m_data.fps, format},
            [&progress](int current, int total) {
                progress.setValue(total > 0 ? current * 100 / total : 0);
                QCoreApplication::processEvents();
                return !progress.wasCanceled();
            },
            &localError);
    if (error) *error = localError;
    return ok;
}

void VideoAnnotationDialog::saveCurrentFrame() {
    if (m_videoPath.isEmpty()) return;
    const QPixmap pixmap =
            static_cast<AnnotationVideoPlayer*>(m_player)->displayedPixmap();
    if (pixmap.isNull()) {
        QMessageBox::information(this, tr("Save current frame"),
                                 tr("No decoded frame is available yet."));
        return;
    }
    const QFileInfo info(m_videoPath);
    const QString frame =
            formatFrameTimecode(m_currentMs, m_data.fps).replace(':', '-');
    const QString path = QFileDialog::getSaveFileName(
            this, tr("Save current frame"),
            QDir(info.absolutePath())
                    .filePath(QStringLiteral("%1_%2.png")
                                      .arg(videoStem(m_videoPath), frame)),
            tr("PNG Image (*.png);;JPEG Image (*.jpg *.jpeg)"));
    if (!path.isEmpty() && !pixmap.save(path))
        QMessageBox::warning(this, tr("Save current frame"),
                             tr("Failed to save the current frame."));
}

void VideoAnnotationDialog::exportSelectedSegmentToVideo() {
    if (m_videoPath.isEmpty()) return;
    int row = -1;
    selectedRow(&row);
    if (row < 0 || !confirmSave()) return;
    const VideoSegment& segment = m_data.segments[row];
    const QFileInfo info(m_videoPath);
    QString path = QFileDialog::getSaveFileName(
            this, tr("Export segment"),
            QDir(info.absolutePath())
                    .filePath(QStringLiteral("%1_%2.mp4")
                                      .arg(videoStem(m_videoPath), segment.id)),
            tr("MP4 Video (*.mp4)"));
    if (path.isEmpty()) return;
    if (!path.endsWith(QStringLiteral(".mp4"), Qt::CaseInsensitive))
        path += QStringLiteral(".mp4");
    QString error;
    if (!exportSelectedSegmentVideo(path, &error))
        QMessageBox::warning(this, tr("Export segment"), error);
}

void VideoAnnotationDialog::openExportDatasetDialog() {
    if (m_videoPath.isEmpty() || m_data.segments.isEmpty()) {
        QMessageBox::information(
                this, tr("Export Dataset"),
                tr("Load a video and annotate at least one segment first."));
        return;
    }
    if (!confirmSave()) return;
    ExportDialog dialog(QDir(QFileInfo(m_videoPath).absolutePath())
                                .filePath(videoStem(m_videoPath)),
                        m_theme, this);
    if (dialog.exec() != QDialog::Accepted) return;
    VideoDatasetExportOptions options;
    options.videoPath = m_videoPath;
    options.outputDirectory = dialog.outputDirectory();
    options.includeVideo = dialog.includeVideo();
    options.includeRawFrames = dialog.includeRawFrames();
    options.rawFrameFps = dialog.rawFrameFps();
    options.reEncodeVideo = dialog.reEncodeVideo();
    options.zipOutput = dialog.zipOutput();
    QProgressDialog progress(tr("Exporting…"), tr("Cancel"), 0, 1000, this);
    progress.setWindowTitle(tr("Export Dataset"));
    progress.setWindowModality(Qt::WindowModal);
    progress.setMinimumDuration(0);
    QString error;
    QString zipPath;
    const bool ok = exportVideoDataset(
            options,
            [&progress](int current, int total) {
                progress.setValue(total > 0 ? current * 1000 / total : 0);
                QCoreApplication::processEvents();
                return !progress.wasCanceled();
            },
            &error, &zipPath, &m_data);
    progress.close();
    if (ok)
        QMessageBox::information(
                this, tr("Export complete"),
                zipPath.isEmpty()
                        ? tr("Exported to %1").arg(options.outputDirectory)
                        : tr("Exported to %1").arg(zipPath));
    else
        QMessageBox::warning(this, tr("Export failed"), error);
}

void VideoAnnotationDialog::runAutoSegmentation() {
    if (m_videoPath.isEmpty()) {
        QMessageBox::information(this, tr("AI Segmentation"),
                                 tr("Please open a video first."));
        return;
    }
    QString selectedId = m_timeline->selectedId();
    const VideoSegment* selected = nullptr;
    for (const VideoSegment& segment : m_data.segments)
        if (segment.id == selectedId) selected = &segment;
    const bool hasSelection = selected != nullptr;
    AIDescriptionDialog dialog(currentAiModelText(),
                               QString::fromLatin1(kSegmentationPrompt),
                               hasSelection, m_theme, this);
    if (dialog.exec() != QDialog::Accepted) return;
    if (dialog.prompt().trimmed().isEmpty()) {
        QMessageBox::information(this, tr("AI Segmentation"),
                                 tr("Prompt cannot be empty."));
        return;
    }
    const bool useFullVideo = dialog.useFullVideo();
    if (useFullVideo && !m_data.segments.isEmpty() &&
        QMessageBox::warning(
                this, tr("AI Segmentation"),
                tr("Existing segments will be overwritten by AI-generated "
                   "segments. Continue?"),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::No) != QMessageBox::Yes)
        return;
    if (!useFullVideo && hasSelection &&
        QMessageBox::warning(
                this, tr("AI Segmentation"),
                tr("The selected segment will be replaced by AI-generated "
                   "segments. Continue?"),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::No) != QMessageBox::Yes)
        return;
    qint64 offsetMs = 0;
    QString sourcePath = m_videoPath;
    QTemporaryDir tempDir;
    if (!useFullVideo && hasSelection) {
        offsetMs = selected->startMs;
        sourcePath =
                QDir(tempDir.path()).filePath(QStringLiteral("segment.mp4"));
        QString error;
        if (!exportVideoSegment(
                    {m_videoPath, sourcePath, selected->startMs,
                     selected->endMs, m_data.fps,
                     VideoSegmentExportFormat::Video},
                    [](int, int) { return true; }, &error)) {
            QMessageBox::warning(
                    this, tr("AI Segmentation"),
                    tr("Failed to prepare selected segment: %1").arg(error));
            return;
        }
    }
    const qint64 maxMs =
            hasSelection && !useFullVideo ? selected->endMs : m_data.durationMs;
    QString text;
    const QString requestError = runAiRequest(
            sourcePath, dialog.prompt(), tr("Generating segments..."), &text);
    m_aiSegmentButton->setEnabled(!m_videoPath.isEmpty());
    selectSegmentById(m_timeline->selectedId());
    if (!requestError.isEmpty()) {
        QMessageBox::warning(this, tr("AI Segmentation"), requestError);
        return;
    }
    const QString active = activeLabel();
    QVector<VideoSegment> generated;
    const QJsonArray events = aiEventArray(text);
    for (const QJsonValue& value : events) {
        const QJsonObject event = value.toObject();
        const qint64 startMs = timeTextToMs(
                event.value("start_time")
                        .toString(event.value("start").toString()));
        const qint64 endMs =
                timeTextToMs(event.value("end_time")
                                     .toString(event.value("end").toString()));
        if (startMs < 0 || endMs <= startMs) continue;
        qint64 start = offsetMs + startMs;
        qint64 end = offsetMs + endMs;
        if (maxMs > 0) {
            start = std::clamp(start, qint64(0), maxMs);
            end = std::clamp(end, qint64(0), maxMs);
        }
        if (end <= start) continue;
        VideoSegment segment = makeSegment(
                active.isEmpty() ? tr("Segment %1").arg(generated.size() + 1)
                                 : active,
                start, end);
        segment.description =
                event.value("event")
                        .toString(event.value("description")
                                          .toString(event.value("action")
                                                            .toString()))
                        .trimmed();
        generated.append(segment);
    }
    if (generated.isEmpty()) {
        QMessageBox::warning(
                this, tr("AI Segmentation"),
                tr("No valid segments found in the AI response.\n\n"
                   "Response preview:\n%1")
                        .arg(text.trimmed().left(600)));
        return;
    }
    pushUndoSnapshot();
    if (useFullVideo) {
        m_data.segments = generated;
    } else {
        int targetRow = -1;
        for (int i = 0; i < m_data.segments.size(); ++i)
            if (m_data.segments[i].id == selectedId) targetRow = i;
        if (targetRow < 0) {
            m_data.segments += generated;
        } else {
            m_data.segments.replace(targetRow, generated.first());
            for (int i = 1; i < generated.size(); ++i)
                m_data.segments.insert(targetRow + i, generated[i]);
        }
    }
    for (const VideoSegment& segment : generated) {
        if (!m_data.labels.contains(segment.label)) {
            m_data.labels.append(segment.label);
            m_data.labelColors.insert(segment.label,
                                      colorFor(m_data.labels.size() - 1));
        }
    }
    setDirty();
    refreshLabels();
    refreshSegments();
    m_timeline->setSelected(generated.first().id);
    selectSegmentById(generated.first().id);
}

void VideoAnnotationDialog::generateDescription() {
    int row = -1;
    selectedRow(&row);
    if (m_videoPath.isEmpty() || row < 0) {
        QMessageBox::information(this, tr("AI Description"),
                                 tr("Please select a segment first."));
        return;
    }
    const QString segmentId = m_data.segments[row].id;
    AIDescriptionDialog dialog(currentAiModelText(),
                               QString::fromLatin1(kDescriptionPrompt), false,
                               m_theme, this);
    if (dialog.exec() != QDialog::Accepted) return;
    if (dialog.prompt().trimmed().isEmpty()) {
        QMessageBox::information(this, tr("AI Description"),
                                 tr("Prompt cannot be empty."));
        return;
    }
    QTemporaryDir tempDir;
    const QString sourcePath =
            QDir(tempDir.path()).filePath(QStringLiteral("segment.mp4"));
    QString error;
    if (!exportVideoSegment(
                {m_videoPath, sourcePath, m_data.segments[row].startMs,
                 m_data.segments[row].endMs, m_data.fps,
                 VideoSegmentExportFormat::Video},
                [](int, int) { return true; }, &error)) {
        QMessageBox::warning(
                this, tr("AI Description"),
                tr("Failed to prepare selected segment: %1").arg(error));
        return;
    }
    QString text;
    error = runAiRequest(sourcePath, dialog.prompt(),
                         tr("Generating description..."), &text);
    selectSegmentById(segmentId);
    if (!error.isEmpty()) {
        QMessageBox::warning(this, tr("AI Description"), error);
        return;
    }
    text = text.trimmed();
    int current = -1;
    for (int i = 0; i < m_data.segments.size(); ++i)
        if (m_data.segments[i].id == segmentId) current = i;
    if (text.isEmpty() || current < 0 ||
        text == m_data.segments[current].description)
        return;
    pushUndoSnapshot();
    m_data.segments[current].description = text;
    m_updating = true;
    m_description->setPlainText(text);
    m_updating = false;
    setDirty();
}

QString VideoAnnotationDialog::currentAiModelText() {
    QString error;
    const QJsonObject settings =
            AnnotationChatConfig::read("models.json", &error)
                    .value("settings")
                    .toObject();
    const QString provider = settings.value("provider").toString();
    const QString model = settings.value("model_id").toString();
    if (provider.isEmpty() && model.isEmpty()) return tr("Not configured");
    return QStringLiteral("%1 (%2)").arg(
            model.isEmpty() ? tr("Not configured") : model,
            provider.isEmpty() ? tr("Not configured") : provider);
}

/** Upstream VideoDescriptionWorker + _call_openai_api, on the GUI thread with a
 *  modal progress dialog: the chat client is asynchronous and the local event
 *  loop keeps the dialog responsive while the request is in flight. */
QString VideoAnnotationDialog::runAiRequest(const QString& videoPath,
                                            const QString& prompt,
                                            const QString& label,
                                            QString* text) {
    QFile video(videoPath);
    if (!video.open(QIODevice::ReadOnly))
        return tr("Failed to read %1").arg(videoPath);
    if (video.size() > kAiVideoMaxBytes)
        return tr(
                "Video size exceeds the 100 MB AI processing limit. "
                "Select a shorter segment.");
    const QByteArray data = QStringLiteral("data:video/mp4;base64,")
                                    .toLatin1()
                                    .append(video.readAll().toBase64());
    QString error;
    const QJsonObject models =
            AnnotationChatConfig::read("models.json", &error);
    const QJsonObject settings = models.value("settings").toObject();
    const QString provider = settings.value("provider").toString();
    ChatServiceClient::Settings clientSettings;
    clientSettings.model = settings.value("model_id").toString();
    clientSettings.timeoutMs = 600000;
    if (settings.value("temperature").isDouble())
        clientSettings.temperature = settings.value("temperature").toDouble();
    if (settings.value("max_length").isDouble())
        clientSettings.maxTokens = settings.value("max_length").toInt();
    const QJsonObject providers =
            AnnotationChatConfig::read("providers.json", &error);
    const QJsonObject entry = providers.value(provider).toObject();
    clientSettings.baseUrl = QUrl(entry.value("api_address").toString());
    clientSettings.apiKey = entry.value("api_key").toString();
    if (clientSettings.model.isEmpty() || clientSettings.baseUrl.isEmpty())
        return tr("Configure the chat model in the Chatbot first.");

    QJsonArray messages;
    const QString systemPrompt = settings.value("system_prompt").toString();
    if (!systemPrompt.trimmed().isEmpty())
        messages.append(
                QJsonObject{{"role", "system"}, {"content", systemPrompt}});
    QJsonObject videoUrl;
    videoUrl.insert("url", QString::fromLatin1(data));
    videoUrl.insert("fps", 2);
    QJsonObject videoPart;
    videoPart.insert("type", "video_url");
    videoPart.insert("video_url", videoUrl);
    QJsonObject textPart;
    textPart.insert("type", "text");
    textPart.insert("text", prompt);
    QJsonArray content;
    content.append(textPart);
    content.append(videoPart);
    QJsonObject userMessage;
    userMessage.insert("role", "user");
    userMessage.insert("content", content);
    messages.append(userMessage);
    QProgressDialog progress(label, tr("Cancel"), 0, 0, this);
    progress.setWindowTitle(tr("AI Description"));
    progress.setMinimumDuration(0);
    progress.setAutoClose(false);
    progress.setAutoReset(false);
    QString failure;
    ChatServiceClient client(this);
    QEventLoop loop;
    connect(&client, &ChatServiceClient::finished, &loop,
            [&loop, text, &failure](const QString& reply,
                                    const QString& error) {
                *text = reply;
                failure = error;
                loop.quit();
            });
    connect(&progress, &QProgressDialog::canceled, &client,
            &ChatServiceClient::cancel);
    client.complete(clientSettings, messages, false);
    if (client.busy()) {
        progress.show();
        loop.exec();
    }
    progress.close();
    return failure;
}

QJsonArray VideoAnnotationDialog::aiEventArray(const QString& text) const {
    QString payload = text.trimmed();
    if (payload.startsWith(QStringLiteral("```"))) {
        payload.remove(
                QRegularExpression(QStringLiteral("^```(?:json)?\\s*"),
                                   QRegularExpression::CaseInsensitiveOption));
        payload.remove(QRegularExpression(QStringLiteral("\\s*```$")));
    }
    const int objectStart = payload.indexOf('{');
    const int objectEnd = payload.lastIndexOf('}');
    const int arrayStart = payload.indexOf('[');
    const int arrayEnd = payload.lastIndexOf(']');
    int start = -1;
    int end = -1;
    if (arrayStart >= 0 && (objectStart < 0 || arrayStart < objectStart)) {
        start = arrayStart;
        end = arrayEnd;
    } else if (objectStart >= 0 && objectEnd >= objectStart) {
        start = objectStart;
        end = objectEnd;
    }
    if (start < 0 || end < start) return {};
    const QJsonDocument document = QJsonDocument::fromJson(
            payload.mid(start, end - start + 1).toUtf8());
    if (document.isArray()) return document.array();
    const QJsonValue events = document.object().value("events");
    return events.isArray() ? events.toArray() : QJsonArray();
}

qint64 VideoAnnotationDialog::timeTextToMs(const QString& text) const {
    const QRegularExpressionMatch match =
            QRegularExpression(
                    QStringLiteral(
                            "^\\s*(\\d{1,2})[:：](\\d{2})[:：](\\d{2})\\s*$"))
                    .match(text);
    if (!match.hasMatch()) return -1;
    const int hours = match.captured(1).toInt();
    const int minutes = match.captured(2).toInt();
    const int seconds = match.captured(3).toInt();
    return qint64((hours * 60 + minutes) * 60 + seconds) * 1000;
}

// ---- preview zoom ---------------------------------------------------------

void VideoAnnotationDialog::setPreviewZoom(int value) {
    // Upstream _on_preview_zoom_changed: 0..100 maps to 25%..100%,
    // 100..200 maps to 100%..400%.
    const double percent =
            value <= 100 ? 25.0 + value * 0.75 : 100.0 + (value - 100) * 3.0;
    m_previewZoomPercent = int(std::lround(percent));
    m_zoomLabel->setText(QStringLiteral("%1%").arg(m_previewZoomPercent));
    static_cast<AnnotationVideoPlayer*>(m_player)->zoomPercent =
            std::max(1, m_previewZoomPercent);
}

void VideoAnnotationDialog::stepPreviewZoom(int delta) {
    m_previewZoom->setValue(std::clamp(m_previewZoom->value() + delta, 0, 200));
}

// ---- persistence ----------------------------------------------------------

bool VideoAnnotationDialog::save() {
    if (m_videoPath.isEmpty()) return true;
    QString error;
    if (!saveVideoSidecar(m_videoPath, m_data, &error)) {
        QMessageBox::critical(this, tr("Save failed"), error);
        return false;
    }
    m_dirty = false;
    setWindowModified(false);
    return true;
}

bool VideoAnnotationDialog::confirmSave() {
    if (!m_dirty) return true;
    const auto answer = QMessageBox::question(
            this, tr("Unsaved video annotations"),
            tr("Save changes before switching videos?"),
            QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel,
            QMessageBox::Cancel);
    // Cancel vetoes the close outright (AnnotationWindow::confirmSave owner
    // pattern); falling through to save() would let a trivially successful
    // save override the veto and break the workspace close chain.
    if (answer == QMessageBox::Cancel) return false;
    return answer == QMessageBox::Discard || save();
}

void VideoAnnotationDialog::closeEvent(QCloseEvent* event) {
    if (confirmSave())
        event->accept();
    else
        event->ignore();
}

// ---- drag & drop ----------------------------------------------------------

void VideoAnnotationDialog::dragEnterEvent(QDragEnterEvent* event) {
    if (acceptsVideoDrop(event->mimeData()))
        event->acceptProposedAction();
    else
        event->ignore();
}

void VideoAnnotationDialog::dragMoveEvent(QDragMoveEvent* event) {
    if (acceptsVideoDrop(event->mimeData()))
        event->acceptProposedAction();
    else
        event->ignore();
}

void VideoAnnotationDialog::dropEvent(QDropEvent* event) {
    for (const QUrl& url : event->mimeData()->urls()) {
        const QFileInfo info(url.toLocalFile());
        if (info.isFile() &&
            kVideoExtensions.contains(info.suffix().toLower())) {
            if (openVideo(info.absoluteFilePath()))
                event->acceptProposedAction();
            return;
        }
    }
    event->ignore();
}

bool VideoAnnotationDialog::eventFilter(QObject* watched, QEvent* event) {
    if ((watched == m_player || watched == m_timeline) && event) {
        if (event->type() == QEvent::DragEnter) {
            dragEnterEvent(static_cast<QDragEnterEvent*>(event));
            return event->isAccepted();
        }
        if (event->type() == QEvent::DragMove) {
            dragMoveEvent(static_cast<QDragMoveEvent*>(event));
            return event->isAccepted();
        }
        if (event->type() == QEvent::Drop) {
            dropEvent(static_cast<QDropEvent*>(event));
            return event->isAccepted();
        }
    }
    return QDialog::eventFilter(watched, event);
}

#include "VideoAnnotationDialog.moc"
