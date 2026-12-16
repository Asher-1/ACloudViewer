// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "PpocrRichTextEditor.h"

#include <Shortcuts/ecvKeySequences.h>

#include <QAbstractScrollArea>
#include <QAbstractTextDocumentLayout>
#include <QAction>
#include <QBuffer>
#include <QCache>
#include <QCoreApplication>
#include <QFile>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeyEvent>
#include <QLabel>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPlainTextEdit>
#include <QProcess>
#include <QProcessEnvironment>
#include <QPushButton>
#include <QQueue>
#include <QRegularExpression>
#include <QShortcut>
#include <QStandardPaths>
#include <QTextBlock>
#include <QTextCursor>
#include <QTextDocumentFragment>
#include <QTextEdit>
#include <QTimer>
#include <QToolButton>
#include <QUrl>
#include <QVBoxLayout>
#include <functional>
#include <memory>
#include <optional>

#include "QtCompat.h"

namespace {
void styleEditorButtons(QPushButton* cancel,
                        QPushButton* save,
                        const QString& background,
                        const QString& textColor,
                        const QString& border,
                        const QString& secondary) {
    cancel->setAutoDefault(false);
    save->setAutoDefault(false);
    cancel->setStyleSheet(
            QString("QPushButton { background: %1; color: %2; border: 1px "
                    "solid %3; "
                    "border-radius: 8px; padding: 8px 16px; font-weight: 600; }"
                    "QPushButton:hover { color: rgb(70, 88, 255); "
                    "border-color: "
                    "rgb(70, 88, 255); } QPushButton:disabled { color: %4; }")
                    .arg(background, textColor, border, secondary));
    save->setStyleSheet(
            "QPushButton { background: rgb(70, 88, 255); color: white; border: "
            "none; border-radius: 8px; padding: 8px 16px; font-weight: 600; }"
            "QPushButton:hover { background: rgb(53, 71, 235); }"
            "QPushButton:disabled { background: rgb(180, 186, 220); }");
}

class LatexSourceEdit final : public QPlainTextEdit {
public:
    explicit LatexSourceEdit(QWidget* parent) : QPlainTextEdit(parent) {
        m_handle = new QWidget(viewport());
        m_handle->setObjectName("PpocrLatexResizeHandle");
        m_handle->setFixedSize(14, 14);
        m_handle->setCursor(Qt::SizeVerCursor);
        m_handle->installEventFilter(this);
        connect(document()->documentLayout(),
                &QAbstractTextDocumentLayout::documentSizeChanged, this,
                [this] { syncHeight(); });
        connect(this, &QPlainTextEdit::textChanged, this,
                [this] { syncHeight(); });
        syncHeight();
    }

protected:
    void showEvent(QShowEvent* event) override {
        QPlainTextEdit::showEvent(event);
        QTimer::singleShot(0, this, [this] { syncHeight(); });
    }
    void resizeEvent(QResizeEvent* event) override {
        QPlainTextEdit::resizeEvent(event);
        positionHandle();
        QTimer::singleShot(0, this, [this] { syncHeight(); });
    }
    bool eventFilter(QObject* watched, QEvent* event) override {
        if (watched != m_handle)
            return QPlainTextEdit::eventFilter(watched, event);
        if (event->type() == QEvent::Paint) {
            QPainter painter(m_handle);
            painter.setRenderHint(QPainter::Antialiasing);
            painter.setPen(QPen(QColor("#c6cad6"), 1));
            for (int offset : {0, 4, 8})
                painter.drawLine(m_handle->width() - 8 - offset,
                                 m_handle->height() - 2, m_handle->width() - 2,
                                 m_handle->height() - 8 - offset);
            return true;
        }
        if (event->type() == QEvent::MouseButtonPress ||
            event->type() == QEvent::MouseMove ||
            event->type() == QEvent::MouseButtonRelease) {
            const auto* mouse = static_cast<QMouseEvent*>(event);
            const int y = qtCompatMouseEventGlobalPosInt(mouse).y();
            if (event->type() == QEvent::MouseButtonPress &&
                mouse->button() == Qt::LeftButton) {
                m_dragging = true;
                m_originY = y;
                m_originHeight = height();
            } else if (event->type() == QEvent::MouseMove &&
                       (mouse->buttons() & Qt::LeftButton)) {
                if (m_dragging) {
                    m_manualHeight =
                            qBound(132, m_originHeight + y - m_originY, 360);
                    setFixedHeight(m_manualHeight);
                    positionHandle();
                }
            } else if (event->type() == QEvent::MouseButtonRelease &&
                       mouse->button() == Qt::LeftButton) {
                m_dragging = false;
            } else {
                return QPlainTextEdit::eventFilter(watched, event);
            }
            event->accept();
            return true;
        }
        return QPlainTextEdit::eventFilter(watched, event);
    }

private:
    void syncHeight() {
        if (m_dragging) return;
        const int height =
                qMax(m_manualHeight,
                     qBound(132, int(document()->size().height()) + 30, 360));
        if (this->height() != height) setFixedHeight(height);
        positionHandle();
    }
    void positionHandle() {
        m_handle->move(qMax(4, viewport()->width() - 18),
                       qMax(4, viewport()->height() - 18));
        m_handle->raise();
    }
    QWidget* m_handle;
    bool m_dragging = false;
    int m_originY = 0, m_originHeight = 0, m_manualHeight = 0;
};

class LatexRenderer final : public QObject {
public:
    using Callback = std::function<void(const QImage&, const QString&)>;
    static LatexRenderer* instance() {
        static QPointer<LatexRenderer> renderer;
        if (!renderer)
            renderer = new LatexRenderer(QCoreApplication::instance());
        return renderer;
    }

    void request(QObject* owner,
                 const QString& source,
                 const QColor& color,
                 Callback callback) {
        m_queue.enqueue({owner, source, color.name(), std::move(callback)});
        QTimer::singleShot(0, this, [this] { next(); });
    }
    void cancel(QObject* owner) {
        for (int i = m_queue.size() - 1; i >= 0; --i)
            if (m_queue[i].owner == owner) m_queue.removeAt(i);
    }

    ~LatexRenderer() override {
        m_process.disconnect(this);
        if (m_process.state() != QProcess::NotRunning) {
            m_process.kill();
            m_process.waitForFinished(1000);
        }
    }

private:
    struct Request {
        QPointer<QObject> owner;
        QString source, color;
        Callback callback;
        QString key() const { return color + ':' + source; }
    };
    explicit LatexRenderer(QObject* parent) : QObject(parent), m_cache(16384) {
        QFile script(
                ":/CC/plugin/qAnyLabeling/resources/ppocr/latex_preview.py");
        if (script.open(QIODevice::ReadOnly)) m_script = script.readAll();
        m_timeout.setSingleShot(true);
        connect(&m_timeout, &QTimer::timeout, this, [this] {
            m_timedOut = true;
            m_process.kill();
        });
        connect(&m_process, &QProcess::errorOccurred, this,
                [this](QProcess::ProcessError error) {
                    if (error == QProcess::FailedToStart) {
                        m_timeout.stop();
                        ++m_candidate;
                        start();
                    }
                });
        connect(&m_process,
                qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this,
                [this](int code, QProcess::ExitStatus status) {
                    m_timeout.stop();
                    const auto output = m_process.readAllStandardOutput();
                    const auto error =
                            QString::fromUtf8(m_process.readAllStandardError());
                    QImage image;
                    if (status == QProcess::NormalExit && code == 0 &&
                        image.loadFromData(output, "PNG")) {
                        m_python = m_candidates[m_candidate];
                        m_cache.insert(
                                m_active.key(), new QImage(image),
                                qMax(1, int(image.sizeInBytes() / 1024)));
                        finish(image, {});
                    } else if (m_timedOut || code == 3 || error.isEmpty() ||
                               status == QProcess::CrashExit) {
                        ++m_candidate;
                        start();
                    } else {
                        finish({},
                               error.isEmpty()
                                       ? tr("Failed to render LaTeX preview.")
                                       : error);
                    }
                });
    }
    void next() {
        if (m_busy) return;
        while (!m_queue.isEmpty()) {
            m_active = m_queue.dequeue();
            if (!m_active.owner) continue;
            if (const auto* cached = m_cache.object(m_active.key())) {
                const auto image = *cached;
                m_active.callback(image, {});
                continue;
            }
            m_busy = true;
            m_candidates.clear();
            for (const auto& candidate :
                 {m_python, QStandardPaths::findExecutable("python3"),
                  QStandardPaths::findExecutable("python")}) {
                if (!candidate.isEmpty() && !m_candidates.contains(candidate))
                    m_candidates.append(candidate);
            }
            m_candidate = 0;
            start();
            return;
        }
    }
    void start() {
        if (!m_active.owner) {
            finish({}, {});
            return;
        }
        if (m_script.isEmpty()) {
            finish({}, tr("LaTeX preview resource is missing."));
            return;
        }
        if (m_candidate >= m_candidates.size()) {
            finish({},
                   tr("LaTeX preview requires Matplotlib in an available "
                      "Python runtime (renderer unavailable or timed out)."));
            return;
        }
        m_timedOut = false;
        auto environment = QProcessEnvironment::systemEnvironment();
        environment.insert("MPLBACKEND", "Agg");
        m_process.setProcessEnvironment(environment);
        m_process.start(m_candidates[m_candidate],
                        {"-c", QString::fromUtf8(m_script)});
        m_process.write(QJsonDocument(QJsonObject{{"source", m_active.source},
                                                  {"color", m_active.color}})
                                .toJson(QJsonDocument::Compact));
        m_process.closeWriteChannel();
        m_timeout.start(8000);
    }
    void finish(const QImage& image, const QString& error) {
        auto completed = std::move(m_active);
        m_active = {};
        m_busy = false;
        if (completed.owner) completed.callback(image, error);
        QTimer::singleShot(0, this, [this] { next(); });
    }
    QProcess m_process;
    QTimer m_timeout;
    QQueue<Request> m_queue;
    Request m_active;
    QCache<QString, QImage> m_cache;
    QByteArray m_script;
    QString m_python;
    QStringList m_candidates;
    int m_candidate = 0;
    bool m_busy = false, m_timedOut = false;
};

struct Heading {
    int points, lineHeight, bottom;
};
constexpr Heading headings[] = {{10, 0, 6},    {29, 123, 19}, {23, 135, 15},
                                {18, 135, 12}, {15, 140, 10}, {12, 150, 8},
                                {11, 157, 7}};
QIcon richIcon(QChar character, const QColor& color) {
    constexpr int size = 20;
    QPixmap pixmap(size * 2, size * 2);
    pixmap.setDevicePixelRatio(2);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHints(QPainter::Antialiasing | QPainter::TextAntialiasing);
    painter.setPen(color);
    QFont font("Georgia");
    if (character == 'H') {
        font.setPixelSize(17);
        font.setWeight(QFont::Medium);
        painter.setFont(font);
        const auto primary = painter.fontMetrics();
        const int primaryWidth = QTCOMPAT_FONTMETRICS_WIDTH(primary, 'T');
        QFont secondary("Georgia");
        secondary.setPixelSize(12);
        painter.setFont(secondary);
        const qreal start =
                (size - primaryWidth -
                 QTCOMPAT_FONTMETRICS_WIDTH(painter.fontMetrics(), 'T') + 2) /
                2.;
        const qreal baseline =
                (size + primary.ascent() - primary.descent()) / 2.;
        painter.setFont(font);
        painter.drawText(QPointF(start, baseline), "T");
        painter.setFont(secondary);
        painter.drawText(QPointF(start + primaryWidth - 2, baseline), "T");
    } else {
        font.setPixelSize(18);
        font.setBold(character == 'B');
        font.setItalic(character == 'I');
        painter.setFont(font);
        painter.drawText(QRectF(0, 0, size, size), Qt::AlignCenter,
                         QString(character));
        if (character == 'S') {
            painter.setPen(QPen(color, 1.3));
            painter.drawLine(QPointF(3, size / 2.),
                             QPointF(size - 3, size / 2.));
        }
    }
    painter.end();
    return QIcon(pixmap);
}
class HeadingItem final : public QWidget {
public:
    HeadingItem(int level,
                bool dark,
                QWidget* parent,
                std::function<void(int)> selected)
        : QWidget(parent),
          m_level(level),
          m_dark(dark),
          m_selected(std::move(selected)) {
        setObjectName(QString("PpocrRichHeadingItem%1").arg(level));
        setCursor(Qt::PointingHandCursor);
        setFixedHeight(44);
        setMinimumWidth(130);
        auto* layout = new QHBoxLayout(this);
        layout->setContentsMargins(16, 0, 16, 0);
        layout->setSpacing(0);
        m_label = new QLabel(QString("H%1").arg(level), this);
        QFont font;
        font.setPointSize(headings[level].points);
        font.setWeight(QFont::DemiBold);
        m_label->setFont(font);
        layout->addWidget(m_label);
        layout->addStretch();
        setSelected(false);
    }
    void setSelected(bool selected) {
        setProperty("selected", selected);
        const QString color = selected ? QString("rgb(70, 88, 255)")
                                       : (m_dark ? "#f5f5f7" : "#1d1d1f");
        m_label->setStyleSheet(
                QString("color: %1; background: transparent; border: none;")
                        .arg(color));
    }

protected:
    bool event(QEvent* event) override {
        if (event->type() == QEvent::Enter || event->type() == QEvent::Leave) {
            m_hovered = event->type() == QEvent::Enter;
            update();
        }
        return QWidget::event(event);
    }
    void paintEvent(QPaintEvent* event) override {
        if (m_hovered) {
            QPainter painter(this);
            painter.setRenderHint(QPainter::Antialiasing);
            painter.setPen(Qt::NoPen);
            painter.setBrush(QColor(m_dark ? "#3a3a3c" : "#e5e5e5"));
            painter.drawRoundedRect(rect(), 4, 4);
        }
        QWidget::paintEvent(event);
    }
    void mousePressEvent(QMouseEvent* event) override {
        if (event->button() == Qt::LeftButton) m_selected(m_level);
        QWidget::mousePressEvent(event);
    }

private:
    int m_level;
    bool m_dark, m_hovered = false;
    QLabel* m_label;
    std::function<void(int)> m_selected;
};
class HeadingDropdown final : public QWidget {
public:
    HeadingDropdown(bool dark,
                    QWidget* parent,
                    std::function<void(int)> selected)
        : QWidget(parent,
                  Qt::Popup | Qt::FramelessWindowHint |
                          Qt::NoDropShadowWindowHint),
          m_dark(dark) {
        setObjectName("PpocrRichHeadingDropdown");
        setAttribute(Qt::WA_TranslucentBackground);
        auto* layout = new QVBoxLayout(this);
        layout->setContentsMargins(4, 4, 4, 4);
        layout->setSpacing(0);
        for (int level = 1; level <= 6; ++level) {
            auto* item = new HeadingItem(level, dark, this,
                                         [this, selected](int level) {
                                             selected(level);
                                             close();
                                         });
            layout->addWidget(item);
            m_items.append(item);
        }
        adjustSize();
    }
    void setCurrentLevel(int level) {
        for (int i = 0; i < m_items.size(); ++i)
            m_items[i]->setSelected(i + 1 == level);
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(QPen(QColor(m_dark ? "#3a3a3c" : "#E5E5E5"), 1));
        painter.setBrush(QColor(m_dark ? "#1c1c1e" : "#ffffff"));
        painter.drawRoundedRect(QRectF(rect()).adjusted(.5, .5, -.5, -.5), 6,
                                6);
    }

private:
    bool m_dark;
    QList<HeadingItem*> m_items;
};
bool imageOnly(const QTextBlock& block) {
    bool image = false;
    for (auto it = block.begin(); !it.atEnd(); ++it) {
        const auto fragment = it.fragment();
        if (!fragment.isValid()) continue;
        if (fragment.charFormat().isImageFormat())
            image = true;
        else if (!fragment.text().trimmed().isEmpty())
            return false;
    }
    return image;
}
bool empty(const QTextBlock& block) {
    return !imageOnly(block) && block.text().trimmed().isEmpty();
}
void metrics(QTextBlockFormat& format, int level) {
    const auto& heading = headings[qBound(0, level, 6)];
    format.setTopMargin(0);
    format.setBottomMargin(heading.bottom);
    format.setLineHeight(heading.lineHeight,
                         level ? QTextBlockFormat::ProportionalHeight
                               : QTextBlockFormat::SingleHeight);
}
void headingFormats(const QTextBlock& block, int previous, int target) {
    const int previousWeight = previous > 0 ? QFont::DemiBold : QFont::Normal;
    for (auto it = block.begin(); !it.atEnd();) {
        const auto fragment = it.fragment();
        ++it;
        if (!fragment.isValid() || fragment.charFormat().isImageFormat())
            continue;
        QTextCursor part(block);
        part.setPosition(fragment.position());
        part.setPosition(fragment.position() + fragment.length(),
                         QTextCursor::KeepAnchor);
        QTextCharFormat character;
        character.setFontPointSize(headings[target].points);
        character.setFontWeight(
                fragment.charFormat().fontWeight() > previousWeight
                        ? fragment.charFormat().fontWeight()
                        : (target ? QFont::DemiBold : QFont::Normal));
        part.mergeCharFormat(character);
    }
}
// Own only a sanitized replacement; leave the borrowed clipboard data intact.
const QMimeData* sanitizedMime(const QMimeData* source,
                               std::unique_ptr<QMimeData>& replacement) {
    static const QStringList images = {"png", "jpg",  "jpeg", "bmp",
                                       "gif", "webp", "tif",  "tiff"};
    for (const auto& url : source->urls())
        if (url.isLocalFile() &&
            images.contains(QFileInfo(url.toLocalFile()).suffix().toLower()))
            return nullptr;
    const auto plainText = [&]() -> const QMimeData* {
        if (!source->hasText() || source->text().trimmed().isEmpty())
            return nullptr;
        replacement.reset(new QMimeData);
        replacement->setText(source->text());
        return replacement.get();
    };
    if (!source->hasHtml()) return source->hasImage() ? plainText() : source;
    static const QRegularExpression image(
            "<img\\b[^>]*>", QRegularExpression::CaseInsensitiveOption);
    const auto html = source->html();
    if (!source->hasImage() && !image.match(html).hasMatch()) return source;
    auto sanitized = html;
    sanitized.remove(image);
    auto visible = sanitized;
    visible.remove(QRegularExpression("<[^>]+>"));
    if (visible.trimmed().isEmpty()) return plainText();
    replacement.reset(new QMimeData);
    replacement->setHtml(sanitized);
    if (source->hasText()) replacement->setText(source->text());
    return replacement.get();
}
class RichEdit final : public QTextEdit {
public:
    using QTextEdit::QTextEdit;

protected:
    void mousePressEvent(QMouseEvent* event) override {
        if (event->button() == Qt::LeftButton) {
            const int previous = m_selectedImage;
            m_selectedImage = imageAt(qtCompatMouseEventPosInt(event));
            if (previous != m_selectedImage) viewport()->update();
            if (m_selectedImage >= 0) {
                event->accept();
                return;
            }
        }
        QTextEdit::mousePressEvent(event);
    }
    void paintEvent(QPaintEvent* event) override {
        QTextEdit::paintEvent(event);
        if (m_selectedImage < 0) return;
        const auto image = imageRect(m_selectedImage);
        if (!image) {
            m_selectedImage = -1;
            return;
        }
        QPainter painter(viewport());
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setBrush(Qt::NoBrush);
        painter.setPen(QPen(QColor(70, 88, 255), 3));
        painter.drawRoundedRect(image->adjusted(-4, -4, 4, 4), 10, 10);
    }
    bool canInsertFromMimeData(const QMimeData* source) const override {
        std::unique_ptr<QMimeData> replacement;
        const auto* sanitized = sanitizedMime(source, replacement);
        return sanitized && QTextEdit::canInsertFromMimeData(sanitized);
    }
    void insertFromMimeData(const QMimeData* source) override {
        std::unique_ptr<QMimeData> replacement;
        const auto* sanitized = sanitizedMime(source, replacement);
        if (!sanitized) return;
        QList<int> levels;
        if (sanitized->hasHtml()) {
            static const QRegularExpression tags(
                    "<(h[1-6]|p|div|li|blockquote)\\b",
                    QRegularExpression::CaseInsensitiveOption);
            auto matches = tags.globalMatch(sanitized->html());
            while (matches.hasNext()) {
                const auto tag = matches.next().captured(1).toLower();
                levels.append(tag.startsWith('h') ? tag.mid(1).toInt() : 0);
            }
        }
        auto cursor = textCursor();
        bool newBlock = false;
        if (cursor.positionInBlock() > 0 || !cursor.block().text().isEmpty()) {
            if (sanitized->hasHtml()) {
                static const QRegularExpression blocks(
                        "<(?:h[1-6]|p|div|ul|ol|li|blockquote|img)\\b",
                        QRegularExpression::CaseInsensitiveOption);
                newBlock = blocks.match(sanitized->html()).hasMatch();
            } else if (sanitized->hasText()) {
                auto text = sanitized->text();
                text.remove(QRegularExpression("^\\s+"));
                newBlock = text.contains('\n') ||
                           QRegularExpression(
                                   "^(#{1,6}\\s|!\\[|\\d+\\.\\s|[-*+]\\s)")
                                   .match(text)
                                   .hasMatch();
            }
        }
        if (newBlock) {
            cursor.insertBlock();
            auto format = cursor.blockFormat();
            qtCompatSetHeadingLevel(format, 0);
            metrics(format, 0);
            cursor.setBlockFormat(format);
            bodyFormat(cursor);
        }
        const int start = textCursor().block().blockNumber();
        QTextEdit::insertFromMimeData(sanitized);
        for (auto block = document()->begin(); block.isValid();
             block = block.next()) {
            QTextCursor blockCursor(block);
            auto format = block.blockFormat();
            const int level = qtCompatHeadingLevel(format);
            metrics(format, level);
            if (imageOnly(block)) {
                format.setBottomMargin(6);
                format.setLineHeight(0, QTextBlockFormat::SingleHeight);
            }
            blockCursor.mergeBlockFormat(format);
        }
        for (int index = 0; index < levels.size(); ++index) {
            if (levels[index] <= 0) continue;
            const auto block = document()->findBlockByNumber(start + index);
            if (!block.isValid()) break;
            QTextCursor blockCursor(block);
            blockCursor.movePosition(QTextCursor::EndOfBlock,
                                     QTextCursor::KeepAnchor);
            auto format = blockCursor.blockFormat();
            const int previous = qtCompatHeadingLevel(format);
            qtCompatSetHeadingLevel(format, levels[index]);
            metrics(format, levels[index]);
            blockCursor.setBlockFormat(format);
            headingFormats(block, previous, levels[index]);
        }
        cursor = textCursor();
        if (!cursor.charFormat().isImageFormat()) bodyFormat(cursor);
        setTextCursor(cursor);
    }
    void keyPressEvent(QKeyEvent* event) override {
        const bool enter =
                event->key() == Qt::Key_Return || event->key() == Qt::Key_Enter;
        const bool reset =
                enter &&
                (qtCompatHeadingLevel(textCursor().blockFormat()) > 0 ||
                 imageOnly(textCursor().block()));
        if (enter && imageOnly(textCursor().block())) {
            const auto next = textCursor().block().next();
            if (next.isValid() && next.text().isEmpty() && !imageOnly(next)) {
                QTextCursor cursor(next);
                auto format = cursor.blockFormat();
                qtCompatSetHeadingLevel(format, 0);
                metrics(format, 0);
                cursor.setBlockFormat(format);
                bodyFormat(cursor);
                event->accept();
                return;
            }
        }
        QTextEdit::keyPressEvent(event);
        if (!enter) return;
        auto cursor = textCursor();
        auto block = cursor.blockFormat();
        if (reset) qtCompatSetHeadingLevel(block, 0);
        metrics(block, qtCompatHeadingLevel(block));
        cursor.setBlockFormat(block);
        if (reset) bodyFormat(cursor);
        setTextCursor(cursor);
    }

private:
    std::optional<QRectF> imageRect(int position) const {
        if (position + 1 >= document()->characterCount()) return std::nullopt;
        QTextCursor end(document());
        end.setPosition(position + 1);
        if (!end.charFormat().isImageFormat()) return std::nullopt;
        QTextCursor start(document());
        start.setPosition(position);
        const auto first = cursorRect(start), last = cursorRect(end);
        const qreal width = qAbs(last.y() - first.y()) < 4
                                    ? last.x() - first.x()
                                    : end.charFormat().toImageFormat().width();
        return QRectF(first.x(), first.y(), width, first.height());
    }
    int imageAt(const QPoint& point) const {
        for (auto block = document()->begin(); block.isValid();
             block = block.next()) {
            for (auto it = block.begin(); !it.atEnd(); ++it) {
                const auto fragment = it.fragment();
                if (!fragment.isValid() ||
                    !fragment.charFormat().isImageFormat())
                    continue;
                const auto image = imageRect(fragment.position());
                if (image && image->contains(point)) return fragment.position();
            }
        }
        return -1;
    }
    int m_selectedImage = -1;
    void bodyFormat(QTextCursor& cursor) {
        QTextCharFormat format;
        QFont font;
        font.setPointSize(10);
        font.setWeight(QFont::Normal);
        format.setFont(font);
        format.setForeground(palette().color(QPalette::Text));
        cursor.setCharFormat(format);
        setCurrentCharFormat(format);
        setTextCursor(cursor);
    }
};
}  // namespace

PpocrLatexPreview::PpocrLatexPreview(QWidget* parent)
    : QLabel(parent), m_timer(new QTimer(this)) {
    setObjectName("PPOCRLatexPreview");
    setTextFormat(Qt::PlainText);
    setWordWrap(true);
    setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
    m_timer->setSingleShot(true);
    connect(m_timer, &QTimer::timeout, this, [this] {
        const auto revision = m_revision;
        LatexRenderer::instance()->request(
                this, m_source, m_color,
                [this, revision](const QImage& image, const QString& error) {
                    if (revision != m_revision) return;
                    m_image = image;
                    setToolTip(error);
                    if (image.isNull())
                        setText(m_showSourceOnError ? m_source : error);
                    updatePreview();
                    emit ready(valid());
                });
    });
    setFixedHeight(72);
}

bool PpocrLatexPreview::isFormula(const QString& label) {
    return QStringList{"display_formula", "formula_number", "algorithm",
                       "formula"}
            .contains(label.trimmed().toLower());
}

void PpocrLatexPreview::setSource(const QString& source,
                                  const QColor& color,
                                  bool showSourceOnError) {
    ++m_revision;
    m_source = source;
    m_color = color;
    m_showSourceOnError = showSourceOnError;
    m_image = {};
    LatexRenderer::instance()->cancel(this);
    setText(tr("Rendering preview..."));
    setToolTip({});
    updatePreview();
    m_timer->start(220);
    emit ready(false);
}

void PpocrLatexPreview::resizeEvent(QResizeEvent* event) {
    QLabel::resizeEvent(event);
    updatePreview();
}

void PpocrLatexPreview::updatePreview() {
    if (!m_showSourceOnError) {
        QString color = m_color.name();
        if (m_image.isNull())
            color = !toolTip().isEmpty()        ? "rgb(255, 77, 79)"
                    : m_color.lightness() > 128 ? "#aeaeb2"
                                                : "#86868b";
        const QString style =
                QString("QLabel { background: transparent; color: %1; "
                        "border: none; %2 }")
                        .arg(color, m_image.isNull() ? "font-size: 13px;" : "");
        if (styleSheet() != style) setStyleSheet(style);
    }
    int height = 72;
    if (!m_image.isNull()) {
        const auto scaled =
                m_image.width() > qMax(1, width())
                        ? m_image.scaledToWidth(qMax(1, width()),
                                                Qt::SmoothTransformation)
                        : m_image;
        setPixmap(QPixmap::fromImage(scaled));
        height = qMax(height, scaled.height());
    } else {
        height = qMax(height,
                      fontMetrics().boundingRect(QRect(0, 0, qMax(1, width()),
                                                       100000),
                                                 Qt::TextWordWrap, text())
                                      .height() +
                              6);
    }
    if (this->height() != height) {
        setFixedHeight(height);
        emit geometryChanged();
    }
}

void PpocrLatexPreview::setInlineContent(QTextEdit* text,
                                         const QString& source,
                                         const QColor& color) {
    static const QRegularExpression formulas(
            R"((?<!\\)(\${1,2})(.+?)(?<!\\)\1)",
            QRegularExpression::DotMatchesEverythingOption);
    struct Inline {
        QPointer<QTextEdit> text;
        QString source;
        QList<QRegularExpressionMatch> matches;
        QStringList images;
    };
    auto state = std::make_shared<Inline>();
    state->text = text;
    state->source = source;
    auto matches = formulas.globalMatch(source);
    while (matches.hasNext()) {
        const auto match = matches.next();
        if (!match.captured(2).trimmed().isEmpty()) {
            state->matches.append(match);
            state->images.append(QString());
        }
    }
    for (int i = 0; i < state->matches.size(); ++i) {
        LatexRenderer::instance()->request(
                text, state->matches[i].captured(), color,
                [state, i](const QImage& image, const QString&) {
                    if (!state->text || image.isNull()) return;
                    QByteArray png;
                    QBuffer buffer(&png);
                    buffer.open(QIODevice::WriteOnly);
                    image.save(&buffer, "PNG");
                    state->images[i] =
                            QString("<img src=\"data:image/png;base64,%1\" "
                                    "style=\"vertical-align: middle;\"/>")
                                    .arg(QString::fromLatin1(png.toBase64()));
                    QString html;
                    int offset = 0;
                    for (int j = 0; j < state->matches.size(); ++j) {
                        const auto& match = state->matches[j];
                        html += state->source
                                        .mid(offset,
                                             match.capturedStart() - offset)
                                        .toHtmlEscaped();
                        html += state->images[j].isEmpty()
                                        ? match.captured().toHtmlEscaped()
                                        : state->images[j];
                        offset = match.capturedEnd();
                    }
                    html += state->source.mid(offset).toHtmlEscaped();
                    state->text->setHtml(html.replace('\n', "<br/>"));
                });
    }
}

PpocrLatexBlockEditor::PpocrLatexBlockEditor(const QString& content,
                                             QWidget* parent)
    : QFrame(parent) {
    setObjectName("PPOCRLatexBlockEditor");
    if (parent) setPalette(parent->palette());
    const bool dark = palette().color(QPalette::Window).lightness() < 128;
    const QString background = dark ? "#1c1c1e" : "#ffffff",
                  textColor = dark ? "#f5f5f7" : "#1d1d1f",
                  secondary = dark ? "#aeaeb2" : "#86868b",
                  border = dark ? "#3a3a3c" : "#e5e5e5",
                  panel = dark ? "#2c2c2e" : "#f5f6f7";
    setStyleSheet(QString("QFrame#PPOCRLatexBlockEditor { background: %1; "
                          "border: 1px solid "
                          "%3; border-radius: 10px; }"
                          "QFrame#PPOCRLatexBlockEditorToolbar { background: "
                          "%1; border: none; "
                          "border-top-left-radius: 10px; "
                          "border-top-right-radius: 10px; "
                          "border-bottom: 1px solid %3; }"
                          "QFrame#PPOCRLatexBlockEditorBody { background: %2; "
                          "border: none; "
                          "border-bottom-left-radius: 10px; "
                          "border-bottom-right-radius: 10px; }"
                          "QFrame#PPOCRLatexPreviewDivider { background: "
                          "transparent; border: "
                          "none; border-top: 1px solid %3; }"
                          "QLabel#PPOCRLatexPreviewTitle { background: %5; "
                          "color: rgb(70, 88, "
                          "255); font-size: 12px; font-weight: 700; padding: "
                          "3px 10px; }"
                          "QLabel { color: %4; background: transparent; "
                          "border: none; }")
                          .arg(panel, background, border, textColor,
                               dark ? "#48484a" : "rgb(241, 245, 255)"));
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    auto* toolbarFrame = new QFrame(this);
    toolbarFrame->setObjectName("PPOCRLatexBlockEditorToolbar");
    auto* toolbar = new QHBoxLayout(toolbarFrame);
    toolbar->setContentsMargins(16, 8, 12, 8);
    toolbar->setSpacing(8);
    auto* title = new QLabel("LaTeX", toolbarFrame);
    QFont titleFont;
    titleFont.setPointSize(12);
    titleFont.setWeight(QFont::DemiBold);
    title->setFont(titleFont);
    toolbar->addWidget(title);
    toolbar->addStretch();
    auto* cancel = new QPushButton(tr("Cancel"), toolbarFrame);
    cancel->setObjectName("PpocrLatexCancel");
    m_save = new QPushButton(tr("Save"), toolbarFrame);
    m_save->setObjectName("PpocrLatexSave");
    m_save->setEnabled(false);
    styleEditorButtons(cancel, m_save, background, textColor, border,
                       secondary);
    toolbar->addWidget(cancel);
    toolbar->addWidget(m_save);
    layout->addWidget(toolbarFrame);
    auto* body = new QFrame(this);
    body->setObjectName("PPOCRLatexBlockEditorBody");
    auto* bodyLayout = new QVBoxLayout(body);
    bodyLayout->setContentsMargins(0, 0, 0, 16);
    bodyLayout->setSpacing(0);
    auto* sourceSection = new QWidget(body);
    auto* sourceLayout = new QVBoxLayout(sourceSection);
    sourceLayout->setContentsMargins(8, 6, 8, 6);
    sourceLayout->setSpacing(0);
    m_text = new LatexSourceEdit(sourceSection);
    m_text->setObjectName("PpocrLatexSource");
    m_text->setFrameShape(QFrame::NoFrame);
    m_text->setPlaceholderText(tr("Enter LaTeX source"));
    m_text->setStyleSheet(
            QString("QPlainTextEdit { background: %1; color: %2; border: none; "
                    "border-radius: 0px; padding: 8px 10px 14px 10px; "
                    "font-family: 'SFMono-Regular', 'Menlo', 'Consolas', "
                    "monospace; font-size: 13px; selection-background-color: "
                    "rgb(70, 88, 255); selection-color: white; }"
                    "QScrollBar:vertical { width: 6px; background: "
                    "transparent; "
                    "margin: 4px 2px; } QScrollBar::handle:vertical { "
                    "background: %3; border-radius: 3px; min-height: 30px; }"
                    "QScrollBar::add-line:vertical, "
                    "QScrollBar::sub-line:vertical "
                    "{ height: 0px; }")
                    .arg(background, textColor, dark ? "#48484a" : "#c1c1c1"));
    m_text->setPlainText(content);
    m_text->moveCursor(QTextCursor::End);
    sourceLayout->addWidget(m_text);
    bodyLayout->addWidget(sourceSection);
    auto* divider = new QFrame(body);
    divider->setObjectName("PPOCRLatexPreviewDivider");
    divider->setFixedHeight(1);
    bodyLayout->addWidget(divider);
    auto* previewTitle = new QLabel(tr("Preview"), body);
    previewTitle->setObjectName("PPOCRLatexPreviewTitle");
    bodyLayout->addWidget(previewTitle, 0, Qt::AlignLeft | Qt::AlignTop);
    auto* previewPanel = new QWidget(body);
    auto* previewLayout = new QVBoxLayout(previewPanel);
    previewLayout->setContentsMargins(16, 6, 16, 0);
    previewLayout->setSpacing(0);
    m_preview = new PpocrLatexPreview(previewPanel);
    m_preview->setAlignment(Qt::AlignLeft | Qt::AlignTop);
    previewLayout->addWidget(m_preview);
    bodyLayout->addWidget(previewPanel);
    layout->addWidget(body);
    connect(m_preview, &PpocrLatexPreview::ready, m_save,
            &QPushButton::setEnabled);
    connect(m_text, &QPlainTextEdit::textChanged, this, [this, textColor] {
        m_preview->setSource(m_text->toPlainText(), QColor(textColor));
    });
    connect(cancel, &QPushButton::clicked, this,
            &PpocrLatexBlockEditor::cancelRequested);
    const auto save = [this] {
        if (m_preview->valid()) emit saveRequested(m_text->toPlainText());
    };
    connect(m_save, &QPushButton::clicked, this, save);
    auto* shortcut = new QShortcut(QKeySequence::Save, this);
    shortcut->setContext(Qt::WidgetWithChildrenShortcut);
    connect(shortcut, &QShortcut::activated, this, save);
    m_preview->setSource(content, QColor(textColor));
    m_text->setFocus();
}

bool PpocrLatexBlockEditor::event(QEvent* event) {
    const bool handled = QFrame::event(event);
    if (event->type() == QEvent::LayoutRequest) emit geometryChanged();
    return handled;
}

PpocrRichTextEditor::PpocrRichTextEditor(const QString& text,
                                         QWidget* parent,
                                         const QString& imagePath)
    : QFrame(parent) {
    setObjectName("PPOCRRichTextBlockEditor");
    if (parent) setPalette(parent->palette());
    const bool dark = palette().color(QPalette::Window).lightness() < 128;
    setProperty("ppocrDark", dark);
    const QString background = dark ? "#1c1c1e" : "#ffffff",
                  textColor = dark ? "#f5f5f7" : "#1d1d1f",
                  secondary = dark ? "#aeaeb2" : "#86868b",
                  border = dark ? "#3a3a3c" : "#E5E5E5",
                  panel = dark ? "#2c2c2e" : "#f5f6f7",
                  selection = dark ? "#48484a" : "rgb(241, 245, 255)";
    setStyleSheet(
            QString("QFrame#PPOCRRichTextBlockEditor { background-color: %1; "
                    "border-radius: 10px; border: 1px solid %3; }"
                    "QFrame#PPOCRRichTextBlockEditorToolbar { "
                    "background-color: %1; "
                    "border: none; border-top-left-radius: 10px; "
                    "border-top-right-radius: "
                    "10px; border-bottom: 1px solid %3; }"
                    "QFrame#PPOCRRichTextBlockEditorBody { background-color: "
                    "%2; "
                    "border: none; border-bottom-left-radius: 10px; "
                    "border-bottom-right-radius: 10px; }"
                    "QLabel#PPOCRRichTextBlockEditorImage { background: "
                    "transparent; "
                    "border: none; padding: 0px; } QLabel { color: %4; }")
                    .arg(panel, background, border, textColor));
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    auto* toolbarFrame = new QFrame(this);
    toolbarFrame->setObjectName("PPOCRRichTextBlockEditorToolbar");
    auto* toolbar = new QHBoxLayout(toolbarFrame);
    toolbar->setContentsMargins(12, 0, 12, 0);
    toolbar->setSpacing(4);
    const auto tool = [this, toolbar, selection, dark](const QString& title,
                                                       const char* name) {
        auto* button = new QToolButton(this);
        button->setObjectName(name);
        button->setIcon(
                richIcon(title.at(0), QColor(dark ? "#aeaeb2" : "#6b6f76")));
        button->setIconSize(QSize(20, 20));
        button->setCheckable(true);
        button->setFocusPolicy(Qt::NoFocus);
        button->setCursor(Qt::PointingHandCursor);
        button->setMinimumSize(32, 32);
        button->setStyleSheet(
                QString("QToolButton { background: transparent; border: none; "
                        "border-radius: 8px; padding: 4px; min-width: 32px; "
                        "min-height: 32px; } QToolButton:hover { "
                        "background-color: %1; }"
                        "QToolButton:checked { background-color: %1; }")
                        .arg(selection));
        toolbar->addWidget(button);
        return button;
    };
    m_heading = tool("H", "PpocrRichHeading");
    m_heading->setCheckable(false);
    m_bold = tool("B", "PpocrRichBold");
    m_italic = tool("I", "PpocrRichItalic");
    m_strike = tool("S", "PpocrRichStrike");
    auto* menu = new HeadingDropdown(
            dark, this, [this](int level) { applyHeading(level); });
    m_headingMenu = menu;
    menu->installEventFilter(this);
    connect(m_heading, &QToolButton::clicked, this, [this, menu]() {
        if (menu->isVisible()) {
            menu->close();
            return;
        }
        menu->setCurrentLevel(selectedHeading());
        menu->move(m_heading->mapToGlobal(QPoint(0, m_heading->height() + 2)));
        menu->show();
        updateHeadingStyle();
    });
    toolbar->addStretch();
    auto* cancel = new QPushButton(tr("Cancel"), this);
    cancel->setObjectName("PpocrRichCancel");
    auto* save = new QPushButton(tr("Save"), this);
    save->setObjectName("PpocrRichSave");
    styleEditorButtons(cancel, save, background, textColor, border, secondary);
    toolbar->addWidget(cancel);
    toolbar->addSpacing(12);
    toolbar->addWidget(save);
    layout->addWidget(toolbarFrame);
    auto* body = new QFrame(this);
    body->setObjectName("PPOCRRichTextBlockEditorBody");
    auto* bodyLayout = new QVBoxLayout(body);
    bodyLayout->setContentsMargins(0, 0, 0, 0);
    bodyLayout->setSpacing(0);
    auto* preview = new QLabel(body);
    preview->setObjectName("PPOCRRichTextBlockEditorImage");
    preview->setAlignment(Qt::AlignLeft | Qt::AlignTop);
    preview->setContentsMargins(24, 24, 24, 0);
    preview->hide();
    bodyLayout->addWidget(preview);
    const QPixmap image(imagePath);
    if (!image.isNull()) {
        const auto scaled = image.scaled(280, 220, Qt::KeepAspectRatio,
                                         Qt::SmoothTransformation);
        m_imageHeight = scaled.height();
        preview->setPixmap(scaled);
        preview->show();
    }
    m_text = new RichEdit(body);
    m_text->setObjectName("PpocrRichContent");
    m_text->setAcceptRichText(true);
    m_text->setPlaceholderText(tr("Enter content"));
    m_text->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    m_text->setMinimumHeight(72);
    m_text->setStyleSheet(
            QString("QTextEdit { background-color: %1; color: %2; border: "
                    "none; "
                    "border-bottom-left-radius: 10px; "
                    "border-bottom-right-radius: 10px; "
                    "padding: 16px; font-size: 13px; "
                    "selection-background-color: "
                    "rgb(70, 88, 255); selection-color: #ffffff; }"
                    "QScrollBar:vertical { width: 6px; background: "
                    "transparent; margin: "
                    "4px 2px; } QScrollBar::handle:vertical { background: %3; "
                    "border-radius: 3px; min-height: 30px; }"
                    "QScrollBar::handle:vertical:hover { background: %4; }"
                    "QScrollBar::add-line:vertical, "
                    "QScrollBar::sub-line:vertical { "
                    "height: 0px; }")
                    .arg(background, textColor, dark ? "#48484a" : "#c1c1c1",
                         dark ? "#636366" : "#a8a8a8"));
    QFont font;
    font.setPointSize(10);
    font.setWeight(QFont::Normal);
    m_text->setFont(font);
    m_text->document()->setDefaultFont(font);
    m_text->document()->setDocumentMargin(0);
    static const QRegularExpression html(
            "</"
            "?(?:p|div|span|h[1-6]|strong|b|em|i|u|s|strike|del|img|br|ul|ol|"
            "li)\\b",
            QRegularExpression::CaseInsensitiveOption);
    if (text.contains('<') && text.contains('>') && html.match(text).hasMatch())
        m_text->setHtml(text);
    else
        qtCompatSetMarkdown(*m_text->document(), text);
    // Trim only empty edge blocks. Embedded images and internal blank lines
    // survive.
    auto* document = m_text->document();
    while (document->blockCount() > 1 && empty(document->begin())) {
        QTextCursor cursor(document);
        cursor.setPosition(document->begin().next().position(),
                           QTextCursor::KeepAnchor);
        cursor.removeSelectedText();
    }
    while (document->blockCount() > 1 && empty(document->lastBlock())) {
        QTextCursor cursor(document);
        cursor.setPosition(document->lastBlock().previous().position() +
                           document->lastBlock().previous().length() - 1);
        cursor.movePosition(QTextCursor::End, QTextCursor::KeepAnchor);
        cursor.removeSelectedText();
    }
    m_text->moveCursor(QTextCursor::End);
    bodyLayout->addWidget(m_text);
    layout->addWidget(body);
    connect(cancel, &QPushButton::clicked, this,
            &PpocrRichTextEditor::cancelRequested);
    connect(save, &QPushButton::clicked, this,
            [this]() { emit saveRequested(content()); });
    const auto bind = [this](const QString& id, QToolButton* button,
                             const QString& category, const QKeySequence& key,
                             const std::function<void()>& callback) {
        connect(button, &QToolButton::clicked, this, callback);
        auto* action = new QAction(button->text(), this);
        action->setObjectName(QStringLiteral("PpocrRich_") + id);
        action->setShortcut(key);
        action->setShortcutContext(Qt::WidgetWithChildrenShortcut);
        addAction(action);
        connect(action, &QAction::triggered, this, callback);
        ecvKeySequences::instance().registerPluginCommand(
                QStringLiteral("cvcorp.cloudviewer.plugin.qAnyLabeling"),
                "annotation/ppocr/rich/" + id, action,
                tr("Annotation / PPOCR / Rich text / ") + category,
                tr("X-AnyLabeling Annotation"));
    };
    bind("bold", m_bold, tr("Formatting"), QKeySequence::Bold, [this]() {
        QTextCharFormat format;
        format.setFontWeight(m_text->currentCharFormat().fontWeight() >=
                                             QFont::Bold
                                     ? QFont::Normal
                                     : QFont::Bold);
        mergeFormat(format);
    });
    bind("italic", m_italic, tr("Formatting"), QKeySequence::Italic, [this]() {
        QTextCharFormat format;
        format.setFontItalic(!m_text->currentCharFormat().fontItalic());
        mergeFormat(format);
    });
    bind("strike", m_strike, tr("Formatting"), QKeySequence("Ctrl+Shift+X"),
         [this]() {
             QTextCharFormat format;
             format.setFontStrikeOut(
                     !m_text->currentCharFormat().fontStrikeOut());
             mergeFormat(format);
         });
    auto* saveCommand = new QAction(save->text(), this);
    saveCommand->setObjectName(QStringLiteral("PpocrRich_save"));
    saveCommand->setShortcut(QKeySequence::Save);
    saveCommand->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    addAction(saveCommand);
    connect(saveCommand, &QAction::triggered, save, &QPushButton::click);
    ecvKeySequences::instance().registerPluginCommand(
            QStringLiteral("cvcorp.cloudviewer.plugin.qAnyLabeling"),
            QStringLiteral("annotation/ppocr/rich/save"), saveCommand,
            tr("Annotation / PPOCR / Rich text / File"),
            tr("X-AnyLabeling Annotation"));
    connect(m_text, &QTextEdit::currentCharFormatChanged, this,
            [this]() { updateToolbar(); });
    connect(m_text, &QTextEdit::cursorPositionChanged, this,
            [this]() { updateToolbar(); });
    connect(m_text, &QTextEdit::selectionChanged, this,
            [this]() { updateToolbar(); });
    connect(document->documentLayout(),
            &QAbstractTextDocumentLayout::documentSizeChanged, this,
            [this]() { updateHeight(); });
    updateToolbar();
    QTimer::singleShot(0, this, [this]() { updateHeight(); });
}

QString PpocrRichTextEditor::content() const {
    QString result = qtCompatToMarkdown(*m_text->document());
    while (result.endsWith('\n')) result.chop(1);
    return result;
}
void PpocrRichTextEditor::mergeFormat(const QTextCharFormat& format) {
    auto cursor = m_text->textCursor();
    if (!cursor.hasSelection()) cursor.select(QTextCursor::WordUnderCursor);
    cursor.mergeCharFormat(format);
    m_text->mergeCurrentCharFormat(format);
    m_text->setFocus();
    updateToolbar();
}
void PpocrRichTextEditor::applyHeading(int level) {
    const auto original = m_text->textCursor();
    const int start = original.hasSelection() ? original.selectionStart()
                                              : original.position();
    const int end = original.hasSelection() ? original.selectionEnd() - 1
                                            : original.position();
    const int target = selectedHeading() == level ? 0 : level;
    auto group = original;
    group.beginEditBlock();
    for (auto block = m_text->document()->findBlock(start);
         block.isValid() && block.position() <= end; block = block.next()) {
        if (imageOnly(block)) continue;
        QTextCursor cursor(block);
        cursor.movePosition(QTextCursor::EndOfBlock, QTextCursor::KeepAnchor);
        auto format = block.blockFormat();
        const int previous = qtCompatHeadingLevel(format);
        qtCompatSetHeadingLevel(format, target);
        metrics(format, target);
        cursor.setBlockFormat(format);
        // Preserve explicitly stronger fragments while changing heading size.
        headingFormats(block, previous, target);
    }
    group.endEditBlock();
    m_text->setTextCursor(original);
    updateToolbar();
    m_text->setFocus();
}
int PpocrRichTextEditor::selectedHeading() const {
    const auto cursor = m_text->textCursor();
    const int end = cursor.hasSelection() ? cursor.selectionEnd() - 1
                                          : cursor.position();
    int current = -1;
    for (auto block = m_text->document()->findBlock(cursor.selectionStart());
         block.isValid() && block.position() <= end; block = block.next()) {
        if (imageOnly(block)) continue;
        const int level = qtCompatHeadingLevel(block.blockFormat());
        if (current != -1 && current != level) return 0;
        current = level;
    }
    return current >= 1 && current <= 6 ? current : 0;
}
void PpocrRichTextEditor::updateToolbar() {
    const auto format = m_text->currentCharFormat();
    m_bold->setChecked(format.fontWeight() >= QFont::Bold);
    m_italic->setChecked(format.fontItalic());
    m_strike->setChecked(format.fontStrikeOut());
    m_heading->setProperty("headingLevel", selectedHeading());
    updateHeadingStyle();
}
void PpocrRichTextEditor::updateHeadingStyle() {
    const bool dark = property("ppocrDark").toBool();
    const bool active = selectedHeading() > 0 ||
                        (m_headingMenu && m_headingMenu->isVisible());
    const QString selection = dark ? "#48484a" : "rgb(241, 245, 255)",
                  secondary = dark ? "#aeaeb2" : "#86868b";
    m_heading->setStyleSheet(
            QString("QToolButton { background-color: %1; border: none; "
                    "border-radius: "
                    "4px; padding: 4px; min-width: 36px; min-height: 36px; "
                    "color: %2; }"
                    "QToolButton:hover { background-color: %3; color: rgb(70, "
                    "88, 255); }")
                    .arg(active ? selection : "transparent",
                         active ? QString("rgb(70, 88, 255)") : secondary,
                         selection));
}
void PpocrRichTextEditor::updateHeight() {
    int limit = 640;
    QWidget* viewport = nullptr;
    for (auto* parent = parentWidget(); parent; parent = parent->parentWidget())
        if (auto* scroll = qobject_cast<QAbstractScrollArea*>(parent)) {
            viewport = scroll->viewport();
            if (viewport->height() > 0)
                limit = qMax(72, int(viewport->height() * .75));
            break;
        }
    if (m_scrollViewport != viewport) {
        if (m_scrollViewport) m_scrollViewport->removeEventFilter(this);
        m_scrollViewport = viewport;
        if (viewport) viewport->installEventFilter(this);
    }
    const int height = qMin(
            qMax(72, int(m_text->document()->size().height()) + 40),
            qMax(72, limit - 32 - m_imageHeight - (m_imageHeight ? 12 : 0)));
    if (m_text->height() == height) return;
    m_text->setFixedHeight(height);
    emit geometryChanged();
}
bool PpocrRichTextEditor::eventFilter(QObject* watched, QEvent* event) {
    if (watched == m_headingMenu && event->type() == QEvent::Hide)
        QTimer::singleShot(0, this, [this]() { updateHeadingStyle(); });
    if (watched == m_scrollViewport && event->type() == QEvent::Resize)
        QTimer::singleShot(0, this, [this]() { updateHeight(); });
    return QFrame::eventFilter(watched, event);
}
void PpocrRichTextEditor::resizeEvent(QResizeEvent* event) {
    QFrame::resizeEvent(event);
    QTimer::singleShot(0, this, [this]() { updateHeight(); });
}
void PpocrRichTextEditor::showEvent(QShowEvent* event) {
    QFrame::showEvent(event);
    QTimer::singleShot(0, this, [this]() { updateHeight(); });
}
