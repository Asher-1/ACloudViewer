// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QColor>
#include <QFrame>
#include <QImage>
#include <QLabel>
#include <QPointer>
#include <QTextCharFormat>

class QTextEdit;
class QPlainTextEdit;
class QToolButton;
class QPushButton;
class QTimer;

// Shared, asynchronous MathText previews for document cards and their editor.
class PpocrLatexPreview final : public QLabel {
    Q_OBJECT
public:
    explicit PpocrLatexPreview(QWidget* parent = nullptr);
    void setSource(const QString& source,
                   const QColor& color,
                   bool showSourceOnError = false);
    bool valid() const { return !m_image.isNull(); }
    static bool isFormula(const QString& label);
    static void setInlineContent(QTextEdit* text,
                                 const QString& source,
                                 const QColor& color);

signals:
    void ready(bool valid);
    void geometryChanged();

protected:
    void resizeEvent(QResizeEvent* event) override;

private:
    void updatePreview();
    QString m_source;
    QColor m_color;
    QImage m_image;
    QTimer* m_timer;
    quint64 m_revision = 0;
    bool m_showSourceOnError = false;
};

class PpocrLatexBlockEditor final : public QFrame {
    Q_OBJECT
public:
    explicit PpocrLatexBlockEditor(const QString& content,
                                   QWidget* parent = nullptr);

signals:
    void saveRequested(const QString& content);
    void cancelRequested();
    void geometryChanged();

protected:
    bool event(QEvent* event) override;

private:
    QPlainTextEdit* m_text;
    PpocrLatexPreview* m_preview;
    QPushButton* m_save;
};

class PpocrRichTextEditor final : public QFrame {
    Q_OBJECT
public:
    explicit PpocrRichTextEditor(const QString& content,
                                 QWidget* parent = nullptr,
                                 const QString& imagePath = {});
    QString content() const;

signals:
    void saveRequested(const QString& content);
    void cancelRequested();
    void geometryChanged();

protected:
    void resizeEvent(QResizeEvent* event) override;
    void showEvent(QShowEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    void mergeFormat(const QTextCharFormat& format);
    void applyHeading(int level);
    int selectedHeading() const;
    void updateToolbar();
    void updateHeadingStyle();
    void updateHeight();
    QTextEdit* m_text;
    QWidget* m_headingMenu = nullptr;
    QPointer<QWidget> m_scrollViewport;
    int m_imageHeight = 0;
    QToolButton *m_heading, *m_bold, *m_italic, *m_strike;
};
