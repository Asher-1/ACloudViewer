// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "PointCloudTaskDialog.h"

#include <QApplication>
#include <QColorDialog>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPainter>
#include <QPushButton>
#include <QRadioButton>
#include <QScreen>
#include <QScrollArea>
#include <QSpinBox>
#include <QStackedWidget>
#include <QVBoxLayout>
#include <functional>

#include "AnnotationChatConfig.h"
#include "PointCloudControls.h"
#include "PointCloudIcons.h"

// Upstream task_dialog.py _TaskProgress: the three step titles behind a
// numbered progress line; the active step is filled and titled.
class PointCloudTaskDialog::PointCloudTaskProgress final : public QWidget {
public:
    PointCloudTaskProgress(const QStringList& titles, QWidget* parent)
        : QWidget(parent), m_titles(titles) {
        setFixedHeight(40);
    }
    void setStep(int step) {
        m_step = step;
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override {
        const bool dark = pointCloudDarkTheme(this);
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        const QColor primary = pointCloudThemeColor("primary", dark);
        const QColor border = pointCloudThemeColor("border", dark);
        const QColor text = pointCloudThemeColor("text", dark);
        const qreal step = width() / 3.0;
        painter.setPen(QPen(border, 1));
        painter.drawLine(QPointF(step, 14), QPointF(step * 2, 14));
        for (int index = 0; index < 3; ++index) {
            const QPointF center(step * index + step / 2, 14);
            painter.setBrush(index <= m_step ? primary : Qt::NoBrush);
            painter.setPen(QPen(index <= m_step ? primary : border, 1));
            painter.drawEllipse(center, 6, 6);
        }
        painter.setPen(text);
        painter.drawText(QRect(0, 26, width(), 14), Qt::AlignCenter,
                         m_titles.value(m_step));
    }

private:
    QStringList m_titles;
    int m_step = 0;
};

namespace {

const QColor kDefaultClassColor(96, 165, 250);

}  // namespace

class PointCloudTaskDialog::ClassRow final : public QWidget {
public:
    explicit ClassRow(PointCloudTaskDialog* dialog) : QWidget(dialog) {
        id = new QSpinBox(this);
        // Upstream add_class: ID 0 is reserved for the unlabeled class.
        id->setRange(1, 65535);
        id->setFixedWidth(86);
        id->setAccessibleName(tr("Class ID"));
        name = new QLineEdit(this);
        name->setPlaceholderText(tr("Class name"));
        colorButton = new QPushButton(this);
        colorButton->setFixedSize(32, 32);
        colorButton->setToolTip(tr("Choose color"));
        colorButton->setFlat(true);
        auto* remove = new QPushButton(this);
        remove->setObjectName(QStringLiteral("pointcloudIconButton"));
        remove->setIcon(pointCloudSvgIcon("trash", Qt::black));
        remove->setIconSize(QSize(18, 18));
        remove->setFixedSize(32, 32);
        remove->setToolTip(tr("Delete class"));
        remove->setFlat(true);
        auto* layout = new QHBoxLayout(this);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->setSpacing(8);
        layout->addWidget(id);
        layout->addWidget(name, 1);
        layout->addWidget(colorButton);
        layout->addWidget(remove);
        connect(colorButton, &QPushButton::clicked, this, &ClassRow::choose);
        connect(remove, &QPushButton::clicked, this, [this] {
            if (onRemove) onRemove(this);
        });
    }
    QSpinBox* id = nullptr;
    QLineEdit* name = nullptr;
    QPushButton* colorButton = nullptr;
    QColor color = kDefaultClassColor;

    void setColor(const QColor& value) {
        color = value;
        colorButton->setStyleSheet(
                QStringLiteral("background-color: %1; border-radius: 4px;")
                        .arg(value.name()));
        colorButton->setToolTip(tr("Choose color") + ": " + value.name());
    }

    std::function<void(ClassRow*)> onRemove;

private:
    void choose() {
        const QColor chosen =
                QColorDialog::getColor(color, this, tr("Choose color"));
        if (chosen.isValid()) setColor(chosen);
    }
};

PointCloudTaskDialog::PointCloudTaskDialog(QWidget* parent) : QDialog(parent) {
    setObjectName(QStringLiteral("PointCloudTaskDialog"));
    setWindowTitle(tr("Create task"));
    setStyleSheet(chatStyle("pointcloud", pointCloudDarkTheme(this)));
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(20, 20, 20, 16);
    layout->setSpacing(16);
    m_progress = new PointCloudTaskProgress(
            {tr("Task and classes"), tr("Point clouds"), tr("Camera images")},
            this);
    layout->addWidget(m_progress);
    m_pages = new QStackedWidget(this);
    layout->addWidget(m_pages, 1);
    buildClassesPage();
    buildDataPage();
    m_cameraPage = new PointCloudCameraConfigurationDialog(m_pages, {}, true);
    m_cameraPage->layout()->setContentsMargins(0, 0, 0, 0);
    // The camera page reserves a scrollbar gutter so its fields never touch
    // the vertical scrollbar; its own style margins add to the indent the
    // footer and the data page keep their fields clear of (upstream
    // _scrollbar_gutter indents by the same total width).
    m_cameraPage->ensurePolished();
    const int gutter = m_cameraPage->scrollbarGutter() +
                       m_cameraPage->contentsMargins().right();
    m_dataLayout->setContentsMargins(0, 0, gutter, 0);
    auto* cameraHint = new QLabel(
            tr("This step is optional. You can create the task now."),
            m_cameraPage);
    cameraHint->setStyleSheet(
            QStringLiteral("color: %1;")
                    .arg(pointCloudThemeColor("primary",
                                              pointCloudDarkTheme(this))
                                 .name()));
    static_cast<QGridLayout*>(m_cameraPage->layout())
            ->addWidget(cameraHint, 5, 0);
    auto* cameraScroll = new QScrollArea(m_pages);
    cameraScroll->setFrameShape(QFrame::NoFrame);
    cameraScroll->setWidgetResizable(true);
    cameraScroll->setWidget(m_cameraPage);
    m_pages->addWidget(cameraScroll);
    m_error = new QLabel(this);
    m_error->setWordWrap(true);
    m_error->setTextFormat(Qt::PlainText);
    m_error->setStyleSheet("color: #e03e3e;");
    m_error->hide();
    auto* errorContent = new QWidget;
    auto* errorLayout = new QVBoxLayout(errorContent);
    errorLayout->setContentsMargins(0, 0, 0, 0);
    errorLayout->setSizeConstraint(QLayout::SetMinAndMaxSize);
    errorLayout->addWidget(m_error);
    m_errorScroll = new QScrollArea(this);
    m_errorScroll->setFrameShape(QFrame::NoFrame);
    m_errorScroll->setStyleSheet("QScrollArea { background: transparent; }");
    m_errorScroll->setWidgetResizable(true);
    m_errorScroll->setWidget(errorContent);
    m_errorScroll->setFixedHeight(40);
    m_errorScroll->hide();
    layout->addWidget(m_errorScroll);
    auto* buttons = new QHBoxLayout;
    buttons->setContentsMargins(0, 0,
                                m_cameraPage->scrollbarGutter() +
                                        m_cameraPage->contentsMargins().right(),
                                0);
    buttons->setSpacing(10);
    m_saveButton = new QPushButton(tr("Save labels"), this);
    m_saveButton->setIcon(pointCloudTintedIcon("pointcloud-download",
                                               pointCloudDarkTheme(this)));
    connect(m_saveButton, &QPushButton::clicked, this,
            &PointCloudTaskDialog::saveClasses);
    buttons->addWidget(m_saveButton);
    buttons->addWidget(m_cameraPage->addButton());
    buttons->addStretch();
    m_back = new QPushButton(tr("Back"), this);
    connect(m_back, &QPushButton::clicked, this, [this] {
        m_pages->setCurrentIndex(m_pages->currentIndex() - 1);
        updateStep();
    });
    buttons->addWidget(m_back);
    m_next = new QPushButton(tr("Next"), this);
    m_next->setObjectName(QStringLiteral("pointcloudConfirmButton"));
    m_next->setDefault(true);
    connect(m_next, &QPushButton::clicked, this, &PointCloudTaskDialog::accept);
    buttons->addWidget(m_next);
    layout->addLayout(buttons);
    // Upstream: only the wizard's Next reacts to Enter; the row and page
    // buttons stay out of the dialog's default chain.
    for (auto* button : findChildren<QPushButton*>())
        button->setAutoDefault(false);
    m_next->setDefault(true);
    // Upstream sizes the wizard once from the camera page's size hint, so the
    // page's own scroll area owns the scrolling and the footer keeps the
    // reserved scrollbar-gutter alignment for every camera count. The camera
    // page fixes its preview height upstream, which keeps its size hint at its
    // minimum; here the larger of the two keeps the page scroll-free.
    const QMargins contents = layout->contentsMargins();
    const int pageHeight = qMax(m_cameraPage->sizeHint().height(),
                                m_cameraPage->minimumSizeHint().height());
    const int height = contents.top() + m_progress->sizeHint().height() +
                       pageHeight + buttons->sizeHint().height() +
                       layout->spacing() * 2 + contents.bottom();
    setFixedSize(
            680,
            qMin(height,
                 QApplication::primaryScreen()->availableGeometry().height() -
                         60));
    updateStep();
}

PointCloudTaskDialog::~PointCloudTaskDialog() = default;

void PointCloudTaskDialog::showEvent(QShowEvent* event) {
    QDialog::showEvent(event);
    // The camera page's grid keeps the layout geometry it computed before the
    // dialog reached its final fixed size; re-activate it against the real
    // geometry so the footer and the page share their right edge.
    m_cameraPage->layout()->invalidate();
    m_cameraPage->layout()->activate();
}

void PointCloudTaskDialog::buildClassesPage() {
    auto* page = new QWidget(m_pages);
    auto* layout = new QVBoxLayout(page);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(12);
    auto* header = new QGridLayout;
    header->setHorizontalSpacing(10);
    header->setVerticalSpacing(12);
    header->setColumnStretch(3, 1);
    header->addWidget(new QLabel(tr("Task:"), page), 0, 0);
    auto* tasks = new QHBoxLayout;
    tasks->setSpacing(10);
    const QString titles[2] = {tr("Det"), tr("Seg")};
    for (int index = 0; index < 2; ++index) {
        auto* button = new QRadioButton(titles[index], page);
        button->setObjectName(index == 0 ? "PointCloudTaskDetection"
                                         : "PointCloudTaskSegmentation");
        button->setChecked(index == 0);
        m_taskButtons[index] = button;
        // Each task keeps its own class drafts (upstream _change_task: the
        // current classes land in the leaving task's draft and the rows are
        // rebuilt from the entering task's draft).
        connect(button, &QRadioButton::toggled, this, [this, index](bool on) {
            const int current = m_task ? 0 : 1;
            if (!on || index == current) return;
            m_drafts[current] = currentClasses();
            m_task = index == 0;
            rebuildRows(m_drafts[index]);
            m_error->hide();
            m_errorScroll->hide();
        });
        tasks->addWidget(button);
    }
    header->addLayout(tasks, 0, 1, Qt::AlignCenter);
    header->addWidget(new QLabel(tr("Classes:"), page), 1, 0);
    auto* add = new QPushButton(tr("New class"), page);
    add->setIcon(pointCloudTintedIcon("new", pointCloudDarkTheme(this)));
    connect(add, &QPushButton::clicked, this, [this] { addClass(); });
    header->addWidget(add, 1, 1);
    auto* load = new QPushButton(tr("Load classes"), page);
    load->setIcon(pointCloudTintedIcon("pointcloud-upload",
                                       pointCloudDarkTheme(this)));
    connect(load, &QPushButton::clicked, this,
            &PointCloudTaskDialog::loadClasses);
    header->addWidget(load, 1, 2);
    layout->addLayout(header);
    auto* scroll = new QScrollArea(page);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setStyleSheet("QScrollArea { background: transparent; }");
    m_rowsWidget = new QWidget;
    m_rowsLayout = new QVBoxLayout(m_rowsWidget);
    m_rowsLayout->setSizeConstraint(QLayout::SetMinimumSize);
    m_rowsLayout->setContentsMargins(0, 0, 8, 0);
    m_rowsLayout->setSpacing(8);
    m_rowsLayout->setAlignment(Qt::AlignTop);
    scroll->setWidget(m_rowsWidget);
    layout->addWidget(scroll, 1);
    m_pages->addWidget(page);
    rebuildRows({{1, tr("Class 1"), kDefaultClassColor}});
}

QVector<PointCloudTaskClass> PointCloudTaskDialog::currentClasses() const {
    QVector<PointCloudTaskClass> classes;
    for (auto* row : m_rows)
        classes.append({row->id->value(), row->name->text(), row->color});
    return classes;
}

void PointCloudTaskDialog::rebuildRows(
        const QVector<PointCloudTaskClass>& classes) {
    while (!m_rows.isEmpty()) removeClass(m_rows.last());
    for (const auto& definition : classes) addClass(definition);
}

void PointCloudTaskDialog::buildDataPage() {
    auto* page = new QWidget(m_pages);
    auto* layout = new QGridLayout(page);
    m_dataLayout = layout;
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setHorizontalSpacing(10);
    layout->setVerticalSpacing(12);
    layout->setColumnStretch(0, 1);
    m_directory = new QLineEdit(page);
    m_directory->setObjectName(QStringLiteral("PointCloudTaskDirectory"));
    m_directory->setPlaceholderText(tr("Point cloud directory"));
    m_output = new QLineEdit(page);
    m_output->setObjectName(QStringLiteral("PointCloudTaskOutput"));
    m_output->setPlaceholderText(
            tr("Optional \xE2\x80\x94 defaults to the point cloud directory"));
    struct Field {
        QString title;
        QLineEdit* edit;
    };
    const Field fields[2] = {{tr("Point cloud directory"), m_directory},
                             {tr("Save directory"), m_output}};
    for (int row = 0; row < 2; ++row) {
        auto* label = new QLabel(fields[row].title, page);
        label->setBuddy(fields[row].edit);
        layout->addWidget(label, row * 2, 0, 1, 2);
        fields[row].edit->setAccessibleName(fields[row].title);
        layout->addWidget(fields[row].edit, row * 2 + 1, 0);
        auto* browse = new QPushButton(tr("Browse\xE2\x80\xA6"), page);
        connect(browse, &QPushButton::clicked, this, [this, fields, row] {
            const QString path = QFileDialog::getExistingDirectory(
                    this, fields[row].title, fields[row].edit->text(),
                    QFileDialog::DontUseNativeDialog |
                            QFileDialog::DontUseCustomDirectoryIcons);
            if (!path.isEmpty()) fields[row].edit->setText(path);
        });
        layout->addWidget(browse, row * 2 + 1, 1);
    }
    layout->setRowStretch(4, 1);
    m_pages->addWidget(page);
}

void PointCloudTaskDialog::addClass(const PointCloudTaskClass& definition) {
    auto* row = new ClassRow(this);
    row->id->setValue(definition.id);
    row->name->setText(definition.name);
    row->setColor(definition.color);
    row->onRemove = [this](ClassRow* target) { removeClass(target); };
    m_rowsLayout->addWidget(row);
    m_rows.append(row);
    if (definition.name.isEmpty()) row->name->setFocus();
}

void PointCloudTaskDialog::removeClass(ClassRow* row) {
    m_rows.removeAll(row);
    m_rowsLayout->removeWidget(row);
    row->deleteLater();
}

void PointCloudTaskDialog::loadClasses() {
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Load classes"), QString(),
            tr("Class definitions (*.json)"), nullptr,
            QFileDialog::DontUseNativeDialog |
                    QFileDialog::DontUseCustomDirectoryIcons);
    if (path.isEmpty()) return;
    // Upstream _upload_classes: a version 1 file with a section for this task.
    QVector<PointCloudTaskClass> classes;
    QString error;
    const PointCloudClassRead read =
            readPointCloudClassConfig(path, m_task, &classes, &error);
    if (read == PointCloudClassRead::NoTaskSection)
        error = tr("This file does not contain classes for the selected task.");
    if (read != PointCloudClassRead::Loaded) {
        showError(error);
        return;
    }
    // Upstream _set_classes: the rows never hold the unlabeled class.
    for (int index = classes.size() - 1; index >= 0; --index)
        if (!classes[index].id) m_unlabeled = classes.takeAt(index);
    if (QMessageBox::question(
                this, tr("Load classes"),
                tr("Replace all %1 classes in this setup with this file?")
                        .arg(m_taskButtons[m_task ? 0 : 1]->text()),
                QMessageBox::Ok | QMessageBox::Cancel,
                QMessageBox::Cancel) != QMessageBox::Ok)
        return;
    rebuildRows(classes);
    m_error->hide();
    m_errorScroll->hide();
}

bool PointCloudTaskDialog::saveClasses() {
    if (!validateClasses()) return false;
    // Same validated list the window receives (segmentation starts at ID 0).
    const QVector<PointCloudTaskClass> classes = m_result.classes;
    QString error;
    const QString path = QFileDialog::getSaveFileName(
            this, tr("Save labels"), QString(),
            tr("Class definitions (*.json)"), nullptr,
            QFileDialog::DontUseNativeDialog |
                    QFileDialog::DontUseCustomDirectoryIcons);
    if (path.isEmpty()) return false;
    // Upstream save_classes: one task section in a version 1 file.
    if (!savePointCloudClassConfig(path, m_task, classes, &error)) {
        showError(error);
        return false;
    }
    m_error->hide();
    m_errorScroll->hide();
    return true;
}

bool PointCloudTaskDialog::validateClasses() {
    QSet<int> used;
    QSet<QString> names;
    QVector<PointCloudTaskClass> classes;
    for (auto* row : m_rows) {
        const QString name = row->name->text().trimmed();
        const int id = row->id->value();
        if (name.isEmpty() || used.contains(id)) {
            showError(tr("Each class needs a name and a unique ID."));
            return false;
        }
        if (m_task && names.contains(name)) {
            showError(tr("Detection class names must be unique"));
            return false;
        }
        used.insert(id);
        names.insert(name);
        classes.append({id, name, row->color});
    }
    if (classes.isEmpty()) {
        showError(tr("Add at least one class."));
        return false;
    }
    m_result.detection = m_task;
    m_result.classes = classes;
    // Upstream _validated_classes: a segmentation task always starts with the
    // unlabeled class, which the wizard rows never hold.
    if (!m_task) m_result.classes.prepend(m_unlabeled);
    return true;
}

bool PointCloudTaskDialog::validateData() {
    if (m_directory->text().trimmed().isEmpty()) {
        showError(tr("Choose a point cloud directory."));
        return false;
    }
    const QString path = m_directory->text().trimmed();
    QString error;
    // Upstream accept(): discover_frames and its errors name the directory.
    const QStringList files = pointCloudDiscoverFrames(path, &error);
    if (!error.isEmpty()) {
        showError(error);
        return false;
    }
    m_result.files = files;
    // Upstream resolves the output with Path.resolve() — the default is the
    // frame's parent — and then climbs with Path.exists(), which is true for a
    // file too: an output pointing at a file fails is_dir() instead of being
    // climbed over.
    QFileInfo output(m_output->text().trimmed().isEmpty()
                             ? QFileInfo(files.first()).absolutePath()
                             : m_output->text().trimmed());
    output = QFileInfo(output.canonicalFilePath().isEmpty()
                               ? output.absoluteFilePath()
                               : output.canonicalFilePath());
    while (!output.exists()) output.setFile(output.dir().absolutePath());
    if (!output.isDir() || !output.isWritable()) {
        showError(tr("Choose a writable save directory."));
        return false;
    }
    m_result.outputDirectory = output.absoluteFilePath();
    return true;
}

bool PointCloudTaskDialog::validateCameras() {
    QString error;
    if (!m_cameraPage->readConfiguration(&error)) {
        showError(error);
        return false;
    }
    m_result.cameras = m_cameraPage->configuration();
    return true;
}

void PointCloudTaskDialog::showError(const QString& text) {
    m_error->setText(text);
    m_error->show();
    m_errorScroll->show();
}

void PointCloudTaskDialog::updateStep() {
    const int step = m_pages->currentIndex();
    for (int index = 0; index < m_pages->count(); ++index)
        m_pages->widget(index)->setSizePolicy(
                QSizePolicy::Preferred,
                index == step ? QSizePolicy::Preferred : QSizePolicy::Ignored);
    m_progress->setStep(step);
    m_saveButton->setVisible(step == 0);
    m_cameraPage->addButton()->setVisible(step == 2);
    m_back->setVisible(step > 0);
    m_next->setText(step == 2 ? tr("Create task") : tr("Next"));
    m_error->hide();
    m_errorScroll->hide();
}

void PointCloudTaskDialog::accept() {
    const int step = m_pages->currentIndex();
    // Validate through the shared path: step 0 classes, step 1 data, step 2
    // cameras; only the last step accepts.
    if (step == 0 && !validateClasses()) return;
    if (step == 1 && !validateData()) return;
    if (step == 2) {
        if (validateCameras()) QDialog::accept();
        return;
    }
    m_pages->setCurrentIndex(step + 1);
    updateStep();
}
