// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "UltralyticsTrainDialog.h"

#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QCloseEvent>
#include <QComboBox>
#include <QDateTime>
#include <QDesktopServices>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QScrollArea>
#include <QScrollBar>
#include <QSettings>
#include <QSlider>
#include <QSpinBox>
#include <QTabWidget>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QTextEdit>
#include <QThread>
#include <QUrl>
#include <QVBoxLayout>
#include <QWheelEvent>

#include "AnnotationWindow.h"
#include "AnnotationYaml.h"
#include "TrainingDataset.h"
#include "TrainingWorker.h"

namespace {

// os.path.normcase(normpath(p)) for the default-project comparison:
// separators unified, '.' and '..' collapsed, no trailing separator, and
// case-folded only on Windows where the file system is case-insensitive.
QString normalizedPath(const QString& path) {
    QString normalized = QDir::cleanPath(QDir::fromNativeSeparators(path));
    while (normalized.size() > 1 && normalized.endsWith(QLatin1Char('/')))
        normalized.chop(1);
#ifdef Q_OS_WIN
    return normalized.toLower();
#else
    return normalized;
#endif
}

// config.py DEFAULT_TRAINING_CONFIG (42 entries).
QJsonObject defaultTrainingConfig() {
    return QJsonObject{{QStringLiteral("epochs"), 100},
                       {QStringLiteral("batch"), 16},
                       {QStringLiteral("imgsz"), 640},
                       {QStringLiteral("workers"), 8},
                       {QStringLiteral("classes"), QString()},
                       {QStringLiteral("single_cls"), false},
                       {QStringLiteral("time"), 0.0},
                       {QStringLiteral("patience"), 100},
                       {QStringLiteral("close_mosaic"), 10},
                       {QStringLiteral("optimizer"), QStringLiteral("auto")},
                       {QStringLiteral("cos_lr"), false},
                       {QStringLiteral("amp"), true},
                       {QStringLiteral("multi_scale"), false},
                       {QStringLiteral("lr0"), 0.01},
                       {QStringLiteral("lrf"), 0.01},
                       {QStringLiteral("momentum"), 0.937},
                       {QStringLiteral("weight_decay"), 0.0005},
                       {QStringLiteral("warmup_epochs"), 3.0},
                       {QStringLiteral("warmup_momentum"), 0.8},
                       {QStringLiteral("warmup_bias_lr"), 0.1},
                       {QStringLiteral("hsv_h"), 0.015},
                       {QStringLiteral("hsv_s"), 0.7},
                       {QStringLiteral("hsv_v"), 0.4},
                       {QStringLiteral("degrees"), 0.0},
                       {QStringLiteral("translate"), 0.1},
                       {QStringLiteral("scale"), 0.5},
                       {QStringLiteral("shear"), 0.0},
                       {QStringLiteral("perspective"), 0.0},
                       {QStringLiteral("dropout"), 0.0},
                       {QStringLiteral("fraction"), 1.0},
                       {QStringLiteral("rect"), false},
                       {QStringLiteral("box"), 7.5},
                       {QStringLiteral("cls"), 0.5},
                       {QStringLiteral("dfl"), 1.5},
                       {QStringLiteral("pose"), 12.0},
                       {QStringLiteral("kobj"), 2.0},
                       {QStringLiteral("save_period"), -1},
                       {QStringLiteral("val"), true},
                       {QStringLiteral("plots"), true},
                       {QStringLiteral("save"), true},
                       {QStringLiteral("resume"), false},
                       {QStringLiteral("cache"), false}};
}

QStringList optimizerOptions() {
    return {QStringLiteral("auto"),   QStringLiteral("SGD"),
            QStringLiteral("Adam"),   QStringLiteral("AdamW"),
            QStringLiteral("NAdam"),  QStringLiteral("RAdam"),
            QStringLiteral("RMSProp")};
}

// config.py TRAINING_STATUS_COLORS / TRAINING_STATUS_TEXTS.
QString statusColor(const QString& status) {
    if (status == QLatin1String("training")) return QStringLiteral("#6f42c1");
    if (status == QLatin1String("completed")) return QStringLiteral("#28a745");
    if (status == QLatin1String("error")) return QStringLiteral("#ffc107");
    return QStringLiteral("#6c757d");
}

QString statusText(const QString& status) {
    if (status == QLatin1String("idle"))
        return QStringLiteral("Ready to train");
    if (status == QLatin1String("training"))
        return QStringLiteral("Training in progress");
    if (status == QLatin1String("completed"))
        return QStringLiteral("Training completed");
    if (status == QLatin1String("error"))
        return QStringLiteral("Training error");
    return QStringLiteral("Unknown status");
}

// _io.py load_config / save_config against settings.json.
QJsonObject loadSettingsConfig(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    const QJsonDocument parsed = QJsonDocument::fromJson(file.readAll());
    return parsed.isObject() ? parsed.object() : QJsonObject{};
}

bool saveSettingsConfig(const QString& path, const QJsonObject& config) {
    QDir().mkpath(QFileInfo(path).absolutePath());
    QSaveFile file(path);
    const QByteArray json =
            QJsonDocument(config).toJson(QJsonDocument::Indented);
    return file.open(QIODevice::WriteOnly) && file.write(json) == json.size() &&
           file.commit();
}

// append_training_log: strip ANSI escape sequences.
QString cleanAnsiCodes(const QString& text) {
    static const QRegularExpression ansi(
            QStringLiteral("\x1B(?:[@-Z\\-_]|\\[[0-?]*[ -/]*[@-~])"));
    return QString(text).remove(ansi);
}

// get_widget_value / set_widget_value dispatch on the concrete widget type.
QJsonValue widgetValue(QWidget* widget) {
    if (auto* edit = qobject_cast<QLineEdit*>(widget)) return edit->text();
    if (auto* spin = qobject_cast<QSpinBox*>(widget)) return spin->value();
    if (auto* dspin = qobject_cast<QDoubleSpinBox*>(widget))
        return dspin->value();
    if (auto* combo = qobject_cast<QComboBox*>(widget))
        return combo->currentText();
    if (auto* check = qobject_cast<QCheckBox*>(widget))
        return check->isChecked();
    if (auto* slider = qobject_cast<QSlider*>(widget)) return slider->value();
    return QJsonValue();
}

void setWidgetValue(const QString& key,
                    QWidget* widget,
                    const QJsonValue& value) {
    if (auto* edit = qobject_cast<QLineEdit*>(widget)) {
        if (key == QLatin1String("classes")) {
            edit->setText(TrainingDataset::formatClassesDisplay(value));
        } else if (value.isString()) {
            edit->setText(value.toString());
        } else if (value.isDouble()) {
            edit->setText(QString::number(value.toDouble()));
        } else {
            edit->clear();
        }
        return;
    }
    if (auto* spin = qobject_cast<QSpinBox*>(widget)) {
        spin->setValue(value.toInt());
        return;
    }
    if (auto* dspin = qobject_cast<QDoubleSpinBox*>(widget)) {
        dspin->setValue(value.toDouble());
        return;
    }
    if (auto* combo = qobject_cast<QComboBox*>(widget)) {
        if (value.isString()) {
            const int index = combo->findText(value.toString());
            if (index >= 0) combo->setCurrentIndex(index);
        } else {
            combo->setCurrentIndex(value.toInt());
        }
        return;
    }
    if (auto* check = qobject_cast<QCheckBox*>(widget)) {
        check->setChecked(value.toBool());
        return;
    }
    if (auto* slider = qobject_cast<QSlider*>(widget)) {
        slider->setValue(value.toInt());
    }
}

// Upstream CustomSpinBox/CustomDoubleSpinBox/CustomSlider ignore wheel
// events; image labels open their file on click. One filter covers all.
bool ignoreWheel(QObject* watched, QEvent* event) {
    if (event->type() == QEvent::Wheel) {
        event->ignore();
        return true;
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// ExportFormatDialog
// ---------------------------------------------------------------------------

ExportFormatDialog::ExportFormatDialog(QWidget* parent, bool supportsEnd2end)
    : QDialog(parent), m_supportsEnd2end(supportsEnd2end) {
    setWindowTitle(tr("Export Settings"));
    setFixedSize(400, supportsEnd2end ? 250 : 220);
    setModal(true);

    auto* layout = new QVBoxLayout(this);
    layout->setSpacing(8);
    layout->setContentsMargins(24, 24, 24, 24);

    auto* desc = new QLabel(
            tr("Select the format for exporting your trained model:"), this);
    layout->addWidget(desc);

    m_format = new QComboBox(this);
    const QVector<QPair<QString, QString>> formats = {
            {QStringLiteral("ONNX"), QStringLiteral("onnx")},
            {QStringLiteral("TorchScript"), QStringLiteral("torchscript")},
            {QStringLiteral("OpenVINO"), QStringLiteral("openvino")},
            {QStringLiteral("TensorRT"), QStringLiteral("engine")},
            {QStringLiteral("CoreML"), QStringLiteral("coreml")},
            {QStringLiteral("TensorFlow SavedModel"),
             QStringLiteral("saved_model")},
            {QStringLiteral("TensorFlow Lite"), QStringLiteral("tflite")},
            {QStringLiteral("TensorFlow Edge TPU"), QStringLiteral("edgetpu")},
            {QStringLiteral("TensorFlow.js"), QStringLiteral("tfjs")},
            {QStringLiteral("PaddlePaddle"), QStringLiteral("paddle")},
            {QStringLiteral("MNN"), QStringLiteral("mnn")},
            {QStringLiteral("NCNN"), QStringLiteral("ncnn")},
            {QStringLiteral("IMX500"), QStringLiteral("imx")},
            {QStringLiteral("RKNN"), QStringLiteral("rknn")}};
    for (const auto& format : formats)
        m_format->addItem(format.first, format.second);
    m_format->setCurrentIndex(0);
    layout->addWidget(m_format);

    auto* end2endLayout = new QHBoxLayout();
    end2endLayout->setSpacing(6);
    m_end2end = new QCheckBox(tr("end2end"), this);
    m_end2end->setVisible(supportsEnd2end);
    m_end2end->setToolTip(
            tr("Enable NMS-free end-to-end output. Leave unchecked for "
               "standard output with external NMS."));
    end2endLayout->addWidget(m_end2end);
    end2endLayout->addStretch();
    layout->addLayout(end2endLayout);

    auto* info = new QLabel(
            tr("Note: Some formats may require additional dependencies to "
               "be installed."),
            this);
    info->setWordWrap(true);
    info->setStyleSheet(QStringLiteral(
            "color: #ffc107; font-size: 12px; margin-top: 8px; padding: 4px;"));
    layout->addWidget(info);

    auto* buttons = new QHBoxLayout();
    buttons->addStretch();
    m_cancel = new QPushButton(tr("Cancel"), this);
    connect(m_cancel, &QPushButton::clicked, this, &ExportFormatDialog::reject);
    buttons->addWidget(m_cancel);
    m_ok = new QPushButton(tr("Export"), this);
    connect(m_ok, &QPushButton::clicked, this,
            &ExportFormatDialog::onPrimaryAction);
    buttons->addWidget(m_ok);
    layout->addLayout(buttons);
}

QString ExportFormatDialog::selectedFormat() const {
    return m_format->currentData().toString();
}

QJsonValue ExportFormatDialog::selectedEnd2end() const {
    if (!m_supportsEnd2end) return QJsonValue();
    return m_end2end->isChecked();
}

void ExportFormatDialog::onPrimaryAction() {
    if (m_actionState == QLatin1String("export"))
        emit exportRequested(selectedFormat());
    else if (m_actionState == QLatin1String("stop"))
        emit stopRequested();
}

void ExportFormatDialog::setExporting(bool canStop) {
    m_actionState =
            canStop ? QStringLiteral("stop") : QStringLiteral("exporting");
    m_ok->setText(canStop ? tr("Stop") : tr("Exporting..."));
    m_ok->setToolTip(canStop ? tr("Stop the current export") : QString());
    m_ok->setEnabled(canStop);
    m_format->setEnabled(false);
    m_end2end->setEnabled(false);
    m_cancel->setEnabled(false);
}

void ExportFormatDialog::resetExport() {
    m_actionState = QStringLiteral("export");
    m_ok->setText(tr("Export"));
    m_ok->setToolTip(QString());
    m_ok->setEnabled(true);
    m_format->setEnabled(true);
    m_end2end->setEnabled(true);
    m_cancel->setEnabled(true);
}

void ExportFormatDialog::reject() {
    if (m_actionState == QLatin1String("stop") ||
        m_actionState == QLatin1String("exporting"))
        return;
    QDialog::reject();
}

// ---------------------------------------------------------------------------
// UltralyticsTrainDialog — construction and lifecycle
// ---------------------------------------------------------------------------

UltralyticsTrainDialog::UltralyticsTrainDialog(AnnotationWindow* parent)
    : QDialog(parent), m_window(parent) {
    setAttribute(Qt::WA_DeleteOnClose);
    setWindowTitle(tr("Ultralytics Training Platforms"));
    setWindowFlags(Qt::Window | Qt::WindowMinimizeButtonHint |
                   Qt::WindowMaximizeButtonHint | Qt::WindowCloseButtonHint);
    resize(1200, 800);
    setMinimumSize(1200, 800);

    // Snapshot of the annotation window state (upstream parent.image_list /
    // parent.output_dir); file items carry the absolute path in UserRole.
    if (m_window && m_window->m_files) {
        for (int i = 0; i < m_window->m_files->count(); ++i)
            m_images << m_window->m_files->item(i)
                                ->data(Qt::UserRole)
                                .toString();
    }
    if (m_window) m_outputDir = m_window->m_outputDir;

    QSettings settings;
    m_workDirectory =
            settings.value(QStringLiteral("qAnyLabeling/workDirectory"),
                           QDir::homePath())
                    .toString();
    m_dataDirectory = TrainingDataset::trainerRootDir(m_workDirectory);
    // environment.py prepare_training_data_directory layout.
    QDir(m_dataDirectory).mkpath(QStringLiteral("datasets"));
    QDir(m_dataDirectory).mkpath(QStringLiteral("weights"));
    QDir(m_dataDirectory).mkpath(QStringLiteral("runs"));

    // Restore the saved training interpreter; the C++ host has no
    // sys.executable, so an unset value selects the PATH interpreter.
    const QJsonObject saved = loadSettingsConfig(
            TrainingDataset::settingsConfigPath(m_workDirectory));
    const QJsonObject savedBasic =
            saved.value(QStringLiteral("basic")).toObject();
    if (savedBasic.contains(QStringLiteral("env")))
        m_trainingPythonSetting =
                savedBasic.value(QStringLiteral("env")).toString();
    m_externalEnvironment = !m_trainingPythonSetting.trimmed().isEmpty();

    m_envWorker = new TrainingWorker(QStringLiteral("probe"), this);
    m_trainWorker = new TrainingWorker(QStringLiteral("train"), this);
    m_exportWorker = new TrainingWorker(QStringLiteral("export"), this);
    m_envWorker->setTimeout(30000);
    for (TrainingWorker* worker :
         {m_envWorker, m_trainWorker, m_exportWorker}) {
        worker->setPythonExecutable(m_trainingPythonSetting);
        worker->setDataDirectory(m_dataDirectory);
        worker->setAutoInstallPackages(true);
    }
    connect(m_envWorker, &TrainingWorker::eventReceived, this,
            [this](const QString& type, const QJsonObject& data) {
                if (type == QLatin1String("environment_detected")) {
                    m_environmentResult = data;
                    m_environmentError.clear();
                    m_environmentReady =
                            data.value(QStringLiteral("cpu_available"))
                                    .toBool() &&
                            !data.value(QStringLiteral("torch_version"))
                                     .toString()
                                     .isEmpty() &&
                            !data.value(QStringLiteral("ultralytics_version"))
                                     .toString()
                                     .isEmpty();
                } else if (type == QLatin1String("environment_error")) {
                    m_environmentResult =
                            data.value(QStringLiteral("environment"))
                                    .toObject();
                    m_environmentError =
                            data.value(QStringLiteral("error"))
                                    .toString(QStringLiteral("Unknown error"));
                    const QString details =
                            data.value(QStringLiteral("details")).toString();
                    if (!details.isEmpty())
                        m_environmentError += QLatin1Char('\n') + details;
                    m_environmentReady = false;
                } else {
                    return;
                }
                applyEnvironmentResult();
            });
    connect(m_trainWorker, &TrainingWorker::eventReceived, this,
            &UltralyticsTrainDialog::onTrainingEvent);
    connect(m_exportWorker, &TrainingWorker::eventReceived, this,
            &UltralyticsTrainDialog::onExportEvent);

    connect(&m_progressTimer, &QTimer::timeout, this,
            &UltralyticsTrainDialog::updateTrainingProgress);
    connect(&m_imageTimer, &QTimer::timeout, this,
            &UltralyticsTrainDialog::updateTrainingImages);

    m_tabs = new QTabWidget(this);
    m_tabs->addTab(new QWidget(this), tr("Data"));
    m_configTab = new QWidget(this);
    m_tabs->addTab(m_configTab, tr("Config"));
    m_tabs->addTab(new QWidget(this), tr("Train"));
    m_tabs->tabBar()->setEnabled(false);
    auto* mainLayout = new QVBoxLayout(this);
    mainLayout->addWidget(m_tabs);

    initDataTab();
    initTrainTab();

    refreshDatasetSummary();
    updateLabeledImagesHint();
    detectEnvironment();
}

UltralyticsTrainDialog::~UltralyticsTrainDialog() {
    m_progressTimer.stop();
    m_imageTimer.stop();
    m_envWorker->stop();
    m_trainWorker->stop();
    m_exportWorker->stop();
    delete m_testDataStaging;
}

void UltralyticsTrainDialog::closeEvent(QCloseEvent* event) {
    if (!prepareToClose(event)) return;
    QDialog::closeEvent(event);
}

bool UltralyticsTrainDialog::prepareToClose(QCloseEvent* event) {
    const bool backgroundActive =
            m_trainWorker->isRunning() || m_exportWorker->isRunning();
    if (backgroundActive && !m_applicationClosing) {
        // Upstream keeps the dialog alive (hidden) while a task runs.
        hide();
        event->ignore();
        return false;
    }
    if ((m_trainingStatus == QLatin1String("completed") ||
         m_trainingStatus == QLatin1String("error") ||
         m_trainingStatus == QLatin1String("stop")) &&
        !m_loadedExistingModel)
        saveTrainingLogsToFile();
    clearCache();
    m_envWorker->stop();
    return true;
}

bool UltralyticsTrainDialog::prepareForApplicationClose() {
    const bool trainingActive = m_trainWorker->isRunning();
    const bool exportActive = m_exportWorker->isRunning();
    if (trainingActive || exportActive) {
        const auto reply = QMessageBox::question(
                m_window ? static_cast<QWidget*>(m_window)
                         : static_cast<QWidget*>(this),
                tr("Background Task Running"),
                tr("A training or export task is still running. "
                   "Stop it and exit?"),
                QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (reply != QMessageBox::Yes) return false;
        // stop() signals the whole child process group immediately; the
        // application exits without waiting for the 5 s SIGKILL fallback.
        if (trainingActive) {
            m_trainWorker->stop();
            m_trainingStatus = QStringLiteral("stop");
        }
        if (exportActive) m_exportWorker->stop();
    }
    m_applicationClosing = true;
    return true;
}

void UltralyticsTrainDialog::goToTab(int index) {
    if (index >= 1) ensureConfigTabInitialized();
    m_tabs->setCurrentIndex(index);
}

void UltralyticsTrainDialog::saveTrainingLogsToFile() {
    if (!m_logDisplay || m_logDisplay->toPlainText().trimmed().isEmpty())
        return;
    if (!QFileInfo::exists(m_currentProjectPath)) return;
    const QString logDir =
            QDir(m_currentProjectPath).filePath(QStringLiteral("logs"));
    QDir().mkpath(logDir);
    const QString filename =
            QStringLiteral("training_log_%1_%2.txt")
                    .arg(m_trainingStatus,
                         QDateTime::currentDateTime().toString(
                                 QStringLiteral("yyyyMMdd_HHmmss")));
    QFile file(QDir(logDir).filePath(filename));
    if (file.open(QIODevice::WriteOnly | QIODevice::Text))
        file.write(m_logDisplay->toPlainText().toUtf8());
}

bool UltralyticsTrainDialog::loadLatestTrainingLog() {
    QDir logDir(QDir(m_currentProjectPath).filePath(QStringLiteral("logs")));
    const QFileInfoList logs = logDir.entryInfoList(
            {QStringLiteral("training_log_*.txt")}, QDir::Files);
    if (logs.isEmpty()) return false;
    QFileInfo latest = logs.first();
    for (const QFileInfo& info : logs)
        if (info.lastModified() > latest.lastModified()) latest = info;
    QFile file(latest.absoluteFilePath());
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) return false;
    m_logDisplay->setPlainText(QString::fromUtf8(file.readAll()));
    return true;
}

bool UltralyticsTrainDialog::eventFilter(QObject* watched, QEvent* event) {
    // Spin boxes and sliders are registered for wheel suppression only.
    if (ignoreWheel(watched, event)) return true;

    if (watched == m_logContainer && m_logActions) {
        if (event->type() == QEvent::Enter) {
            m_logActions->setVisible(true);
        } else if (event->type() == QEvent::Leave) {
            m_logActions->setVisible(false);
        } else if (event->type() == QEvent::Resize) {
            m_logActions->adjustSize();
            const int x = m_logContainer->width() - m_logActions->width() - 20;
            m_logActions->move(qMax(0, x), 8);
            m_logActions->raise();
        }
    }

    // _TrainingImagesScrollArea.resized -> update_training_image_layout.
    if (watched == m_imagesScrollArea && event->type() == QEvent::Resize)
        updateImageLayout();

    // _TrainingImagesScrollArea: vertical wheel scrolls horizontally.
    if (m_imagesScrollArea && watched == m_imagesScrollArea->viewport() &&
        event->type() == QEvent::Wheel) {
        auto* wheel = static_cast<QWheelEvent*>(event);
        QScrollBar* bar = m_imagesScrollArea->horizontalScrollBar();
        if (bar->maximum() > bar->minimum()) {
            int distance = wheel->pixelDelta().x();
            if (!distance) distance = wheel->pixelDelta().y();
            if (!distance) distance = wheel->angleDelta().x();
            if (!distance) distance = wheel->angleDelta().y();
            if (distance) {
                bar->setValue(bar->value() - distance);
                event->accept();
                return true;
            }
        }
    }

    const int imageIndex =
            m_imageLabels.indexOf(qobject_cast<QLabel*>(watched));
    if (imageIndex >= 0 && event->type() == QEvent::MouseButtonPress) {
        if (imageIndex < m_imagePaths.size() &&
            !m_imagePaths[imageIndex].isEmpty())
            QDesktopServices::openUrl(
                    QUrl::fromLocalFile(m_imagePaths[imageIndex]));
        return true;
    }
    return QDialog::eventFilter(watched, event);
}

// ---------------------------------------------------------------------------
// Data tab
// ---------------------------------------------------------------------------

void UltralyticsTrainDialog::initDataTab() {
    auto* layout = new QVBoxLayout(m_tabs->widget(0));
    auto* scrollArea = new QScrollArea;
    auto* scrollWidget = new QWidget;
    auto* scrollLayout = new QVBoxLayout(scrollWidget);

    auto* taskRow = new QHBoxLayout;
    taskRow->addWidget(new QLabel(tr("Task Type:")));
    const QStringList tasks = TrainingDataset::taskTypes();
    for (const QString& task : tasks) {
        auto* button = new QPushButton(task);
        button->setCheckable(true);
        connect(button, &QPushButton::clicked, this,
                [this, task]() { onTaskTypeSelected(task); });
        taskRow->addWidget(button);
        m_taskButtons.insert(task, button);
    }
    taskRow->addStretch();
    m_labeledImagesHint = new QLabel;
    m_labeledImagesHint->setVisible(false);
    m_labeledImagesHint->setStyleSheet(
            QStringLiteral("color: #6c757d; font-size: 10px;"));
    taskRow->addWidget(m_labeledImagesHint);
    scrollLayout->addLayout(taskRow);

    scrollLayout->addWidget(new QLabel(tr("Dataset Summary:")));
    m_emptyDatasetHint = new QLabel(
            tr("No images loaded. Select a task and click Next to train with "
               "an existing dataset."));
    m_emptyDatasetHint->setAlignment(Qt::AlignCenter);
    m_emptyDatasetHint->setWordWrap(true);
    m_emptyDatasetHint->setStyleSheet(QStringLiteral("color: #6c757d;"));
    scrollLayout->addWidget(m_emptyDatasetHint, 1);
    m_summaryTable = new QTableWidget;
    m_summaryTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_summaryTable->horizontalHeader()->setSectionResizeMode(
            QHeaderView::Stretch);
    m_summaryTable->verticalHeader()->setVisible(false);
    scrollLayout->addWidget(m_summaryTable);
    scrollLayout->addStretch();

    scrollArea->setWidget(scrollWidget);
    scrollArea->setWidgetResizable(true);
    layout->addWidget(scrollArea);

    auto* actions = new QHBoxLayout;
    auto* loadButton = new QPushButton(tr("Load Images"));
    connect(loadButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::loadImages);
    actions->addWidget(loadButton);
    auto* testDataButton = new QPushButton(tr("Use Test Data"));
    testDataButton->setToolTip(
            tr("Fill the official detection sample and all training options "
               "for a one-click test run"));
    connect(testDataButton, &QPushButton::clicked, this, [this]() {
        if (m_window)
            m_window->useTestData(AnnotationWindow::TestDataTarget::Training);
    });
    actions->addWidget(testDataButton);
    actions->addStretch();
    auto* nextButton = new QPushButton(tr("Next"));
    connect(nextButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::proceedToConfig);
    actions->addWidget(nextButton);
    layout->addLayout(actions);
}

void UltralyticsTrainDialog::onTaskTypeSelected(const QString& task) {
    QString normalized;
    const QStringList tasks = TrainingDataset::taskTypes();
    for (const QString& candidate : tasks) {
        if (candidate.compare(task, Qt::CaseInsensitive) == 0) {
            normalized = candidate;
            break;
        }
    }
    if (normalized.isEmpty() || !m_taskButtons.contains(normalized)) return;

    if (m_selectedTask == normalized) {
        m_selectedTask.clear();
        m_taskButtons[normalized]->setChecked(false);
        setPoseConfigVisible(false);
    } else {
        if (!m_selectedTask.isEmpty() && m_taskButtons.contains(m_selectedTask))
            m_taskButtons[m_selectedTask]->setChecked(false);
        m_selectedTask = normalized;
        m_taskButtons[normalized]->setChecked(true);
        setPoseConfigVisible(normalized == QLatin1String("Pose"));
    }
    refreshDatasetSummary();
    updateLabeledImagesHint();
}

void UltralyticsTrainDialog::setPoseConfigVisible(bool visible) {
    if (!m_poseConfigLabel) return;  // config tab not built yet
    m_poseConfigLabel->setVisible(visible);
    if (m_poseConfigRow) m_poseConfigRow->setVisible(visible);
}

void UltralyticsTrainDialog::updateLabeledImagesHint() {
    if (m_selectedTask.isEmpty()) {
        m_labeledImagesHint->setVisible(false);
        return;
    }
    if (!m_validImageCountCache.contains(m_selectedTask))
        m_validImageCountCache.insert(
                m_selectedTask, TrainingDataset::taskValidImages(
                                        m_images, m_selectedTask, m_outputDir));
    const int valid = m_validImageCountCache.value(m_selectedTask);
    // MIN_LABELED_IMAGES_THRESHOLD = 0 (config.py).
    const QString color =
            valid >= 0 ? QStringLiteral("#28a745") : QStringLiteral("#dc3545");
    m_labeledImagesHint->setText(tr("Valid Images: %1 | Required: "
                                    "<span style=\"color: %2;\">0</span>")
                                         .arg(valid)
                                         .arg(color));
    m_labeledImagesHint->setVisible(true);
}

void UltralyticsTrainDialog::refreshDatasetSummary() {
    if (m_images.isEmpty()) {
        m_summaryTable->clear();
        m_summaryTable->setRowCount(0);
        m_summaryTable->setColumnCount(0);
        m_summaryTable->setVisible(false);
        m_emptyDatasetHint->setVisible(true);
        m_summaryViewMode.clear();
        return;
    }
    m_emptyDatasetHint->setVisible(false);
    m_summaryTable->setVisible(true);
    const QString mode = m_selectedTask == QLatin1String("Classify")
                                 ? QStringLiteral("classify")
                                 : QStringLiteral("detect");
    if (m_summaryViewMode == mode) return;

    const QStringList shapes = TrainingDataset::supportedShapes();
    QVector<QStringList> rows;
    if (mode == QLatin1String("classify")) {
        if (!m_classificationCached) {
            // Upstream counts flag images per label; every shape column
            // stays zero and Total carries the image count.
            const QVector<QStringList> flagRows =
                    TrainingDataset::statisticsTable(
                            m_images, {QStringLiteral("flags")}, m_outputDir);
            m_classificationCache.clear();
            m_classificationCache.append(QStringList{tr("Label")} + shapes +
                                         QStringList{tr("Total")});
            for (int i = 1; i < flagRows.size(); ++i) {
                const QStringList& source = flagRows[i];
                QStringList row{source.first()};
                for (int s = 0; s < shapes.size(); ++s)
                    row << QStringLiteral("0");
                row << source.last();
                m_classificationCache.append(row);
            }
            m_classificationCached = true;
        }
        rows = m_classificationCache;
    } else {
        if (!m_detectionCached) {
            m_detectionCache = TrainingDataset::statisticsTable(
                    m_images, shapes, m_outputDir);
            if (m_detectionCache.isEmpty())
                m_detectionCache.append(QStringList{tr("Label")} + shapes +
                                        QStringList{tr("Total")});
            m_detectionCached = true;
        }
        rows = m_detectionCache;
    }

    const QStringList header = rows.first();
    m_summaryTable->clear();
    m_summaryTable->setColumnCount(header.size());
    m_summaryTable->setHorizontalHeaderLabels(header);
    m_summaryTable->setRowCount(rows.size() - 1);
    for (int r = 1; r < rows.size(); ++r) {
        for (int c = 0; c < header.size() && c < rows[r].size(); ++c)
            m_summaryTable->setItem(r - 1, c, new QTableWidgetItem(rows[r][c]));
    }
    m_summaryViewMode = mode;
}

void UltralyticsTrainDialog::clearCache() {
    m_classificationCache.clear();
    m_detectionCache.clear();
    m_classificationCached = false;
    m_detectionCached = false;
    m_validImageCountCache.clear();
    m_summaryViewMode.clear();
}

void UltralyticsTrainDialog::loadImages() {
    if (!m_window) return;
    m_window->openDirectory();
    m_images.clear();
    if (m_window->m_files) {
        for (int i = 0; i < m_window->m_files->count(); ++i)
            m_images << m_window->m_files->item(i)
                                ->data(Qt::UserRole)
                                .toString();
    }
    clearCache();
    refreshDatasetSummary();
    updateLabeledImagesHint();
}

void UltralyticsTrainDialog::proceedToConfig() {
    const QString error = TrainingDataset::validateTaskRequirements(
            m_selectedTask, m_images, m_outputDir);
    if (!error.isEmpty()) {
        QMessageBox::warning(this, tr("Validation Error"), error);
        return;
    }
    ensureConfigTabInitialized();
    // Upstream b123e692/e725c365: a custom project directory survives Next;
    // only an empty field or one of the default task directories is
    // replaced, compared on normalized paths.
    const QDir defaultDir(TrainingDataset::defaultProjectDir(m_workDirectory));
    if (auto* edit = qobject_cast<QLineEdit*>(
                m_configWidgets.value(QStringLiteral("project")))) {
        const QString current = edit->text().trimmed();
        bool isDefault = current.isEmpty();
        for (const QString& task : TrainingDataset::taskTypes()) {
            isDefault |= normalizedPath(current) ==
                         normalizedPath(defaultDir.filePath(task.toLower()));
        }
        if (isDefault)
            edit->setText(defaultDir.filePath(m_selectedTask.toLower()));
    }
    goToTab(1);
}

void UltralyticsTrainDialog::fillFromTestData() {
    if (!m_window || !m_window->m_files) return;
    // The official test data ships its annotations next to the images and
    // the staged train copy carries its sidecar in the staging directory,
    // so this flow always resolves sidecars adjacent to each image.
    const auto sidecarFor = [](const QString& image) {
        const QFileInfo info(image);
        return QDir(info.absolutePath())
                .filePath(info.completeBaseName() + QStringLiteral(".json"));
    };
    const auto hasRectangle = [&sidecarFor](const QString& image) {
        QFile file(sidecarFor(image));
        if (!file.open(QIODevice::ReadOnly)) return false;
        const QJsonArray shapes = QJsonDocument::fromJson(file.readAll())
                                          .object()
                                          .value(QStringLiteral("shapes"))
                                          .toArray();
        for (const QJsonValue& value : shapes)
            if (value.toObject()
                        .value(QStringLiteral("shape_type"))
                        .toString() == QLatin1String("rectangle"))
                return true;
        return false;
    };
    // The official demo ships a single labeled Detect image; duplicate it
    // once per session so both train and val splits hold a labeled sample
    // after the ratio partition. The copy lives in a dialog-owned staging
    // directory: the shared test-data cache stays byte-identical to the
    // pinned archive and the window file list keeps its original count.
    QString stagedCopy;
    for (int i = 0; i < m_window->m_files->count(); ++i) {
        const QString image =
                m_window->m_files->item(i)->data(Qt::UserRole).toString();
        if (!hasRectangle(image)) continue;
        if (!m_testDataStaging) m_testDataStaging = new QTemporaryDir;
        if (!m_testDataStaging->isValid()) break;
        const QFileInfo info(image);
        const QString copy = m_testDataStaging->filePath(
                info.completeBaseName() + QStringLiteral("_train_copy.") +
                info.suffix());
        if (!QFileInfo::exists(copy)) {
            QFile::copy(image, copy);
            QFile::copy(sidecarFor(image),
                        m_testDataStaging->filePath(
                                info.completeBaseName() +
                                QStringLiteral("_train_copy.json")));
        }
        stagedCopy = copy;
        break;
    }
    m_images.clear();
    for (int i = 0; i < m_window->m_files->count(); ++i)
        m_images << m_window->m_files->item(i)->data(Qt::UserRole).toString();
    if (!stagedCopy.isEmpty()) m_images << stagedCopy;
    m_outputDir = m_window->m_outputDir;
    clearCache();
    if (m_selectedTask != QLatin1String("Detect"))
        onTaskTypeSelected(QStringLiteral("Detect"));
    refreshDatasetSummary();
    updateLabeledImagesHint();
    proceedToConfig();
    if (m_tabs->currentIndex() != 1) return;

    // Class names come from the session sidecars; the seed yaml feeds the
    // shared createYoloDataset builder exactly like a user-provided file.
    QStringList classes;
    for (const QString& image : m_images) {
        QFile file(sidecarFor(image));
        if (!file.open(QIODevice::ReadOnly)) continue;
        const QJsonArray shapes = QJsonDocument::fromJson(file.readAll())
                                          .object()
                                          .value(QStringLiteral("shapes"))
                                          .toArray();
        for (const QJsonValue& value : shapes) {
            const QJsonObject shape = value.toObject();
            if (shape.value(QStringLiteral("shape_type")).toString() !=
                QLatin1String("rectangle"))
                continue;
            const QString label =
                    shape.value(QStringLiteral("label")).toString();
            if (!label.isEmpty() && !classes.contains(label))
                classes.append(label);
        }
    }
    if (classes.isEmpty()) {
        appendTrainingLog(QStringLiteral(
                "Test data fill: no labeled detection sample found"));
        return;
    }
    const QString datasetsDirectory =
            TrainingDataset::datasetsDir(m_workDirectory);
    const QString seedPath =
            QDir(datasetsDirectory)
                    .filePath(QStringLiteral("anylabeling_test_seed.yaml"));
    QString yaml = QStringLiteral("names:\n");
    for (int i = 0; i < classes.size(); ++i)
        yaml += QStringLiteral("  %1: %2\n").arg(i).arg(classes.at(i));
    QSaveFile seed(seedPath);
    if (!seed.open(QIODevice::WriteOnly) ||
        seed.write(yaml.toUtf8()) != yaml.toUtf8().size() || !seed.commit()) {
        appendTrainingLog(
                QStringLiteral("Test data fill: cannot write seed yaml %1")
                        .arg(seedPath));
        return;
    }
    TrainingDataset::DatasetRequest request;
    request.images = m_images;
    request.taskType = m_selectedTask;
    request.ratio = 0.5;
    request.dataFile = seedPath;
    // Adjacent resolution: the bundled demo sidecars and the staged copy
    // sidecar both live next to their images (see sidecarFor above).
    request.outputDir = QString();
    request.datasetsDirectory = datasetsDirectory;
    QString error;
    const QString datasetDir =
            TrainingDataset::createYoloDataset(request, &error);
    if (datasetDir.isEmpty()) {
        appendTrainingLog(QStringLiteral("Test data fill: %1").arg(error));
        return;
    }
    appendTrainingLog(QStringLiteral("Test data fill: created dataset %1")
                              .arg(datasetDir));
    if (auto* edit = qobject_cast<QLineEdit*>(
                m_configWidgets.value(QStringLiteral("data"))))
        edit->setText(QDir(datasetDir).filePath(QStringLiteral("data.yaml")));
    // Upstream-recommended starter weight. A cached local weight wins when
    // present; otherwise the bare release name is left in place and
    // worker.run_train downloads it into the trainer weights directory on
    // the first run.
    QString model = QStringLiteral("yolo11n.pt");
    const QDir weightsDir(
            QDir(m_dataDirectory).filePath(QStringLiteral("weights")));
    const QStringList cached = weightsDir.entryList({QStringLiteral("*.pt")},
                                                    QDir::Files, QDir::Name);
    if (!cached.isEmpty()) model = weightsDir.filePath(cached.first());
    if (auto* edit = qobject_cast<QLineEdit*>(
                m_configWidgets.value(QStringLiteral("model"))))
        edit->setText(model);
    // A fresh run name keeps repeated one-click fills from hitting the
    // "Directory Exists" confirmation for a previous test run.
    const QDir runDir(QDir(TrainingDataset::defaultProjectDir(m_workDirectory))
                              .filePath(m_selectedTask.toLower()));
    QString runName = QStringLiteral("anylabeling_test");
    for (int suffix = 2; QFileInfo::exists(runDir.filePath(runName)); ++suffix)
        runName = QStringLiteral("anylabeling_test_%1").arg(suffix);
    if (auto* edit = qobject_cast<QLineEdit*>(
                m_configWidgets.value(QStringLiteral("name"))))
        edit->setText(runName);
    if (auto* spin = qobject_cast<QSpinBox*>(
                m_configWidgets.value(QStringLiteral("epochs"))))
        spin->setValue(3);
}

// ---------------------------------------------------------------------------
// Config tab
// ---------------------------------------------------------------------------

void UltralyticsTrainDialog::ensureConfigTabInitialized() {
    if (m_configTabInitialized) return;
    initConfigTab();
    m_configTabInitialized = true;
}

void UltralyticsTrainDialog::initConfigTab() {
    auto* layout = new QVBoxLayout(m_configTab);
    auto* scrollArea = new QScrollArea;
    auto* scrollWidget = new QWidget;
    auto* scrollLayout = new QVBoxLayout(scrollWidget);

    initBasicSettings(scrollLayout);
    initTrainSettings(scrollLayout);

    scrollLayout->addStretch();
    scrollArea->setWidget(scrollWidget);
    scrollArea->setWidgetResizable(true);
    layout->addWidget(scrollArea);

    auto* buttons = new QHBoxLayout;
    auto* importButton = new QPushButton(tr("Import Config"));
    connect(importButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::importConfig);
    buttons->addWidget(importButton);
    auto* saveButton = new QPushButton(tr("Save Config"));
    connect(saveButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::saveCurrentConfig);
    buttons->addWidget(saveButton);
    buttons->addStretch();
    auto* previousButton = new QPushButton(tr("Previous"));
    connect(previousButton, &QPushButton::clicked, this,
            [this]() { goToTab(0); });
    buttons->addWidget(previousButton);
    auto* nextButton = new QPushButton(tr("Next"));
    connect(nextButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::startTraining);
    buttons->addWidget(nextButton);
    layout->addLayout(buttons);

    loadDefaultConfig();
}

void UltralyticsTrainDialog::initBasicSettings(QVBoxLayout* layout) {
    auto* group = new QGroupBox(tr("Basic Settings"));
    auto* form = new QFormLayout(group);
    form->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);
    form->setRowWrapPolicy(QFormLayout::DontWrapRows);

    auto* project = new QLineEdit;
    const QString task = m_selectedTask.isEmpty() ? QStringLiteral("detect")
                                                  : m_selectedTask.toLower();
    project->setText(QDir(TrainingDataset::defaultProjectDir(m_workDirectory))
                             .filePath(task));
    m_configWidgets.insert(QStringLiteral("project"), project);
    form->addRow(tr("Project:"), project);

    auto* name = new QLineEdit(QStringLiteral("exp"));
    m_configWidgets.insert(QStringLiteral("name"), name);
    form->addRow(tr("Name:"), name);

    auto makeBrowseRow = [this](const QString& key, const QString& initial,
                                void (UltralyticsTrainDialog::*browse)()) {
        auto* row = new QWidget;
        auto* rowLayout = new QHBoxLayout(row);
        rowLayout->setContentsMargins(0, 0, 0, 0);
        auto* edit = new QLineEdit(initial);
        m_configWidgets.insert(key, edit);
        auto* button = new QPushButton(tr("Browse"));
        connect(button, &QPushButton::clicked, this, browse);
        rowLayout->addWidget(edit);
        rowLayout->addWidget(button);
        return row;
    };

    QWidget* envRow =
            makeBrowseRow(QStringLiteral("env"), m_trainingPythonSetting,
                          &UltralyticsTrainDialog::browseTrainingEnvironment);
    if (auto* edit = qobject_cast<QLineEdit*>(
                m_configWidgets.value(QStringLiteral("env"))))
        connect(edit, &QLineEdit::editingFinished, this,
                [this, edit]() { configureTrainingEnvironment(edit->text()); });
    form->addRow(tr("Env:"), envRow);

    form->addRow(tr("Model:"),
                 makeBrowseRow(QStringLiteral("model"), QString(),
                               &UltralyticsTrainDialog::browseModelFile));
    form->addRow(tr("Data:"),
                 makeBrowseRow(QStringLiteral("data"), QString(),
                               &UltralyticsTrainDialog::browseDataFile));

    m_poseConfigRow =
            makeBrowseRow(QStringLiteral("pose_config"), QString(),
                          &UltralyticsTrainDialog::browsePoseConfigFile);
    m_poseConfigLabel = new QLabel(tr("Pose Config:"));
    form->addRow(m_poseConfigLabel, m_poseConfigRow);
    const bool poseVisible = m_selectedTask == QLatin1String("Pose");
    m_poseConfigLabel->setVisible(poseVisible);
    m_poseConfigRow->setVisible(poseVisible);

    auto* deviceRow = new QWidget;
    auto* deviceLayout = new QHBoxLayout(deviceRow);
    deviceLayout->setContentsMargins(0, 0, 0, 0);
    auto* device = new QComboBox;
    m_configWidgets.insert(QStringLiteral("device"), device);
    m_deviceCheckboxes = new QWidget;
    m_deviceCheckboxes->setVisible(false);
    connect(device, &QComboBox::currentTextChanged, this,
            &UltralyticsTrainDialog::onDeviceChanged);
    deviceLayout->addWidget(device);
    deviceLayout->addWidget(m_deviceCheckboxes);
    form->addRow(tr("Device:"), deviceRow);
    applyEnvironmentResult();

    auto* ratioRow = new QWidget;
    auto* ratioLayout = new QHBoxLayout(ratioRow);
    ratioLayout->setContentsMargins(0, 0, 0, 0);
    auto* ratio = new QSlider(Qt::Horizontal);
    ratio->setRange(5, 95);
    ratio->setValue(80);
    ratio->installEventFilter(this);
    m_configWidgets.insert(QStringLiteral("dataset_ratio"), ratio);
    m_datasetRatioLabel = new QLabel(QStringLiteral("0.8"));
    connect(ratio, &QSlider::valueChanged, this, [this](int value) {
        m_datasetRatioLabel->setText(QString::number(value / 100.0));
    });
    ratioLayout->addWidget(ratio);
    ratioLayout->addWidget(m_datasetRatioLabel);
    form->addRow(tr("Dataset Ratio:"), ratioRow);

    layout->addWidget(group);
}

void UltralyticsTrainDialog::initTrainSettings(QVBoxLayout* layout) {
    auto* group = new QGroupBox(tr("Train Settings"));
    auto* groupLayout = new QVBoxLayout(group);
    const QJsonObject defaults = defaultTrainingConfig();

    auto makeSpin = [&](const QString& key, int min, int max,
                        const QString& special = QString()) {
        auto* widget = new QSpinBox;
        widget->setRange(min, max);
        widget->setValue(defaults.value(key).toInt());
        if (!special.isEmpty()) widget->setSpecialValueText(special);
        widget->installEventFilter(this);
        m_configWidgets.insert(key, widget);
        return widget;
    };
    // CustomDoubleSpinBox keeps the Qt default range (0..99.99) unless the
    // upstream row sets one explicitly.
    auto makeDouble = [&](const QString& key, int decimals, double min = 0.0,
                          double max = 0.0, bool customRange = false) {
        auto* widget = new QDoubleSpinBox;
        if (customRange) widget->setRange(min, max);
        widget->setDecimals(decimals);
        widget->setValue(defaults.value(key).toDouble());
        widget->installEventFilter(this);
        m_configWidgets.insert(key, widget);
        return widget;
    };
    auto makeCheck = [&](const QString& key, const QString& text,
                         bool checked) {
        auto* widget = new QCheckBox(text);
        widget->setChecked(checked);
        m_configWidgets.insert(key, widget);
        return widget;
    };
    auto addField = [](QHBoxLayout* row, const QString& label,
                       QWidget* widget) {
        row->addWidget(new QLabel(label));
        row->addWidget(widget);
    };

    auto* basicGroup = new QGroupBox(tr("Basic"));
    auto* basicRow = new QHBoxLayout(basicGroup);
    addField(basicRow, tr("Epochs:"),
             makeSpin(QStringLiteral("epochs"), 1, 10000));
    addField(basicRow, tr("Batch:"),
             makeSpin(QStringLiteral("batch"), -1, 8192));
    addField(basicRow, tr("Image Size:"),
             makeSpin(QStringLiteral("imgsz"), 32, 8192));
    addField(basicRow, tr("Workers:"),
             makeSpin(QStringLiteral("workers"), 0,
                      QThread::idealThreadCount()));
    auto* classes =
            new QLineEdit(defaults.value(QStringLiteral("classes")).toString());
    classes->setPlaceholderText(
            tr("Class indices (e.g., 0,1,2) or leave empty for all"));
    m_configWidgets.insert(QStringLiteral("classes"), classes);
    addField(basicRow, tr("Classes:"), classes);
    basicRow->addWidget(
            makeCheck(QStringLiteral("single_cls"), tr("Single Class"),
                      defaults.value(QStringLiteral("single_cls")).toBool()));
    basicRow->addStretch();
    groupLayout->addWidget(basicGroup);

    auto* advancedContainer = new QWidget;
    auto* containerLayout = new QVBoxLayout(advancedContainer);
    containerLayout->setContentsMargins(0, 0, 0, 0);
    auto* header = new QWidget;
    auto* headerLayout = new QHBoxLayout(header);
    headerLayout->setContentsMargins(0, 0, 0, 0);
    headerLayout->setSpacing(5);
    auto* advancedLabel = new QLabel(tr("Advanced Settings"));
    advancedLabel->setStyleSheet(QStringLiteral("font-weight: bold;"));
    headerLayout->addWidget(advancedLabel);
    m_advancedToggle = new QPushButton;
    m_advancedToggle->setFixedSize(32, 32);
    if (m_window)
        m_advancedToggle->setIcon(
                m_window->newIcon(QStringLiteral("caret-down")));
    headerLayout->addWidget(m_advancedToggle);
    headerLayout->addStretch();
    containerLayout->addWidget(header);

    m_advancedContent = new QWidget;
    m_advancedContent->setVisible(false);
    auto* advancedLayout = new QVBoxLayout(m_advancedContent);
    connect(m_advancedToggle, &QPushButton::clicked, this, [this]() {
        const bool show = !m_advancedContent->isVisible();
        m_advancedContent->setVisible(show);
        if (m_window)
            m_advancedToggle->setIcon(
                    m_window->newIcon(show ? QStringLiteral("caret-up")
                                           : QStringLiteral("caret-down")));
    });

    // 1. Training Strategy
    auto* strategyGroup = new QGroupBox(tr("Training Strategy"));
    auto* strategyRow = new QHBoxLayout(strategyGroup);
    auto* time = makeDouble(QStringLiteral("time"), 2);
    time->setSpecialValueText(tr("None"));
    addField(strategyRow, tr("Time (h):"), time);
    addField(strategyRow, tr("Patience:"),
             makeSpin(QStringLiteral("patience"), 1, 10000));
    addField(strategyRow, tr("Close Mosaic:"),
             makeSpin(QStringLiteral("close_mosaic"), 0, 1000));
    auto* optimizer = new QComboBox;
    optimizer->addItems(optimizerOptions());
    m_configWidgets.insert(QStringLiteral("optimizer"), optimizer);
    addField(strategyRow, tr("Optimizer:"), optimizer);
    strategyRow->addWidget(
            makeCheck(QStringLiteral("cos_lr"), tr("Cosine LR"), false));
    strategyRow->addWidget(makeCheck(QStringLiteral("amp"), tr("AMP"), true));
    strategyRow->addWidget(
            makeCheck(QStringLiteral("multi_scale"), tr("Multi Scale"), false));
    strategyRow->addStretch();
    advancedLayout->addWidget(strategyGroup);

    // 2. Learning Rate
    auto* lrGroup = new QGroupBox(tr("Learning Rate"));
    auto* lrRow = new QHBoxLayout(lrGroup);
    addField(lrRow, tr("LR0:"), makeDouble(QStringLiteral("lr0"), 6));
    addField(lrRow, tr("LRF:"), makeDouble(QStringLiteral("lrf"), 6));
    addField(lrRow, tr("Momentum:"), makeDouble(QStringLiteral("momentum"), 3));
    addField(lrRow, tr("Weight Decay:"),
             makeDouble(QStringLiteral("weight_decay"), 6));
    lrRow->addStretch();
    advancedLayout->addWidget(lrGroup);

    // 3. Warmup Parameters
    auto* warmupGroup = new QGroupBox(tr("Warmup Parameters"));
    auto* warmupRow = new QHBoxLayout(warmupGroup);
    addField(warmupRow, tr("Warmup Epochs:"),
             makeDouble(QStringLiteral("warmup_epochs"), 1));
    addField(warmupRow, tr("Warmup Momentum:"),
             makeDouble(QStringLiteral("warmup_momentum"), 3));
    addField(warmupRow, tr("Warmup Bias LR:"),
             makeDouble(QStringLiteral("warmup_bias_lr"), 3));
    warmupRow->addStretch();
    advancedLayout->addWidget(warmupGroup);

    // 4. Augmentation Settings (4 label/spin pairs per grid row)
    auto* augmentGroup = new QGroupBox(tr("Augmentation Settings"));
    auto* augmentLayout = new QVBoxLayout(augmentGroup);
    struct AugmentParam {
        const char* key;
        const char* label;
        double min;
        double max;
        int decimals;
    };
    const AugmentParam augmentParams[] = {
            {"hsv_h", "HSV Hue:", 0.0, 1.0, 3},
            {"hsv_s", "HSV Saturation:", 0.0, 1.0, 3},
            {"hsv_v", "HSV Value:", 0.0, 1.0, 3},
            {"degrees", "Rotation Degrees:", -180.0, 180.0, 1},
            {"translate", "Translate:", 0.0, 1.0, 3},
            {"scale", "Scale:", 0.0, 2.0, 3},
            {"shear", "Shear:", -45.0, 45.0, 1},
            {"perspective", "Perspective:", 0.0, 0.001, 6}};
    auto* grid = new QGridLayout;
    grid->setHorizontalSpacing(10);
    grid->setVerticalSpacing(5);
    for (int i = 0; i < 8; ++i) {
        const AugmentParam& param = augmentParams[i];
        const int row = i / 4;
        const int col = (i % 4) * 2;
        auto* label = new QLabel(tr(param.label));
        label->setMinimumWidth(80);
        grid->addWidget(label, row, col);
        QWidget* widget =
                makeDouble(QString::fromLatin1(param.key), param.decimals,
                           param.min, param.max, true);
        widget->setMinimumWidth(80);
        grid->addWidget(widget, row, col + 1);
    }
    grid->setColumnStretch(8, 1);
    grid->setColumnStretch(9, 1);
    augmentLayout->addLayout(grid);
    advancedLayout->addWidget(augmentGroup);

    // 5. Regularization
    auto* regGroup = new QGroupBox(tr("Regularization"));
    auto* regRow = new QHBoxLayout(regGroup);
    addField(regRow, tr("Dropout:"), makeDouble(QStringLiteral("dropout"), 3));
    addField(regRow, tr("Fraction:"),
             makeDouble(QStringLiteral("fraction"), 3));
    regRow->addWidget(
            makeCheck(QStringLiteral("rect"), tr("Rectangular"), false));
    regRow->addStretch();
    advancedLayout->addWidget(regGroup);

    // 6. Loss Weights
    auto* lossGroup = new QGroupBox(tr("Loss Weights"));
    auto* lossRow = new QHBoxLayout(lossGroup);
    addField(lossRow, tr("Box:"), makeDouble(QStringLiteral("box"), 2));
    addField(lossRow, tr("Cls:"), makeDouble(QStringLiteral("cls"), 2));
    addField(lossRow, tr("DFL:"), makeDouble(QStringLiteral("dfl"), 2));
    addField(lossRow, tr("Pose:"), makeDouble(QStringLiteral("pose"), 2));
    addField(lossRow, tr("Kobj:"), makeDouble(QStringLiteral("kobj"), 2));
    lossRow->addStretch();
    advancedLayout->addWidget(lossGroup);

    // 7. Checkpoint and Validation
    auto* ckptGroup = new QGroupBox(tr("Checkpoint and Validation"));
    auto* ckptRow = new QHBoxLayout(ckptGroup);
    addField(ckptRow, tr("Save Period:"),
             makeSpin(QStringLiteral("save_period"), -1, 1000, tr("Disabled")));
    ckptRow->addWidget(
            makeCheck(QStringLiteral("val"), tr("Validation"), true));
    ckptRow->addWidget(makeCheck(QStringLiteral("plots"), tr("Plots"), true));
    ckptRow->addWidget(makeCheck(QStringLiteral("save"), tr("Save"), true));
    ckptRow->addWidget(
            makeCheck(QStringLiteral("resume"), tr("Resume"), false));
    ckptRow->addWidget(makeCheck(QStringLiteral("cache"), tr("Cache"), false));
    ckptRow->addWidget(makeCheck(QStringLiteral("skip_empty_files"),
                                 tr("Skip Empty Files"), false));
    ckptRow->addWidget(makeCheck(QStringLiteral("only_checked_files"),
                                 tr("Only Checked Files"), false));
    ckptRow->addStretch();
    advancedLayout->addWidget(ckptGroup);

    containerLayout->addWidget(m_advancedContent);
    groupLayout->addWidget(advancedContainer);
    layout->addWidget(group);
}

void UltralyticsTrainDialog::browseModelFile() {
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select Model File"), QString(),
            tr("Model Files (*.pt);;All Files (*)"));
    if (!path.isEmpty())
        qobject_cast<QLineEdit*>(m_configWidgets.value(QStringLiteral("model")))
                ->setText(path);
}

void UltralyticsTrainDialog::browseDataFile() {
    auto* edit = qobject_cast<QLineEdit*>(
            m_configWidgets.value(QStringLiteral("data")));
    if (m_selectedTask == QLatin1String("Classify")) {
        const QString dir = QFileDialog::getExistingDirectory(
                this, tr("Select Classification Dataset Directory"));
        if (!dir.isEmpty()) edit->setText(dir);
        return;
    }
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select Data File"), QString(),
            tr("Text Files (*.yaml);;All Files (*)"));
    if (path.isEmpty()) return;
    const TrainingDataset::DataFileValidation validation =
            TrainingDataset::validateDataFile(path);
    if (validation.valid) {
        edit->setText(path);
        m_names = validation.classNames;
    } else {
        QMessageBox::warning(this, tr("Invalid Data File"), validation.error);
        edit->clear();
        m_names.clear();
    }
}

void UltralyticsTrainDialog::browsePoseConfigFile() {
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select Pose Config File"), QString(),
            tr("YAML Files (*.yaml *.yml);;All Files (*)"));
    if (!path.isEmpty())
        qobject_cast<QLineEdit*>(
                m_configWidgets.value(QStringLiteral("pose_config")))
                ->setText(path);
}

void UltralyticsTrainDialog::browseTrainingEnvironment() {
    auto* edit = qobject_cast<QLineEdit*>(
            m_configWidgets.value(QStringLiteral("env")));
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select Python Executable"), edit->text().trimmed(),
            tr("All Files (*)"));
    if (!path.isEmpty()) {
        edit->setText(path);
        configureTrainingEnvironment(path);
    }
}

bool UltralyticsTrainDialog::configureTrainingEnvironment(
        const QString& value) {
    const QString configured = value.trimmed();
    if (configured == m_trainingPythonSetting) return false;
    m_trainingPythonSetting = configured;
    m_externalEnvironment = !configured.isEmpty();
    for (TrainingWorker* worker : {m_envWorker, m_trainWorker, m_exportWorker})
        worker->setPythonExecutable(configured);
    detectEnvironment();
    return true;
}

void UltralyticsTrainDialog::setupCudaCheckboxes(
        const QJsonArray& gpus,
        const QVector<int>& selectedIndices,
        bool hasSelection) {
    if (!m_cudaLayout) {
        m_cudaLayout = new QHBoxLayout(m_deviceCheckboxes);
        m_cudaLayout->setContentsMargins(0, 0, 0, 0);
        m_cudaLayout->setSpacing(5);
    } else {
        while (m_cudaLayout->count()) {
            QLayoutItem* child = m_cudaLayout->takeAt(0);
            delete child->widget();
            delete child;
        }
    }
    for (const QJsonValue& value : gpus) {
        const QJsonObject gpu = value.toObject();
        const int index = gpu.value(QStringLiteral("index")).toInt();
        auto* checkbox = new QCheckBox(
                QStringLiteral("GPU %1: %2")
                        .arg(index)
                        .arg(gpu.value(QStringLiteral("name")).toString()));
        checkbox->setProperty("gpu_index", index);
        checkbox->setMaximumHeight(20);
        const bool available = gpu.value(QStringLiteral("available")).toBool();
        checkbox->setChecked(available && (!hasSelection ||
                                           selectedIndices.contains(index)));
        checkbox->setEnabled(available);
        const QString error = gpu.value(QStringLiteral("error")).toString();
        if (!error.isEmpty()) checkbox->setToolTip(error);
        m_cudaLayout->addWidget(checkbox);
    }
}

void UltralyticsTrainDialog::onDeviceChanged(const QString& text) {
    if (!m_deviceCheckboxes) return;
    m_deviceCheckboxes->setVisible(
            text == QLatin1String("cuda") && !m_environmentResult.isEmpty() &&
            m_environmentResult.value(QStringLiteral("cuda_available"))
                    .toBool());
}

void UltralyticsTrainDialog::applyEnvironmentResult() {
    auto* device = qobject_cast<QComboBox*>(
            m_configWidgets.value(QStringLiteral("device")));
    if (!device) return;  // config tab not built yet
    device->blockSignals(true);
    device->clear();
    if (m_environmentReady && !m_environmentResult.isEmpty()) {
        const QJsonObject& result = m_environmentResult;
        bool preferredValid = false;
        QVector<int> selectedIndices;
        bool hasSelection = false;
        if (result.value(QStringLiteral("cuda_available")).toBool()) {
            device->addItem(QStringLiteral("cuda"));
            const QJsonArray gpus =
                    result.value(QStringLiteral("gpus")).toArray();
            if (m_hasPendingDevice &&
                m_pendingDevice == QLatin1String("cuda")) {
                QVector<int> availableIndices;
                for (const QJsonValue& value : gpus) {
                    const QJsonObject gpu = value.toObject();
                    if (gpu.value(QStringLiteral("available")).toBool())
                        availableIndices
                                << gpu.value(QStringLiteral("index")).toInt();
                }
                hasSelection = !m_pendingGpuIndices.isEmpty();
                selectedIndices = m_pendingGpuIndices;
                preferredValid = hasSelection;
                for (int index : m_pendingGpuIndices)
                    if (!availableIndices.contains(index))
                        preferredValid = false;
            }
            setupCudaCheckboxes(
                    gpus, preferredValid ? selectedIndices : QVector<int>(),
                    preferredValid && hasSelection);
        }
        if (result.value(QStringLiteral("mps_available")).toBool()) {
            device->addItem(QStringLiteral("mps"));
            preferredValid =
                    preferredValid || (m_hasPendingDevice &&
                                       m_pendingDevice == QLatin1String("mps"));
        }
        if (result.value(QStringLiteral("cpu_available")).toBool()) {
            device->addItem(QStringLiteral("cpu"));
            preferredValid =
                    preferredValid || (m_hasPendingDevice &&
                                       m_pendingDevice == QLatin1String("cpu"));
        }
        if (m_hasPendingDevice && preferredValid)
            device->setCurrentText(m_pendingDevice);
        else if (m_hasPendingDevice &&
                 result.value(QStringLiteral("cpu_available")).toBool())
            device->setCurrentText(QStringLiteral("cpu"));
        m_hasPendingDevice = false;
        m_pendingGpuIndices.clear();
        device->setEnabled(device->count() > 0);
    } else {
        device->addItem(m_environmentError.isEmpty() ? tr("Detecting...")
                                                     : tr("Unavailable"));
        device->setEnabled(false);
    }
    device->blockSignals(false);
    onDeviceChanged(device->currentText());
    if (m_startTrainingButton)
        m_startTrainingButton->setEnabled(m_environmentReady);
}

void UltralyticsTrainDialog::detectEnvironment() {
    if (auto* device = qobject_cast<QComboBox*>(
                m_configWidgets.value(QStringLiteral("device")))) {
        if (m_environmentReady) {
            QString selected = device->currentText();
            QVector<int> indices;
            if (selected == QLatin1String("cuda") && m_cudaLayout) {
                for (int i = 0; i < m_cudaLayout->count(); ++i) {
                    auto* checkbox = qobject_cast<QCheckBox*>(
                            m_cudaLayout->itemAt(i)->widget());
                    if (checkbox && checkbox->isEnabled() &&
                        checkbox->isChecked())
                        indices << checkbox->property("gpu_index").toInt();
                }
                if (indices.isEmpty()) selected = QStringLiteral("cpu");
            }
            m_pendingDevice = selected;
            m_pendingGpuIndices = indices;
            m_hasPendingDevice = true;
        }
    }
    m_environmentResult = QJsonObject{};
    m_environmentError.clear();
    m_environmentReady = false;
    applyEnvironmentResult();
    QString error;
    if (!m_envWorker->start(QJsonObject{}, QJsonObject{}, &error)) {
        m_environmentError = error;
        applyEnvironmentResult();
    }
}

QJsonObject UltralyticsTrainDialog::getCurrentConfig() const {
    auto value = [this](const QString& key) -> QJsonValue {
        QWidget* widget = m_configWidgets.value(key);
        return widget ? widgetValue(widget) : QJsonValue();
    };
    auto text = [&value](const QString& key) -> QString {
        return value(key).toString();
    };
    QJsonObject basic{
            {QStringLiteral("project"), value(QStringLiteral("project"))},
            {QStringLiteral("name"), value(QStringLiteral("name"))},
            {QStringLiteral("env"), text(QStringLiteral("env")).trimmed()},
            {QStringLiteral("model"),
             QString(text(QStringLiteral("model"))).remove(QLatin1Char('"'))},
            {QStringLiteral("data"),
             QString(text(QStringLiteral("data"))).remove(QLatin1Char('"'))},
            {QStringLiteral("device"), value(QStringLiteral("device"))},
            {QStringLiteral("dataset_ratio"),
             value(QStringLiteral("dataset_ratio")).toDouble() / 100.0},
            {QStringLiteral("pose_config"),
             value(QStringLiteral("pose_config"))}};
    // parse_string_to_digit_list returns None when no digits are found.
    QJsonValue classes;
    const QVector<int> digits =
            TrainingDataset::parseDigitList(text(QStringLiteral("classes")));
    if (!digits.isEmpty()) {
        QJsonArray array;
        for (int digit : digits) array.append(digit);
        classes = array;
    }
    QJsonObject train{
            {QStringLiteral("epochs"), value(QStringLiteral("epochs"))},
            {QStringLiteral("batch"), value(QStringLiteral("batch"))},
            {QStringLiteral("imgsz"), value(QStringLiteral("imgsz"))},
            {QStringLiteral("workers"), value(QStringLiteral("workers"))},
            {QStringLiteral("single_cls"), value(QStringLiteral("single_cls"))},
            {QStringLiteral("classes"), classes}};
    QJsonObject strategy{
            {QStringLiteral("time"), value(QStringLiteral("time"))},
            {QStringLiteral("patience"), value(QStringLiteral("patience"))},
            {QStringLiteral("close_mosaic"),
             value(QStringLiteral("close_mosaic"))},
            {QStringLiteral("optimizer"), value(QStringLiteral("optimizer"))},
            {QStringLiteral("cos_lr"), value(QStringLiteral("cos_lr"))},
            {QStringLiteral("amp"), value(QStringLiteral("amp"))},
            {QStringLiteral("multi_scale"),
             value(QStringLiteral("multi_scale"))}};
    QJsonObject learningRate{
            {QStringLiteral("lr0"), value(QStringLiteral("lr0"))},
            {QStringLiteral("lrf"), value(QStringLiteral("lrf"))},
            {QStringLiteral("momentum"), value(QStringLiteral("momentum"))},
            {QStringLiteral("weight_decay"),
             value(QStringLiteral("weight_decay"))}};
    QJsonObject warmup{{QStringLiteral("warmup_epochs"),
                        value(QStringLiteral("warmup_epochs"))},
                       {QStringLiteral("warmup_momentum"),
                        value(QStringLiteral("warmup_momentum"))},
                       {QStringLiteral("warmup_bias_lr"),
                        value(QStringLiteral("warmup_bias_lr"))}};
    QJsonObject augment{
            {QStringLiteral("hsv_h"), value(QStringLiteral("hsv_h"))},
            {QStringLiteral("hsv_s"), value(QStringLiteral("hsv_s"))},
            {QStringLiteral("hsv_v"), value(QStringLiteral("hsv_v"))},
            {QStringLiteral("degrees"), value(QStringLiteral("degrees"))},
            {QStringLiteral("translate"), value(QStringLiteral("translate"))},
            {QStringLiteral("scale"), value(QStringLiteral("scale"))},
            {QStringLiteral("shear"), value(QStringLiteral("shear"))},
            {QStringLiteral("perspective"),
             value(QStringLiteral("perspective"))}};
    QJsonObject regularization{
            {QStringLiteral("dropout"), value(QStringLiteral("dropout"))},
            {QStringLiteral("fraction"), value(QStringLiteral("fraction"))},
            {QStringLiteral("rect"), value(QStringLiteral("rect"))}};
    QJsonObject lossWeights{
            {QStringLiteral("box"), value(QStringLiteral("box"))},
            {QStringLiteral("cls"), value(QStringLiteral("cls"))},
            {QStringLiteral("dfl"), value(QStringLiteral("dfl"))},
            {QStringLiteral("pose"), value(QStringLiteral("pose"))},
            {QStringLiteral("kobj"), value(QStringLiteral("kobj"))}};
    QJsonObject checkpoint{
            {QStringLiteral("save_period"),
             value(QStringLiteral("save_period"))},
            {QStringLiteral("val"), value(QStringLiteral("val"))},
            {QStringLiteral("plots"), value(QStringLiteral("plots"))},
            {QStringLiteral("save"), value(QStringLiteral("save"))},
            {QStringLiteral("resume"), value(QStringLiteral("resume"))},
            {QStringLiteral("cache"), value(QStringLiteral("cache"))},
            {QStringLiteral("skip_empty_files"),
             value(QStringLiteral("skip_empty_files"))},
            {QStringLiteral("only_checked_files"),
             value(QStringLiteral("only_checked_files"))}};
    return QJsonObject{{QStringLiteral("basic"), basic},
                       {QStringLiteral("train"), train},
                       {QStringLiteral("strategy"), strategy},
                       {QStringLiteral("learning_rate"), learningRate},
                       {QStringLiteral("warmup"), warmup},
                       {QStringLiteral("augment"), augment},
                       {QStringLiteral("regularization"), regularization},
                       {QStringLiteral("loss_weights"), lossWeights},
                       {QStringLiteral("checkpoint"), checkpoint}};
}

void UltralyticsTrainDialog::loadConfigToUi(const QJsonObject& config) {
    const QStringList sections = {
            QStringLiteral("basic"),          QStringLiteral("train"),
            QStringLiteral("augment"),        QStringLiteral("strategy"),
            QStringLiteral("learning_rate"),  QStringLiteral("warmup"),
            QStringLiteral("regularization"), QStringLiteral("loss_weights"),
            QStringLiteral("checkpoint")};
    for (const QString& section : sections) {
        const QJsonObject values = config.value(section).toObject();
        for (auto it = values.begin(); it != values.end(); ++it) {
            const QString key = it.key();
            QWidget* widget = m_configWidgets.value(key);
            if (!widget) continue;
            const QJsonValue value = it.value();
            if (key == QLatin1String("dataset_ratio")) {
                auto* slider = qobject_cast<QSlider*>(widget);
                const double ratio = value.toDouble();
                if (ratio >= 0.0 && ratio <= 1.0) {
                    slider->setValue(int(ratio * 100));
                    m_datasetRatioLabel->setText(QString::number(ratio));
                } else {
                    slider->setValue(int(ratio));
                    m_datasetRatioLabel->setText(
                            QString::number(ratio / 100.0));
                }
            } else if (key == QLatin1String("device")) {
                auto* combo = qobject_cast<QComboBox*>(widget);
                const int index = combo->findText(value.toString());
                if (index >= 0) {
                    combo->setCurrentIndex(index);
                    onDeviceChanged(value.toString());
                }
            } else if (key == QLatin1String("pose_config")) {
                if (!value.toString().isEmpty())
                    qobject_cast<QLineEdit*>(widget)->setText(value.toString());
            } else {
                setWidgetValue(key, widget, value);
            }
        }
    }
    for (auto it = config.begin(); it != config.end(); ++it) {
        if (sections.contains(it.key())) continue;
        QWidget* widget = m_configWidgets.value(it.key());
        if (widget) setWidgetValue(it.key(), widget, it.value());
    }
    const QJsonObject basic = config.value(QStringLiteral("basic")).toObject();
    if (basic.contains(QStringLiteral("env")))
        configureTrainingEnvironment(
                basic.value(QStringLiteral("env")).toString());
}

void UltralyticsTrainDialog::loadDefaultConfig() {
    loadConfigToUi(loadSettingsConfig(
            TrainingDataset::settingsConfigPath(m_workDirectory)));
}

void UltralyticsTrainDialog::saveCurrentConfig() {
    const QString path = TrainingDataset::settingsConfigPath(m_workDirectory);
    if (saveSettingsConfig(path, getCurrentConfig())) {
        QMessageBox::information(
                this, tr("Success"),
                tr("Configuration saved successfully to %1").arg(path));
    } else {
        QMessageBox::warning(this, tr("Error"),
                             tr("Failed to save config: %1").arg(path));
    }
}

void UltralyticsTrainDialog::importConfig() {
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Import Config"), QString(),
            tr("JSON Files (*.json);;All Files (*)"));
    if (path.isEmpty()) return;
    const QJsonObject config = loadSettingsConfig(path);
    if (!config.isEmpty()) {
        loadConfigToUi(config);
        QMessageBox::information(this, tr("Success"),
                                 tr("Config imported successfully"));
    } else {
        QMessageBox::warning(this, tr("Error"), tr("Failed to import config"));
    }
}

bool UltralyticsTrainDialog::usesExistingDataset(const QString& dataPath,
                                                 QString* error) const {
    if (m_selectedTask == QLatin1String("Classify") &&
        QFileInfo(dataPath).isDir())
        return true;
    QString resolveError;
    if (!TrainingDataset::resolvePreparedDataset(
                 dataPath, TrainingDataset::datasetsDir(m_workDirectory),
                 &resolveError)
                 .isEmpty())
        return true;
    if (TrainingDataset::dataFileDeclaresDataset(dataPath) && error)
        *error = resolveError;
    return false;
}

void UltralyticsTrainDialog::startTraining() {
    if (m_trainingStatus == QLatin1String("training")) {
        QMessageBox::warning(
                this, tr("Training in Progress"),
                tr("Training is currently in progress. Please stop the "
                   "training first if you need to reconfigure."));
        return;
    }
    const QJsonObject config = getCurrentConfig();
    const QJsonObject basic = config.value(QStringLiteral("basic")).toObject();
    configureTrainingEnvironment(basic.value(QStringLiteral("env")).toString());
    if (!m_environmentReady) {
        QMessageBox::warning(
                this, tr("Environment Error"),
                m_environmentError.isEmpty()
                        ? tr("Training environment detection is still in "
                             "progress")
                        : m_environmentError);
        return;
    }

    const QString dataPath =
            basic.value(QStringLiteral("data")).toString().trimmed();
    QString datasetError;
    const bool existingDataset = usesExistingDataset(dataPath, &datasetError);
    if (!datasetError.isEmpty()) {
        QMessageBox::warning(this, tr("Validation Error"), datasetError);
        appendTrainingLog(
                QStringLiteral("Validation Error: %1").arg(datasetError));
        return;
    }
    const bool classifyDir = m_selectedTask == QLatin1String("Classify") &&
                             QFileInfo(dataPath).isDir();
    if (!classifyDir) {
        const TrainingDataset::DataFileValidation validation =
                TrainingDataset::validateDataFile(dataPath);
        if (!validation.valid) {
            QMessageBox::warning(this, tr("Validation Error"),
                                 validation.error);
            appendTrainingLog(QStringLiteral("Validation Error: %1")
                                      .arg(validation.error));
            return;
        }
        m_names = validation.classNames;
    }
    if (m_images.isEmpty() && !existingDataset) {
        QString message =
                tr("When no images are loaded, the data file must reference "
                   "existing train and val directories.");
        QString datasetError;
        TrainingDataset::resolvePreparedDataset(
                dataPath, TrainingDataset::datasetsDir(m_workDirectory),
                &datasetError);
        if (!datasetError.isEmpty())
            message += QLatin1Char('\n') + datasetError;
        QMessageBox::warning(this, tr("Validation Error"), message);
        appendTrainingLog(QStringLiteral("Validation Error: %1").arg(message));
        return;
    }

    // prepare_training_data_directory writability probe.
    QDir dataDir(m_dataDirectory);
    if (!dataDir.exists() && !QDir().mkpath(m_dataDirectory)) {
        QMessageBox::warning(this, tr("Training Directory Error"),
                             tr("Training data directory is not writable: %1")
                                     .arg(m_dataDirectory));
        return;
    }

    const TrainingDataset::BasicConfigValidation validation =
            TrainingDataset::validateBasicConfig(basic);
    // A resumed run owns its existing checkpoint and output directory. The
    // retraining/export branch below can delete that checkpoint before the
    // external worker has a chance to restore its optimizer and epoch.
    if (validation.status ==
                TrainingDataset::BasicConfigValidation::DirectoryExists &&
        !config.value(QStringLiteral("checkpoint"))
                 .toObject()
                 .value(QStringLiteral("resume"))
                 .toBool()) {
        const QString projectDir = validation.message;
        const QString bestModel =
                QDir(projectDir).filePath(QStringLiteral("weights/best.pt"));
        if (QFileInfo::exists(bestModel)) {
            const auto reply = QMessageBox::question(
                    this, tr("Existing Model Detected"),
                    tr("A trained model already exists at this location.\n\n"
                       "Do you want to:\n"
                       "Yes - Export the existing model directly\n"
                       "No - Continue to retrain (will overwrite)"),
                    QMessageBox::Yes | QMessageBox::No, QMessageBox::Yes);
            if (reply == QMessageBox::Yes) {
                m_currentProjectPath = projectDir;
                m_loadedExistingModel = true;
                m_trainingStatus = QStringLiteral("completed");
                saveSettingsConfig(
                        TrainingDataset::settingsConfigPath(m_workDirectory),
                        config);
                goToTab(2);
                updateTrainingStatusDisplay();
                m_startTrainingButton->setVisible(false);
                m_exportButton->setVisible(true);
                m_previousButton->setVisible(true);
                if (!loadLatestTrainingLog())
                    appendTrainingLog(
                            QStringLiteral("Loaded existing model from: %1")
                                    .arg(bestModel));
                QTimer::singleShot(
                        0, this, &UltralyticsTrainDialog::updateTrainingImages);
                return;
            }
        }
        const auto reply = QMessageBox::question(
                this, tr("Directory Exists"),
                tr("Project directory already exists! Do you want to "
                   "overwrite it?\nIf not, please manually modify the "
                   "`Name` field value."),
                QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (reply == QMessageBox::Yes) {
            if (QDir(projectDir).removeRecursively()) {
                appendTrainingLog(
                        QStringLiteral("Removed existing directory: %1")
                                .arg(projectDir));
            } else {
                appendTrainingLog(
                        QStringLiteral("Failed to remove directory: %1")
                                .arg(projectDir));
                return;
            }
        } else {
            return;
        }
    } else if (validation.status ==
               TrainingDataset::BasicConfigValidation::Invalid) {
        QMessageBox::warning(this, tr("Validation Error"), validation.message);
        appendTrainingLog(
                QStringLiteral("Validation Error: %1").arg(validation.message));
        return;
    }

    if (m_selectedTask.isEmpty()) {
        QMessageBox::warning(this, tr("Error"),
                             tr("Please select a task type first"));
        return;
    }
    if (m_selectedTask.compare(QLatin1String("pose"), Qt::CaseInsensitive) ==
        0) {
        const QString poseConfig =
                basic.value(QStringLiteral("pose_config")).toString();
        if (poseConfig.isEmpty() || !QFileInfo::exists(poseConfig)) {
            QMessageBox::warning(
                    this, tr("Error"),
                    tr("Please select a valid pose configuration file for "
                       "pose detection tasks"));
            return;
        }
    }

    if (m_trainingStatus == QLatin1String("completed") ||
        m_trainingStatus == QLatin1String("error")) {
        const auto reply = QMessageBox::question(
                this, tr("Reset Training"),
                tr("Training traces detected. Do you want to reset the "
                   "training tab?"),
                QMessageBox::Yes | QMessageBox::No, QMessageBox::Yes);
        if (reply == QMessageBox::Yes) resetTrainTab();
    } else if (m_trainingStatus == QLatin1String("stop")) {
        m_startTrainingButton->setVisible(true);
    }

    saveSettingsConfig(TrainingDataset::settingsConfigPath(m_workDirectory),
                       config);
    goToTab(2);
}

// ---------------------------------------------------------------------------
// Train tab
// ---------------------------------------------------------------------------

void UltralyticsTrainDialog::initTrainTab() {
    auto* layout = new QVBoxLayout(m_tabs->widget(2));
    auto* scrollArea = new QScrollArea;
    scrollArea->setWidgetResizable(true);
    auto* scrollWidget = new QWidget;
    auto* scrollLayout = new QVBoxLayout(scrollWidget);

    // Training Status
    auto* statusGroup = new QGroupBox(tr("Training Status"));
    auto* statusLayout = new QVBoxLayout(statusGroup);
    m_statusLabel = new QLabel(tr("Ready to train"));
    m_statusLabel->setStyleSheet(QStringLiteral(
            "font-size: 14px; font-weight: bold; color: #6c757d;"));
    statusLayout->addWidget(m_statusLabel);
    auto* progressRow = new QHBoxLayout;
    progressRow->addWidget(new QLabel(tr("Progress:")));
    m_progressBar = new QProgressBar;
    m_progressBar->setRange(0, 100);
    m_progressBar->setValue(0);
    m_progressBar->setFormat(QStringLiteral("0/0"));
    progressRow->addWidget(m_progressBar);
    statusLayout->addLayout(progressRow);
    scrollLayout->addWidget(statusGroup);

    // Training Logs with the floating copy/clear actions.
    auto* logsGroup = new QGroupBox(tr("Training Logs"));
    auto* logsLayout = new QVBoxLayout(logsGroup);
    m_logContainer = new QWidget;
    auto* containerLayout = new QVBoxLayout(m_logContainer);
    containerLayout->setContentsMargins(0, 0, 0, 0);
    m_logDisplay = new QTextEdit;
    m_logDisplay->setReadOnly(true);
    m_logDisplay->setMinimumHeight(250);
    m_logDisplay->setStyleSheet(QStringLiteral(
            "QTextEdit { font-family: 'Consolas', 'Monaco', 'Courier New', "
            "monospace; font-size: 11px; padding: 8px; }"));
    containerLayout->addWidget(m_logDisplay);
    m_logActions = new QWidget(m_logContainer);
    m_logActions->setObjectName(QStringLiteral("trainingLogActions"));
    auto* actionLayout = new QHBoxLayout(m_logActions);
    actionLayout->setContentsMargins(0, 0, 0, 0);
    actionLayout->setSpacing(6);
    m_copyLogsButton = new QPushButton;
    auto* clearLogsButton = new QPushButton;
    if (m_window) {
        m_copyLogsButton->setIcon(m_window->newIcon(QStringLiteral("copy")));
        clearLogsButton->setIcon(m_window->newIcon(QStringLiteral("trash")));
    }
    for (QPushButton* button : {m_copyLogsButton, clearLogsButton}) {
        button->setIconSize(QSize(16, 16));
        button->setFixedSize(20, 20);
        button->setStyleSheet(QStringLiteral(
                "QPushButton { border: none; background: transparent; }"));
        actionLayout->addWidget(button);
    }
    m_copyLogsButton->setToolTip(tr("Copy"));
    clearLogsButton->setToolTip(tr("Clear"));
    connect(m_copyLogsButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::copyTrainingLogs);
    connect(clearLogsButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::clearTrainingLogs);
    m_logActions->setVisible(false);
    m_logContainer->installEventFilter(this);
    logsLayout->addWidget(m_logContainer);
    scrollLayout->addWidget(logsGroup, 1);

    // Training Images
    auto* imagesGroup = new QGroupBox(tr("Training Images"));
    auto* imagesLayout = new QVBoxLayout(imagesGroup);
    imagesLayout->setContentsMargins(5, 5, 5, 5);
    m_imagesWidget = new QWidget;
    m_imagesRowLayout = new QHBoxLayout(m_imagesWidget);
    m_imagesRowLayout->setSpacing(10);
    m_imagesRowLayout->setContentsMargins(0, 0, 0, 0);
    m_imagesScrollArea = new QScrollArea;
    m_imagesScrollArea->setFrameShape(QFrame::NoFrame);
    m_imagesScrollArea->setWidgetResizable(true);
    m_imagesScrollArea->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    m_imagesScrollArea->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    m_imagesScrollArea->setWidget(m_imagesWidget);
    m_imagesScrollArea->installEventFilter(this);
    m_imagesScrollArea->viewport()->installEventFilter(this);
    setImageSlotCount(6);
    imagesLayout->addWidget(m_imagesScrollArea, 1);
    scrollLayout->addWidget(imagesGroup);

    scrollLayout->addStretch();
    scrollArea->setWidget(scrollWidget);
    layout->addWidget(scrollArea);

    auto* actions = new QHBoxLayout;
    m_openDirButton = new QPushButton(tr("Open Directory"));
    connect(m_openDirButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::openTrainingDirectory);
    actions->addWidget(m_openDirButton);
    actions->addStretch();
    m_stopTrainingButton = new QPushButton(tr("Stop Training"));
    connect(m_stopTrainingButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::stopTraining);
    m_stopTrainingButton->setVisible(false);
    actions->addWidget(m_stopTrainingButton);
    m_previousButton = new QPushButton(tr("Previous"));
    connect(m_previousButton, &QPushButton::clicked, this,
            [this]() { goToTab(1); });
    actions->addWidget(m_previousButton);
    m_startTrainingButton = new QPushButton(tr("Start Training"));
    connect(m_startTrainingButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::startTrainingFromTrainTab);
    m_startTrainingButton->setEnabled(m_environmentReady);
    actions->addWidget(m_startTrainingButton);
    m_exportButton = new QPushButton(tr("Export"));
    connect(m_exportButton, &QPushButton::clicked, this,
            &UltralyticsTrainDialog::onExportButtonClicked);
    m_exportButton->setVisible(false);
    actions->addWidget(m_exportButton);
    layout->addLayout(actions);
}

void UltralyticsTrainDialog::updateTrainingStatusDisplay() {
    m_statusLabel->setText(
            tr(statusText(m_trainingStatus).toUtf8().constData()));
    m_statusLabel->setStyleSheet(
            QStringLiteral("font-size: 14px; font-weight: bold; color: %1;")
                    .arg(statusColor(m_trainingStatus)));
}

void UltralyticsTrainDialog::updateTrainingProgress() {
    if (m_currentProjectPath.isEmpty()) return;
    QFile results(
            QDir(m_currentProjectPath).filePath(QStringLiteral("results.csv")));
    if (!results.open(QIODevice::ReadOnly | QIODevice::Text)) return;
    int rows = 0;
    while (!results.atEnd()) {
        results.readLine();
        ++rows;
    }
    if (rows > 1 && m_totalEpochs > 0) {
        m_currentEpochs = rows - 1;
        const int progress = qMin(100, m_currentEpochs * 100 / m_totalEpochs);
        m_progressBar->setValue(progress);
        m_progressBar->setFormat(QStringLiteral("%1/%2")
                                         .arg(m_currentEpochs)
                                         .arg(m_totalEpochs));
    }
}

void UltralyticsTrainDialog::updateTrainingImages() {
    if (m_currentProjectPath.isEmpty()) return;
    QDir dir(m_currentProjectPath);
    auto findByPatterns = [&dir](const QStringList& patterns, int maxCount) {
        QStringList found;
        for (const QString& pattern : patterns) {
            const QStringList matches =
                    dir.entryList({pattern}, QDir::Files, QDir::Name);
            for (const QString& match : matches) found << dir.filePath(match);
            if (found.size() >= maxCount) break;
        }
        return found.mid(0, maxCount);
    };
    QStringList allImages =
            findByPatterns({QStringLiteral("train_batch*.jpg")}, 3);
    const QStringList secondPatterns =
            m_selectedTask == QLatin1String("Classify")
                    ? QStringList{QStringLiteral("val_batch0_labels.jpg"),
                                  QStringLiteral("val_batch0_pred.jpg"),
                                  QStringLiteral("results.png")}
                    : QStringList{QStringLiteral("*PR_curve.png"),
                                  QStringLiteral("*F1_curve.png"),
                                  QStringLiteral("results.png")};
    allImages += findByPatterns(secondPatterns, 3);
    const QStringList selected = allImages;
    const QStringList extensions = {
            QStringLiteral("bmp"), QStringLiteral("jpeg"),
            QStringLiteral("jpg"), QStringLiteral("png"),
            QStringLiteral("webp")};
    const QFileInfoList entries = dir.entryInfoList(QDir::Files, QDir::Name);
    for (const QFileInfo& info : entries) {
        const QString path = info.absoluteFilePath();
        if (extensions.contains(info.suffix().toLower()) &&
            !selected.contains(path))
            allImages << path;
    }

    setImageSlotCount(qMax(6, allImages.size()));
    for (int i = 0; i < m_imageLabels.size(); ++i) {
        QLabel* label = m_imageLabels[i];
        QPixmap pixmap;
        if (i < allImages.size()) pixmap.load(allImages[i]);
        if (!pixmap.isNull()) {
            label->setPixmap(pixmap.scaled(150, 150, Qt::KeepAspectRatio,
                                           Qt::SmoothTransformation));
            label->setText(QString());
            label->setToolTip(QFileInfo(allImages[i]).fileName());
            m_imagePaths[i] = allImages[i];
        } else {
            label->clear();
            label->setText(tr("No image"));
            label->setToolTip(QString());
            m_imagePaths[i].clear();
        }
    }
}

void UltralyticsTrainDialog::setImageSlotCount(int count) {
    while (m_imageLabels.size() < count) {
        auto* label = new QLabel;
        label->setFixedHeight(150);
        label->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
        label->setFrameShape(QFrame::Box);
        label->setLineWidth(1);
        label->setAutoFillBackground(true);
        QPalette palette = label->palette();
        palette.setColor(QPalette::Window,
                         palette.color(QPalette::AlternateBase));
        label->setPalette(palette);
        label->setAlignment(Qt::AlignCenter);
        label->setText(tr("No image"));
        label->setScaledContents(false);
        label->installEventFilter(this);
        m_imageLabels.append(label);
        m_imagePaths.append(QString());
        m_imagesRowLayout->addWidget(label);
    }
    while (m_imageLabels.size() > count) {
        QLabel* label = m_imageLabels.takeLast();
        m_imagePaths.removeLast();
        m_imagesRowLayout->removeWidget(label);
        label->deleteLater();
    }
    updateImageLayout();
}

void UltralyticsTrainDialog::updateImageLayout() {
    if (!m_imagesScrollArea || !m_imagesWidget) return;
    const int viewportWidth = m_imagesScrollArea->viewport()->width();
    const int spacing = m_imagesRowLayout->spacing();
    const int cardWidth = qMax(150, (viewportWidth - spacing * 5) / 6);
    for (QLabel* label : m_imageLabels) label->setFixedWidth(cardWidth);
    const int contentWidth = cardWidth * m_imageLabels.size() +
                             spacing * qMax(0, m_imageLabels.size() - 1);
    m_imagesWidget->setMinimumWidth(contentWidth);
    m_imagesScrollArea->setFixedHeight(contentWidth > viewportWidth ? 162
                                                                    : 150);
}

void UltralyticsTrainDialog::appendTrainingLog(const QString& text) {
    if (m_logDisplay) m_logDisplay->append(cleanAnsiCodes(text).trimmed());
}

void UltralyticsTrainDialog::clearTrainingLogs() {
    if (!m_logDisplay) return;
    const auto reply = QMessageBox::question(
            this, tr("Clear Logs"),
            tr("Are you sure you want to clear all training logs?"),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
    if (reply == QMessageBox::Yes) m_logDisplay->clear();
}

void UltralyticsTrainDialog::copyTrainingLogs() {
    if (!m_logDisplay) return;
    const QString text = m_logDisplay->toPlainText();
    if (text.isEmpty()) return;
    QApplication::clipboard()->setText(text);
    if (m_window) {
        m_copyLogsButton->setIcon(m_window->newIcon(QStringLiteral("check")));
        QTimer::singleShot(1000, this, [this]() {
            if (m_window)
                m_copyLogsButton->setIcon(
                        m_window->newIcon(QStringLiteral("copy")));
        });
    }
}

void UltralyticsTrainDialog::openTrainingDirectory() {
    if (!m_currentProjectPath.isEmpty() &&
        QFileInfo::exists(m_currentProjectPath)) {
        if (!QDesktopServices::openUrl(
                    QUrl::fromLocalFile(m_currentProjectPath))) {
            appendTrainingLog(QStringLiteral("Failed to open directory: %1")
                                      .arg(m_currentProjectPath));
            QMessageBox::information(this, tr("Info"),
                                     QStringLiteral("Directory path: %1")
                                             .arg(m_currentProjectPath));
        }
    } else {
        QMessageBox::information(this, tr("Info"),
                                 tr("No training directory available"));
    }
}

void UltralyticsTrainDialog::stopTraining() {
    const auto reply = QMessageBox::question(
            this, tr("Confirm Stop"),
            tr("Are you sure you want to stop the training?"),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
    if (reply != QMessageBox::Yes) return;
    if (m_trainWorker->isRunning()) {
        m_trainWorker->stop();
        appendTrainingLog(tr("Stopping training..."));
    } else {
        appendTrainingLog(tr("Cancel to stop training"));
    }
}

QJsonObject UltralyticsTrainDialog::getTrainingArgs(const QJsonObject& config,
                                                    QString* error) {
    const QJsonObject basic = config.value(QStringLiteral("basic")).toObject();
    const QJsonObject checkpoint =
            config.value(QStringLiteral("checkpoint")).toObject();
    QString dataPath = basic.value(QStringLiteral("data")).toString();
    const QString datasetsDirectory =
            TrainingDataset::datasetsDir(m_workDirectory);
    QString resolveError;
    if (!usesExistingDataset(dataPath, &resolveError)) {
        if (!resolveError.isEmpty()) {
            *error = resolveError;
            return {};
        }
        TrainingDataset::DatasetRequest request;
        request.images = m_images;
        request.taskType = m_selectedTask;
        request.ratio = basic.value(QStringLiteral("dataset_ratio")).toDouble();
        request.dataFile = dataPath;
        request.outputDir = m_outputDir;
        request.poseConfigFile =
                basic.value(QStringLiteral("pose_config")).toString();
        request.skipEmptyFiles =
                checkpoint.value(QStringLiteral("skip_empty_files")).toBool();
        request.onlyCheckedFiles =
                checkpoint.value(QStringLiteral("only_checked_files")).toBool();
        request.datasetsDirectory = datasetsDirectory;
        const QString datasetDir =
                TrainingDataset::createYoloDataset(request, error);
        if (datasetDir.isEmpty()) return {};
        appendTrainingLog(
                QStringLiteral("Created dataset: %1").arg(datasetDir));
        dataPath = m_selectedTask == QLatin1String("Classify")
                           ? datasetDir
                           : QDir(datasetDir)
                                     .filePath(QStringLiteral("data.yaml"));
    } else if (m_selectedTask != QLatin1String("Classify")) {
        const QString resolved = TrainingDataset::resolvePreparedDataset(
                dataPath, datasetsDirectory, &resolveError);
        if (resolved.isEmpty()) {
            *error = resolveError;
            return {};
        }
        dataPath = resolved;
    }

    QJsonValue device = basic.value(QStringLiteral("device"));
    if (device.toString() == QLatin1String("cuda") && m_cudaLayout) {
        QJsonArray selectedGpus;
        for (int i = 0; i < m_cudaLayout->count(); ++i) {
            auto* checkbox =
                    qobject_cast<QCheckBox*>(m_cudaLayout->itemAt(i)->widget());
            if (checkbox && checkbox->isChecked())
                selectedGpus.append(checkbox->property("gpu_index").toInt());
        }
        device = selectedGpus.isEmpty() ? QJsonValue(QStringLiteral("cpu"))
                                        : QJsonValue(selectedGpus);
    }

    QJsonObject args{
            {QStringLiteral("data"), dataPath},
            {QStringLiteral("model"), basic.value(QStringLiteral("model"))},
            {QStringLiteral("project"), basic.value(QStringLiteral("project"))},
            {QStringLiteral("name"), basic.value(QStringLiteral("name"))},
            {QStringLiteral("device"), device}};
    const QStringList sections = {
            QStringLiteral("train"),         QStringLiteral("strategy"),
            QStringLiteral("learning_rate"), QStringLiteral("warmup"),
            QStringLiteral("augment"),       QStringLiteral("regularization"),
            QStringLiteral("loss_weights"),  QStringLiteral("checkpoint")};
    for (const QString& section : sections) {
        const QJsonObject values = config.value(section).toObject();
        for (auto it = values.begin(); it != values.end(); ++it) {
            // X-AnyLabeling-only knobs are not ultralytics arguments.
            if (it.key() == QLatin1String("skip_empty_files") ||
                it.key() == QLatin1String("only_checked_files"))
                continue;
            args.insert(it.key(), it.value());
        }
    }
    m_totalEpochs = args.value(QStringLiteral("epochs")).toInt(100);

    // Log the equivalent yolo CLI command (Python-style value rendering).
    auto render = [](const QJsonValue& value) -> QString {
        if (value.isBool())
            return value.toBool() ? QStringLiteral("True")
                                  : QStringLiteral("False");
        if (value.isArray()) {
            QStringList parts;
            for (const QJsonValue& entry : value.toArray())
                parts << QString::number(entry.toDouble());
            return QLatin1Char('[') + parts.join(QStringLiteral(", ")) +
                   QLatin1Char(']');
        }
        if (value.isDouble()) return QString::number(value.toDouble());
        if (value.isNull()) return QStringLiteral("None");
        return value.toString();
    };
    QStringList command{QStringLiteral("yolo"), m_selectedTask.toLower(),
                        QStringLiteral("train")};
    for (auto it = args.begin(); it != args.end(); ++it)
        command << QStringLiteral("%1=%2").arg(it.key(), render(it.value()));
    appendTrainingLog(QStringLiteral("Training command: %1")
                              .arg(command.join(QLatin1Char(' '))));
    return args;
}

void UltralyticsTrainDialog::startTrainingFromTrainTab() {
    if (!m_environmentReady) {
        QMessageBox::warning(
                this, tr("Environment Error"),
                m_environmentError.isEmpty()
                        ? tr("Training environment detection is still in "
                             "progress")
                        : m_environmentError);
        return;
    }
    const QJsonObject config = getCurrentConfig();
    const QJsonObject basic = config.value(QStringLiteral("basic")).toObject();
    m_currentProjectPath =
            QDir(basic.value(QStringLiteral("project")).toString())
                    .filePath(basic.value(QStringLiteral("name")).toString());

    const QString dataPath = basic.value(QStringLiteral("data")).toString();
    if (usesExistingDataset(dataPath)) {
        appendTrainingLog(
                QStringLiteral("Using custom dataset: %1").arg(dataPath));
    } else {
        appendTrainingLog(
                tr("Using workspace snapshot: %1 images").arg(m_images.size()));
        appendTrainingLog(
                tr("Changes made during training will be used in the next "
                   "run."));
    }
    appendTrainingLog(tr("Preparing training..."));
    QString error;
    const QJsonObject args = getTrainingArgs(config, &error);
    if (!error.isEmpty()) {
        const QString message =
                QStringLiteral("Failed to start training: %1").arg(error);
        appendTrainingLog(QStringLiteral("ERROR: %1").arg(message));
        QMessageBox::critical(this, tr("Training Error"), message);
        return;
    }
    const QJsonObject paths{
            {QStringLiteral("weights_directory"),
             QDir(m_dataDirectory).filePath(QStringLiteral("weights"))},
            {QStringLiteral("data_directory"), m_dataDirectory}};
    if (!m_trainWorker->start(args, paths, &error)) {
        appendTrainingLog(
                QStringLiteral("Failed to start training: %1").arg(error));
        QMessageBox::critical(this, tr("Training Error"), error);
    }
}

void UltralyticsTrainDialog::resetTrainTab() {
    m_trainingStatus = QStringLiteral("idle");
    m_currentProjectPath.clear();
    m_currentEpochs = 0;
    m_progressBar->setValue(0);
    m_progressBar->setFormat(QStringLiteral("0/0"));
    updateTrainingStatusDisplay();
    if (m_logDisplay) m_logDisplay->clear();
    setImageSlotCount(6);
    for (int i = 0; i < m_imageLabels.size(); ++i) {
        m_imageLabels[i]->clear();
        m_imageLabels[i]->setText(tr("No image"));
        m_imageLabels[i]->setToolTip(QString());
        m_imagePaths[i].clear();
    }
    m_previousButton->setVisible(true);
    m_startTrainingButton->setVisible(true);
    resetExportButton();
    m_exportButton->setVisible(false);
    m_stopTrainingButton->setVisible(false);
}

void UltralyticsTrainDialog::onTrainingEvent(const QString& type,
                                             const QJsonObject& data) {
    if (type == QLatin1String("training_started")) {
        m_loadedExistingModel = false;
        m_trainingStatus = QStringLiteral("training");
        m_totalEpochs = data.value(QStringLiteral("total_epochs")).toInt();
        m_currentEpochs = 0;
        m_progressBar->setValue(0);
        m_progressBar->setFormat(QStringLiteral("0/%1").arg(m_totalEpochs));
        updateTrainingStatusDisplay();
        m_startTrainingButton->setVisible(false);
        m_stopTrainingButton->setVisible(true);
        m_exportButton->setVisible(false);
        m_previousButton->setVisible(false);
        m_progressTimer.start(1000);
        m_imageTimer.start(5000);
        appendTrainingLog(tr("Training is about to start..."));
    } else if (type == QLatin1String("training_completed")) {
        m_trainingStatus = QStringLiteral("completed");
        updateTrainingStatusDisplay();
        m_stopTrainingButton->setVisible(false);
        m_startTrainingButton->setVisible(false);
        m_previousButton->setVisible(true);
        m_exportButton->setVisible(true);
        m_progressTimer.stop();
        m_imageTimer.stop();
        updateTrainingProgress();
        updateTrainingImages();
        appendTrainingLog(tr("Training completed successfully!"));
    } else if (type == QLatin1String("training_error")) {
        m_trainingStatus = QStringLiteral("error");
        updateTrainingStatusDisplay();
        m_startTrainingButton->setVisible(false);
        m_previousButton->setVisible(true);
        m_stopTrainingButton->setVisible(false);
        m_exportButton->setVisible(false);
        m_progressTimer.stop();
        m_imageTimer.stop();
        appendTrainingLog(
                QStringLiteral("ERROR: %1")
                        .arg(data.value(QStringLiteral("error"))
                                     .toString(QStringLiteral("Unknown error "
                                                              "occurred"))));
    } else if (type == QLatin1String("training_stopped")) {
        m_trainingStatus = QStringLiteral("stop");
        updateTrainingStatusDisplay();
        m_startTrainingButton->setVisible(false);
        m_previousButton->setVisible(true);
        m_stopTrainingButton->setVisible(false);
        m_exportButton->setVisible(false);
        m_progressTimer.stop();
        m_imageTimer.stop();
        appendTrainingLog(tr("Training stopped by user"));
    } else if (type == QLatin1String("training_log")) {
        const QString message =
                data.value(QStringLiteral("message")).toString();
        if (!message.isEmpty()) appendTrainingLog(message);
    }
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

void UltralyticsTrainDialog::onExportButtonClicked() {
    if (m_exportWorker->isRunning()) {
        stopExport();
        return;
    }
    startExport();
}

void UltralyticsTrainDialog::startExport() {
    if (m_currentProjectPath.isEmpty()) {
        QMessageBox::warning(this, tr("Error"),
                             tr("No training project available for export"));
        return;
    }
    const QString weightsPath =
            QDir(m_currentProjectPath)
                    .filePath(QStringLiteral("weights/best.pt"));
    if (!m_externalEnvironment && !QFileInfo::exists(weightsPath)) {
        QMessageBox::warning(
                this, tr("Model Not Found"),
                tr("Model weights not found at: %1").arg(weightsPath));
        return;
    }

    // args.yaml records the model/task actually trained (upstream
    // load_yaml_config); fall back to the current UI configuration.
    QString trainedModel;
    QString trainedTask;
    QFile argsFile(
            QDir(m_currentProjectPath).filePath(QStringLiteral("args.yaml")));
    if (argsFile.open(QIODevice::ReadOnly | QIODevice::Text)) {
        QByteArray content = argsFile.readAll();
        if (content.startsWith("\xef\xbb\xbf")) content.remove(0, 3);
        const AnnotationYamlResult parsed =
                parseAnnotationYaml(QString::fromUtf8(content));
        if (parsed.error.isEmpty() &&
            parsed.root.type == AnnotationYamlNode::Mapping) {
            for (const auto& entry : parsed.root.mapping) {
                if (entry.first == QLatin1String("model"))
                    trainedModel = entry.second.scalar;
                else if (entry.first == QLatin1String("task"))
                    trainedTask = entry.second.scalar;
            }
        }
    }
    const QJsonObject basic =
            getCurrentConfig().value(QStringLiteral("basic")).toObject();
    if (trainedModel.isEmpty())
        trainedModel = basic.value(QStringLiteral("model")).toString();
    if (trainedTask.isEmpty()) trainedTask = m_selectedTask.toLower();
    const QString modelName = trainedModel.toLower();
    const bool supportsEnd2end = trainedTask != QLatin1String("classify") &&
                                 (modelName.contains(QLatin1String("yolo26")) ||
                                  modelName.contains(QLatin1String("yolov10")));

    auto* dialog = new ExportFormatDialog(this, supportsEnd2end);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    connect(dialog, &ExportFormatDialog::exportRequested, this,
            &UltralyticsTrainDialog::startSelectedExport);
    connect(dialog, &ExportFormatDialog::stopRequested, this,
            &UltralyticsTrainDialog::stopExport);
    m_exportDialog = dialog;
    dialog->exec();
    m_exportDialog.clear();
}

void UltralyticsTrainDialog::startSelectedExport(const QString& format) {
    QJsonObject args{{QStringLiteral("format"), format}};
    if (format == QLatin1String("torchscript") ||
        format == QLatin1String("onnx") || format == QLatin1String("engine")) {
        const QJsonObject basic =
                getCurrentConfig().value(QStringLiteral("basic")).toObject();
        QJsonValue device = basic.value(QStringLiteral("device"));
        if (device.toString() == QLatin1String("cuda") && m_cudaLayout) {
            for (int i = 0; i < m_cudaLayout->count(); ++i) {
                auto* checkbox = qobject_cast<QCheckBox*>(
                        m_cudaLayout->itemAt(i)->widget());
                if (checkbox && checkbox->isChecked()) {
                    device = checkbox->property("gpu_index").toInt();
                    break;
                }
            }
        }
        args.insert(QStringLiteral("device"), device);
    }
    if (m_exportDialog) {
        const QJsonValue end2end = m_exportDialog->selectedEnd2end();
        if (!end2end.isNull()) args.insert(QStringLiteral("end2end"), end2end);
    }
    const QJsonObject paths{
            {QStringLiteral("weights_path"),
             QDir(m_currentProjectPath)
                     .filePath(QStringLiteral("weights/best.pt"))},
            {QStringLiteral("data_directory"), m_dataDirectory}};
    QString error;
    if (m_exportWorker->start(args, paths, &error)) {
        if (m_exportDialog) m_exportDialog->setExporting(m_externalEnvironment);
        return;
    }
    QMessageBox::critical(this, tr("Export Error"), error);
    appendTrainingLog(QStringLiteral("Failed to start export: %1").arg(error));
}

void UltralyticsTrainDialog::stopExport() {
    const auto reply = QMessageBox::question(
            this, tr("Confirm Stop"),
            tr("Are you sure you want to stop the export?"),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
    if (reply != QMessageBox::Yes) return;
    if (m_exportWorker->isRunning()) {
        m_exportWorker->stop();
    } else {
        appendTrainingLog(tr("No export is in progress"));
        // Upstream 53a902db: a stop that lands after the worker already
        // ended still recovers a dialog left in its stop/exporting state.
        if (m_exportDialog &&
            (m_exportDialog->actionState() == QLatin1String("stop") ||
             m_exportDialog->actionState() == QLatin1String("exporting")))
            m_exportDialog->resetExport();
        resetExportButton();
    }
}

void UltralyticsTrainDialog::resetExportButton() {
    m_exportButton->setText(tr("Export"));
    m_exportButton->setEnabled(true);
}

void UltralyticsTrainDialog::onExportEvent(const QString& type,
                                           const QJsonObject& data) {
    if (type == QLatin1String("export_started")) {
        appendTrainingLog(tr("Export started..."));
        if (m_exportDialog) m_exportDialog->setExporting(m_externalEnvironment);
        if (m_externalEnvironment) {
            m_exportButton->setText(tr("Stop Export"));
            m_exportButton->setEnabled(true);
        } else {
            m_exportButton->setEnabled(false);
        }
    } else if (type == QLatin1String("export_completed")) {
        const QString exportedPath =
                data.value(QStringLiteral("exported_path")).toString();
        const QString format = data.value(QStringLiteral("format"))
                                       .toString(QStringLiteral("onnx"));
        appendTrainingLog(tr("Export completed successfully! File saved "
                             "to: %1")
                                  .arg(exportedPath));
        // The C++ host has no ONNX auto-labeling consumer, so every
        // format (ONNX included) reports completion the same way.
        QMessageBox::information(
                this, tr("Export Successful"),
                tr("Model successfully exported to %1 format:\n%2")
                        .arg(format.toUpper(), exportedPath));
        if (m_exportDialog) m_exportDialog->accept();
        resetExportButton();
    } else if (type == QLatin1String("export_error")) {
        const QString error =
                data.value(QStringLiteral("error"))
                        .toString(QStringLiteral("Unknown error occurred"));
        appendTrainingLog(QStringLiteral("ERROR: %1").arg(error));
        QMessageBox::warning(this, tr("Export Error"), error);
        if (m_exportDialog) m_exportDialog->resetExport();
        resetExportButton();
    } else if (type == QLatin1String("export_stopped")) {
        appendTrainingLog(tr("Export stopped by user"));
        // Upstream 53a902db: only a dialog still waiting on the stop resets;
        // one that already completed or errored keeps its recovered state.
        if (m_exportDialog &&
            (m_exportDialog->actionState() == QLatin1String("stop") ||
             m_exportDialog->actionState() == QLatin1String("exporting")))
            m_exportDialog->resetExport();
        resetExportButton();
    } else if (type == QLatin1String("export_log")) {
        const QString message =
                data.value(QStringLiteral("message")).toString();
        if (!message.isEmpty()) appendTrainingLog(message);
    }
}
