// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "qMultiViewRecon.h"

#include <ecvAICoreUiHelper.h>
#include <ecvCameraSensor.h>
#include <ecvCameraSensorDisplayUtils.h>
#include <ecvImage.h>
#include <ecvMainAppInterface.h>
#include <ecvPluginDbNaming.h>
#include <ecvPointCloud.h>
#include <ecvViewManager.h>

#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QMainWindow>
#include <QMessageBox>
#include <QTimer>
#include <QUuid>
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "MultiViewReconGeometry.h"
#include "MultiViewReconModelCatalog.h"
#include "MultiViewReconReconstructCommand.h"
#include "MultiViewReconScene.h"
#include "MultiViewReconSceneExport.h"
#include "MultiViewReconSceneMeta.h"
#include "MultiViewReconSceneStudio.h"
#include "aicore/inference_log.h"
#include "ecvPersistentSettings.h"

#ifdef AICore_ENABLED
#include "aicore/backend_capi.h"
#endif

namespace {

constexpr ecvColor::Rgb kMapCameraPlaneColor(255, 25, 0);
constexpr ecvColor::Rgb kMapCameraFrameColor(204, 25, 0);
constexpr float kCameraBaselineFraction = 0.12f;
constexpr float kFallbackCameraDisplaySize = 0.01f;

float medianCameraBaseline(std::vector<float> baselines) {
    if (baselines.empty()) return 0.0f;
    std::sort(baselines.begin(), baselines.end());
    const size_t middle = baselines.size() / 2;
    return baselines.size() % 2 == 0
                   ? 0.5f * (baselines[middle - 1] + baselines[middle])
                   : baselines[middle];
}

// Mirrors qLingbotMap's proven sensor builder (shared
// ecvCameraSensorDisplay helpers; VtkColmap pose frame).
ccCameraSensor* buildMapCameraSensor(const float* rowMajorCam2world,
                                     float focalPx,
                                     int imageWidth,
                                     int imageHeight,
                                     float imageDisplaySize) {
    if (!rowMajorCam2world || imageWidth < 1 || imageHeight < 1 ||
        imageDisplaySize <= 0.f || focalPx <= 0.f) {
        return nullptr;
    }
    const float displayFocalMm =
            ecvCameraSensorDisplay::ComputeFrustumDisplayFocalMm(
                    imageDisplaySize, imageWidth, imageHeight, focalPx);
    const float viewportVFovRad =
            ecvCameraSensorDisplay::ComputeVerticalFovRad(focalPx, imageHeight);

    auto* sensor = new ccCameraSensor();
    sensor->setPoseFrame(ccCameraSensor::PoseFrame::VtkColmap);
    sensor->setPlaneColor(kMapCameraPlaneColor);
    sensor->setFrameColor(kMapCameraFrameColor);

    int retinaScale = 1;
    if (auto* view = ecvViewManager::instance().getEffectiveView()) {
        retinaScale = std::max(view->getDevicePixelRatio(), 1);
    }

    ccCameraSensor::IntrinsicParameters iParams;
    iParams.zNear_mm = 1e-3f;
    const float estImagePlaneDepth = std::abs(displayFocalMm);
    iParams.zFar_mm =
            std::max(std::max(estImagePlaneDepth * 4.0f, 1e-3f), 1e-3f);
    iParams.pixelSize_mm[0] = imageDisplaySize;
    iParams.pixelSize_mm[1] = imageDisplaySize;
    iParams.vertFocal_pix = ccCameraSensor::ConvertFocalMMToPix(
            displayFocalMm, imageDisplaySize);
    iParams.vFOV_rad = viewportVFovRad;
    iParams.arrayWidth = imageWidth;
    iParams.arrayHeight = imageHeight;
    iParams.principal_point[0] = static_cast<float>(imageWidth) * 0.5f;
    iParams.principal_point[1] = static_cast<float>(imageHeight) * 0.5f;
    sensor->setIntrinsicParameters(iParams);
    sensor->setApplyViewportVFov_rad(viewportVFovRad);
    sensor->setGraphicScale(PC_ONE /
                            static_cast<PointCoordinateType>(retinaScale));
    sensor->setRigidTransformation(
            ecvCameraSensorDisplay::RowMajorCam2worldToVtkCameraSensorMatrix(
                    rowMajorCam2world));
    sensor->setEnabled(true);
    sensor->setVisible(true);
    sensor->setLocked(true);
    return sensor;
}

/** Entities staged by this plugin. */
bool isStagedReconName(const QString& name) {
    return name.startsWith(QStringLiteral("MultiViewRecon_")) ||
           name.startsWith(QStringLiteral("MultiViewReconDepth_")) ||
           name.startsWith(QStringLiteral("MultiViewReconConf_")) ||
           name.startsWith(QStringLiteral("MultiViewReconCameras_")) ||
           name.startsWith(QStringLiteral("MultiViewReconMasks_")) ||
           name.startsWith(QStringLiteral("MultiViewReconNormals_")) ||
           name.startsWith(QStringLiteral("MultiViewReconViews_"));
}

}  // namespace

qMultiViewRecon::qMultiViewRecon(QObject* parent)
    : QObject(parent),
      ccStdPluginInterface(":/CC/plugin/qMultiViewRecon/info.json") {
    ecvPS::registerSettingsGroup(QStringLiteral("qMultiViewRecon"));
    qRegisterMetaType<MultiViewReconResult>("MultiViewReconResult");
    qRegisterMetaType<MultiViewReconDialog::Settings>(
            "MultiViewReconDialog::Settings");
    m_action =
            new QAction(tr("MultiViewRecon Multi-View Reconstruction"), this);
    m_action->setToolTip(
            tr("Universal feed-forward metric 3D reconstruction "
               "(VGGT-Omega / Pi3 / Pi4 / MapAnything / DUSt3R, "
               "GGML)"));
    m_action->setIcon(
            QIcon(":/CC/plugin/qMultiViewRecon/images/qMultiViewRecon.svg"));
    connect(m_action, &QAction::triggered, this, &qMultiViewRecon::showDialog);
}

QList<QAction*> qMultiViewRecon::getActions() { return {m_action}; }

void qMultiViewRecon::registerCommands(ccCommandLineInterface* cmd) {
    if (cmd == nullptr) return;
    cmd->registerCommand(ccCommandLineInterface::Command::Shared(
            new CommandMultiViewReconReconstruct));
}

ccImage* qMultiViewRecon::findDbImage(const QString& name) const {
    if (!m_app) return nullptr;
    ccHObject* root = m_app->dbRootObject();
    if (!root) return nullptr;
    ccHObject::Container images;
    root->filterChildren(images, true, CV_TYPES::IMAGE, false);
    for (ccHObject* obj : images) {
        if (obj && obj->getName() == name) {
            return dynamic_cast<ccImage*>(obj);
        }
    }
    return nullptr;
}

QStringList qMultiViewRecon::selectedDbImageNames() const {
    QStringList names;
    for (ccHObject* obj : m_selectedEntities) {
        if (!obj) continue;
        if (obj->isA(CV_TYPES::IMAGE)) {
            ccImage* img = dynamic_cast<ccImage*>(obj);
            if (!img || img->data().isNull()) continue;
            names.append(obj->getName());
        } else if (obj->isGroup()) {
            ccHObject::Container images;
            obj->filterChildren(images, true, CV_TYPES::IMAGE, false);
            for (ccHObject* child : images) {
                if (!child) continue;
                ccImage* img = dynamic_cast<ccImage*>(child);
                if (!img || img->data().isNull()) continue;
                names.append(child->getName());
            }
        }
    }
    return names;
}

void qMultiViewRecon::onNewSelection(
        const ccHObject::Container& selectedEntities) {
    m_selectedEntities = selectedEntities;
    if (!m_dialog || !m_dialog->isVisible()) return;
    const QStringList names = selectedDbImageNames();
    if (!names.isEmpty()) {
        m_dialog->applyDbTreeSelection(names);
    }
}

void qMultiViewRecon::refreshDbImages() {
    if (!m_app || !m_dialog) return;
    // The shared input list keeps db:// entries; selection changes append
    // the newly selected DB images (dedup happens in the dialog).
    const QStringList names = selectedDbImageNames();
    if (!names.isEmpty()) {
        m_dialog->applyDbTreeSelection(names);
    }
}

void qMultiViewRecon::showDialog() {
    if (!m_app) return;
    if (!m_dialog) {
        m_dialog = new MultiViewReconDialog(
                static_cast<QWidget*>(m_app->getMainWindow()));
        ecvAICoreUi::bindDialogAction(m_action, m_dialog);
        m_dialog->setAppInterface(m_app);
        connect(m_dialog, &MultiViewReconDialog::runRequested, this,
                &qMultiViewRecon::executeTask);
        connect(m_dialog, &MultiViewReconDialog::cancelRequested, this,
                &qMultiViewRecon::cancelTask);
        connect(m_dialog, &MultiViewReconDialog::pi4SceneImportRequested, this,
                &qMultiViewRecon::importSceneZip);
        connect(m_dialog, &MultiViewReconDialog::refreshDbImagesRequested, this,
                [this]() { refreshDbImages(); });
        // Chrome request wiring lives here (not in the export path) so a
        // pre-run toggle choice is remembered until the studio exists.
        connect(m_dialog, &MultiViewReconDialog::pi4ChromeVisibilityRequested,
                this, [this](bool visible) {
                    if (m_sceneStudio != nullptr)
                        m_sceneStudio->setChromeVisible(visible);
                });
    }
    m_dialog->refreshModelList();
    refreshDbImages();
    m_dialog->show();
    m_dialog->raise();
    m_dialog->activateWindow();
}

void qMultiViewRecon::ensureSceneStudio() {
    if (m_sceneStudio != nullptr) return;
    m_sceneStudio = new MultiViewReconSceneStudio(
            m_app, static_cast<QMainWindow*>(m_app->getMainWindow()));
    m_app->getMainWindow()->addDockWidget(Qt::RightDockWidgetArea,
                                          m_sceneStudio);
    connect(m_sceneStudio, &MultiViewReconSceneStudio::logMessage, m_dialog,
            &MultiViewReconDialog::appendLog);
    connect(m_sceneStudio, &MultiViewReconSceneStudio::chromeChanged, m_dialog,
            &MultiViewReconDialog::setPi4ChromeVisible);
    m_sceneStudio->setChromeVisible(m_dialog->pi4ChromeWanted());
    m_dialog->setPi4ChromeVisible(m_sceneStudio->chromeVisible());
}

void qMultiViewRecon::importSceneZip() {
    if (!m_app || !m_dialog || (m_worker && m_worker->isRunning())) return;
    const QString path =
            QFileDialog::getOpenFileName(m_dialog, tr("Import Pi4 scene"),
                                         QString(), tr("Pi4 scene (*.zip)"));
    if (path.isEmpty()) return;
    MultiViewReconScene::Scene scene;
    QString error;
    if (!MultiViewReconSceneExport::readSceneZip(path, &scene, &error)) {
        m_dialog->appendLog(
                tr("[Error] Cannot import Pi4 scene: %1").arg(error));
        return;
    }
    ensureSceneStudio();
    const QString name = QFileInfo(path).completeBaseName();
    auto group = std::make_unique<ccHObject>(name);
    group->setMetaData(QStringLiteral("MultiViewRecon"), true);
    group->setMetaData(QStringLiteral("Source"), path);
    if (!m_sceneStudio->setScene(scene, group.get(), name, CCVector3d(0, 0, 0),
                                 nullptr, &error)) {
        m_sceneStudio->reset();
        m_dialog->appendLog(tr("[Error] Cannot open Pi4 scene: %1").arg(error));
        return;
    }
    ccHObject* root = group.release();
    m_app->addToDB(root, true, true, false, true);
    m_app->zoomOnEntities(root);
    m_app->setSelectedInDB(root, true);
    if (m_sceneStudio->chromeVisible()) {
        m_sceneStudio->show();
        m_sceneStudio->raise();
    }
    m_sceneStudio->enterCamera(true);
    m_sceneStudio->setPlaying(scene.frameCount > 1);
    m_dialog->appendLog(tr("[MultiViewRecon] Imported Pi4 scene: %1 frames.")
                                .arg(scene.frameCount));
}

bool qMultiViewRecon::resolveInputPaths(
        MultiViewReconDialog::Settings& settings) {
    QStringList resolved;
    for (const QString& raw : settings.imagePaths) {
        if (!raw.startsWith(QStringLiteral("db://"))) {
            if (QFile::exists(raw)) resolved.append(raw);
            continue;
        }
        const QString name = raw.mid(5);
        ccImage* img = findDbImage(name);
        if (!img || img->data().isNull()) {
            m_dialog->appendLog(
                    tr("[Error] DB image not found or empty: %1").arg(name));
            clearStagedInputFiles();
            return false;
        }
        const QString tmpDir =
                MultiViewReconDialog::modelCacheDir() + "/../tmp";
        QDir().mkpath(tmpDir);
        const QString outPath =
                tmpDir + "/multi-view-recon-" +
                QUuid::createUuid().toString(QUuid::WithoutBraces) + ".png";
        if (!img->data().save(outPath)) {
            m_dialog->appendLog(
                    tr("[Error] Failed to export DB image: %1").arg(name));
            clearStagedInputFiles();
            return false;
        }
        m_stagedInputFiles << outPath;
        resolved.append(outPath);
    }
    settings.imagePaths = resolved;
    return !resolved.isEmpty();
}

void qMultiViewRecon::clearStagedInputFiles() {
    for (const QString& path : m_stagedInputFiles) {
        QFile::remove(path);
    }
    m_stagedInputFiles.clear();
}

void qMultiViewRecon::executeTask(
        const MultiViewReconDialog::Settings& settings) {
    if (m_worker && m_worker->isRunning()) return;

    // Materialized-result cleanup (qLingbotMap lesson): remove the previous
    // run's outputs before starting a new one, otherwise the old cloud /
    // depth rasters alias the new run in the DB tree and read as
    // "reconstruction out of sync". The scene studio holds pointers into
    // that subtree: detach it first.
    if (m_sceneStudio) m_sceneStudio->reset();
    if (m_app != nullptr) {
        ccHObject* root = m_app->dbRootObject();
        if (root != nullptr) {
            std::vector<ccHObject*> stale;
            ccHObject::Container children;
            root->filterChildren(children, true, CV_TYPES::POINT_CLOUD, false);
            root->filterChildren(children, true, CV_TYPES::IMAGE, false);
            root->filterChildren(children, true, CV_TYPES::HIERARCHY_OBJECT,
                                 false);
            for (ccHObject* child : children) {
                if (child == nullptr || !isStagedReconName(child->getName())) {
                    continue;
                }
                // Keep only TOP-LEVEL stale items: removeFromDB deletes the
                // whole subtree (autoDelete=true), so a nested descendant
                // collected here would be a dangling pointer by the time
                // its turn came (SIGSEGV on the second run of a session
                // that already holds MultiViewRecon results).
                bool ancestorStale = false;
                for (ccHObject* p = child->getParent();
                     p != nullptr && p != root; p = p->getParent()) {
                    if (isStagedReconName(p->getName())) {
                        ancestorStale = true;
                        break;
                    }
                }
                if (!ancestorStale) stale.push_back(child);
            }
            for (ccHObject* child : stale) {
                m_app->removeFromDB(child);  // DB tree ownership
            }
        }
    }

    if (m_worker) {
        m_worker->disconnect(this);
        m_worker->disconnect(m_dialog);
        m_worker->releaseContextOnMainThread();
        m_worker->deleteLater();
        m_worker = nullptr;
    }
    clearStagedInputFiles();

    const bool pi4Video = !settings.videoPath.isEmpty();
    if (settings.modelPath.isEmpty()) {
        m_dialog->appendLog(tr("[Error] Model required."));
        return;
    }
    if (settings.imagePaths.isEmpty() && !pi4Video) {
        m_dialog->appendLog(tr("[Error] No input images."));
        return;
    }

    MultiViewReconDialog::Settings workerSettings = settings;
    // pi4 Video input: the worker samples the video itself; the image list
    // (and its DB staging) is not part of that run.
    if (pi4Video) workerSettings.imagePaths.clear();
    if (!workerSettings.imagePaths.isEmpty() &&
        !resolveInputPaths(workerSettings)) {
        m_dialog->appendLog(tr("[Error] No resolvable input images."));
        return;
    }

    QString workerDevice = settings.device;
#ifdef AICore_ENABLED
    if (aicore_warmup_backend(workerDevice.toUtf8().constData()) != 0) {
        if (aicore_is_gpu_device(workerDevice.toUtf8().constData())) {
            workerDevice = QStringLiteral("cpu");
            m_dialog->appendLog(
                    tr("[MultiViewRecon] GPU backend unavailable — using CPU "
                       "for this run."));
        }
    }
#endif
    workerSettings.device = workerDevice;

    m_currentSettings = settings;
    MultiViewReconWorker::Settings ws;
    ws.modelPath = workerSettings.modelPath;
    ws.imagePaths = workerSettings.imagePaths;
    ws.threads = workerSettings.threads;
    ws.device = workerDevice;
    ws.imageSize = workerSettings.imageSize;
    ws.resizeMode = workerSettings.resizeMode;
    ws.outSizeOriginal = workerSettings.outSizeOriginal;
    ws.addPointCloud = workerSettings.addPointCloud;
    ws.addDepthRasters = workerSettings.addDepthRasters;
    ws.addPerViewClouds = workerSettings.addPerViewClouds;
    ws.responsiveStreaming = workerSettings.responsiveStreaming;
    ws.minConf = workerSettings.minConf;
    // pi4 page: video sampling (official loader) + dense motion tracking;
    // the per-frame dense points feed the scene studio.
    ws.videoPath = workerSettings.videoPath;
    ws.stride = workerSettings.stride;
    ws.maxFrames = workerSettings.maxFrames;
    ws.tracking = workerSettings.pi4Input && workerSettings.tracking;
    ws.queryFrame = workerSettings.queryFrame;
    ws.keepFramePoints = workerSettings.pi4Input;
    ws.bundleAdjust = workerSettings.bundleAdjust;
    if (!workerSettings.refImagesPath.isEmpty()) {
        // The user's own camera positions (model_aligner text). Names are
        // matched against the resolved paths, so DB-staged copies (random
        // file names) are not matched and fail the run loudly.
        ws.refImagesPath = workerSettings.refImagesPath;
        ws.refIsGps = workerSettings.refIsGps;
    } else if (workerSettings.anchorToReferenceFrame && !pi4Video) {
        MultiViewReconModelEntry modelEntry;
        const bool knownModel = MultiViewReconHelpers::findModelByFilename(
                QFileInfo(workerSettings.modelPath).fileName(), &modelEntry);
        if (knownModel &&
            !MultiViewReconHelpers::publishesCameraPoses(modelEntry.variant)) {
            m_dialog->appendLog(
                    tr("[MultiViewRecon] %1 publishes no camera poses; the "
                       "benchmark reference-frame anchor is not applicable "
                       "and the result keeps the model's own camera frame.")
                            .arg(modelEntry.displayName));
        } else {
            // Resolved paths: DB-staged copies never sit in a benchmark scene.
            ws.gtMetaPath = MultiViewReconSceneMeta::discover(ws.imagePaths);
            if (ws.gtMetaPath.isEmpty()) {
                m_dialog->appendLog(tr(
                        "[MultiViewRecon] Not a benchmark scene (no "
                        "scene_meta.json beside images/) and no reference "
                        "cameras file: the result keeps the model's official "
                        "output frame and unit."));
            }
        }
    }

    m_worker = new MultiViewReconWorker(ws, this);
    connect(m_worker, &MultiViewReconWorker::logMessage, m_dialog,
            &MultiViewReconDialog::appendLog, Qt::QueuedConnection);
    connect(m_worker, &MultiViewReconWorker::progressUpdate, this,
            &qMultiViewRecon::onWorkerProgress, Qt::QueuedConnection);
    connect(m_worker, &MultiViewReconWorker::resultReady, this,
            &qMultiViewRecon::onResultReady, Qt::QueuedConnection);
    connect(m_worker, &MultiViewReconWorker::taskFinished, this,
            &qMultiViewRecon::onTaskFinished, Qt::QueuedConnection);
    connect(m_worker, &MultiViewReconWorker::modelInfoReady, m_dialog,
            &MultiViewReconDialog::appendLog, Qt::QueuedConnection);
    m_dialog->setRunning(true);
    m_worker->start();
}

void qMultiViewRecon::cancelTask() {
    if (m_worker && m_worker->isRunning()) m_worker->requestTaskCancel();
}

void qMultiViewRecon::onWorkerProgress(int current, int total) {
    if (!m_dialog) return;
    m_dialog->setProgress(current, total);
    const int pct = total > 0 ? (current * 100 / total) : 0;
    // Step layout (see MultiViewReconWorker::runInference): 1 model load,
    // 1 decode, N per-view assembly (one per view, first-cover chunk),
    // 1 scene filter. Map stages at those boundaries so the label never
    // disagrees with the bar.
    QString stage;
    if (current <= 1) {
        stage = tr("Loading GGUF model...");
    } else if (current == 2) {
        stage = tr("Decoding views & running multi-view inference...");
    } else if (current < total) {
        stage = tr("Inference & per-view assembly... (%1%)").arg(pct);
    } else {
        stage = tr("Scene-wide confidence filter... (%1%)").arg(pct);
    }
    m_dialog->setTaskStage(stage, pct);
}

void qMultiViewRecon::onResultReady(const MultiViewReconResult& result) {
    if (!m_app) return;
    addResultToDb(result);
}

void qMultiViewRecon::addResultToDb(const MultiViewReconResult& result) {
    QString dbStage = QStringLiteral("start");
    try {
        // Stage-tracked exception guard: libstdc++ range-check exceptions
        // thrown from deep inside the DB/display layer carry no usable
        // throw-site stack (the __cxa_throw interposition cannot see them), so
        // the exported entities are tagged with the stage they were produced
        // in - a failure names the exact producer instead of a bare
        // "_M_range_check" line.
        if (!m_app) return;

        const QString deviceTag = ecvPluginDbNaming::deviceTagFromName(
                result.resolvedDevice.isEmpty() ? m_currentSettings.device
                                                : result.resolvedDevice);
        const QString modelTag = ecvPluginDbNaming::modelTagFromFilename(
                result.modelPath.isEmpty() ? m_currentSettings.modelPath
                                           : result.modelPath);
        // Grouped layout: one root folder per run holding the cloud, the
        // depth folder, the confidence folder and the camera folder — flat
        // 16-raster dumps made the DB tree unmanageable.
        auto* rootGroup = new ccHObject(QStringLiteral("MultiViewRecon_%1_%2")
                                                .arg(modelTag, deviceTag));
        rootGroup->setMetaData(QStringLiteral("MultiViewRecon"), true);
        dbStage = QStringLiteral("depth/conf/cam folders");
        ccHObject* mergedCloud = nullptr;  // the DB selection target
        auto* depthFolder = new ccHObject(
                QStringLiteral("MultiViewReconDepth_%1").arg(modelTag));
        auto* confFolder = new ccHObject(
                QStringLiteral("MultiViewReconConf_%1").arg(modelTag));
        auto* camFolder = new ccHObject(
                QStringLiteral("MultiViewReconCameras_%1").arg(modelTag));
        auto* maskFolder = new ccHObject(
                QStringLiteral("MultiViewReconMasks_%1").arg(modelTag));
        auto* normalFolder = new ccHObject(
                QStringLiteral("MultiViewReconNormals_%1").arg(modelTag));
        auto* perViewFolder = new ccHObject(
                QStringLiteral("MultiViewReconViews_%1").arg(modelTag));
        depthFolder->setMetaData(QStringLiteral("MultiViewRecon"), true);
        confFolder->setMetaData(QStringLiteral("MultiViewRecon"), true);
        camFolder->setMetaData(QStringLiteral("MultiViewRecon"), true);
        maskFolder->setMetaData(QStringLiteral("MultiViewRecon"), true);
        normalFolder->setMetaData(QStringLiteral("MultiViewRecon"), true);
        perViewFolder->setMetaData(QStringLiteral("MultiViewRecon"), true);
        rootGroup->addChild(depthFolder);
        rootGroup->addChild(confFolder);
        rootGroup->addChild(camFolder);
        rootGroup->addChild(maskFolder);
        rootGroup->addChild(normalFolder);
        rootGroup->addChild(perViewFolder);

        dbStage = QStringLiteral("merged cloud");
        // Reference frames with large coordinates (UTM, ECEF...): the
        // entities hold local floats, the clouds carry the offset as their
        // global shift (local = global + shift), so picking, measurement
        // and export see the true coordinates.
        const CCVector3d globalShift(-result.referenceOffset[0],
                                     -result.referenceOffset[1],
                                     -result.referenceOffset[2]);
        if (result.pointCount > 0) {
            const QString name = ecvPluginDbNaming::makeUnique(
                    QStringLiteral("MultiViewRecon_%1_%2")
                            .arg(modelTag, deviceTag),
                    m_app);
            auto* cloud = new ccPointCloud(name);
            if (cloud->reserve(result.pointCount)) {
                for (int i = 0; i < result.pointCount; ++i) {
                    cloud->addPoint(CCVector3(result.points[3 * i + 0],
                                              result.points[3 * i + 1],
                                              result.points[3 * i + 2]));
                }
                if (cloud->reserveTheRGBTable()) {
                    for (int i = 0; i < result.pointCount; ++i) {
                        const ecvColor::Rgb col(result.colors[3 * i + 0],
                                                result.colors[3 * i + 1],
                                                result.colors[3 * i + 2]);
                        cloud->addRGBColor(col);
                    }
                    cloud->showColors(true);
                }
                cloud->setMetaData(QStringLiteral("MultiViewRecon"), true);
                cloud->setMetaData(
                        QStringLiteral("MultiViewRecon/Architecture"),
                        result.architecture);
                cloud->setMetaData(QStringLiteral("MultiViewRecon/Views"),
                                   static_cast<qlonglong>(result.viewCount));
                cloud->setMetaData(
                        QStringLiteral("MultiViewRecon/MinConf"),
                        static_cast<double>(m_currentSettings.minConf));
                cloud->setMetaData(QStringLiteral("Runtime (ms)"),
                                   result.e2eMs);
                cloud->setGlobalShift(globalShift);
                if (!result.referenceFrame.isEmpty()) {
                    cloud->setMetaData(
                            QStringLiteral("MultiViewRecon/ReferenceFrame"),
                            result.referenceFrame);
                    cloud->setMetaData(
                            QStringLiteral("MultiViewRecon/ReferenceScale"),
                            static_cast<double>(result.referenceScale));
                }
                if (result.hasMetricScale) {
                    // mapanything / pi4: the exported poses and points are
                    // already metric (AICore folds the factor into them), so
                    // this is reference metadata, not a factor to apply.
                    cloud->setMetaData(
                            QStringLiteral("MultiViewRecon/MetricScale"),
                            static_cast<double>(result.metricScale));
                }
                if (!result.resolvedDevice.isEmpty()) {
                    cloud->setMetaData(QStringLiteral("Device"),
                                       result.resolvedDevice);
                }
                if (result.intrinsics.size() == result.viewCount * 4) {
                    // Per-view pinhole calibration (pixels of the result
                    // grid): vggt-family pose_enc and MoGe-2/MoGe-3 carry it
                    // directly. Pose-less MoGe results have no camera folder,
                    // so the cloud metadata is their intrinsics record.
                    QString intrinsicsJson = QStringLiteral("[");
                    for (int v = 0; v < result.viewCount; ++v) {
                        const float* k =
                                result.intrinsics.constData() + (size_t)v * 4;
                        if (v > 0) intrinsicsJson += QLatin1Char(',');
                        intrinsicsJson += QStringLiteral("[%1,%2,%3,%4]")
                                                  .arg(k[0], 0, 'g', 9)
                                                  .arg(k[1], 0, 'g', 9)
                                                  .arg(k[2], 0, 'g', 9)
                                                  .arg(k[3], 0, 'g', 9);
                    }
                    intrinsicsJson += QLatin1Char(']');
                    cloud->setMetaData(
                            QStringLiteral("MultiViewRecon/Intrinsics"),
                            intrinsicsJson);
                }
                rootGroup->addChild(cloud);
                mergedCloud = cloud;
                m_dialog->appendLog(tr("[MultiViewRecon] Added point cloud "
                                       "'%1' (%2 points).")
                                            .arg(name)
                                            .arg(result.pointCount));
            } else {
                delete cloud;
                m_dialog->appendLog(
                        tr("[Error] Failed to allocate the output "
                           "point cloud."));
            }
        }

        int depthAdded = 0;
        for (int i = 0; i < result.views.size(); ++i) {
            const MultiViewReconViewResult& view = result.views[i];
            if (view.depthImage.isNull()) continue;
            const QString name = ecvPluginDbNaming::makeUnique(
                    QStringLiteral("MultiViewReconDepth_%1_%2")
                            .arg(i + 1)
                            .arg(modelTag),
                    m_app);
            auto* img = new ccImage(view.depthImage, name);
            img->setMetaData(QStringLiteral("MultiViewRecon"), true);
            img->setMetaData(QStringLiteral("MultiViewRecon/View"),
                             static_cast<qlonglong>(i + 1));
            img->setMetaData(QStringLiteral("MultiViewRecon/Architecture"),
                             result.architecture);
            if (!view.sourcePath.isEmpty()) {
                img->setMetaData(QStringLiteral("Source"), view.sourcePath);
            }
            // NOT hidden per-entity: the DB-tree checkbox drives the ENABLED
            // state, and the raster folders ship UNCHECKED below (one checkbox
            // hides the whole folder; ticking it shows every raster).
            depthFolder->addChild(img);
            ++depthAdded;
        }
        // One summary line per run: per-raster names are already visible in
        // the DB tree under 'MultiViewReconDepth_<model>'.
        if (depthAdded > 0) {
            m_dialog->appendLog(tr("[MultiViewRecon] Added %1 depth rasters to "
                                   "'MultiViewReconDepth_%2'.")
                                        .arg(depthAdded)
                                        .arg(modelTag));
        }

        // Normalized-confidence rasters (same crop as the depth rasters).
        for (int i = 0; i < result.views.size(); ++i) {
            const MultiViewReconViewResult& view = result.views[i];
            if (view.confImage.isNull()) continue;
            const QString name = ecvPluginDbNaming::makeUnique(
                    QStringLiteral("MultiViewReconConf_%1_%2")
                            .arg(i + 1)
                            .arg(modelTag),
                    m_app);
            auto* img = new ccImage(view.confImage, name);
            img->setMetaData(QStringLiteral("MultiViewRecon"), true);
            img->setMetaData(QStringLiteral("MultiViewRecon/View"),
                             static_cast<qlonglong>(i + 1));
            if (!view.sourcePath.isEmpty()) {
                img->setMetaData(QStringLiteral("Source"), view.sourcePath);
            }
            confFolder->addChild(img);
        }

        dbStage = QStringLiteral("mask rasters");
        // Validity-mask rasters (mapanything / MoGe architectures; same crop
        // as the depth/conf rasters; 255 = in-mask).
        for (int i = 0; i < result.views.size(); ++i) {
            const MultiViewReconViewResult& view = result.views[i];
            if (view.maskImage.isNull()) continue;
            const QString name = ecvPluginDbNaming::makeUnique(
                    QStringLiteral("MultiViewReconMask_%1_%2")
                            .arg(i + 1)
                            .arg(modelTag),
                    m_app);
            auto* img = new ccImage(view.maskImage, name);
            img->setMetaData(QStringLiteral("MultiViewRecon"), true);
            img->setMetaData(QStringLiteral("MultiViewRecon/View"),
                             static_cast<qlonglong>(i + 1));
            if (!view.sourcePath.isEmpty()) {
                img->setMetaData(QStringLiteral("Source"), view.sourcePath);
            }
            maskFolder->addChild(img);
        }

        dbStage = QStringLiteral("normal rasters");
        // Normal-map rasters (MoGe-3 only; same crop as the other rasters,
        // RGB = n * 0.5 + 0.5, black outside the validity mask).
        for (int i = 0; i < result.views.size(); ++i) {
            const MultiViewReconViewResult& view = result.views[i];
            if (view.normalImage.isNull()) continue;
            const QString name = ecvPluginDbNaming::makeUnique(
                    QStringLiteral("MultiViewReconNormal_%1_%2")
                            .arg(i + 1)
                            .arg(modelTag),
                    m_app);
            auto* img = new ccImage(view.normalImage, name);
            img->setMetaData(QStringLiteral("MultiViewRecon"), true);
            img->setMetaData(QStringLiteral("MultiViewRecon/View"),
                             static_cast<qlonglong>(i + 1));
            img->setMetaData(QStringLiteral("MultiViewRecon/Architecture"),
                             result.architecture);
            if (!view.sourcePath.isEmpty()) {
                img->setMetaData(QStringLiteral("Source"), view.sourcePath);
            }
            normalFolder->addChild(img);
        }

        // Cameras (vggt family: FoV intrinsics are published by pose_enc).
        if (result.hasCameras) {
            // A frustum is renderer-only auxiliary geometry.  Its scale derives
            // from the actual c2w trajectory, never from the
            // reconstructed-cloud extent: learned/non-metric geometry and
            // outliers must not enlarge a camera.  camPoses16 remains
            // byte-for-byte untouched.
            std::vector<float> baselines;
            baselines.reserve(std::max(0, result.viewCount - 1));
            for (int i = 1; i < result.viewCount; ++i) {
                const float* previous =
                        result.camPoses16.constData() + (size_t)(i - 1) * 16;
                const float* current =
                        result.camPoses16.constData() + (size_t)i * 16;
                const float dx = current[3] - previous[3];
                const float dy = current[7] - previous[7];
                const float dz = current[11] - previous[11];
                const float baseline = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (std::isfinite(baseline) && baseline > 1e-6f) {
                    baselines.push_back(baseline);
                }
            }
            const float medianBaseline =
                    medianCameraBaseline(std::move(baselines));
            const float planeWidth =
                    medianBaseline > 0.0f
                            ? medianBaseline * kCameraBaselineFraction
                            : kFallbackCameraDisplaySize;
            const float displaySize = planeWidth *
                                      ecvCameraSensorDisplay::kBaseCameraWidth /
                                      std::max(1, result.camWidth);
            int added = 0;
            // Official CameraLayer: at most 72 cameras sampled along the
            // trajectory; Pi4 publishes no focal, so the display focal is
            // synthesized from the official glyph (camera-layer.js corners
            // (+-aspect, +-1, 2.5)) instead of dropping the camera layer.
            for (int i : MultiViewReconGeometry::camera_layer_view_indices(
                         result.viewCount)) {
                const float focal =
                        MultiViewReconGeometry::camera_layer_focal_px(
                                result.camFocalPx.value(i, 0.0f),
                                result.camHeight);
                auto* sensor = buildMapCameraSensor(
                        result.camPoses16.constData() + (size_t)i * 16, focal,
                        result.camWidth, result.camHeight, displaySize);
                if (sensor == nullptr) continue;
                sensor->setName(QStringLiteral("MultiViewReconCam_%1_%2")
                                        .arg(i + 1)
                                        .arg(modelTag));
                sensor->setMetaData(QStringLiteral("MultiViewRecon"), true);
                sensor->setMetaData(QStringLiteral("MultiViewRecon/View"),
                                    static_cast<qlonglong>(i + 1));
                camFolder->addChild(sensor);
                ++added;
            }
            if (added > 0) {
                m_dialog->appendLog(
                        tr("[MultiViewRecon] Added %1 camera sensors to "
                           "'MultiViewReconCameras_%2'.")
                                .arg(added)
                                .arg(modelTag));
            }
        }

        // Opt-in per-view world-frame clouds (Settings::addPerViewClouds,
        // large).
        for (int i = 0; i < result.perViewPoints.size(); ++i) {
            const QVector<float>& pts = result.perViewPoints[i];
            const int n = pts.size() / 3;
            if (n == 0) {
                // Fully confidence-filtered view: an EMPTY ccPointCloud in the
                // DB tree makes the display/pick path throw
                // std::vector::_M_range_check on its zero-length internals.
                continue;
            }
            const QString name = ecvPluginDbNaming::makeUnique(
                    QStringLiteral("MultiViewReconView_%1_%2")
                            .arg(i + 1)
                            .arg(modelTag),
                    m_app);
            auto* cloud = new ccPointCloud(name);
            if (!cloud->reserve(n)) {
                delete cloud;
                continue;
            }
            for (int p = 0; p < n; ++p) {
                cloud->addPoint(CCVector3(pts[3 * p + 0], pts[3 * p + 1],
                                          pts[3 * p + 2]));
            }
            const QVector<quint8>& cols = result.perViewColors[i];
            if (cloud->reserveTheRGBTable()) {
                // reserveTheRGBTable() reserves CAPACITY only (size stays 0):
                // indexed setPointColor writes throw vector::_M_range_check on
                // the empty table - the exact GUI-crash fingerprint. Append
                // instead, same as the merged-cloud section above.
                for (int p = 0; p < n; ++p) {
                    const ecvColor::Rgb col(cols[3 * p + 0], cols[3 * p + 1],
                                            cols[3 * p + 2]);
                    cloud->addRGBColor(col);
                }
                cloud->showColors(true);
            }
            cloud->setMetaData(QStringLiteral("MultiViewRecon"), true);
            cloud->setMetaData(QStringLiteral("MultiViewRecon/View"),
                               static_cast<qlonglong>(i + 1));
            cloud->setGlobalShift(globalShift);
            perViewFolder->addChild(cloud);
        }

        // vggt-omega-256-text: the embedding has no geometric meaning, so it is
        // only summarized here (the headless command writes the raw sidecar).
        if (result.textEmbeddingDim > 0) {
            const float* e = reinterpret_cast<const float*>(
                    result.textEmbedding.constData());
            double l2 = 0.0;
            for (int i = 0; i < result.textEmbeddingDim; ++i) {
                l2 += double(e[i]) * double(e[i]);
            }
            m_dialog->appendLog(tr("[MultiViewRecon] Text embedding: dim=%1, "
                                   "L2=%.4f (headless "
                                   "runs export the raw sidecar file).")
                                        .arg(result.textEmbeddingDim)
                                        .arg(std::sqrt(l2)));
        }

        // Raster folders ship UNCHECKED — the DB-tree checkbox IS the enabled
        // state, and the folder ALONE carries it: the children keep
        // enabled=true (their checkboxes render checked, matching the
        // expectation that only the group is switched off). At birth the
        // folder's disabled state suppresses the whole subtree through
        // ccHObject::draw's entry gate
        // (!isEnabled -> hideObject_recursive), so nothing renders; ticking the
        // folder re-enables it and the tree's enable branch (forceRedraw +
        // redraw) reaches the children, whose draw pass creates their
        // representations. Disabling the CHILDREN here would permanently wedge
        // them: the tree's enable path never restores child enabled flags.
        // NOTE: also MUST run BEFORE the finalize section below —
        // rootGroup->removeChild() DELETES an emptied folder (DP_DELETE_OTHER
        // dependency), so any folder touched afterwards would be a dangling
        // pointer (SIGSEGV in the disable recursion, crash log 092256).
        depthFolder->setEnabled(false);
        confFolder->setEnabled(false);
        maskFolder->setEnabled(false);
        normalFolder->setEnabled(false);
        // Camera frusta follow the same birth contract: the studio's
        // "Camera views" toggle (born unchecked) is their live owner.
        camFolder->setEnabled(false);
        dbStage = QStringLiteral("finalize folders");
        if (depthFolder->getChildrenNumber() == 0)
            rootGroup->removeChild(depthFolder);
        if (confFolder->getChildrenNumber() == 0)
            rootGroup->removeChild(confFolder);
        ccHObject* cameraFolderForStudio = camFolder;
        if (camFolder->getChildrenNumber() == 0) {
            rootGroup->removeChild(camFolder);
            cameraFolderForStudio = nullptr;  // removed with DP_DELETE_OTHER
        }
        if (maskFolder->getChildrenNumber() == 0)
            rootGroup->removeChild(maskFolder);
        if (normalFolder->getChildrenNumber() == 0)
            rootGroup->removeChild(normalFolder);
        if (perViewFolder->getChildrenNumber() == 0)
            rootGroup->removeChild(perViewFolder);
        if (rootGroup->getChildrenNumber() == 0) {
            delete rootGroup;
            return;
        }
        // pi4 scene studio: per-frame static clouds + dynamic layer + track
        // polylines under the run group, driven by the official viewer rules.
        if (!result.framePoints.isEmpty()) {
            dbStage = QStringLiteral("scene studio");
            MultiViewReconScene::Scene scene;
            QString sceneError;
            if (!MultiViewReconScene::build(result, &scene, &sceneError)) {
                m_dialog->appendLog(tr("[Warning] Scene studio skipped: %1")
                                            .arg(sceneError));
            } else {
                ensureSceneStudio();
                QString studioError;
                if (m_sceneStudio->setScene(scene, rootGroup, modelTag,
                                            globalShift, cameraFolderForStudio,
                                            &studioError)) {
                    m_dialog->appendLog(
                            tr("[MultiViewRecon] Scene studio: %1 frames, %2 "
                               "points/frame cap, %3 tracks%4.")
                                    .arg(scene.frameCount)
                                    .arg(scene.pointLimit)
                                    .arg(scene.hasTracks
                                                 ? QString::number(
                                                           scene.tracks
                                                                   .queryCount)
                                                 : tr("no"))
                                    .arg(scene.hasMotionMask
                                                 ? tr(", motion mask")
                                                 : QString()));
                    m_showSceneStudio = true;
                    if (mergedCloud != nullptr) {
                        // The studio plays the official incremental per-frame
                        // build; the static merged cloud would occlude it, so
                        // it ships UNCHECKED (the DB-tree checkbox is the
                        // enabled state - tick the cloud to show it instead).
                        mergedCloud->setEnabled(false);
                        m_dialog->appendLog(tr(
                                "[MultiViewRecon] Merged cloud unchecked while "
                                "the scene studio plays the incremental "
                                "build."));
                    }
                } else {
                    m_dialog->appendLog(tr("[Warning] Scene studio skipped: %1")
                                                .arg(studioError));
                }
            }
        }

        m_app->addToDB(rootGroup, true, true, false, true);
        // Frame the reconstructed geometry explicitly: addToDB's generic
        // auto-zoom is suppressed whenever the subtree contains IMAGE
        // children (the depth/conf rasters), which left the default view
        // zoomed into a tiny local region. zoomOnEntities targets the cloud
        // bounds directly so the whole reconstruction is visible at once.
        // Official open() order: fitCloud(true) BEFORE enterCamera(true) -
        // the follow distance is captured from the live (already fitted)
        // camera, so entering the frame-0 pose first would seed the follow
        // distance from the unfitted default view.
        m_app->zoomOnEntities(mergedCloud != nullptr ? mergedCloud : rootGroup);
        if (m_showSceneStudio && m_sceneStudio != nullptr) {
            m_showSceneStudio = false;
            // The pre-run chrome choice is authoritative: showing the dock
            // here would re-enable a Pi4 UI the user asked to keep hidden.
            if (m_sceneStudio->chromeVisible()) {
                m_sceneStudio->show();
                m_sceneStudio->raise();
            }
            // Official open(): snap onto the frame-0 camera, then auto-play
            // the incremental build. Playback stops on the last frame; the
            // next Play press restarts the accumulation from frame 0.
            if (m_sceneStudio->hasCameras()) m_sceneStudio->enterCamera(true);
            if (m_sceneStudio->frameCount() > 1)
                m_sceneStudio->setPlaying(true);
        }
        if (mergedCloud != nullptr) {
            // The scene studio appends its folders after the cloud, so the
            // selection target is the cloud itself, not the last child.
            m_app->setSelectedInDB(mergedCloud, true);
        } else if (rootGroup->getChildrenNumber() > 0) {
            m_app->setSelectedInDB(rootGroup, true);
        }
        m_dialog->appendLog(tr("[MultiViewRecon] Results grouped under '%1'.")
                                    .arg(rootGroup->getName()));
    } catch (const std::exception& e) {
        aicore_inference_log::log(
                QStringLiteral(
                        "[Error] [MultiViewRecon] DB export failed during "
                        "stage '%1': %2")
                        .arg(dbStage, QString::fromUtf8(e.what())));
    } catch (...) {
        aicore_inference_log::log(
                QStringLiteral(
                        "[Error] [MultiViewRecon] DB export failed during "
                        "stage '%1': unknown exception")
                        .arg(dbStage));
    }
}

void qMultiViewRecon::onTaskFinished(bool success) {
    m_dialog->setRunning(false);
    if (m_worker) {
        m_worker->releaseContextOnMainThread();
        m_worker->deleteLater();
        m_worker = nullptr;
    }
    clearStagedInputFiles();
    if (!success) m_dialog->appendLog(tr("[Error] Task failed."));
}
