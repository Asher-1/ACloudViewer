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
#include <ecvPolyline.h>
#include <ecvRedrawScope.h>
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
#include "MultiViewReconLoopFilter.h"
#include "MultiViewReconLoopMerge.h"
#include "MultiViewReconLoopState.h"
#include "MultiViewReconLoopStudio.h"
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
#include "aicore/multi_view_recon_capi.h"
#endif

namespace {

constexpr ecvColor::Rgb kMapCameraPlaneColor(255, 25, 0);
constexpr ecvColor::Rgb kMapCameraFrameColor(204, 25, 0);
// Official LoopMap project page colors: LoopMap/reconstructed paths red
// #d62839, ground truth trajectory charcoal, same as the upstream viewer's
// FRUSTUM_RGBA.
constexpr ecvColor::Rgb kLoopTrajectoryColor(214, 40, 57);
constexpr ecvColor::Rgb kGtTrajectoryColor(40, 40, 40);
constexpr float kTrajectoryLineWidth = 3.0f;
constexpr int kMaxTrajectoryPoints = 2001;
constexpr float kCameraBaselineFraction = 0.12f;
constexpr float kFallbackCameraDisplaySize = 0.01f;

// Camera centers from a row-major 4x4 pose array (translation slots 3/7/11).
QVector<float> trajectoryXyzFromPoses16(const QVector<float>& poses16) {
    QVector<float> xyz;
    const int count = poses16.size() / 16;
    if (count < 2) return xyz;
    xyz.reserve(count * 3);
    for (int i = 0; i < count; ++i) {
        const float* p = poses16.constData() + (size_t)i * 16;
        if (!std::isfinite(p[3]) || !std::isfinite(p[7]) ||
            !std::isfinite(p[11])) {
            continue;
        }
        xyz << p[3] << p[7] << p[11];
    }
    return xyz;
}

// Keeps finite xyz entries and resamples long sequences to at most
// kMaxTrajectoryPoints vertices (same resampling bound as the SLAM trajectory).
QVector<float> resampleTrajectoryXyz(const QVector<float>& xyz) {
    QVector<float> finite;
    const int count = xyz.size() / 3;
    finite.reserve(xyz.size());
    for (int i = 0; i < count; ++i) {
        const float x = xyz[3 * i + 0];
        const float y = xyz[3 * i + 1];
        const float z = xyz[3 * i + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            continue;
        }
        finite << x << y << z;
    }
    const int valid = finite.size() / 3;
    if (valid < 2 || valid <= kMaxTrajectoryPoints) return finite;
    QVector<float> out;
    out.reserve(kMaxTrajectoryPoints * 3);
    for (int k = 0; k < kMaxTrajectoryPoints; ++k) {
        const int idx = int(std::lround(double(k) * double(valid - 1) /
                                        double(kMaxTrajectoryPoints - 1)));
        out << finite.value(3 * idx, 0.0f) << finite.value(3 * idx + 1, 0.0f)
            << finite.value(3 * idx + 2, 0.0f);
    }
    return out;
}

ccPolyline* makeTrajectoryPolyline(const QString& name,
                                   const QVector<float>& xyz,
                                   const CCVector3d& globalShift,
                                   const ecvColor::Rgb& color,
                                   const QString& kind) {
    const int count = xyz.size() / 3;
    if (count < 2) return nullptr;
    auto* vertices = new ccPointCloud(name + QStringLiteral("_vertices"));
    vertices->setGlobalShift(globalShift);
    if (!vertices->reserve((unsigned)count)) {
        delete vertices;
        return nullptr;
    }
    for (int i = 0; i < count; ++i) {
        vertices->addPoint(
                CCVector3(xyz[3 * i + 0], xyz[3 * i + 1], xyz[3 * i + 2]));
    }
    auto* polyline = new ccPolyline(vertices);
    polyline->addPointIndex(0, vertices->size());
    polyline->addChild(vertices);
    vertices->setVisible(false);
    polyline->setName(name);
    polyline->setClosed(false);
    polyline->setWidth(kTrajectoryLineWidth);
    polyline->setColor(color);
    // setColor alone keeps the default colorsShown()==false (the pointer
    // constructor does not enable it), so the display pipeline would fall
    // back to context.defaultPolylineColor (green) instead of the legend
    // colors.
    polyline->showColors(true);
    polyline->setMetaData(QStringLiteral("MultiViewRecon"), true);
    polyline->setMetaData(QStringLiteral("MultiViewRecon/TrajectoryKind"),
                          kind);
    return polyline;
}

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
           name.startsWith(QStringLiteral("MultiViewReconViews_")) ||
           name.startsWith(QStringLiteral("MultiViewReconPasses_")) ||
           name.startsWith(QStringLiteral("MultiViewReconTrajectory_"));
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
               "(VGGT-Omega / Pi3 / Pi4 / MapAnything / DUSt3R / MoGe / "
               "LoopMap, GGML)"));
    m_action->setIcon(
            QIcon(":/CC/plugin/qMultiViewRecon/images/qMultiViewRecon.svg"));
    connect(m_action, &QAction::triggered, this, &qMultiViewRecon::showDialog);
}

qMultiViewRecon::~qMultiViewRecon() { releaseRuntimeResources(); }

void qMultiViewRecon::stop() { releaseRuntimeResources(); }

void qMultiViewRecon::releaseRuntimeResources() {
    if (m_worker != nullptr) {
        m_worker->disconnect();
        m_worker->requestTaskCancel();
        // ~MultiViewReconWorker waits without a timeout as well: never free
        // m_pendingCtx while the worker thread may still be using it.
        if (m_worker->isRunning()) m_worker->wait();
        m_worker->releaseContextOnMainThread();
        delete m_worker;
        m_worker = nullptr;
    }
    // LoopMap keeps its GPU context alive between runs for Continue the loop.
    // The plugin singleton is not destroyed before process exit, so this
    // cached context must be released from stop() while the shared ggml
    // backends are still alive (otherwise libggml-metal's device teardown
    // aborts on a non-empty resource-set list).
    clearLoopCache();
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
                &qMultiViewRecon::onRunRequested);
        connect(m_dialog, &MultiViewReconDialog::cancelRequested, this,
                &qMultiViewRecon::cancelTask);
        connect(m_dialog, &MultiViewReconDialog::loopAutoSaveChanged, this,
                &qMultiViewRecon::onLoopAutoSaveChanged);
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

void qMultiViewRecon::ensureLoopStudio() {
    if (m_loopStudio != nullptr) return;
    auto* mainWindow = static_cast<QMainWindow*>(m_app->getMainWindow());
    if (mainWindow == nullptr) return;
    m_loopStudio = new MultiViewReconLoopStudio(m_app, mainWindow);
    mainWindow->addDockWidget(Qt::RightDockWidgetArea, m_loopStudio);
    connect(m_loopStudio, &MultiViewReconLoopStudio::logMessage, m_dialog,
            &MultiViewReconDialog::appendLog);
    connect(m_loopStudio, &MultiViewReconLoopStudio::continueLoopRequested,
            this, &qMultiViewRecon::continueLoop);
    connect(m_loopStudio, &MultiViewReconLoopStudio::autoSaveConfigRequested,
            this, &qMultiViewRecon::onAutoSaveConfigRequestedFromStudio);
}

void qMultiViewRecon::clearLoopCache() {
#ifdef AICore_ENABLED
    if (m_loopCache.ctx != nullptr) {
        aicore_multi_view_recon_free(m_loopCache.ctx);
        m_loopCache.ctx = nullptr;
    }
#endif
    if (!m_loopCache.statePath.isEmpty()) {
        QFile::remove(m_loopCache.statePath);
    }
    if (!m_loopCache.metaPath.isEmpty()) {
        QFile::remove(m_loopCache.metaPath);
    }
    m_loopCache = LoopStateCache();
}

QString qMultiViewRecon::makeTempStatePath(const QString& suffix) const {
    return QDir::tempPath() + QStringLiteral("/acloudviewer_loopmap_") +
           QUuid::createUuid().toString(QUuid::WithoutBraces) + suffix;
}

void qMultiViewRecon::onRunRequested(
        const MultiViewReconDialog::Settings& settings) {
    if (m_worker && m_worker->isRunning()) return;
    if (m_loopStudio != nullptr && m_loopStudio->hasPasses() &&
        m_loopStudio->needsOverwritePrompt()) {
        const MultiViewReconResult* shown = m_loopStudio->result();
        const bool sameModel =
                shown != nullptr &&
                MultiViewReconLoopState::isSameModelRun(
                        shown->modelPath, shown->architecture,
                        settings.modelPath, settings.modelVariant);
        // A new Run is never blocked on exporting the previous in-memory
        // result: the user may have replaced the input data or switched
        // models, and executeTask keeps prior results in the DB tree
        // (disabled) anyway. Remind in the console and run immediately.
        m_dialog->appendLog(
                sameModel ? tr("[MultiViewRecon] Replacing the in-memory "
                               "LoopMap result with the new run; the previous "
                               "result stays in the DB tree (disabled). Export "
                               "it from LoopMap Studio first if you need it.")
                          : tr("[MultiViewRecon] Current LoopMap result is "
                               "not exported and will be replaced by the new "
                               "run (%1). Export it from the LoopMap Studio "
                               "first if you need it.")
                                    .arg(settings.modelVariant.isEmpty()
                                                 ? tr("new model")
                                                 : settings.modelVariant));
    }
    executeTask(settings);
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

MultiViewReconWorker::Settings qMultiViewRecon::buildWorkerSettings(
        const MultiViewReconDialog::Settings& settings, bool continuation) {
    QString workerDevice = settings.device;
#ifdef AICore_ENABLED
    if (aicore_warmup_backend(workerDevice.toUtf8().constData()) != 0) {
        if (aicore_is_gpu_device(workerDevice.toUtf8().constData())) {
            workerDevice = QStringLiteral("cpu");
            if (m_dialog != nullptr) {
                m_dialog->appendLog(
                        tr("[MultiViewRecon] GPU backend unavailable — "
                           "using CPU for this run."));
            }
        }
    }
#endif
    MultiViewReconWorker::Settings ws;
    ws.modelPath = settings.modelPath;
    ws.imagePaths = settings.imagePaths;
    ws.threads = settings.threads;
    ws.device = workerDevice;
    ws.imageSize = settings.imageSize;
    ws.resizeMode = settings.resizeMode;
    ws.outSizeOriginal = settings.outSizeOriginal;
    ws.addPointCloud = settings.addPointCloud;
    ws.addDepthRasters = settings.addDepthRasters;
    ws.addPerViewClouds = settings.addPerViewClouds;
    ws.responsiveStreaming = settings.responsiveStreaming;
    ws.minConf = settings.minConf;
    // pi4 page: video sampling (official loader) + dense motion tracking;
    // the per-frame dense points feed the scene studio.
    ws.videoPath = settings.videoPath;
    ws.stride = settings.stride;
    ws.maxFrames = settings.maxFrames;
    ws.tracking = settings.pi4Input && settings.tracking;
    ws.queryFrame = settings.queryFrame;
    ws.keepFramePoints = settings.pi4Input;
    ws.bundleAdjust = settings.bundleAdjust;
    ws.loopMaxSteps = settings.loopMaxSteps;
    ws.loopCutoff = settings.loopCutoff;
    ws.loopPatience = settings.loopPatience;
    ws.loopDecodeSteps = settings.loopDecodeSteps;
    ws.loopDecodeAll = settings.loopDecodeAll;
    ws.loopF32Accuracy = settings.loopF32Accuracy;
    // LoopMap page video input + keyframe-SLAM selection.
    ws.loopSlam = settings.loopSlam;
    ws.loopVideoPath = settings.loopVideoPath;
    ws.loopVideoFps = settings.loopVideoFps;
    ws.loopSlamFps = settings.loopSlamFps;
    ws.loopSlamMaxKeyframes = settings.loopSlamMaxKeyframes;
    ws.loopSlamTokenBudget = settings.loopSlamTokenBudget;
    ws.loopSlamKeyframeHz = settings.loopSlamKeyframeHz;
    ws.loopSlamMinKeyframeHz = settings.loopSlamMinKeyframeHz;
    ws.loopAccelerate = settings.loopAccelerate;
    ws.loopAccelerateBackend = settings.loopAccelerateBackend;
    ws.loopMemoryPreset = settings.loopMemoryPreset;
    ws.loopQuantizeWeights = settings.loopQuantizeWeights;
    ws.loopChunkTokens = settings.loopChunkTokens;
    ws.loopRetainedOutputs = settings.loopRetainedOutputs;
    ws.loopNumGpus = settings.loopNumGpus;
    if (continuation) {
        // The retained timeline/processed images replace disk inputs; skip
        // the reference discovery/validation (the stored anchor is reused).
        return ws;
    }
    const bool pi4Video = !settings.videoPath.isEmpty();
    const bool loopVideo = !settings.loopVideoPath.isEmpty();
    if (!settings.refImagesPath.isEmpty()) {
        // The user's own camera positions (model_aligner text). Names are
        // matched against the resolved paths, so DB-staged copies (random
        // file names) are not matched and fail the run loudly.
        ws.refImagesPath = settings.refImagesPath;
        ws.refIsGps = settings.refIsGps;
    } else if (settings.anchorToReferenceFrame && !pi4Video && !loopVideo) {
        MultiViewReconModelEntry modelEntry;
        const bool knownModel = MultiViewReconHelpers::findModelByFilename(
                QFileInfo(settings.modelPath).fileName(), &modelEntry);
        if (knownModel &&
            !MultiViewReconHelpers::publishesCameraPoses(modelEntry.variant)) {
            if (m_dialog != nullptr) {
                m_dialog->appendLog(
                        tr("[MultiViewRecon] %1 publishes no camera poses; "
                           "the benchmark reference-frame anchor is not "
                           "applicable and the result keeps the model's own "
                           "camera frame.")
                                .arg(modelEntry.displayName));
            }
        } else {
            // Resolved paths: DB-staged copies never sit in a benchmark scene.
            ws.gtMetaPath = MultiViewReconSceneMeta::discover(ws.imagePaths);
            if (ws.gtMetaPath.isEmpty() && m_dialog != nullptr) {
                m_dialog->appendLog(
                        tr("[MultiViewRecon] Not a benchmark scene (no "
                           "scene_meta.json beside images/) and no reference "
                           "cameras file: the result keeps the model's "
                           "official output frame and unit."));
            }
        }
    }
    return ws;
}

void qMultiViewRecon::startWorker(const MultiViewReconWorker::Settings& ws,
                                  bool continuation) {
    m_workerIsContinuation = continuation;
    m_lastTaskLoopMap = false;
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

void qMultiViewRecon::executeTask(
        const MultiViewReconDialog::Settings& settings) {
    if (m_worker && m_worker->isRunning()) return;
    clearLoopCache();

    // Materialized-result lifecycle: keep every previous run in the DB tree
    // but uncheck (disable) its top-level group instead of deleting it. Each
    // export owns a unique root folder name, so users can compare runs and
    // remove old ones manually from the DB tree. The scene / loop studios
    // hold pointers into the previous subtree: detach them first.
    if (m_sceneStudio) m_sceneStudio->reset();
    if (m_loopStudio) m_loopStudio->reset();
    if (m_app != nullptr) {
        ccHObject* root = m_app->dbRootObject();
        if (root != nullptr) {
            int disabled = 0;
            for (unsigned i = 0; i < root->getChildrenNumber(); ++i) {
                ccHObject* child = root->getChild(i);
                if (child == nullptr || !isStagedReconName(child->getName())) {
                    continue;
                }
                if (child->isEnabled()) {
                    child->setEnabled(false);
                    ++disabled;
                }
            }
            if (disabled > 0) {
                ecvRedrawScope scope(false, false);
                if (m_dialog != nullptr) {
                    m_dialog->appendLog(
                            tr("[MultiViewRecon] Kept %1 previous result "
                               "group(s) disabled in the DB tree.")
                                    .arg(disabled));
                }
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
    const bool loopVideo = !settings.loopVideoPath.isEmpty();
    if (settings.modelPath.isEmpty()) {
        m_dialog->appendLog(tr("[Error] Model required."));
        return;
    }
    if (settings.imagePaths.isEmpty() && !pi4Video && !loopVideo) {
        m_dialog->appendLog(tr("[Error] No input images."));
        return;
    }

    MultiViewReconDialog::Settings workerSettings = settings;
    // pi4 Video input / LoopMap video input: the worker samples the video
    // itself; the image list (and its DB staging) is not part of that run.
    if (pi4Video || loopVideo) workerSettings.imagePaths.clear();
    if (!workerSettings.imagePaths.isEmpty() &&
        !resolveInputPaths(workerSettings)) {
        m_dialog->appendLog(tr("[Error] No resolvable input images."));
        return;
    }

    m_currentSettings = settings;
    MultiViewReconWorker::Settings ws =
            buildWorkerSettings(workerSettings, false);
    m_pendingStatePath = makeTempStatePath(QStringLiteral(".lmapstate"));
    m_pendingStateMetaPath = makeTempStatePath(QStringLiteral(".json"));
    ws.loopStatePath = m_pendingStatePath;
    ws.loopStateMetaPath = m_pendingStateMetaPath;
    startWorker(ws, false);
}

void qMultiViewRecon::cancelTask() {
    if (m_worker && m_worker->isRunning()) m_worker->requestTaskCancel();
}

bool qMultiViewRecon::loopStateCacheUsable(QString* reason) const {
    const auto fail = [reason](const QString& why) {
        if (reason != nullptr) *reason = why;
        return false;
    };
    if (!m_loopCache.valid) {
        return fail(QStringLiteral("no cached LoopMap state"));
    }
    if (m_loopCache.statePath.isEmpty() ||
        !QFileInfo::exists(m_loopCache.statePath) ||
        QFileInfo(m_loopCache.statePath).size() <= 0) {
        return fail(QStringLiteral("state file missing"));
    }
    if (m_loopCache.metaPath.isEmpty() ||
        !QFileInfo::exists(m_loopCache.metaPath)) {
        return fail(QStringLiteral("state metadata missing"));
    }
    MultiViewReconLoopState::StateMetadata cached;
    QString error;
    if (!MultiViewReconLoopState::readMetadata(m_loopCache.metaPath, &cached,
                                               &error)) {
        return fail(error);
    }
    if (!MultiViewReconLoopState::metadataMatches(m_loopCache.expected, cached,
                                                  &error)) {
        return fail(error);
    }
    return true;
}

void qMultiViewRecon::continueLoop(int morePasses) {
    if (m_dialog == nullptr) return;
    if (m_worker && m_worker->isRunning()) {
        m_dialog->appendLog(
                tr("[MultiViewRecon] Busy: wait for the current task to finish "
                   "before continuing the loop."));
        return;
    }
    if (m_loopStudio == nullptr || !m_loopStudio->hasPasses()) {
        m_dialog->appendLog(
                tr("[MultiViewRecon] Reconstruct first, then continue the "
                   "loop."));
        return;
    }
    const MultiViewReconResult* shown = m_loopStudio->result();
    if (shown == nullptr || shown->architecture != QStringLiteral("loopmap")) {
        m_dialog->appendLog(
                tr("[MultiViewRecon] Reconstruct first, then continue the "
                   "loop."));
        return;
    }
    if (morePasses < 1) {
        m_dialog->appendLog(tr("[MultiViewRecon] Run at least one more pass."));
        return;
    }
    const int done = shown->loopExecutedSteps > 0 ? shown->loopExecutedSteps
                                                  : shown->loopMaxSteps;
    const int total = done + morePasses;
    MultiViewReconDialog::Settings next = m_currentSettings;
    next.loopMaxSteps = total;
    if (next.loopDecodeAll) {
        next.loopDecodeSteps.clear();
    } else {
        // Upstream continue_loop keeps every pass already decoded (the old
        // K_stop becomes K<old> when the moving rule fires between passes)
        // and decodes the new last pass (plus every new pass with Decode all
        // passes). A fresh loop decodes its endpoint, the listed passes and
        // stops after the last listed pass, so total must be listed too.
        std::vector<int> steps = next.loopDecodeSteps;
        for (const MultiViewReconLoopPass& pass : shown->loopPasses)
            steps.push_back(pass.step);
        if (shown->loopStopStep > 0) steps.push_back(shown->loopStopStep);
        if (shown->loopExecutedSteps > 0)
            steps.push_back(shown->loopExecutedSteps);
        steps.push_back(total);
        std::sort(steps.begin(), steps.end());
        steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
        steps.erase(std::remove_if(steps.begin(), steps.end(),
                                   [total](int step) {
                                       return step < 1 || step > total;
                                   }),
                    steps.end());
        next.loopDecodeSteps = steps;
    }
    m_currentSettings = next;
    const bool hasRetainedImages =
            shown->viewCount > 0 &&
            shown->loopImages.size() == shown->viewCount &&
            shown->denseHeight > 0 && shown->denseWidth > 0;
    QString stateReason;
    const bool stateUsable = loopStateCacheUsable(&stateReason);
    const auto mode = MultiViewReconLoopState::chooseContinueMode(
            morePasses, stateUsable, hasRetainedImages);
    if (mode == MultiViewReconLoopState::ContinueMode::FullRerun &&
        !hasRetainedImages && !stateUsable) {
        m_dialog->appendLog(
                tr("[MultiViewRecon] Continue the loop: no cached loop state "
                   "or retained images; running a fresh loop."));
        executeTask(next);
        return;
    }
    if (m_loopCache.statePath.isEmpty()) {
        m_loopCache.statePath = makeTempStatePath(QStringLiteral(".lmapstate"));
        m_loopCache.metaPath = makeTempStatePath(QStringLiteral(".json"));
    }
    MultiViewReconWorker::Settings ws = buildWorkerSettings(next, true);
    MultiViewReconLoopState::MultiViewReconLoopResume resume;
    resume.enabled = true;
    resume.mode = static_cast<int>(mode);
    resume.statePath = m_loopCache.statePath;
    resume.metaPath = m_loopCache.metaPath;
    resume.prevExecutedSteps = done;
    resume.prevStopStep = shown->loopStopStep;
    resume.prevStopped = shown->loopStopped;
    resume.prevMaxSteps = shown->loopMaxSteps > 0 ? shown->loopMaxSteps : done;
    resume.totalMaxSteps = total;
    resume.denseHeight = shown->denseHeight;
    resume.denseWidth = shown->denseWidth;
    for (const MultiViewReconLoopPass& pass : shown->loopPasses) {
        resume.prevDecodedSteps.append(pass.step);
    }
    resume.loopImages = shown->loopImages;
    resume.frameLabels = shown->frameLabels;
    resume.originalInputPaths = next.imagePaths;
    resume.sourceLabel = shown->sourceLabel;
    resume.sourcePath = shown->sourcePath;
    resume.sourceFps = shown->sourceFps;
    resume.sourceFrameIndices = shown->sourceFrameIndices;
    resume.loopSlam = shown->loopSlam;
    resume.loopSourceFrameCount = shown->loopSourceFrameCount;
    resume.loopKeyframePositions = shown->loopKeyframePositions;
    resume.loopTimestamps = shown->loopTimestamps;
    resume.loopTimestampSource = shown->loopTimestampSource;
    resume.loopSequenceLabels = shown->loopSequenceLabels;
    resume.loopKeyframeStride = shown->loopKeyframeStride;
    resume.loopPatchesPerFrame = shown->loopPatchesPerFrame;
    resume.loopStreamHz = shown->loopStreamHz;
    resume.loopKeyframeTokenBudget = shown->loopKeyframeTokenBudget;
    resume.loopKeyframeMaxKeyframes = shown->loopKeyframeMaxKeyframes;
    resume.loopKeyframeHz = shown->loopKeyframeHz;
    resume.loopKeyframeMinKeyframeHz = shown->loopKeyframeMinKeyframeHz;
    resume.loopDecodeAll = next.loopDecodeAll;
    resume.anchored = shown->loopAnchored;
    resume.anchorR = shown->loopAnchorR;
    resume.anchorT = shown->loopAnchorT;
    resume.anchorS = shown->loopAnchorS;
    resume.referenceFrame = shown->referenceFrame;
    resume.referenceScale = shown->referenceScale;
    for (int k = 0; k < 3; ++k) {
        resume.referenceOffset[k] = shown->referenceOffset[k];
    }
    resume.modelPath =
            shown->modelPath.isEmpty() ? next.modelPath : shown->modelPath;
    resume.modelDigest = m_loopCache.modelDigest;
    resume.inputDigest = m_loopCache.inputDigest;
    resume.prevLoadSeconds = shown->loopLoadSeconds;
    resume.prevLoopSeconds = shown->loopLoopSeconds;
    resume.accelerateResolved = shown->loopAccelerateResolved;
    resume.memoryResolved = shown->loopMemoryResolved;
    ws.loopResume = resume;
    ws.loopStatePath = resume.statePath;
    ws.loopStateMetaPath = resume.metaPath;
    if (m_loopCache.ctx != nullptr) {
        ws.loopReuseContext = m_loopCache.ctx;
        m_loopCache.ctx = nullptr;
    }
    const QString modeName =
            mode == MultiViewReconLoopState::ContinueMode::ResumeState
                    ? QStringLiteral("resume_state")
            : mode == MultiViewReconLoopState::ContinueMode::
                                    RebuildStateThenResume
                    ? QStringLiteral("rebuild_state_resume")
                    : QStringLiteral("full_rerun_retained_images");
    m_dialog->appendLog(
            tr("[MultiViewRecon] Continue the loop: pass %1 -> %2 (%3 more "
               "pass(es)).")
                    .arg(done)
                    .arg(total)
                    .arg(morePasses));
    m_dialog->appendLog(
            tr("[MultiViewRecon] LoopMap continue mode: %1%2.")
                    .arg(modeName, stateUsable ? QString()
                                               : QStringLiteral(" (%1)").arg(
                                                         stateReason)));
    startWorker(ws, true);
}

void qMultiViewRecon::applyAutoSaveConfig(bool enabled, const QString& dir) {
    const QString trimmed = dir.trimmed();
    m_currentSettings.loopAutoSave = enabled;
    m_currentSettings.loopAutoSaveDir = trimmed;
    if (m_loopStudio != nullptr) {
        m_loopStudio->setAutoSaveConfig(enabled, trimmed);
    }
    if (!enabled) return;
    QString reason;
    if (!MultiViewReconLoopState::autoSaveDirectoryValid(trimmed, &reason)) {
        if (m_dialog != nullptr) {
            m_dialog->appendLog(
                    tr("[Warning] LoopMap auto-save folder invalid: %1")
                            .arg(reason));
        }
        if (m_loopStudio != nullptr) {
            m_loopStudio->notifyAutoSaveResult(false, trimmed, reason);
        }
        return;
    }
    if (m_loopStudio != nullptr && m_loopStudio->hasPasses() &&
        m_loopStudio->result() != nullptr &&
        m_loopStudio->result()->architecture == QStringLiteral("loopmap") &&
        !m_loopStudio->autoSaved()) {
        autoSaveCurrentLoopResult();
    }
}

void qMultiViewRecon::onLoopAutoSaveChanged(bool enabled, const QString& dir) {
    applyAutoSaveConfig(enabled, dir);
}

void qMultiViewRecon::onAutoSaveConfigRequestedFromStudio(bool enabled,
                                                          const QString& dir) {
    if (m_dialog != nullptr) {
        m_dialog->setLoopAutoSaveConfigTransient(enabled, dir);
    }
    applyAutoSaveConfig(enabled, dir);
}

MultiViewReconLoopExport::RunFolderOptions
qMultiViewRecon::loopRunFolderOptions(
        const MultiViewReconResult& result) const {
    MultiViewReconLoopExport::RunFolderOptions options;
    options.source = result.sourcePath.isEmpty() ? result.sourceLabel
                                                 : result.sourcePath;
    options.timestampSource = result.loopTimestampSource;
    options.streamHz = result.loopStreamHz;
    options.patchesPerFrame = result.loopPatchesPerFrame;
    options.stride = result.loopKeyframeStride;
    options.tokenBudget = result.loopKeyframeTokenBudget;
    options.maxKeyframes = result.loopKeyframeMaxKeyframes;
    options.keyframeHz = result.loopKeyframeHz;
    options.minKeyframeHz = result.loopKeyframeMinKeyframeHz;
    options.maxSteps = result.loopMaxSteps;
    options.cutoff = result.loopCutoff;
    options.patience = result.loopPatience;
    options.accelerate = result.loopAccelerateResolved;
    options.memoryEfficient =
            !result.loopMemoryResolved.isEmpty() &&
            result.loopMemoryResolved != QStringLiteral("off");
    options.numGpus = result.loopNumGpus;
    options.loadSeconds = result.loopLoadSeconds;
    options.loopSeconds = result.loopLoopSeconds;
    options.maxPoints = 2000000;
    if (result.referenceOffset[0] != 0.0 || result.referenceOffset[1] != 0.0 ||
        result.referenceOffset[2] != 0.0) {
        options.hasPlyOffset = true;
        for (int k = 0; k < 3; ++k) {
            options.plyOffset[k] = result.referenceOffset[k];
        }
    }
    return options;
}

void qMultiViewRecon::autoSaveCurrentLoopResult() {
    if (m_loopStudio == nullptr || !m_loopStudio->hasPasses()) return;
    if (!m_currentSettings.loopAutoSave) return;
    const QString dir = m_currentSettings.loopAutoSaveDir.trimmed();
    QString reason;
    if (!MultiViewReconLoopState::autoSaveDirectoryValid(dir, &reason)) {
        if (m_dialog != nullptr) {
            m_dialog->appendLog(
                    tr("[Warning] LoopMap auto-save skipped: %1").arg(reason));
        }
        m_loopStudio->notifyAutoSaveResult(false, dir, reason);
        return;
    }
    const MultiViewReconResult* result = m_loopStudio->result();
    if (result == nullptr || result->loopPasses.isEmpty()) return;
    const auto options = loopRunFolderOptions(*result);
    QString error;
    if (!MultiViewReconLoopExport::exportRunFolder(*result, dir, options,
                                                   &error)) {
        if (m_dialog != nullptr) {
            m_dialog->appendLog(
                    tr("[Warning] LoopMap auto-save failed: %1").arg(error));
        }
        m_loopStudio->notifyAutoSaveResult(false, dir, error);
        return;
    }
    m_loopStudio->notifyAutoSaveResult(true, dir, QString());
    if (m_dialog != nullptr) {
        m_dialog->appendLog(
                tr("[MultiViewRecon] Auto-saved LoopMap run folder -> %1")
                        .arg(dir));
    }
}

void qMultiViewRecon::onWorkerProgress(int current,
                                       int total,
                                       const QString& stage) {
    if (!m_dialog) return;
    m_dialog->setProgress(current, total);
    const int pct = total > 0 ? (current * 100 / total) : 0;
    QString label = stage.isEmpty() ? tr("Running...") : stage;
    label += QStringLiteral(" (%1%)").arg(pct);
    m_dialog->setTaskStage(label, pct);
}

void qMultiViewRecon::onResultReady(const MultiViewReconResult& result) {
    if (!m_app) return;
    m_lastTaskLoopMap = result.architecture == QStringLiteral("loopmap");
    if (m_workerIsContinuation) {
        handleContinueResult(result);
        return;
    }
    addResultToDb(result);
}

ccHObject* qMultiViewRecon::addLoopPassGroup(
        const MultiViewReconResult& result,
        const MultiViewReconLoopPass& pass,
        const QString& modelTag,
        const CCVector3d& globalShift,
        bool isStop,
        const MultiViewReconLoopFilter::Filters& displayFilters) {
    auto* group = new ccHObject(QStringLiteral("MultiViewReconPass_K%1_%2")
                                        .arg(pass.step)
                                        .arg(modelTag));
    group->setMetaData(QStringLiteral("MultiViewRecon"), true);
    group->setMetaData(QStringLiteral("MultiViewRecon/PassStep"),
                       static_cast<qlonglong>(pass.step));
    group->setMetaData(QStringLiteral("MultiViewRecon/PassStop"), isStop);
    MultiViewReconLoopFilter::Selection selection;
    bool haveSelection = false;
    if (MultiViewReconLoopFilter::hasDenseGrid(result, pass)) {
        QString selectError;
        if (MultiViewReconLoopFilter::selectDisplayPoints(
                    result, pass, displayFilters, {}, &selection,
                    &selectError)) {
            haveSelection = true;
        } else {
            m_dialog->appendLog(
                    tr("[Warning] LoopMap pass %1 display selection "
                       "failed: %2")
                            .arg(pass.step)
                            .arg(selectError));
        }
    }
    if (!haveSelection) {
        selection.xyz = pass.previewPoints;
        selection.rgb = pass.previewColors;
    }
    const int n = selection.pointCount();
    if (n > 0) {
        const QString cloudName = ecvPluginDbNaming::makeUnique(
                QStringLiteral("MultiViewReconPassCloud_K%1_%2")
                        .arg(pass.step)
                        .arg(modelTag),
                m_app);
        auto* cloud = new ccPointCloud(cloudName);
        if (cloud->reserve(n)) {
            for (int p = 0; p < n; ++p) {
                cloud->addPoint(CCVector3(selection.xyz[p * 3 + 0],
                                          selection.xyz[p * 3 + 1],
                                          selection.xyz[p * 3 + 2]));
            }
            if (cloud->reserveTheRGBTable()) {
                for (int p = 0; p < n; ++p) {
                    const int ci = 3 * p;
                    cloud->addRGBColor(
                            ecvColor::Rgb(selection.rgb.value(ci, 255),
                                          selection.rgb.value(ci + 1, 255),
                                          selection.rgb.value(ci + 2, 255)));
                }
                cloud->showColors(true);
            }
            cloud->setPointSize(2);
            cloud->setMetaData(QStringLiteral("MultiViewRecon"), true);
            cloud->setMetaData(QStringLiteral("MultiViewRecon/PassStep"),
                               static_cast<qlonglong>(pass.step));
            cloud->setGlobalShift(globalShift);
            cloud->setVisible(false);
            group->addChild(cloud);
        } else {
            delete cloud;
        }
    }
    if (result.viewCount > 0 &&
        pass.camPoses16.size() == result.viewCount * 16 &&
        pass.intrinsics.size() == result.viewCount * 4) {
        std::vector<float> baselines;
        for (int i = 1; i < result.viewCount; ++i) {
            const float* a = pass.camPoses16.constData() + (i - 1) * 16;
            const float* b = pass.camPoses16.constData() + i * 16;
            const float dx = b[3] - a[3];
            const float dy = b[7] - a[7];
            const float dz = b[11] - a[11];
            const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (std::isfinite(d) && d > 1e-6f) baselines.push_back(d);
        }
        const float medianBaseline = medianCameraBaseline(std::move(baselines));
        const float planeWidth =
                medianBaseline > 0.0f ? medianBaseline * kCameraBaselineFraction
                                      : kFallbackCameraDisplaySize;
        const float displaySize = planeWidth *
                                  ecvCameraSensorDisplay::kBaseCameraWidth /
                                  std::max(1, result.denseWidth);
        auto* cameras =
                new ccHObject(QStringLiteral("MultiViewReconPassCameras_K%1_%2")
                                      .arg(pass.step)
                                      .arg(modelTag));
        cameras->setMetaData(QStringLiteral("MultiViewRecon"), true);
        int added = 0;
        for (int i : MultiViewReconGeometry::camera_layer_view_indices(
                     result.viewCount)) {
            const float* pose = pass.camPoses16.constData() + (size_t)i * 16;
            bool finitePose = true;
            for (int k = 0; k < 16; ++k)
                finitePose = finitePose && std::isfinite(pose[k]);
            if (!finitePose) continue;
            const float focal = MultiViewReconGeometry::camera_layer_focal_px(
                    pass.intrinsics.value(i * 4, 0.0f), result.denseHeight);
            auto* sensor =
                    buildMapCameraSensor(pose, focal, result.denseWidth,
                                         result.denseHeight, displaySize);
            if (sensor == nullptr) continue;
            sensor->setName(QStringLiteral("MultiViewReconPassCam_K%1_%2_%3")
                                    .arg(pass.step)
                                    .arg(i + 1)
                                    .arg(modelTag));
            sensor->setMetaData(QStringLiteral("MultiViewRecon"), true);
            sensor->setVisible(false);
            cameras->addChild(sensor);
            ++added;
        }
        if (added > 0) {
            group->addChild(cameras);
        } else {
            delete cameras;
        }
    }
    {
        // Per-pass reconstructed trajectory: full camera path of this pass
        // (reconstruction: camera poses in input order; SLAM: interpolated
        // full-sequence trajectory), red #d62839 like the official project
        // page. Playback only toggles its visibility.
        const QVector<float>& poses = !pass.trajectoryPoses16.isEmpty()
                                              ? pass.trajectoryPoses16
                                              : pass.camPoses16;
        const QVector<float> centers =
                resampleTrajectoryXyz(trajectoryXyzFromPoses16(poses));
        auto* passTrajectory = makeTrajectoryPolyline(
                QStringLiteral("MultiViewReconPassTrajectory_K%1_%2")
                        .arg(pass.step)
                        .arg(modelTag),
                centers, globalShift, kLoopTrajectoryColor,
                QStringLiteral("reconstructed"));
        if (passTrajectory != nullptr) {
            passTrajectory->setMetaData(
                    QStringLiteral("MultiViewRecon/PassStep"),
                    static_cast<qlonglong>(pass.step));
            passTrajectory->setMetaData(
                    QStringLiteral("MultiViewRecon/PassStop"), isStop);
            passTrajectory->setVisible(false);
            group->addChild(passTrajectory);
        }
    }
    return group;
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
        // Grouped layout: one uniquely named root folder per run holding the
        // cloud, the depth folder, the confidence folder and the camera
        // folder — flat 16-raster dumps made the DB tree unmanageable and a
        // fixed name could not tell repeated exports apart.
        const QString rootName = ecvPluginDbNaming::makeUnique(
                QStringLiteral("MultiViewRecon_%1_%2").arg(modelTag, deviceTag),
                m_app);
        auto* rootGroup = new ccHObject(rootName);
        rootGroup->setMetaData(QStringLiteral("MultiViewRecon"), true);
        dbStage = QStringLiteral("depth/conf/cam folders");
        ccHObject* mergedCloud = nullptr;     // the DB selection target
        ccHObject* loopPassFolder = nullptr;  // LoopMap iteration passes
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

        // LoopMap iteration studio inputs: one display cloud + (optional)
        // camera frusta per decoded pass. The studio plays these entities
        // (visibility/style only, no DB-tree edits) and exports them via
        // MultiViewReconLoopExport. A pass folder is built for every LoopMap
        // run with decoded passes (including a single K_stop pass) so the
        // display/camera/filter controls stay usable; Play/slider only
        // activate with more than one pass, matching the upstream viewer
        // (which hides the K slider when there are fewer than two passes).
        // The merged cloud is unchecked whenever the pass folder exists so it
        // does not occlude the pass clouds.
        if (result.architecture == QStringLiteral("loopmap") &&
            !result.loopPasses.isEmpty()) {
            dbStage = QStringLiteral("LoopMap pass folder");
            loopPassFolder = new ccHObject(
                    QStringLiteral("MultiViewReconPasses_%1").arg(modelTag));
            loopPassFolder->setMetaData(QStringLiteral("MultiViewRecon"), true);
            MultiViewReconLoopFilter::Filters displayFilters;
            displayFilters.maxPoints =
                    MultiViewReconLoopFilter::viewerMaxPoints(
                            (int)result.loopPasses.size());
            for (const MultiViewReconLoopPass& pass : result.loopPasses) {
                ccHObject* group =
                        addLoopPassGroup(result, pass, modelTag, globalShift,
                                         pass.isStop, displayFilters);
                if (group != nullptr) loopPassFolder->addChild(group);
            }
            rootGroup->addChild(loopPassFolder);
            if (mergedCloud != nullptr) {
                mergedCloud->setEnabled(false);
                m_dialog->appendLog(tr(
                        "[MultiViewRecon] Merged cloud unchecked while the "
                        "LoopMap iteration studio plays the decoded passes."));
            }
        }
        // Ground-truth/reference camera trajectory overlay (project-page
        // parity: charcoal GT path over the red per-pass reconstructed paths).
        if (!result.gtTrajectoryPoints.isEmpty()) {
            const QVector<float> gtCenters =
                    resampleTrajectoryXyz(result.gtTrajectoryPoints);
            if (gtCenters.size() / 3 >= 2) {
                const QString gtName = ecvPluginDbNaming::makeUnique(
                        QStringLiteral("MultiViewReconGtTrajectory_%1")
                                .arg(modelTag),
                        m_app);
                auto* gtTrajectory = makeTrajectoryPolyline(
                        gtName, gtCenters, globalShift, kGtTrajectoryColor,
                        QStringLiteral("ground_truth"));
                if (gtTrajectory != nullptr) {
                    gtTrajectory->setMetaData(
                            QStringLiteral("MultiViewRecon/GtTrajectory"),
                            true);
                    gtTrajectory->setMetaData(
                            QStringLiteral("MultiViewRecon/Points"),
                            static_cast<qlonglong>(gtCenters.size() / 3));
                    gtTrajectory->setEnabled(true);
                    gtTrajectory->setVisible(true);
                    rootGroup->addChild(gtTrajectory);
                    m_dialog->appendLog(
                            tr("[MultiViewRecon] Added GT trajectory '%1' "
                               "(%2 camera(s), charcoal).")
                                    .arg(gtName)
                                    .arg(gtCenters.size() / 3));
                }
            }
        }
        // Keyframe-SLAM trajectory: the interpolated full-sequence camera
        // path of the displayed pass (K_stop) as a thin polyline, matching
        // the upstream viewer's dark interpolated line.
        if (result.architecture == QStringLiteral("loopmap") &&
            result.loopSlam && result.loopSourceFrameCount > 1 &&
            !result.loopPasses.isEmpty()) {
            const MultiViewReconLoopPass* primary = nullptr;
            for (const MultiViewReconLoopPass& pass : result.loopPasses) {
                if (pass.step == result.loopStopStep) primary = &pass;
            }
            if (primary == nullptr) {
                for (const MultiViewReconLoopPass& pass : result.loopPasses) {
                    if (pass.isStop) primary = &pass;
                }
            }
            if (primary == nullptr) primary = &result.loopPasses.last();
            if (primary != nullptr &&
                primary->trajectoryPoses16.size() ==
                        result.loopSourceFrameCount * 16) {
                dbStage = QStringLiteral("SLAM trajectory");
                const int frames = result.loopSourceFrameCount;
                const int keepCount = std::min(frames, 2001);
                std::vector<int> keep;
                keep.reserve((size_t)keepCount);
                if (keepCount == frames) {
                    for (int i = 0; i < frames; ++i) keep.push_back(i);
                } else {
                    for (int k = 0; k < keepCount; ++k) {
                        const double t = double(k) * double(frames - 1) /
                                         double(keepCount - 1);
                        keep.push_back(int(std::lround(t)));
                    }
                    std::sort(keep.begin(), keep.end());
                    keep.erase(std::unique(keep.begin(), keep.end()),
                               keep.end());
                }
                const QString polyName = ecvPluginDbNaming::makeUnique(
                        QStringLiteral("MultiViewReconTrajectory_%1")
                                .arg(modelTag),
                        m_app);
                auto* vertices = new ccPointCloud(polyName +
                                                  QStringLiteral("_vertices"));
                vertices->setGlobalShift(globalShift);
                if (vertices->reserve((unsigned)keep.size())) {
                    for (int idx : keep) {
                        const float* pose =
                                primary->trajectoryPoses16.constData() +
                                (size_t)idx * 16;
                        if (std::isfinite(pose[3]) && std::isfinite(pose[7]) &&
                            std::isfinite(pose[11])) {
                            vertices->addPoint(
                                    CCVector3(pose[3], pose[7], pose[11]));
                        }
                    }
                    if (vertices->size() >= 2) {
                        auto* polyline = new ccPolyline(vertices);
                        polyline->addPointIndex(0, vertices->size());
                        polyline->addChild(vertices);
                        vertices->setVisible(false);
                        polyline->setName(polyName);
                        polyline->setClosed(false);
                        polyline->setWidth(kTrajectoryLineWidth);
                        polyline->setColor(kLoopTrajectoryColor);
                        polyline->showColors(true);
                        polyline->setMetaData(QStringLiteral("MultiViewRecon"),
                                              true);
                        polyline->setMetaData(
                                QStringLiteral("MultiViewRecon/LoopSlam"),
                                true);
                        polyline->setMetaData(
                                QStringLiteral("MultiViewRecon/TrajectoryKind"),
                                QStringLiteral("reconstructed"));
                        polyline->setMetaData(
                                QStringLiteral("MultiViewRecon/Keyframes"),
                                static_cast<qlonglong>(
                                        result.loopKeyframePositions.size()));
                        // The per-pass trajectories under each pass group own
                        // the animated path; this K_stop entity stays hidden
                        // to avoid drawing a duplicate static red line.
                        polyline->setVisible(false);
                        rootGroup->addChild(polyline);
                    } else {
                        delete vertices;
                    }
                } else {
                    delete vertices;
                }
            }
        }
        if (rootGroup->getChildrenNumber() == 0) {
            delete rootGroup;
            return;
        }
        // pi4 scene studio: per-frame static clouds + dynamic layer + track
        // polylines under the run group, driven by the official viewer rules.
        if (!result.framePoints.isEmpty() && !result.frameImages.isEmpty()) {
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
        if (result.architecture == QStringLiteral("loopmap") &&
            !result.loopPasses.isEmpty()) {
            ensureLoopStudio();
            if (m_loopStudio != nullptr &&
                m_loopStudio->setPasses(result, rootGroup, loopPassFolder,
                                        modelTag, globalShift)) {
                m_dialog->appendLog(
                        tr("[MultiViewRecon] LoopMap iteration studio: %1 "
                           "decoded pass(es)%2.")
                                .arg(result.loopPasses.size())
                                .arg(result.loopPasses.size() > 1
                                             ? tr(", play-through active")
                                             : tr(" (tick 'Decode all passes' "
                                                  "in the LoopMap page for "
                                                  "iteration playback)")));
                m_loopStudio->show();
                m_loopStudio->raise();
                if (result.loopPasses.size() > 1) {
                    m_loopStudio->setPlaying(true);
                }
            }
            if (m_loopStudio != nullptr) {
                m_loopCache = LoopStateCache();
                m_loopCache.valid = result.loopStateSaved &&
                                    !result.loopStatePath.isEmpty();
                m_loopCache.statePath = result.loopStatePath;
                m_loopCache.metaPath = result.loopStateMetaPath;
                m_loopCache.modelDigest = result.loopModelDigest;
                m_loopCache.inputDigest = result.loopInputDigest;
                m_loopCache.rootGroup = rootGroup;
                m_loopCache.passFolder = loopPassFolder;
                m_loopCache.modelTag = modelTag;
                m_loopCache.globalShift = globalShift;
                MultiViewReconLoopState::StateMetadata expected;
                expected.modelDigest = result.loopModelDigest;
                expected.inputDigest = result.loopInputDigest;
                expected.viewCount = result.viewCount;
                expected.height = result.denseHeight;
                expected.width = result.denseWidth;
                expected.accelerate = m_currentSettings.loopAccelerate;
                expected.accelerateBackend =
                        m_currentSettings.loopAccelerateBackend;
                expected.memoryPreset = m_currentSettings.loopMemoryPreset;
                expected.quantizeWeights =
                        m_currentSettings.loopQuantizeWeights;
                expected.chunkTokens = m_currentSettings.loopChunkTokens;
                expected.retainedOutputs =
                        m_currentSettings.loopRetainedOutputs;
                expected.f32Accuracy = m_currentSettings.loopF32Accuracy;
                expected.numGpus = m_currentSettings.loopNumGpus;
                expected.cutoff = m_currentSettings.loopCutoff;
                expected.patience = m_currentSettings.loopPatience;
                expected.accelerateResolved = result.loopAccelerateResolved;
                expected.memoryResolved = result.loopMemoryResolved;
                expected.maxSteps = result.loopMaxSteps;
                expected.stepsDone = result.loopExecutedSteps;
                expected.stopStep = result.loopStopStep;
                expected.stopped = result.loopStopped;
                m_loopCache.expected = expected;
                m_loopStudio->setAutoSaveConfig(
                        m_currentSettings.loopAutoSave,
                        m_currentSettings.loopAutoSaveDir);
                autoSaveCurrentLoopResult();
            }
        }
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

void qMultiViewRecon::handleContinueResult(const MultiViewReconResult& result) {
    if (m_app == nullptr || m_dialog == nullptr || m_loopStudio == nullptr) {
        return;
    }
    try {
        ccHObject* passFolder = m_loopCache.passFolder;
        if (passFolder == nullptr) {
            m_dialog->appendLog(
                    tr("[Warning] Continue the loop result ignored: pass "
                       "folder unavailable."));
            return;
        }
        const MultiViewReconResult* oldResult = m_loopStudio->result();
        QVector<int> oldSteps;
        int mergedStop = 0;
        if (oldResult != nullptr) {
            for (const MultiViewReconLoopPass& pass : oldResult->loopPasses) {
                oldSteps.append(pass.step);
                mergedStop = std::max(mergedStop, pass.step);
            }
        }
        QVector<MultiViewReconLoopPass> newPasses;
        for (const MultiViewReconLoopPass& pass : result.loopPasses) {
            if (oldSteps.contains(pass.step)) continue;
            newPasses.append(pass);
            mergedStop = std::max(mergedStop, pass.step);
        }
        std::sort(newPasses.begin(), newPasses.end(),
                  [](const MultiViewReconLoopPass& a,
                     const MultiViewReconLoopPass& b) {
                      return a.step < b.step;
                  });
        if (mergedStop <= 0) mergedStop = std::max(result.loopStopStep, 1);
        const int oldCount =
                oldResult != nullptr ? oldResult->loopPasses.size() : 0;
        MultiViewReconLoopFilter::Filters displayFilters;
        displayFilters.maxPoints = MultiViewReconLoopFilter::viewerMaxPoints(
                std::max(1, oldCount + (int)newPasses.size()));
        QStringList appended;
        for (const MultiViewReconLoopPass& pass : newPasses) {
            ccHObject* group = addLoopPassGroup(
                    result, pass, m_loopCache.modelTag, m_loopCache.globalShift,
                    pass.step == mergedStop, displayFilters);
            if (group == nullptr) continue;
            passFolder->addChild(group);
            m_app->addToDB(group, false, false, false, true);
            appended << QString::number(pass.step);
        }
        // Relabel K_stop on every existing/new pass group and its per-pass
        // trajectory metadata (old child nodes stay untouched).
        for (unsigned gi = 0; gi < passFolder->getChildrenNumber(); ++gi) {
            ccHObject* group = passFolder->getChild(gi);
            if (group == nullptr) continue;
            const int step =
                    (int)group
                            ->getMetaData(QStringLiteral("MultiViewRecon/"
                                                         "PassStep"))
                            .toLongLong();
            const bool stop = step == mergedStop;
            group->setMetaData(QStringLiteral("MultiViewRecon/PassStop"), stop);
            for (unsigned ci = 0; ci < group->getChildrenNumber(); ++ci) {
                ccHObject* child = group->getChild(ci);
                if (child == nullptr) continue;
                const QVariant childStep = child->getMetaData(
                        QStringLiteral("MultiViewRecon/PassStep"));
                if (childStep.isValid()) {
                    child->setMetaData(
                            QStringLiteral("MultiViewRecon/PassStop"), stop);
                }
            }
        }
        m_app->updateUI();
        if (!m_loopStudio->appendResult(result)) {
            m_dialog->appendLog(
                    tr("[Warning] Continue the loop merged no new pass."));
        }
        if (result.loopStateSaved && !result.loopStatePath.isEmpty()) {
            m_loopCache.valid = true;
            m_loopCache.statePath = result.loopStatePath;
            m_loopCache.metaPath = result.loopStateMetaPath;
            if (!result.loopModelDigest.isEmpty()) {
                m_loopCache.modelDigest = result.loopModelDigest;
                m_loopCache.expected.modelDigest = result.loopModelDigest;
            }
            if (!result.loopInputDigest.isEmpty()) {
                m_loopCache.inputDigest = result.loopInputDigest;
                m_loopCache.expected.inputDigest = result.loopInputDigest;
            }
        }
        m_loopStudio->setAutoSaveConfig(m_currentSettings.loopAutoSave,
                                        m_currentSettings.loopAutoSaveDir);
        autoSaveCurrentLoopResult();
        m_dialog->appendLog(
                tr("[MultiViewRecon] Continue the loop: appended pass(es) "
                   "[%1], K_stop now pass %2.")
                        .arg(appended.join(QLatin1Char(',')))
                        .arg(mergedStop));
    } catch (const std::exception& e) {
        aicore_inference_log::log(
                QStringLiteral(
                        "[Error] [MultiViewRecon] Continue DB append failed: "
                        "%1")
                        .arg(QString::fromUtf8(e.what())));
    } catch (...) {
        aicore_inference_log::log(
                QStringLiteral("[Error] [MultiViewRecon] Continue DB append "
                               "failed: unknown exception"));
    }
}

void qMultiViewRecon::onTaskFinished(bool success) {
    m_dialog->setRunning(false);
    bool cancelled = false;
    if (m_worker) {
        cancelled = m_worker->wasCancelled();
        struct aicore_multi_view_recon_ctx* keep = nullptr;
        if (success && m_lastTaskLoopMap && m_loopCache.passFolder != nullptr) {
            keep = m_worker->takeContextOnMainThread();
        }
        if (keep != nullptr) {
#ifdef AICore_ENABLED
            if (m_loopCache.ctx != nullptr) {
                aicore_multi_view_recon_free(m_loopCache.ctx);
            }
#endif
            m_loopCache.ctx = keep;
        } else {
            m_worker->releaseContextOnMainThread();
        }
        m_worker->deleteLater();
        m_worker = nullptr;
    }
    if (!success) {
        if (!m_workerIsContinuation) {
            if (!m_pendingStatePath.isEmpty()) {
                QFile::remove(m_pendingStatePath);
            }
            if (!m_pendingStateMetaPath.isEmpty()) {
                QFile::remove(m_pendingStateMetaPath);
            }
            m_pendingStatePath.clear();
            m_pendingStateMetaPath.clear();
        }
        if (!cancelled) m_dialog->appendLog(tr("[Error] Task failed."));
    } else if (!m_workerIsContinuation) {
        if (!m_lastTaskLoopMap) {
            if (!m_pendingStatePath.isEmpty()) {
                QFile::remove(m_pendingStatePath);
            }
            if (!m_pendingStateMetaPath.isEmpty()) {
                QFile::remove(m_pendingStateMetaPath);
            }
        }
        m_pendingStatePath.clear();
        m_pendingStateMetaPath.clear();
    }
    clearStagedInputFiles();
    m_workerIsContinuation = false;
    m_dialog->setTaskFinished(success);
}
