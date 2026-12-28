// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// LoopMap demo-compatible exports (upstream loopmap-ggml demo/CLI):
//   NumPy (.npz): images (V,3,H,W) f32, camera_to_world (V,4,4),
//                 intrinsics (V,3,3), depth (V,H,W), points (V,H,W,3),
//                 refinement_steps, frames (+ keyframes for SLAM).
//   3D scene (.glb): display points + camera frustum nodes (camera_000...),
//                 OpenCV -> glTF axes, scene-centered like the upstream
//                 viewer.
//   COLMAP (.zip): modern sparse/0 binary model (rigs/frames/cameras/images/
//                 points3D.bin) + images/frame_000001.png (upstream
//                 loopmap.utils.colmap.write_colmap_zip).
//   TUM trajectory (.txt): timestamp tx ty tz qx qy qz qw
//                 (`trajectory_tum.txt` in demo_slam.py).
//   SLAM trajectory (.npz): camera_to_world, intrinsics, is_keyframe,
//                 keyframes, frames, timestamps, timestamp_source,
//                 stop_step, trajectory_step and per-pass
//                 camera_to_world_K<k>.
// ----------------------------------------------------------------------------

#pragma once

#include <QString>
#include <QVector>

#include "MultiViewReconLoopFilter.h"
#include "MultiViewReconWorker.h"

namespace MultiViewReconLoopExport {

enum class Format {
    Npz,
    Glb,
    Colmap,
    Tum,
    TrajectoryNpz,
};

/** User-facing format names in the demo order (NumPy, 3D scene, COLMAP, TUM,
 *  SLAM trajectory). */
QString displayName(Format format);
QString suffix(Format format);
QString defaultFileName(Format format, int passStep, bool isStop, bool slam);

/** False with a reason when the format needs data absent from this result
 *  (e.g. the SLAM trajectory on a single-pass run). */
bool available(const MultiViewReconResult& result,
               const MultiViewReconLoopPass& pass,
               Format format,
               QString* reason = nullptr);

/** Options for one export. The viewer display filters and non-sky masks apply
 *  to the 3D scene GLB and the COLMAP archive (upstream render() /
 *  _export_colmap); NumPy / TUM / SLAM trajectory keep the full raw pass.
 *  filters.frameIndex selects one view for the GLB points (upstream Frames
 *  dropdown; COLMAP ignores frame selection). GLB camera frusta and the SLAM
 *  trajectory follow includeCameras / includeTrajectory (upstream render()
 *  adds them only while show_cameras is checked); sharedCenterPass (the
 *  K_stop pass) supplies the shared scene center and camera scale so stepping
 *  through exported GLBs keeps the view. A dense-grid pass always selects its
 *  GLB points with the shared viewer selector (upstream select_points);
 *  preview-only passes fall back to the precomputed preview with the
 *  brightness filters. */
struct ExportOptions {
    MultiViewReconLoopFilter::Filters filters;
    QVector<quint8> nonSkyMasks;  // views*H*W when filters.maskSky
    /** GLB only: reference pass whose selected points define the shared
     *  scene center / camera scale (the K_stop pass upstream); nullptr uses
     *  this pass's own selection. */
    const MultiViewReconLoopPass* sharedCenterPass = nullptr;
    /** GLB only: include camera frusta (upstream show_cameras). */
    bool includeCameras = true;
    /** GLB only: include the SLAM trajectory (upstream adds it with
     *  show_cameras). */
    bool includeTrajectory = true;
};

/** Writes one decoded pass (or the SLAM trajectory for TrajectoryNpz) to
 *  \p path. Returns false and fills \p error on failure; on success the
 *  file is complete. */
bool exportPass(const MultiViewReconResult& result,
                const MultiViewReconLoopPass& pass,
                Format format,
                const QString& path,
                QString* error);

/** Same as above with explicit viewer/export options. */
bool exportPass(const MultiViewReconResult& result,
                const MultiViewReconLoopPass& pass,
                Format format,
                const QString& path,
                const ExportOptions& options,
                QString* error);

/** Run-folder metadata for the automatic/manual full artifact set (the same
 *  file set the headless -MULTI_VIEW_RECONSTRUCT SLAM path writes). */
struct RunFolderOptions {
    QString source;
    QString timestampSource;
    double streamHz = 0.0;
    int patchesPerFrame = 0;
    int stride = 0;
    int tokenBudget = 1147968;
    int maxKeyframes = 0;
    double keyframeHz = 0.0;
    double minKeyframeHz = 0.0;
    int maxSteps = 0;
    double cutoff = MultiViewReconLoopState::kDefaultLoopCutoff;
    int patience = MultiViewReconLoopState::kDefaultLoopPatience;
    QString accelerate;
    bool memoryEfficient = false;
    int numGpus = 1;
    double loadSeconds = 0.0;
    double loopSeconds = 0.0;
    int maxPoints = 2000000;
    bool noScene = false;
    bool hasPlyOffset = false;
    double plyOffset[3] = {0.0, 0.0, 0.0};
};

/** Writes the complete run folder into \p outputDir: trajectory.npz,
 *  trajectory_tum.txt, keyframes_K_stop.npz / keyframes_K<k>.npz,
 *  keyframes.ply, scene.glb and summary.json. Reconstruction results
 *  synthesize the single-view-per-frame SLAM timeline so the same artifact
 *  set exists. Every file is written to a temporary path and atomically
 *  renamed; on failure *error names the file and no partial file replaces an
 *  existing one. */
bool exportRunFolder(const MultiViewReconResult& result,
                     const QString& outputDir,
                     const RunFolderOptions& options,
                     QString* error);

}  // namespace MultiViewReconLoopExport
