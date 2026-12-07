// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QObject>
#include <QString>
#include <QStringList>
#include <QVector>
#include <functional>

#include "CVPluginAPI.h"
#include "ecvAssetIntegrity.h"

class ecvModelDownloader;

/**
 * @brief Unified test data repository for application plugins.
 *
 * Provides a single source of truth for downloading, caching, and accessing
 * test datasets used by reconstruction and AI inference plugins.
 *
 * Directory structure:
 *   ~/cloudViewer_data/
 *     ├── download/          # Raw zip files
 *     │   ├── dataset_monstree.zip
 *     │   ├── friends_faces.zip
 *     │   └── objects_detection_data.zip
 *     └── extract/           # Extracted datasets
 *         ├── dataset_monstree/
 *         ├── friends_faces/
 *         ├── objects_detection_data/
 *         └── lingbot_map_test_data/   # Grouped plugin datasets
 *             ├── courthouse/
 *             └── loop/
 */
class CVPLUGIN_LIB_API ecvTestDataRepository : public QObject {
    Q_OBJECT

public:
    /** Available test datasets. */
    enum class Dataset {
        Monstree,          ///< Monstree dataset for image-based reconstruction
        FriendsFaces,      ///< FriendsFaces video for face capture
        ObjectsDetection,  ///< Shared images/videos for AI inference plugins
        Image2Mesh,        ///< Single-image-to-3D samples (qTrellis etc.)
        SAM3,              ///< SAM3 segmentation images + tracking videos
        GeneralKeypointDetection,  ///< Official GKDT demo images (qGKD)
        LightGlueTestImages,  ///< Official LightGlue demo pair (qLightGlue)
        Ppocr,  ///< Official PaddleOCR demo/test images (qOCR, qAnyLabeling)
        LingbotMapCourthouse,  ///< LingBot-Map courthouse stream (outdoor)
        LingbotMapLoop,        ///< LingBot-Map loop-closure stream (indoor)
        LingbotMapOxford,      ///< LingBot-Map Oxford Spires stream (outdoor)
        LingbotMapOxfordSkyMasks,  ///< Cached native sky masks for oxford
        LingbotMapUniversity,      ///< LingBot-Map university stream (outdoor)
        LingbotMapUniversitySkyMasks,  ///< Cached sky masks for university
        /** LingBot-Map official long-model demo videos (single-file mp4
         *  assets, no extraction): drive = N=1050 @ fps10 / auto kf=4,
         *  lingbo_world = N=667 / auto kf=3 — the datasets the upstream
         *  long_real campaign runs with the long-model GGUFs. */
        LingbotMapDriveVideo,        ///< drive_frames.mp4 (long-model dataset)
        LingbotMapLingboWorldVideo,  ///< lingbo_world_frames.mp4 (long model)
        RAM,             ///< Official Recognize Anything demo/evaluation data
        RelateAnything,  ///< Relation image and video demonstrations
        /** Official ETH3D benchmark scenes (qMultiViewRecon multi-view
         *  reconstruction inputs; the sets published with the upstream
         *  checkpoints). All 13 scene zips come from the
         *  multi_view_recon_test_data release and land UNDER the
         *  "multi_view_recon_test_data" group directory. */
        MultiViewReconCourtyard,     ///< courtyard scene (multi-view set)
        MultiViewReconDeliveryArea,  ///< delivery_area scene
        MultiViewReconElectro,       ///< electro scene
        MultiViewReconFacade,        ///< facade scene
        MultiViewReconKicker,        ///< kicker scene
        MultiViewReconMeadow,        ///< meadow scene
        MultiViewReconOffice,        ///< office scene
        MultiViewReconPipes,         ///< pipes scene
        MultiViewReconPlayground,    ///< playground scene
        MultiViewReconRelief,        ///< relief scene
        MultiViewReconRelief2,       ///< relief_2 scene
        MultiViewReconTerrace,       ///< terrace scene
        MultiViewReconTerrains,      ///< terrains scene
        /** OpenPCDet detection samples (qOpenPCDet), v2 multi-frame bundle:
         *  selectable KITTI / nuScenes LiDAR frames under frames/<id>/, each
         *  with its PointRCNN pre-sampled variant (KITTI) and calibrated
         *  scene directory (CaDDN single-camera / BEVFusion 6-camera) the
         *  panels map onto. */
        OpenPCDetSample,  ///< KITTI + nuScenes LiDAR frames and scene bundles
        /** VLX-Seek official demo/evaluation originals (qVLXSeek): the two
         *  upstream demo photos plus seven MS-COCO/embodied originals the
         *  upstream benchmark pipeline runs, shipped as
         *  vlx_seek_test_images.zip on the Asher-1/VLX-Seek-1.5-10B-GGUF
         *  model repository next to the GGUF weights. */
        VlxSeek,  ///< VLX-Seek official test images (qVLXSeek)
        /** PP-OCR table-recognition validation pages (qOCR tables mode):
         *  the official real-document table pages (50 zh + 50 ja) shipped
         *  as ocr_tables_data.zip on the PP-OCR release — whole-page
         *  documents the SLANet_plus table stage detects and rebuilds.
         *  Appended last: existing enumerator values stay stable for
         *  plugins compiled against the previous layout. */
        PpocrTables,  ///< PP-OCR real-document table pages (qOCR tables mode)
        /** qAnyLabeling official annotation test data: the upstream
         *  X-AnyLabeling-GGML demo assets bundled as
         *  anylabeling_test_data.zip on the cloudViewer_downloads release —
         *  per-mode image+sidecar demo pairs under image_modes/ (the File
         *  > Use Test Data one-click fill), import/export format samples,
         *  PaddleOCR KIE/rec samples, the LLVIP compare pair, the video
         *  tracking demo and the KITTI 3D cuboid sample. */
        AnyLabeling,  ///< X-AnyLabeling official annotation demos
                      ///< (qAnyLabeling)
        /** WeVisOne-VL official test images (qWeVisOne): the upstream
         *  test_data bundle (25 demo/evaluation photos plus the task-sample
         *  manifest.json) shipped as wevisone_vl_test_data.zip on the
         *  Asher-1/WeVisOne-VL-GGML model repository next to the GGUF
         *  weights. Appended last: existing enumerator values stay stable
         *  for plugins compiled against the previous layout. */
        WeVisOne,  ///< WeVisOne-VL official test images (qWeVisOne)
        /** Pi4 official Space example videos (qMultiViewRecon pi4 page): the
         *  seven examples/ catalog clips of the yyfz233/Pi4 Space (pinned
         *  revision) shipped as pi4_examples.zip on the cloudViewer_downloads
         *  release, landing UNDER the "multi_view_recon_test_data" group
         *  directory. Appended last: existing enumerator values stay stable
         *  for plugins compiled against the previous layout. */
        Pi4Examples  ///< Pi4 official Space example videos (qMultiViewRecon)
    };

    /** Dataset metadata. */
    struct DatasetInfo {
        Dataset kind;
        QString displayName;               ///< Human-readable name
        QString zipFileName;               ///< Name of the zip file
        QString extractDirName;            ///< Directory name after extraction
        QString downloadUrl;               ///< Remote URL
        ecvAssetIntegrity::Anchor anchor;  ///< Content identity pinned in
                                           ///< source; verified once at
                                           ///< ingestion (streamed digest)
                                           ///< and recorded in the
                                           ///< <zip>.cvintegrity ledger —
                                           ///< later access checks are
                                           ///< stat-only.
        /** Optional group subdirectory UNDER extract/ (e.g.
         *  "lingbot_map_test_data"): datasets of one plugin family land in
         *  extract/<group>/<extractDirName> instead of littering the
         *  extract root shared with the model catalogs. Empty = extract
         *  root (legacy single-dataset layout). */
        QString extractGroupName;
        /** Pre-rename group directory for the same dataset (empty = no
         *  migration). extractPath() keeps resolving extract/<legacyGroup>/...
         *  while extract/<group>/ does not exist yet, so a rename never
         *  forces a re-download of multi-hundred-MB scene bundles. Same rule
         *  as aicore::extract_model_dir_with_legacy for model caches. */
        QString legacyGroupName;
    };

    /** Returns the shared instance owned by QCoreApplication.
     *  Call from the application's thread, while the application exists. */
    static ecvTestDataRepository& instance();

    /** Get metadata for a dataset. */
    static DatasetInfo getDatasetInfo(Dataset kind);

    /** CLOUDVIEWER_DATA_ROOT, falling back to ~/cloudViewer_data. */
    static QString dataRoot();

    /** Returns the download directory below dataRoot(). */
    static QString downloadDir();

    /** Returns the extract directory below dataRoot(). */
    static QString extractDir();

    /** Returns the path where a dataset zip should be stored. */
    static QString zipPath(Dataset kind);

    /** Returns the path where a dataset should be extracted. Datasets with
     *  an extractGroupName land in extract/<group>/<extractDirName>. */
    static QString extractPath(Dataset kind);

    /** Find one uniquely named file below a dataset's extraction directory. */
    static QString findDatasetFile(Dataset kind, const QString& fileName);

    /** True when the dataset is a single-file asset (the downloaded file
     *  itself is the content; no zip extraction step). */
    static bool isSingleFileDataset(Dataset kind);

    /** List the sample images of a GeneralKeypointDetection bundle root
     *  (the official GKDT demo images, sorted case-insensitively). */
    static QStringList getGeneralKeypointDetectionImages(
            const QString& bundleRoot);

    /** One selectable test frame of the OpenPCDet v2 bundle (frames/<id>/):
     *  the raw LiDAR input, the optional PointRCNN pre-sampled variant and
     *  the calibrated scene directory. Paths are absolute; empty members
     *  are absent from the frame. */
    struct OpenPCDetFrame {
        QString id;           ///< "kitti_000008", "nuscenes_n015", ...
        QString displayName;  ///< "KITTI 000008", "nuScenes n015", ...
        QString pointsFile;   ///< raw LiDAR .bin (KITTI <id>.bin / nuScenes
                              ///< <id>_lidar.bin)
        QString sampledFile;  ///< PointRCNN 16384-point variant (KITTI only)
        QString sceneDir;     ///< calibrated scene/ directory
    };

    /** List the selectable frames of an extracted OpenPCDet bundle root
     *  (frames/<id>/ subdirectories, sorted by id). A frame without a LiDAR
     *  input is skipped. */
    static QVector<OpenPCDetFrame> getOpenPCDetFrames(
            const QString& bundleRoot);

    /** Returns true if the dataset is extracted or a verified zip is
     *  cached. */
    bool isDatasetAvailable(Dataset kind) const;

    /**
     * @brief Start downloading a dataset.
     * Emits downloadProgress, downloadLogMessage, and downloadFinished signals.
     */
    void startDownload(Dataset kind);

    /** Cancel any in-progress download. */
    void cancelDownload();

    /** Returns true if a download is in progress. */
    bool isDownloadInProgress() const { return m_downloadInProgress; }

    /**
     * @brief Extract a downloaded zip to the extract directory.
     * Emits extractionProgress signal during extraction.
     * @param kind The dataset kind
     * @return true if extraction succeeded
     */
    bool extractDataset(Dataset kind);

    /** Single-call readiness chain owning the full download->extract state
     *  machine: already-extracted -> datasetReady(true) immediately;
     *  verified zip cached -> extract; otherwise -> download, then extract.
     *  Exactly one datasetReady(ok, kind) is emitted per accepted call
     *  (a refused call while another preparation is in flight emits
     *  datasetReady(false)). This is the preferred consumer API — plugins
     *  must not re-implement the download->extract ordering themselves. */
    void ensureDatasetReady(Dataset kind);

    /**
     * @brief Extract a zip file to a target directory with callback progress.
     * This is a static utility method for callers that need callback-based
     * progress reporting (e.g., worker threads with weighted progress).
     * @param zipPath Path to the zip file
     * @param extractDir Target directory
     * @param onProgress Callback(current, total) for progress reporting
     * @return true if extraction succeeded
     */
    using ExtractProgressFn = std::function<void(int current, int total)>;
    static bool extractZip(const QString& zipPath,
                           const QString& extractDir,
                           const ExtractProgressFn& onProgress = {});

    /**
     * @brief Count entries in a zip file.
     * @param zipPath Path to the zip file
     * @return Number of entries, or 0 if unreadable
     */
    static int zipEntryCount(const QString& zipPath);

    /**
     * @brief Get list of image files from Monstree dataset.
     * @param bundleRoot Path to the extracted dataset root
     * @return Sorted list of absolute image file paths
     */
    static QStringList getMonstreeImages(const QString& bundleRoot);

    /**
     * @brief Find the first video file in FriendsFaces dataset.
     * @param bundleRoot Path to the extracted dataset root
     * @return Absolute path to the video file, or empty if not found
     */
    static QString findFriendsVideo(const QString& bundleRoot);

    /**
     * @brief Get the sample images from the Image2Mesh dataset.
     * Scans <root>/examples_images for the main single-image-to-3D samples.
     * @param bundleRoot Path to the extracted dataset root
     * @return Sorted list of absolute image file paths
     */
    static QStringList getImage2MeshImages(const QString& bundleRoot);

    /**
     * @brief Get the sample images from the SAM3 dataset.
     * Scans <root>/images for segmentation samples.
     * @param bundleRoot Path to the extracted dataset root
     * @return Sorted list of absolute image file paths
     */
    static QStringList getSamImages(const QString& bundleRoot);

    /**
     * @brief Get the SAM 3D Objects scene images from the Image2Mesh bundle.
     * Scans <root>/sam3d_images (the official sam-3d-objects demo scenes
     * shipped inside image_to_mesh_data.zip; RGBA image.png with the object
     * mask embedded as alpha).
     * @param bundleRoot Path to the extracted dataset root
     * @return Sorted list of absolute image file paths
     */
    static QStringList getSam3dObjectImages(const QString& bundleRoot);

    /**
     * @brief Get the sample videos from the SAM3 dataset.
     * Scans <root>/videos for tracking samples.
     * @param bundleRoot Path to the extracted dataset root
     * @return Sorted list of absolute video file paths
     */
    static QStringList getSamVideos(const QString& bundleRoot);

    /** @brief List the stream frames of a LingBot-Map scene bundle root
     *  (ordered 000000.png ... image sequence, sorted case-insensitively).
     *  Used for both the scene image datasets and the sky-mask datasets.
     * @param bundleRoot Path to the extracted dataset root
     * @return Sorted list of absolute image file paths
     */
    static QStringList getLingbotMapImages(const QString& bundleRoot);

    /** @brief List the multi-view frames of a multi-view-recon scene bundle
     *  root (recursive image scan, sorted case-insensitively — the WAI-format
     *  scene zips keep their images in an inner directory).
     * @param bundleRoot Path to the extracted dataset root
     * @return Sorted list of absolute image file paths
     */
    static QStringList getMultiViewReconSceneImages(const QString& bundleRoot);

signals:
    /** Emitted during download with progress (0-100). */
    void downloadProgress(int percent, const QString& statusText);

    /** Emitted for log messages during download/extraction. */
    void downloadLogMessage(const QString& message);

    /** Emitted when download completes. success=false if download failed. */
    void downloadFinished(bool success, Dataset kind);

    /** Emitted during extraction with progress (current, total entries). */
    void extractionProgress(int current, int total);

    /** Emitted when extraction completes. success=false if extraction failed.
     */
    void extractionFinished(bool success, Dataset kind);

    /** Emitted by ensureDatasetReady() when the full download->extract
     *  chain settles (success or failure). */
    void datasetReady(bool success, Dataset kind);

private slots:
    void onDownloaderProgress(qint64 received, qint64 total);
    void onDownloaderFinished(bool ok, const QString& destPath);

private:
    explicit ecvTestDataRepository(QObject* parent = nullptr);
    ~ecvTestDataRepository() override;

    // Prevent copying
    ecvTestDataRepository(const ecvTestDataRepository&) = delete;
    ecvTestDataRepository& operator=(const ecvTestDataRepository&) = delete;

    ecvModelDownloader* m_downloader = nullptr;
    bool m_downloadInProgress = false;
    Dataset m_currentDataset = Dataset::Monstree;

    /** True when the extracted content is fully on disk (the first half of
     *  isDatasetAvailable, WITHOUT the verified-zip fallback). */
    bool isExtractedComplete(Dataset kind) const;
    /** Central extractionFinished emitter: keeps the ensureDatasetReady
     *  chain convergence in one place. */
    void finishExtraction(Dataset kind, bool success);
    /** ensureDatasetReady chain state (m_ensureKind valid only while
     *  pending). Appended last: existing member offsets stay stable for
     *  plugins compiled against the previous layout. */
    bool m_ensurePending = false;
    Dataset m_ensureKind = Dataset::Monstree;
};
