// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <zlib.h>

#include <QByteArray>
#include <QFile>
#include <QString>
#include <QVector>
#include <cstdint>

#include "MultiViewReconScene.h"

/** Scene export of the official Pi4 Space result bundle (pi4/io.py
 *  save_results, Space 37c42173): the pc_preview.ply point cloud and the
 *  `pi4_scene_v1` ZIP (scene.json + pc_preview.ply + tracks.bin +
 *  frames/NNNNNN.jpg + points/NNNNNN.bin). zlib deflate / crc32 only - the
 *  bundled minizip has no ZIP writer. */
namespace MultiViewReconSceneExport {

/** The official binary PLY header (float xyz + uchar rgb). */
QByteArray plyHeader(qint64 count);

/** Writes xyz (n*3) + rgb (n*3) as one binary PLY. */
bool writePly(const QVector<float>& xyz,
              const QVector<quint8>& rgb,
              const QString& path,
              QString* error);

/** The scene's pc_preview.ply content to \p path. */
bool writePreviewPly(const MultiViewReconScene::Scene& scene,
                     const QString& path,
                     QString* error);

/** The official scene.json document of \p scene (viewer=True layout). */
QByteArray sceneJson(const MultiViewReconScene::Scene& scene);

/** Writes the complete `pi4_scene_v1` ZIP. Requires finite camera poses. */
bool writeSceneZip(const MultiViewReconScene::Scene& scene,
                   const QString& path,
                   QString* error);

/** Reads a complete bundle, validating archive members and typed array bounds.
 *  On failure, leaves \p scene unchanged. */
bool readSceneZip(const QString& path,
                  MultiViewReconScene::Scene* scene,
                  QString* error);

/** Minimal streaming ZIP writer (deflate, 32-bit sizes: < 4 GiB total). */
class ZipWriter {
public:
    explicit ZipWriter(QString path);
    ~ZipWriter();
    bool isOpen() const;
    /** Adds one stored-or-deflated member; the name uses forward slashes. */
    bool addFile(const QString& name,
                 const QByteArray& data,
                 bool deflate = true);
    /** Writes the central directory and closes the file. */
    bool finish(QString* error);

private:
    struct Entry {
        QString name;
        quint32 crc = 0;
        quint32 compressed = 0;
        quint32 size = 0;
        quint32 offset = 0;
        quint16 method = 0;
    };

    QFile* m_file = nullptr;
    QVector<Entry> m_entries;
    QString m_error;
    bool m_finished = false;
};

}  // namespace MultiViewReconSceneExport
