// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <FileSystem.h>
#include <gtest/gtest.h>

#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QNetworkProxy>
#include <QTemporaryDir>
#include <cstdio>

#include "ecvAssetIntegrity.h"
#include "ecvTestDataRepository.h"

TEST(DatasetRepositoryIntegration, CachedPreparationReentryRepairAndRetry) {
    int argc = 1;
    char program[] = "cvpluginapi-integration-test";
    char* argv[] = {program, nullptr};
    QCoreApplication app(argc, argv);
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    const QString cacheRoot =
            QDir(temporary.path())
                    .filePath(QString::fromUtf8(
                            u8"cache \u6a21\u578b-\U0001f9e0"));
    ASSERT_TRUE(QDir().mkpath(cacheRoot));
    ASSERT_TRUE(cloudViewer::utility::filesystem::SetEnvVar(
            "CLOUDVIEWER_DATA_ROOT", cacheRoot.toUtf8().toStdString()));
    using Repository = ecvTestDataRepository;
    using Dataset = Repository::Dataset;
    auto& repository = Repository::instance();
    const auto fixture = [](Dataset kind, const QByteArray& bytes) {
        const QString path = Repository::zipPath(kind);
        QDir().mkpath(QFileInfo(path).absolutePath());
        QFile file(path);
        if (!file.open(QIODevice::WriteOnly) ||
            file.write(bytes) != bytes.size())
            return false;
        file.close();
        return ecvAssetIntegrity::markVerified(
                path, Repository::getDatasetInfo(kind).anchor);
    };
    ASSERT_TRUE(
            fixture(Dataset::Monstree,
                    QByteArray::fromHex("504b0304140000000000d664695d6fc811d914"
                                        "0000001400000020000000646174617365"
                                        "745f6d6f6e73747265652f6d696e69332f6672"
                                        "616d652e6a706773796e74686574696320"
                                        "696d6167652070617468504b01021403140000"
                                        "000000d664695d6fc811d9140000001400"
                                        "00002000000000000000000000008001000000"
                                        "00646174617365745f6d6f6e7374726565"
                                        "2f6d696e69332f6672616d652e6a7067504b05"
                                        "0600000000010001004e00000052000000"
                                        "0000")));
    // Store real PNG contents: Qt 5.12 does not decode PPM bytes through a
    // .png path, unlike newer Qt versions that sniff the contents again.
    ASSERT_TRUE(
            fixture(Dataset::Image2Mesh,
                    QByteArray::fromHex("504b0304140000000000d664495d510fda0245"
                                        "000000450000002d000000696d6167655f"
                                        "746f5f6d6573685f646174612f6578616d706c"
                                        "65735f696d616765732f73616d706c652e"
                                        "706e6789504e470d0a1a0a0000000d49484452"
                                        "00000001000000010802000000907753de"
                                        "0000000c49444154789c63f8cfc00000030101"
                                        "00c9fe92ef0000000049454e44ae426082"
                                        "504b0304140000000000d664495d510fda0245"
                                        "000000450000002f000000696d6167655f"
                                        "746f5f6d6573685f646174612f73616d33645f"
                                        "696d616765732f7363656e652f696d6167"
                                        "652e706e6789504e470d0a1a0a0000000d4948"
                                        "4452000000010000000108020000009077"
                                        "53de0000000c49444154789c63f8cfc0000003"
                                        "010100c9fe92ef0000000049454e44ae42"
                                        "6082504b01021403140000000000d664495d51"
                                        "0fda0245000000450000002d0000000000"
                                        "000000000000800100000000696d6167655f74"
                                        "6f5f6d6573685f646174612f6578616d70"
                                        "6c65735f696d616765732f73616d706c652e70"
                                        "6e67504b01021403140000000000d66449"
                                        "5d510fda0245000000450000002f0000000000"
                                        "000000000000800190000000696d616765"
                                        "5f746f5f6d6573685f646174612f73616d3364"
                                        "5f696d616765732f7363656e652f696d61"
                                        "67652e706e67504b05060000000002000200b8"
                                        "000000220100000000")));
    int completions = 0;
    int failures = 0;
    int extracts = 0;
    QObject::connect(&repository, &Repository::downloadLogMessage, &app,
                     [](const QString& message) {
                         std::fprintf(stderr, "%s\n",
                                      message.toUtf8().constData());
                     });
    QObject::connect(&repository, &Repository::extractionFinished, &app,
                     [&](bool, Dataset) { ++extracts; });
    QObject::connect(
            &repository, &Repository::datasetReady, &app,
            [&](bool ok, Dataset kind) {
                ++completions;
                if (!ok) ++failures;
                std::fprintf(stderr,
                             "dataset %d: ready=%d, completions=%d, "
                             "failures=%d, extracts=%d\n",
                             static_cast<int>(kind), ok, completions, failures,
                             extracts);
                if (ok && kind == Dataset::Monstree && completions == 1)
                    repository.ensureDatasetReady(Dataset::Image2Mesh);
            });
    // A cached ZIP prepares without transport; its callback may start the
    // next dataset immediately, exactly as a multi-stage plugin does.
    repository.ensureDatasetReady(Dataset::Monstree);
    ASSERT_TRUE(completions == 2 && failures == 0 && extracts == 2);
    ASSERT_TRUE(!Repository::getMonstreeImages(
                         Repository::extractPath(Dataset::Monstree))
                         .isEmpty());
    repository.ensureDatasetReady(Dataset::Monstree);
    repository.ensureDatasetReady(Dataset::Image2Mesh);
    ASSERT_TRUE(completions == 4 && extracts == 2);
    // An interrupted extract missing one consumer's subtree is recovered
    // from the cached ZIP, without another download.
    ASSERT_TRUE(QDir(QDir(Repository::extractPath(Dataset::Image2Mesh))
                             .filePath("sam3d_images"))
                        .removeRecursively());
    repository.ensureDatasetReady(Dataset::Image2Mesh);
    ASSERT_TRUE(completions == 5 && extracts == 3 && failures == 0);
    ASSERT_TRUE(!Repository::getSam3dObjectImages(
                         Repository::extractPath(Dataset::Image2Mesh))
                         .isEmpty());
    // Extraction failure settles once and releases the service for retry.
    ASSERT_TRUE(QDir(Repository::extractPath(Dataset::Monstree))
                        .removeRecursively());
    ASSERT_TRUE(fixture(Dataset::Monstree, "invalid zip fixture"));
    repository.ensureDatasetReady(Dataset::Monstree);
    ASSERT_TRUE(completions == 6 && extracts == 4 && failures == 1);
    ASSERT_TRUE(
            fixture(Dataset::Monstree,
                    QByteArray::fromHex("504b0304140000000000d664695d6fc811d914"
                                        "0000001400000020000000646174617365"
                                        "745f6d6f6e73747265652f6d696e69332f6672"
                                        "616d652e6a706773796e74686574696320"
                                        "696d6167652070617468504b01021403140000"
                                        "000000d664695d6fc811d9140000001400"
                                        "00002000000000000000000000008001000000"
                                        "00646174617365745f6d6f6e7374726565"
                                        "2f6d696e69332f6672616d652e6a7067504b05"
                                        "0600000000010001004e00000052000000"
                                        "0000")));
    repository.ensureDatasetReady(Dataset::Monstree);
    ASSERT_TRUE(completions == 7 && extracts == 5 && failures == 1);
    ASSERT_TRUE(!repository.isDownloadInProgress());
    // Long-model videos must not overwrite one another. A forged source
    // ledger used by these transport-free fixtures cannot bless wrong bytes.
    const auto video = Dataset::LingbotMapDriveVideo;
    const auto otherVideo = Dataset::LingbotMapLingboWorldVideo;
    ASSERT_NE(Repository::extractPath(video),
              Repository::extractPath(otherVideo));
    ASSERT_TRUE(fixture(video, "synthetic verified video"));
    ASSERT_TRUE(Repository::findDatasetFile(
                        video, Repository::getDatasetInfo(video).zipFileName)
                        .isEmpty());
    repository.ensureDatasetReady(video);
    ASSERT_TRUE(completions == 8 && extracts == 6 && failures == 2);
    ASSERT_FALSE(QFileInfo::exists(Repository::extractPath(video)));
    ASSERT_TRUE(fixture(otherVideo, "synthetic second video"));
    repository.ensureDatasetReady(otherVideo);
    ASSERT_TRUE(completions == 9 && extracts == 7 && failures == 3);
    ASSERT_FALSE(QFileInfo::exists(Repository::extractPath(otherVideo)));
    // A failed copy leaves the previous payload and its ledger usable.
    const QByteArray previousBytes("previous valid cached video");
    QFile previous(Repository::extractPath(video));
    ASSERT_TRUE(previous.open(QIODevice::WriteOnly));
    ASSERT_EQ(previous.write(previousBytes), previousBytes.size());
    previous.close();
    const ecvAssetIntegrity::Anchor previousAnchor{
            QCryptographicHash::Sha256,
            QCryptographicHash::hash(previousBytes, QCryptographicHash::Sha256)
                    .toHex()};
    ASSERT_TRUE(ecvAssetIntegrity::markVerified(previous.fileName(),
                                                previousAnchor));
    QFile ledger(previous.fileName() + ".cvintegrity");
    ASSERT_TRUE(ledger.open(QIODevice::ReadOnly));
    const QByteArray previousLedger = ledger.readAll();
    ledger.close();
    repository.ensureDatasetReady(video);
    ASSERT_TRUE(completions == 10 && extracts == 8 && failures == 4);
    ASSERT_TRUE(previous.open(QIODevice::ReadOnly));
    EXPECT_EQ(previous.readAll(), previousBytes);
    previous.close();
    ASSERT_TRUE(ledger.open(QIODevice::ReadOnly));
    EXPECT_EQ(ledger.readAll(), previousLedger);
    ledger.close();
    EXPECT_TRUE(
            ecvAssetIntegrity::isVerified(previous.fileName(), previousAnchor));
    // Cancel may synchronously start another preparation. Force transport
    // through loopback; no external connection or event loop is needed.
    const QNetworkProxy savedProxy = QNetworkProxy::applicationProxy();
    QNetworkProxy::setApplicationProxy(QNetworkProxy(
            QNetworkProxy::HttpProxy, QStringLiteral("127.0.0.1"), 9));
    const QString oldDownloadPath = Repository::zipPath(Dataset::RAM);
    QFile oldDownload(oldDownloadPath);
    ASSERT_TRUE(oldDownload.open(QIODevice::WriteOnly));
    ASSERT_EQ(oldDownload.write(previousBytes), previousBytes.size());
    oldDownload.close();
    ASSERT_TRUE(
            ecvAssetIntegrity::markVerified(oldDownloadPath, previousAnchor));
    QFile oldDownloadLedger(oldDownloadPath + ".cvintegrity");
    ASSERT_TRUE(oldDownloadLedger.open(QIODevice::ReadOnly));
    const QByteArray downloadLedgerBytes = oldDownloadLedger.readAll();
    oldDownloadLedger.close();
    const auto retry = QObject::connect(
            &repository, &Repository::datasetReady, &app,
            [&](bool ok, Dataset kind) {
                if (!ok && kind == Dataset::RAM)
                    repository.ensureDatasetReady(Dataset::RelateAnything);
            });
    repository.ensureDatasetReady(Dataset::RAM);
    ASSERT_TRUE(repository.isDownloadInProgress());
    repository.cancelDownload();
    ASSERT_TRUE(completions == 11 && failures == 5);
    ASSERT_TRUE(repository.isDownloadInProgress());
    ASSERT_TRUE(oldDownload.open(QIODevice::ReadOnly));
    EXPECT_EQ(oldDownload.readAll(), previousBytes);
    oldDownload.close();
    ASSERT_TRUE(oldDownloadLedger.open(QIODevice::ReadOnly));
    EXPECT_EQ(oldDownloadLedger.readAll(), downloadLedgerBytes);
    oldDownloadLedger.close();
    EXPECT_TRUE(ecvAssetIntegrity::isVerified(oldDownloadPath, previousAnchor));
    QObject::disconnect(retry);
    repository.cancelDownload();
    ASSERT_TRUE(completions == 12 && failures == 6);
    ASSERT_TRUE(!repository.isDownloadInProgress());
    QNetworkProxy::setApplicationProxy(savedProxy);

    // Group-directory rename migration. The qMultiViewRecon scene bundles are
    // hundreds of MB each, so a cache filled under the pre-rename group must
    // keep resolving; the renamed group wins once it exists and receives every
    // fresh download. extractDataset() shares this resolution, so a rename
    // cannot split one family across two trees.
    {
        const auto scene = Dataset::MultiViewReconCourtyard;
        const auto info = Repository::getDatasetInfo(scene);
        QDir root(Repository::extractDir());
        const QString renamed = root.filePath(
                QStringLiteral("multi_view_recon_test_data/courtyard"));
        const QString legacy = root.filePath(
                QStringLiteral("map_anything_test_data/courtyard"));
        ASSERT_NE(renamed, legacy);
        // The release tag was renamed server-side and GitHub does not redirect
        // a renamed tag, so the only valid endpoint is the canonical one.
        EXPECT_TRUE(info.downloadUrl.startsWith(QStringLiteral("https://")));
        EXPECT_TRUE(info.downloadUrl.contains(QStringLiteral(
                "/releases/download/multi_view_recon_test_data/")));
        EXPECT_TRUE(
                info.downloadUrl.endsWith(QStringLiteral("/courtyard.zip")));
        // Empty cache: the renamed location is where a download lands.
        ASSERT_FALSE(QFileInfo::exists(renamed));
        ASSERT_FALSE(QFileInfo::exists(legacy));
        EXPECT_EQ(Repository::extractPath(scene), renamed);
        // Pre-rename cache alone: keeps resolving, no re-download.
        ASSERT_TRUE(QDir().mkpath(legacy));
        EXPECT_EQ(Repository::extractPath(scene), legacy);
        // Renamed directory present: it wins.
        ASSERT_TRUE(QDir().mkpath(renamed));
        EXPECT_EQ(Repository::extractPath(scene), renamed);
    }
}
