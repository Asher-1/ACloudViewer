// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
// Cold-start evidence for the qAnyLabeling "Use Test Data" action: a
// previously absent cache must go through the shared repository's download
// -> digest verification -> extraction chain and expose the pinned demo
// members. Warm reuse (already-extracted / verified-zip) is a separate,
// cheaper check. The archive itself is assembled by the plugin's
// scripts/build_test_data.py from the official X-AnyLabeling-GGML demo
// assets; the shared sample catalog entry (anylabeling-test-data) pins the
// archive and member digests.

#include <gtest/gtest.h>

#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QTimer>
#include <QtGlobal>

#include "aicore/assets_capi.h"
#include "ecvTestDataRepository.h"

namespace {

QString isolatedDataRoot;

constexpr auto kDataset = ecvTestDataRepository::Dataset::AnyLabeling;

QString zipPath() { return ecvTestDataRepository::zipPath(kDataset); }
QString extractPath() { return ecvTestDataRepository::extractPath(kDataset); }

/** Removes ONLY the AnyLabeling dataset artifacts (zip + extracted tree).
 *  Other datasets' caches are untouched. */
void makeCold() {
    ASSERT_TRUE(zipPath().startsWith(isolatedDataRoot + QLatin1Char('/')));
    ASSERT_TRUE(extractPath().startsWith(isolatedDataRoot + QLatin1Char('/')));
    QFile::remove(zipPath());
    QDir(extractPath()).removeRecursively();
}

const aicore_sample_catalog_entry* datasetEntry() {
    for (int i = 0; i < aicore_sample_catalog_count(); ++i) {
        const auto* entry = aicore_sample_catalog_at(i);
        if (entry && QString::fromUtf8(entry->asset_id) ==
                             QStringLiteral("anylabeling-test-data"))
            return entry;
    }
    return nullptr;
}

/** ensureDatasetReady resolves synchronously when the verified zip is
 *  already cached (the signal fires before any event loop starts), so the
 *  wait only spins when an actual download is in flight. */
bool ensureReady(int* readyCalls) {
    ecvTestDataRepository& repo = ecvTestDataRepository::instance();
    *readyCalls = 0;
    bool ok = false;
    QEventLoop loop;
    QObject::connect(&repo, &ecvTestDataRepository::datasetReady, &loop,
                     [&](bool success, ecvTestDataRepository::Dataset kind) {
                         if (kind != kDataset) return;
                         ++(*readyCalls);
                         ok = success;
                         loop.quit();
                     });
    QTimer::singleShot(15 * 60 * 1000, &loop, &QEventLoop::quit);
    repo.ensureDatasetReady(kDataset);
    if (!*readyCalls) loop.exec();
    return ok;
}

}  // namespace

TEST(AnyLabelingTestData, MetadataAndPinnedDigest) {
    const ecvTestDataRepository::DatasetInfo info =
            ecvTestDataRepository::getDatasetInfo(kDataset);
    EXPECT_EQ(info.zipFileName, QStringLiteral("anylabeling_test_data_v2.zip"));
    EXPECT_EQ(info.extractDirName, QStringLiteral("anylabeling_test_data_v2"));
    EXPECT_TRUE(info.downloadUrl.startsWith(QStringLiteral("https://")));
    // The anchor must resolve to the pinned digest, i.e. 64 hex characters
    // — an empty digest would mean an unpinned asset.
    EXPECT_EQ(info.anchor.digestHex.size(), 64);

    const auto* entry = datasetEntry();
    ASSERT_NE(entry, nullptr);
    EXPECT_EQ(QString::fromLatin1(entry->sha256), info.anchor.digestHex);
    EXPECT_EQ(entry->size_bytes, 13429923u);
    EXPECT_EQ(QString::fromUtf8(entry->download_url), info.downloadUrl);
    // These formal model scenarios consume pinned members of the UI bundle.
    QStringList tasks;
    for (size_t index = 0; index < entry->task_count; ++index)
        tasks.append(QString::fromUtf8(entry->tasks[index]));
    EXPECT_EQ(tasks,
              (QStringList{"attribute", "reid", "yolo", "dfine", "sam3"}));
    EXPECT_GT(entry->member_count, 0u);
}

TEST(AnyLabelingTestData, ColdDownloadExtractAndDemoFill) {
    ecvTestDataRepository& repo = ecvTestDataRepository::instance();
    makeCold();
    ASSERT_FALSE(repo.isDatasetAvailable(kDataset));

    int readyCalls = 0;
    const bool ok = ensureReady(&readyCalls);
    ASSERT_TRUE(ok) << "cold download/extract chain failed";
    // Exactly one datasetReady(ok) emission for the accepted call.
    ASSERT_EQ(readyCalls, 1);

    // The first-fill demo pair the action opens (image_modes/ prefix).
    for (const QString& demo : {QStringLiteral("01_rectangle_demo.jpg"),
                                QStringLiteral("01_rectangle_demo.json")}) {
        const QString path =
                ecvTestDataRepository::findDatasetFile(kDataset, demo);
        EXPECT_FALSE(path.isEmpty()) << demo.toUtf8().constData();
        EXPECT_TRUE(QFileInfo::exists(path));
    }
    // The retained zip stays cached for offline re-extraction.
    EXPECT_TRUE(QFileInfo::exists(zipPath()));
}

TEST(AnyLabelingTestData, WarmCachePinnedMembersAndReuse) {
    ecvTestDataRepository& repo = ecvTestDataRepository::instance();
    if (!QFileInfo::exists(zipPath()) && !repo.isDatasetAvailable(kDataset)) {
        GTEST_SKIP() << "no cached archive on this runner; the cold-download "
                        "test owns the transport chain";
    }
    int readyCalls = 0;
    ASSERT_TRUE(ensureReady(&readyCalls))
            << "warm cache failed to verify/extract";
    EXPECT_EQ(readyCalls, 1);
    ASSERT_TRUE(repo.isDatasetAvailable(kDataset));

    // The deterministic first-fill demo pair (upstream canonical rectangle
    // demo), the guide, and every pinned representative member of the
    // 26-input collection.
    const QStringList members = {QStringLiteral("README.md"),
                                 QStringLiteral("01_rectangle_demo.jpg"),
                                 QStringLiteral("01_rectangle_demo.json"),
                                 QStringLiteral("02_polygon_cat_dog.json"),
                                 QStringLiteral("03_rotation_harbor.json"),
                                 QStringLiteral("04_line_lane.json"),
                                 QStringLiteral("05_point_pose.json"),
                                 QStringLiteral("13_mot_group_bangkok.json"),
                                 QStringLiteral("14_cuboid_street.json"),
                                 QStringLiteral("15_kie_linking.jpg"),
                                 QStringLiteral("15_kie_linking.json"),
                                 QStringLiteral("16_circle_pandas.json"),
                                 QStringLiteral("17_quadrilateral_car.json"),
                                 QStringLiteral("od.json"),
                                 QStringLiteral("ppocr_kie.json")};
    for (const QString& member : members) {
        const QString path =
                ecvTestDataRepository::findDatasetFile(kDataset, member);
        EXPECT_FALSE(path.isEmpty()) << member.toUtf8().constData();
        EXPECT_TRUE(QFileInfo::exists(path)) << member.toUtf8().constData();
    }
    const auto* entry = datasetEntry();
    ASSERT_NE(entry, nullptr);
    for (size_t i = 0; i < entry->member_count; ++i) {
        const auto& member = entry->members[i];
        const QString relative = QString::fromUtf8(member.relative_path);
        QFile file(
                QDir(ecvTestDataRepository::extractDir()).filePath(relative));
        ASSERT_TRUE(file.open(QIODevice::ReadOnly)) << qPrintable(relative);
        const QByteArray contents = file.readAll();
        EXPECT_EQ(static_cast<uint64_t>(contents.size()), member.size_bytes);
        EXPECT_EQ(QString::fromLatin1(
                          QCryptographicHash::hash(contents,
                                                   QCryptographicHash::Sha256)
                                  .toHex()),
                  QString::fromLatin1(member.sha256))
                << qPrintable(relative);
    }
    // The retained zip stays cached for offline re-extraction.
    EXPECT_TRUE(QFileInfo::exists(zipPath()));

    // Warm reuse: a second ensureDatasetReady resolves immediately without
    // another download (still exactly one ready emission per call).
    int warmCalls = 0;
    QEventLoop warmLoop;
    QObject::connect(&repo, &ecvTestDataRepository::datasetReady, &warmLoop,
                     [&](bool success, ecvTestDataRepository::Dataset kind) {
                         if (kind != kDataset) return;
                         ++warmCalls;
                         EXPECT_TRUE(success);
                         warmLoop.quit();
                     });
    repo.ensureDatasetReady(kDataset);
    if (!warmCalls) warmLoop.exec();
    EXPECT_EQ(warmCalls, 1);
}

int main(int argc, char** argv) {
    QTemporaryDir data;
    if (!data.isValid()) return 2;
    isolatedDataRoot = data.path();
    qputenv("CLOUDVIEWER_DATA_ROOT", data.path().toUtf8());
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QCoreApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
