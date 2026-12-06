// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHostAddress>
#include <QLockFile>
#include <QProcess>
#include <QProcessEnvironment>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "aicore/assets_capi.h"

namespace {

QByteArray sha256(const QByteArray& bytes) {
    return QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex();
}

void append16(QByteArray* output, uint16_t value) {
    output->append(static_cast<char>(value & 0xff));
    output->append(static_cast<char>((value >> 8) & 0xff));
}

void append32(QByteArray* output, uint32_t value) {
    append16(output, static_cast<uint16_t>(value & 0xffff));
    append16(output, static_cast<uint16_t>(value >> 16));
}

uint32_t crc32Bytes(const QByteArray& bytes) {
    uint32_t crc = UINT32_C(0xffffffff);
    for (const unsigned char byte : bytes) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            const uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (UINT32_C(0xedb88320) & mask);
        }
    }
    return ~crc;
}

struct ZipMember {
    QByteArray name;
    QByteArray content;
    uint32_t unix_mode = 0100000u | 0644u;
};

QByteArray makeZip(const std::vector<ZipMember>& members) {
    QByteArray archive;
    QByteArray central_directory;
    for (const ZipMember& member : members) {
        const uint32_t local_offset = static_cast<uint32_t>(archive.size());
        const uint32_t checksum = crc32Bytes(member.content);
        append32(&archive, UINT32_C(0x04034b50));
        append16(&archive, 20);
        append16(&archive, 0);
        append16(&archive, 0);
        append16(&archive, 0);
        append16(&archive, 0);
        append32(&archive, checksum);
        append32(&archive, static_cast<uint32_t>(member.content.size()));
        append32(&archive, static_cast<uint32_t>(member.content.size()));
        append16(&archive, static_cast<uint16_t>(member.name.size()));
        append16(&archive, 0);
        archive.append(member.name);
        archive.append(member.content);

        append32(&central_directory, UINT32_C(0x02014b50));
        append16(&central_directory, static_cast<uint16_t>((3u << 8) | 20u));
        append16(&central_directory, 20);
        append16(&central_directory, 0);
        append16(&central_directory, 0);
        append16(&central_directory, 0);
        append16(&central_directory, 0);
        append32(&central_directory, checksum);
        append32(&central_directory,
                 static_cast<uint32_t>(member.content.size()));
        append32(&central_directory,
                 static_cast<uint32_t>(member.content.size()));
        append16(&central_directory, static_cast<uint16_t>(member.name.size()));
        append16(&central_directory, 0);
        append16(&central_directory, 0);
        append16(&central_directory, 0);
        append16(&central_directory, 0);
        append32(&central_directory, member.unix_mode << 16);
        append32(&central_directory, local_offset);
        central_directory.append(member.name);
    }
    const uint32_t central_offset = static_cast<uint32_t>(archive.size());
    archive.append(central_directory);
    append32(&archive, UINT32_C(0x06054b50));
    append16(&archive, 0);
    append16(&archive, 0);
    append16(&archive, static_cast<uint16_t>(members.size()));
    append16(&archive, static_cast<uint16_t>(members.size()));
    append32(&archive, static_cast<uint32_t>(central_directory.size()));
    append32(&archive, central_offset);
    append16(&archive, 0);
    return archive;
}

QByteArray tarEntry(const QByteArray& name,
                    const QByteArray& payload,
                    char type = '0') {
    QByteArray header(512, '\0');
    std::memcpy(header.data(), name.constData(),
                std::min<int>(name.size(), 100));
    std::memcpy(header.data() + 100, "0000644", 7);
    const QByteArray size =
            QByteArray::number(payload.size(), 8).rightJustified(11, '0');
    std::memcpy(header.data() + 124, size.constData(), 11);
    std::memset(header.data() + 148, ' ', 8);
    header[156] = type;
    unsigned checksum = 0;
    for (const unsigned char byte : header) checksum += byte;
    const QByteArray sum =
            QByteArray::number(checksum, 8).rightJustified(6, '0');
    std::memcpy(header.data() + 148, sum.constData(), 6);
    header[154] = '\0';
    return header + payload +
           QByteArray((512 - payload.size() % 512) % 512, '\0');
}

class OneShotHttpServer {
public:
    explicit OneShotHttpServer(QByteArray body) : body_(std::move(body)) {
        worker_ = std::thread([this] { serve(); });
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return ready_flag_; });
    }

    ~OneShotHttpServer() {
        stop_.store(true, std::memory_order_relaxed);
        if (worker_.joinable()) worker_.join();
    }

    QByteArray baseUrl() const {
        return QByteArray("http://127.0.0.1:") + QByteArray::number(port_);
    }

    QByteArray url() const { return baseUrl() + "/asset"; }

    int rangeRequests() const {
        return range_requests_.load(std::memory_order_relaxed);
    }

private:
    void serve() {
        QTcpServer server;
        const bool listening = server.listen(QHostAddress::LocalHost, 0);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ready_flag_ = true;
            if (listening) port_ = server.serverPort();
        }
        ready_.notify_one();
        if (!listening) return;

        while (!stop_.load(std::memory_order_relaxed)) {
            if (!server.waitForNewConnection(50)) continue;
            std::unique_ptr<QTcpSocket> socket(server.nextPendingConnection());
            if (!socket) continue;
            QByteArray request;
            while (!request.contains("\r\n\r\n")) {
                if (!socket->waitForReadyRead(3000)) break;
                request.append(socket->readAll());
            }
            if (request.toLower().contains("range:")) {
                range_requests_.fetch_add(1, std::memory_order_relaxed);
            }
            const QByteArray response = "HTTP/1.1 200 OK\r\nContent-Length: " +
                                        QByteArray::number(body_.size()) +
                                        "\r\nConnection: close\r\n\r\n" + body_;
            socket->write(response);
            socket->waitForBytesWritten(3000);
            socket->disconnectFromHost();
        }
    }

    QByteArray body_;
    std::thread worker_;
    std::atomic<bool> stop_{false};
    std::atomic<int> range_requests_{0};
    std::mutex mutex_;
    std::condition_variable ready_;
    bool ready_flag_ = false;
    quint16 port_ = 0;
};

int cancelProgress(void*, uint64_t, uint64_t) { return 0; }

aicore_asset_status extractArchive(const QString& archive_path,
                                   const QByteArray& archive,
                                   const QString& destination,
                                   char* error,
                                   size_t error_capacity) {
    aicore_asset_extract_options options = AICORE_ASSET_EXTRACT_OPTIONS_INIT;
    const QByteArray digest = sha256(archive);
    const QByteArray archive_utf8 = archive_path.toUtf8();
    const QByteArray destination_utf8 = destination.toUtf8();
    return aicore_asset_extract_archive(
            archive_utf8.constData(), digest.constData(),
            destination_utf8.constData(), &options, nullptr, nullptr, nullptr,
            error, error_capacity);
}

TEST(AICoreAssetsCAPI, VerifiesPinnedCacheAndRejectsChangedBytes) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QByteArray bytes = QByteArrayLiteral("verified asset\n");
    const QString path = temp.filePath(QStringLiteral("asset.bin"));
    QFile file(path);
    ASSERT_TRUE(file.open(QIODevice::WriteOnly));
    ASSERT_EQ(file.write(bytes), bytes.size());
    file.close();

    const QByteArray path_utf8 = path.toUtf8();
    const QByteArray digest = sha256(bytes);
    EXPECT_EQ(aicore_asset_has_verified_record(path_utf8.constData(),
                                               digest.constData(), 0, 0),
              0);
    EXPECT_EQ(
            aicore_asset_is_verified(path_utf8.constData(), digest.constData(),
                                     static_cast<uint64_t>(bytes.size()), 0, 0),
            1);
    EXPECT_EQ(
            aicore_asset_is_verified(path_utf8.constData(),
                                     QByteArray(64, '0').constData(), 0, 0, 0),
            0);

    ASSERT_TRUE(file.open(QIODevice::WriteOnly | QIODevice::Truncate));
    ASSERT_EQ(file.write("modified", 8), 8);
    file.close();
    EXPECT_EQ(
            aicore_asset_is_verified(path_utf8.constData(), digest.constData(),
                                     static_cast<uint64_t>(bytes.size()), 0, 0),
            0);
}

TEST(AICoreAssetsCAPI, ResumesAndRestartsWhenServerIgnoresRange) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    QByteArray body(128 * 1024, 'A');
    body.replace(65000, 8, QByteArrayLiteral("payload!"));
    OneShotHttpServer server(body);
    const QString destination = temp.filePath(QStringLiteral("asset.bin"));
    QFile partial(destination + QStringLiteral(".part"));
    ASSERT_TRUE(partial.open(QIODevice::WriteOnly));
    ASSERT_EQ(partial.write(body.constData(), 1234), 1234);
    partial.close();

    const QByteArray url = server.url();
    const char* urls[] = {url.constData()};
    const QByteArray destination_utf8 = destination.toUtf8();
    const QByteArray digest = sha256(body);
    aicore_asset_request request = AICORE_ASSET_REQUEST_INIT;
    request.urls = urls;
    request.url_count = 1;
    request.destination_path = destination_utf8.constData();
    request.sha256 = digest.constData();
    request.expected_size_bytes = static_cast<uint64_t>(body.size());
    request.maximum_attempts = 3;
    char error[512] = {};
    const auto status = aicore_asset_prepare_file(
            &request, nullptr, nullptr, nullptr, error, sizeof(error));
    EXPECT_EQ(status, AICORE_ASSET_OK) << error;
    EXPECT_GE(server.rangeRequests(), 1);

    QFile downloaded(destination);
    ASSERT_TRUE(downloaded.open(QIODevice::ReadOnly));
    EXPECT_EQ(downloaded.readAll(), body);
    EXPECT_EQ(aicore_asset_is_verified(
                      destination_utf8.constData(), digest.constData(),
                      static_cast<uint64_t>(body.size()), 0, 0),
              1);
}

TEST(AICoreAssetsCAPI, CancellationAndDestinationLockAreReported) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QString destination = temp.filePath(QStringLiteral("asset.bin"));
    const QByteArray destination_utf8 = destination.toUtf8();
    const QByteArray body(128 * 1024, 'B');
    OneShotHttpServer server(body);
    const QByteArray url = server.url();
    const char* urls[] = {url.constData()};
    const QByteArray digest = sha256(body);
    aicore_asset_request request = AICORE_ASSET_REQUEST_INIT;
    request.urls = urls;
    request.url_count = 1;
    request.destination_path = destination_utf8.constData();
    request.sha256 = digest.constData();
    char error[512] = {};

    QLockFile lock(destination + QStringLiteral(".download.lock"));
    lock.setStaleLockTime(0);
    ASSERT_TRUE(lock.tryLock(0));
    EXPECT_EQ(aicore_asset_prepare_file(&request, nullptr, nullptr, nullptr,
                                        error, sizeof(error)),
              AICORE_ASSET_LOCKED);
    lock.unlock();

    aicore_asset_cancel_token* token = aicore_asset_cancel_token_create();
    ASSERT_NE(token, nullptr);
    aicore_asset_cancel_token_cancel(token);
    EXPECT_EQ(aicore_asset_prepare_file(&request, nullptr, nullptr, token,
                                        error, sizeof(error)),
              AICORE_ASSET_CANCELLED);
    aicore_asset_cancel_token_destroy(token);

    const QString cancelled_destination =
            temp.filePath(QStringLiteral("cancelled.bin"));
    const QByteArray cancelled_path_utf8 = cancelled_destination.toUtf8();
    request.destination_path = cancelled_path_utf8.constData();
    EXPECT_EQ(aicore_asset_prepare_file(&request, cancelProgress, nullptr,
                                        nullptr, error, sizeof(error)),
              AICORE_ASSET_CANCELLED);
    EXPECT_FALSE(QFileInfo::exists(cancelled_destination));
}

TEST(AICoreAssetsCAPI, ExplicitProxyCarriesPinnedTransfer) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QByteArray payload("payload delivered through the proxy");
    OneShotHttpServer origin("unexpected direct response");
    OneShotHttpServer proxy(payload);
    const QByteArray origin_url = origin.url();
    const QByteArray proxy_url = proxy.baseUrl();
    const QByteArray path = temp.filePath(QStringLiteral("asset.bin")).toUtf8();
    const QByteArray digest = sha256(payload);
    const char* urls[] = {origin_url.constData()};
    aicore_asset_request request = AICORE_ASSET_REQUEST_INIT;
    request.urls = urls;
    request.url_count = 1;
    request.destination_path = path.constData();
    request.sha256 = digest.constData();
    request.proxy_url = proxy_url.constData();
    request.maximum_attempts = 1;
    request.timeout_seconds = 5;
    // A caller built before source_path was appended still owns proxy_url.
    request.struct_size = offsetof(aicore_asset_request, source_path);
    request.source_path = "outside the caller's declared struct";
    char error[512] = {};
    ASSERT_EQ(aicore_asset_prepare_file(&request, nullptr, nullptr, nullptr,
                                        error, sizeof(error)),
              AICORE_ASSET_OK)
            << error;
    QFile downloaded(QString::fromUtf8(path));
    ASSERT_TRUE(downloaded.open(QIODevice::ReadOnly));
    EXPECT_EQ(downloaded.readAll(), payload);
}

TEST(AICoreAssetsCAPI, LocalCopyRehashesAndPreservesPriorCache) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QByteArray old_bytes("GGUFprevious verified payload");
    const QByteArray new_bytes("GGUFreplacement payload");
    const QByteArray source_path = temp.filePath("source.bin").toUtf8();
    const QByteArray destination = temp.filePath("asset.bin").toUtf8();
    const QByteArray old_digest = sha256(old_bytes);
    const QByteArray new_digest = sha256(new_bytes);
    const auto write = [](const QByteArray& path, const QByteArray& bytes) {
        QFile file(QString::fromUtf8(path));
        return file.open(QIODevice::WriteOnly) &&
               file.write(bytes) == bytes.size();
    };
    const auto read = [](const QByteArray& path) {
        QFile file(QString::fromUtf8(path));
        return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
    };
    ASSERT_TRUE(write(destination, old_bytes));
    ASSERT_EQ(aicore_asset_is_verified(destination.constData(),
                                       old_digest.constData(), old_bytes.size(),
                                       0, 1),
              1);
    const QByteArray ledger_path = destination + ".cvintegrity";
    const QByteArray old_ledger = read(ledger_path);
    ASSERT_FALSE(old_ledger.isEmpty());
    aicore_asset_request request = AICORE_ASSET_REQUEST_INIT;
    request.source_path = source_path.constData();
    request.destination_path = destination.constData();
    request.sha256 = new_digest.constData();
    request.expected_size_bytes = new_bytes.size();
    request.require_gguf_magic = 1;
    char error[512] = {};
    auto prepare = [&](aicore_asset_progress_fn progress = nullptr) {
        return aicore_asset_prepare_file(&request, progress, nullptr, nullptr,
                                         error, sizeof(error));
    };
    auto prior_is_intact = [&] {
        EXPECT_EQ(read(destination), old_bytes);
        EXPECT_EQ(read(ledger_path), old_ledger);
    };
    // Matching source size cannot bless bytes that do not match the pin.
    ASSERT_TRUE(write(source_path, QByteArray(new_bytes.size(), 'x')));
    EXPECT_EQ(prepare(), AICORE_ASSET_INTEGRITY_FAILED) << error;
    prior_is_intact();
    ASSERT_TRUE(write(source_path, new_bytes));
    EXPECT_EQ(prepare([](void*, uint64_t completed, uint64_t) -> int {
                  return completed == 0;
              }),
              AICORE_ASSET_CANCELLED)
            << error;
    prior_is_intact();
    QLockFile lock(QString::fromUtf8(destination) + ".download.lock");
    lock.setStaleLockTime(0);
    ASSERT_TRUE(lock.tryLock(0));
    EXPECT_EQ(prepare(), AICORE_ASSET_LOCKED) << error;
    prior_is_intact();
    lock.unlock();
    // Invalid size and GGUF magic cannot replace a previously verified file.
    request.expected_size_bytes += 1;
    EXPECT_EQ(prepare(), AICORE_ASSET_INTEGRITY_FAILED) << error;
    request.expected_size_bytes -= 1;
    const QByteArray non_gguf(new_bytes.size(), 'x');
    const QByteArray non_gguf_digest = sha256(non_gguf);
    ASSERT_TRUE(write(source_path, non_gguf));
    request.sha256 = non_gguf_digest.constData();
    EXPECT_EQ(prepare(), AICORE_ASSET_INTEGRITY_FAILED) << error;
    prior_is_intact();
    request.sha256 = new_digest.constData();
    ASSERT_TRUE(write(source_path, new_bytes));
    const char* urls[] = {"http://127.0.0.1:9/unused"};
    request.urls = urls;
    request.url_count = 1;
    EXPECT_EQ(prepare(), AICORE_ASSET_INVALID_ARGUMENT) << error;
    prior_is_intact();
    request.urls = nullptr;
    request.url_count = 0;
    // A non-file ledger destination must fail before the prior payload moves.
    ASSERT_TRUE(QFile::rename(QString::fromUtf8(ledger_path),
                              QString::fromUtf8(ledger_path) + ".saved"));
    ASSERT_TRUE(QDir().mkpath(QString::fromUtf8(ledger_path)));
    EXPECT_EQ(prepare(), AICORE_ASSET_IO_FAILED) << error;
    EXPECT_EQ(read(destination), old_bytes);
    ASSERT_TRUE(QDir(QString::fromUtf8(ledger_path)).removeRecursively());
    ASSERT_TRUE(QFile::rename(QString::fromUtf8(ledger_path) + ".saved",
                              QString::fromUtf8(ledger_path)));
    prior_is_intact();
    EXPECT_EQ(prepare(), AICORE_ASSET_OK) << error;
    EXPECT_EQ(read(destination), new_bytes);
    EXPECT_EQ(read(source_path), new_bytes);
    EXPECT_EQ(aicore_asset_has_verified_record(destination.constData(),
                                               new_digest.constData(), 0, 1),
              1);
    const auto mtime = QFileInfo(QString::fromUtf8(destination)).lastModified();
    // A warm valid destination does not require its former source to remain.
    ASSERT_TRUE(QFile::remove(QString::fromUtf8(source_path)));
    EXPECT_EQ(prepare(), AICORE_ASSET_OK) << error;
    EXPECT_EQ(QFileInfo(QString::fromUtf8(destination)).lastModified(), mtime);
    EXPECT_TRUE(QDir(temp.path())
                        .entryList({"*.aicore-local-*"}, QDir::Files)
                        .isEmpty());
}

TEST(AICoreAssetsCAPI, ExtractsVerifiedZipAndRejectsUnsafeMembers) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QString archive_path = temp.filePath(QStringLiteral("sample.zip"));
    const QString destination = temp.filePath(QStringLiteral("sample"));
    char error[512] = {};
    const QByteArray valid_zip =
            makeZip({{QByteArrayLiteral("images/input.txt"),
                      QByteArrayLiteral("sample input")}});
    QFile archive(archive_path);
    ASSERT_TRUE(archive.open(QIODevice::WriteOnly));
    ASSERT_EQ(archive.write(valid_zip), valid_zip.size());
    archive.close();
    ASSERT_EQ(extractArchive(archive_path, valid_zip, destination, error,
                             sizeof(error)),
              AICORE_ASSET_OK)
            << error;
    QFile extracted(destination + QStringLiteral("/images/input.txt"));
    ASSERT_TRUE(extracted.open(QIODevice::ReadOnly));
    EXPECT_EQ(extracted.readAll(), QByteArrayLiteral("sample input"));

    const QByteArray unsafe_zip = makeZip(
            {{QByteArrayLiteral("../escaped.txt"), QByteArrayLiteral("bad")}});
    ASSERT_TRUE(archive.open(QIODevice::WriteOnly | QIODevice::Truncate));
    ASSERT_EQ(archive.write(unsafe_zip), unsafe_zip.size());
    archive.close();
    EXPECT_EQ(extractArchive(archive_path, unsafe_zip,
                             temp.filePath(QStringLiteral("unsafe")), error,
                             sizeof(error)),
              AICORE_ASSET_ARCHIVE_FAILED);
    EXPECT_TRUE(QFileInfo::exists(destination +
                                  QStringLiteral("/images/input.txt")));
    EXPECT_FALSE(
            QFileInfo::exists(temp.filePath(QStringLiteral("escaped.txt"))));
}

TEST(AICoreAssetsCAPI, RejectsDuplicateAndSymlinkZipMembers) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QString archive_path = temp.filePath(QStringLiteral("unsafe.zip"));
    QFile archive(archive_path);
    ASSERT_TRUE(archive.open(QIODevice::WriteOnly));
    char error[512] = {};

    const QByteArray duplicate_zip = makeZip(
            {{QByteArrayLiteral("same.txt"), QByteArrayLiteral("one")},
             {QByteArrayLiteral("same.txt"), QByteArrayLiteral("two")}});
    ASSERT_EQ(archive.write(duplicate_zip), duplicate_zip.size());
    archive.close();
    EXPECT_EQ(extractArchive(archive_path, duplicate_zip,
                             temp.filePath(QStringLiteral("duplicate")), error,
                             sizeof(error)),
              AICORE_ASSET_ARCHIVE_FAILED);

    const QByteArray symlink_zip =
            makeZip({{QByteArrayLiteral("link"), QByteArrayLiteral("target"),
                      0120000u | 0777u}});
    ASSERT_TRUE(archive.open(QIODevice::WriteOnly | QIODevice::Truncate));
    ASSERT_EQ(archive.write(symlink_zip), symlink_zip.size());
    archive.close();
    EXPECT_EQ(extractArchive(archive_path, symlink_zip,
                             temp.filePath(QStringLiteral("symlink")), error,
                             sizeof(error)),
              AICORE_ASSET_ARCHIVE_FAILED);
}

TEST(AICoreAssetsCAPI, RejectsArchiveRecordsWithoutChangingVerifiedCache) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QByteArray archive_path = temp.filePath("fixture.zip").toUtf8();
    const QByteArray root = temp.filePath("extract").toUtf8();
    const QByteArray original("verified original");
    char error[512] = {};
    auto publish = [&](const QByteArray& bytes) {
        QFile archive(QString::fromUtf8(archive_path));
        if (!archive.open(QIODevice::WriteOnly | QIODevice::Truncate) ||
            archive.write(bytes) != bytes.size()) {
            return AICORE_ASSET_IO_FAILED;
        }
        archive.close();
        const QByteArray digest = sha256(bytes);
        return aicore_asset_extract_archive_members(
                archive_path.constData(), digest.constData(), root.constData(),
                nullptr, 0, nullptr, nullptr, nullptr, error, sizeof(error));
    };
    ASSERT_EQ(publish(makeZip({{"data.bin", original}})), AICORE_ASSET_OK)
            << error;
    const QByteArray data_path = root + "/data.bin";
    const QByteArray digest = sha256(original);
    QFile ledger(QString::fromUtf8(data_path) + ".cvintegrity");
    ASSERT_TRUE(ledger.open(QIODevice::ReadOnly));
    const QByteArray original_ledger = ledger.readAll();
    ledger.close();
    for (const QByteArray& name :
         {QByteArray("data.bin.cvintegrity"),
          QByteArray("DATA.bin.DOWNLOAD.LOCK"),
          QByteArray("data.bin.aicore-transaction.json"),
          QByteArray("data.bin.aicore-backup-fake"),
          QByteArray("data.bin.aicore-stage-fake/entry"),
          QByteArray("nested.cvintegrity/entry"),
          QByteArray("nested.download.lock/entry")}) {
        SCOPED_TRACE(name.constData());
        const QByteArray bytes = makeZip(
                {{"data.bin", "replacement"}, {name, "forged service record"}});
        EXPECT_EQ(publish(bytes), AICORE_ASSET_ARCHIVE_FAILED) << error;
        EXPECT_EQ(extractArchive(QString::fromUtf8(archive_path), bytes,
                                 QString::fromUtf8(root), error, sizeof(error)),
                  AICORE_ASSET_ARCHIVE_FAILED)
                << error;
        EXPECT_TRUE(aicore_asset_is_verified(data_path.constData(),
                                             digest.constData(),
                                             original.size(), 1, 0));
        QFile data(QString::fromUtf8(data_path));
        ASSERT_TRUE(data.open(QIODevice::ReadOnly));
        EXPECT_EQ(data.readAll(), original);
        ASSERT_TRUE(ledger.open(QIODevice::ReadOnly));
        EXPECT_EQ(ledger.readAll(), original_ledger);
        ledger.close();
    }
}

TEST(AICoreAssetsCAPI, FailedReplacementKeepsExistingVerifiedFile) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QByteArray original("valid old asset");
    const QString path = temp.filePath(QStringLiteral("asset.bin"));
    QFile file(path);
    ASSERT_TRUE(file.open(QIODevice::WriteOnly));
    ASSERT_EQ(file.write(original), original.size());
    file.close();
    const QByteArray path_utf8 = path.toUtf8();
    const QByteArray old_digest = sha256(original);
    ASSERT_EQ(aicore_asset_is_verified(path_utf8.constData(),
                                       old_digest.constData(), original.size(),
                                       0, 0),
              1);
    OneShotHttpServer server(QByteArray("untrusted new bytes"));
    const QByteArray url = server.url();
    const char* urls[] = {url.constData()};
    const QByteArray expected = sha256(QByteArray("expected replacement"));
    aicore_asset_request request = AICORE_ASSET_REQUEST_INIT;
    request.urls = urls;
    request.url_count = 1;
    request.destination_path = path_utf8.constData();
    request.sha256 = expected.constData();
    char error[512] = {};
    EXPECT_EQ(aicore_asset_prepare_file(&request, nullptr, nullptr, nullptr,
                                        error, sizeof(error)),
              AICORE_ASSET_INTEGRITY_FAILED);
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    EXPECT_EQ(file.readAll(), original);
    file.close();
    EXPECT_EQ(aicore_asset_is_verified(path_utf8.constData(),
                                       old_digest.constData(), original.size(),
                                       0, 0),
              1);
}

TEST(AICoreAssetsCAPI, UnsafeOrInterruptedExtractionKeepsExistingDirectory) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QString destination = temp.filePath(QStringLiteral("extracted"));
    const QString archive_path = temp.filePath(QStringLiteral("archive.zip"));
    const QByteArray good =
            makeZip({{QByteArray("kept.txt"), QByteArray("kept")}});
    QFile archive(archive_path);
    ASSERT_TRUE(archive.open(QIODevice::WriteOnly));
    archive.write(good);
    archive.close();
    char error[512] = {};
    ASSERT_EQ(extractArchive(archive_path, good, destination, error,
                             sizeof(error)),
              AICORE_ASSET_OK);
    const QList<QByteArray> bad_names = {"../escape", "/absolute", "NUL.txt",
                                         "x./input",  "x /input",  "AUX",
                                         "COM1.txt",  "x:stream"};
    for (const auto& name : bad_names) {
        const QByteArray bad = makeZip({{name, QByteArray("bad")}});
        ASSERT_TRUE(archive.open(QIODevice::WriteOnly | QIODevice::Truncate));
        archive.write(bad);
        archive.close();
        EXPECT_EQ(extractArchive(archive_path, bad, destination, error,
                                 sizeof(error)),
                  AICORE_ASSET_ARCHIVE_FAILED)
                << name.constData();
        QFile kept(destination + QStringLiteral("/kept.txt"));
        ASSERT_TRUE(kept.open(QIODevice::ReadOnly));
        EXPECT_EQ(kept.readAll(), QByteArray("kept"));
    }
    const QByteArray next =
            makeZip({{QByteArray("next.txt"), QByteArray("next")}});
    ASSERT_TRUE(archive.open(QIODevice::WriteOnly | QIODevice::Truncate));
    archive.write(next);
    archive.close();
    const QByteArray archive_utf8 = archive_path.toUtf8();
    const QByteArray destination_utf8 = destination.toUtf8();
    const QByteArray digest = sha256(next);
    aicore_asset_extract_options options = AICORE_ASSET_EXTRACT_OPTIONS_INIT;
    EXPECT_EQ(aicore_asset_extract_archive(
                      archive_utf8.constData(), digest.constData(),
                      destination_utf8.constData(), &options, cancelProgress,
                      nullptr, nullptr, error, sizeof(error)),
              AICORE_ASSET_CANCELLED);
    EXPECT_TRUE(QFileInfo::exists(destination + QStringLiteral("/kept.txt")));
    EXPECT_FALSE(QFileInfo::exists(destination + QStringLiteral("/next.txt")));
}

TEST(AICoreAssetsCAPI, PublishesPinnedMembersWithoutReplacingSharedCache) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QString root = temp.filePath(QStringLiteral("extract"));
    ASSERT_TRUE(QDir().mkpath(root));
    QFile unrelated(root + QStringLiteral("/kept.gguf"));
    ASSERT_TRUE(unrelated.open(QIODevice::WriteOnly));
    unrelated.write("existing model");
    unrelated.close();
    const QByteArray bytes("sample image");
    const QByteArray zip = makeZip(
            {{"images/input.bin", bytes}, {"unselected.txt", "not requested"}});
    const QByteArray archive_path = temp.filePath("samples.zip").toUtf8();
    QFile archive(QString::fromUtf8(archive_path));
    ASSERT_TRUE(archive.open(QIODevice::WriteOnly));
    archive.write(zip);
    archive.close();
    const QByteArray digest = sha256(zip), member_digest = sha256(bytes);
    const aicore_asset_archive_member member{
            "images/input.bin", member_digest.constData(),
            static_cast<uint64_t>(bytes.size())};
    const QByteArray root_path = root.toUtf8();
    const QString input = root + "/images/input.bin";
    char error[512] = {};
    const auto cancelPublication = [](void*, uint64_t completed,
                                      uint64_t total) {
        if (total == 0) return 1;
        EXPECT_EQ(completed, 1u);
        EXPECT_EQ(total, 1u);
        return 0;
    };
    ASSERT_EQ(aicore_asset_extract_archive_members(
                      archive_path.constData(), digest.constData(),
                      root_path.constData(), &member, 1, cancelPublication,
                      nullptr, nullptr, error, sizeof(error)),
              AICORE_ASSET_CANCELLED)
            << error;
    EXPECT_FALSE(QFileInfo::exists(input));
    EXPECT_FALSE(QFileInfo::exists(input + ".cvintegrity"));
    ASSERT_EQ(aicore_asset_extract_archive_members(
                      archive_path.constData(), digest.constData(),
                      root_path.constData(), &member, 1, nullptr, nullptr,
                      nullptr, error, sizeof(error)),
              AICORE_ASSET_OK)
            << error;
    ASSERT_TRUE(unrelated.open(QIODevice::ReadOnly));
    EXPECT_EQ(unrelated.readAll(), QByteArray("existing model"));
    EXPECT_FALSE(QFileInfo::exists(root + "/unselected.txt"));
    const QByteArray input_path = input.toUtf8();
    EXPECT_EQ(aicore_asset_is_verified(input_path.constData(),
                                       member_digest.constData(), bytes.size(),
                                       0, 0),
              1);

    // Whole-archive discovery shares publication with pinned members and
    // preserves the downloaded archive's existing integrity record.
    ASSERT_EQ(aicore_asset_is_verified(archive_path.constData(),
                                       digest.constData(), zip.size(), 0, 0),
              1);
    QFile record(QString::fromUtf8(archive_path) + ".cvintegrity");
    ASSERT_TRUE(record.open(QIODevice::ReadOnly));
    const QByteArray original_record = record.readAll();
    record.close();
    ASSERT_EQ(aicore_asset_extract_archive_members(
                      archive_path.constData(), digest.constData(),
                      root_path.constData(), nullptr, 0, nullptr, nullptr,
                      nullptr, error, sizeof(error)),
              AICORE_ASSET_OK)
            << error;
    EXPECT_TRUE(QFileInfo::exists(root + "/unselected.txt"));
    EXPECT_TRUE(QFileInfo::exists(unrelated.fileName()));
    ASSERT_TRUE(record.open(QIODevice::ReadOnly));
    EXPECT_EQ(record.readAll(), original_record);
}

TEST(AICoreAssetsCAPI, VerifiesEveryMemberBeforePublishingAnyReplacement) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QString root = temp.filePath("extract");
    ASSERT_TRUE(QDir().mkpath(root));
    QFile original(root + "/first.bin");
    ASSERT_TRUE(original.open(QIODevice::WriteOnly));
    original.write("original");
    original.close();
    const QByteArray zip =
            makeZip({{"first.bin", "new first"}, {"second.bin", "bad second"}});
    const QByteArray archive_path = temp.filePath("samples.zip").toUtf8();
    QFile archive(QString::fromUtf8(archive_path));
    ASSERT_TRUE(archive.open(QIODevice::WriteOnly));
    archive.write(zip);
    archive.close();
    const QByteArray digest = sha256(zip), first = sha256("new first"),
                     second = sha256("expected second"),
                     old = sha256("original");
    const QByteArray original_path = original.fileName().toUtf8();
    ASSERT_EQ(aicore_asset_is_verified(original_path.constData(),
                                       old.constData(), 8, 0, 0),
              1);
    const aicore_asset_archive_member members[] = {
            {"first.bin", first.constData(), 9},
            {"second.bin", second.constData(), 0}};
    const QByteArray root_path = root.toUtf8();
    char error[512] = {};
    EXPECT_EQ(aicore_asset_extract_archive_members(
                      archive_path.constData(), digest.constData(),
                      root_path.constData(), members, 2, nullptr, nullptr,
                      nullptr, error, sizeof(error)),
              AICORE_ASSET_INTEGRITY_FAILED);
    EXPECT_EQ(aicore_asset_is_verified(original_path.constData(),
                                       old.constData(), 8, 0, 0),
              1);
    EXPECT_FALSE(QFileInfo::exists(root + "/second.bin"));
    QLockFile lock(root + "/first.bin.download.lock");
    ASSERT_TRUE(lock.tryLock(0));
    EXPECT_EQ(aicore_asset_extract_archive_members(
                      archive_path.constData(), digest.constData(),
                      root_path.constData(), members, 1, nullptr, nullptr,
                      nullptr, error, sizeof(error)),
              AICORE_ASSET_LOCKED);
}

TEST(AICoreAssetsCAPI, ExtractsPinnedTarThroughTheSamePublicationProtocol) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QByteArray payload("pinned tar member");
    QByteArray header(512, '\0');
    std::memcpy(header.data(), "./dataset/input.bin", 19);
    std::memcpy(header.data() + 100, "0000644", 7);
    std::memcpy(header.data() + 108, "0000000", 7);
    std::memcpy(header.data() + 116, "0000000", 7);
    const QByteArray size =
            QByteArray::number(payload.size(), 8).rightJustified(11, '0');
    std::memcpy(header.data() + 124, size.constData(), 11);
    std::memcpy(header.data() + 136, "00000000000", 11);
    std::memset(header.data() + 148, ' ', 8);
    header[156] = '0';
    unsigned checksum = 0;
    for (const unsigned char c : header) checksum += c;
    const QByteArray sum =
            QByteArray::number(checksum, 8).rightJustified(6, '0');
    std::memcpy(header.data() + 148, sum.constData(), 6);
    header[154] = '\0';
    QByteArray tar = header + payload;
    tar.append(QByteArray(512 - payload.size(), '\0'));
    tar.append(QByteArray(1024, '\0'));
    const QByteArray path = temp.filePath("fixture.tar").toUtf8();
    QFile archive(QString::fromUtf8(path));
    ASSERT_TRUE(archive.open(QIODevice::WriteOnly));
    archive.write(tar);
    archive.close();
    const QByteArray digest = sha256(tar), member_digest = sha256(payload);
    const QByteArray root = temp.filePath("extract").toUtf8();
    const aicore_asset_archive_member member{
            "dataset/input.bin", member_digest.constData(),
            static_cast<uint64_t>(payload.size())};
    char error[512] = {};
    EXPECT_EQ(aicore_asset_extract_archive_members(
                      path.constData(), digest.constData(), root.constData(),
                      &member, 1, nullptr, nullptr, nullptr, error,
                      sizeof(error)),
              AICORE_ASSET_OK)
            << error;
    QFile output(QString::fromUtf8(root) + "/dataset/input.bin");
    ASSERT_TRUE(output.open(QIODevice::ReadOnly));
    EXPECT_EQ(output.readAll(), payload);
}

TEST(AICoreAssetsCAPI, TarExtensionsAndMalformedMembersPreserveVerifiedCache) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QString path = temp.filePath("fixture.tar");
    const QString destination = temp.filePath("extract");
    const QByteArray long_name =
            "nested/" + QByteArray(120, 'x') + "/input.bin";
    const QByteArray record_body = "path=" + long_name + '\n';
    int record_size = record_body.size() + 2;
    while (record_size !=
           record_body.size() + QByteArray::number(record_size).size() + 1) {
        record_size =
                record_body.size() + QByteArray::number(record_size).size() + 1;
    }
    const QByteArray record =
            QByteArray::number(record_size) + ' ' + record_body;
    const QByteArray end(1024, '\0');
    char error[512] = {};
    const auto extract = [&](const QByteArray& bytes) {
        QFile archive(path);
        if (!archive.open(QIODevice::WriteOnly | QIODevice::Truncate) ||
            archive.write(bytes) != bytes.size())
            return AICORE_ASSET_IO_FAILED;
        archive.close();
        return extractArchive(path, bytes, destination, error, sizeof(error));
    };
    const QByteArray valid = tarEntry("PaxHeader", record, 'x') +
                             tarEntry("input.bin", "kept") + end;
    ASSERT_EQ(extract(valid), AICORE_ASSET_OK) << error;
    QFile output(QDir(destination).filePath(QString::fromUtf8(long_name)));
    ASSERT_TRUE(output.open(QIODevice::ReadOnly));
    EXPECT_EQ(output.readAll(), QByteArray("kept"));
    output.close();

    QByteArray checksum = tarEntry("input.bin", "bad") + end;
    checksum[0] = 'X';
    const QList<QByteArray> invalid = {
            checksum,
            tarEntry("../escape", "bad") + end,
            tarEntry("link", "", '2') + end,
            tarEntry("hardlink", "", '1') + end,
            tarEntry("input.bin", "bad") + tarEntry("input.bin", "bad") + end,
            tarEntry("PaxHeader", "5 path=../escape\n", 'x') + end,
            tarEntry("PaxHeader", "", 'x') + end,
            tarEntry("input.bin", "bad").left(514),
            valid.left(valid.size() - 512),
            valid + QByteArray("unexpected")};
    for (const QByteArray& bytes : invalid) {
        EXPECT_EQ(extract(bytes), AICORE_ASSET_ARCHIVE_FAILED) << error;
        ASSERT_TRUE(output.open(QIODevice::ReadOnly));
        EXPECT_EQ(output.readAll(), QByteArray("kept"));
        output.close();
        EXPECT_FALSE(QFileInfo::exists(temp.filePath("escape")));
    }
    ASSERT_EQ(extract(tarEntry("LongName", long_name + '\0', 'L') +
                      tarEntry("input.bin", "kept") + end),
              AICORE_ASSET_OK)
            << error;
}

constexpr int kPublicationInterrupted = 73;

TEST(AICoreAssetsCAPI, ChildPublicationProcess) {
    const QByteArray root = qgetenv("ACV_ASSET_CRASH_ROOT");
    if (root.isEmpty()) return;
    QFile archive(QString::fromUtf8(root) + "/fixture.zip");
    ASSERT_TRUE(archive.open(QIODevice::ReadOnly));
    const auto digest = sha256(archive.readAll());
    const auto path = archive.fileName().toUtf8();
    archive.close();
    const QByteArray destination = root + "/extract";
    const auto interrupt = [](void*, uint64_t completed, uint64_t total) {
        if (completed == 1 && total > 0) {
            // Terminate after the first member and its ledger were published,
            // before the transaction can commit or unwind into rollback.
            std::_Exit(kPublicationInterrupted);
        }
        return 1;
    };
    char error[512] = {};
    ASSERT_EQ(aicore_asset_extract_archive_members(
                      path.constData(), digest.constData(),
                      destination.constData(), nullptr, 0, interrupt, nullptr,
                      nullptr, error, sizeof(error)),
              AICORE_ASSET_OK)
            << error;
}

TEST(AICoreAssetsCAPI, ProcessTerminationRestoresPreviousSharedCache) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QString root = temp.filePath("extract");
    ASSERT_TRUE(QDir().mkpath(root));
    const QByteArray old_bytes("previous verified payload");
    const QByteArray old_digest = sha256(old_bytes);
    const std::vector<ZipMember> members = {
            {"first.bin", "first replacement"},
            {"second.bin", "second replacement"}};
    for (const auto& member : members) {
        const auto path =
                QDir(root).filePath(QString::fromLatin1(member.name)).toUtf8();
        QFile file(QString::fromUtf8(path));
        ASSERT_TRUE(file.open(QIODevice::WriteOnly));
        ASSERT_EQ(file.write(old_bytes), old_bytes.size());
        file.close();
        ASSERT_EQ(aicore_asset_is_verified(path.constData(),
                                           old_digest.constData(),
                                           old_bytes.size(), 0, 0),
                  1);
    }
    const auto zip = makeZip(members);
    QFile archive(temp.filePath("fixture.zip"));
    ASSERT_TRUE(archive.open(QIODevice::WriteOnly));
    ASSERT_EQ(archive.write(zip), zip.size());
    archive.close();
    QProcess child;
    auto environment = QProcessEnvironment::systemEnvironment();
    environment.insert("ACV_ASSET_CRASH_ROOT", temp.path());
    child.setProcessEnvironment(environment);
    child.setProcessChannelMode(QProcess::MergedChannels);
    const auto arguments = ::testing::internal::GetArgvs();
    ASSERT_FALSE(arguments.empty());
    child.start(QFileInfo(QString::fromLocal8Bit(arguments[0].c_str()))
                        .absoluteFilePath(),
                {"--gtest_filter=AICoreAssetsCAPI.ChildPublicationProcess"});
    ASSERT_TRUE(child.waitForStarted(5000));
    ASSERT_TRUE(child.state() == QProcess::NotRunning ||
                child.waitForFinished(30000))
            << child.readAll().constData();
    ASSERT_EQ(child.exitStatus(), QProcess::NormalExit)
            << child.readAll().constData();
    ASSERT_EQ(child.exitCode(), kPublicationInterrupted)
            << child.readAll().constData();
    ASSERT_TRUE(QFileInfo::exists(root + ".aicore-transaction.json"));
    QFile published(QDir(root).filePath("first.bin"));
    ASSERT_TRUE(published.open(QIODevice::ReadOnly));
    EXPECT_EQ(published.readAll(), members.front().content);
    published.close();
    EXPECT_FALSE(QFileInfo::exists(QDir(root).filePath("second.bin")));
    const auto path = archive.fileName().toUtf8();
    const auto digest = sha256(zip);
    const auto destination = root.toUtf8();
    auto* token = aicore_asset_cancel_token_create();
    aicore_asset_cancel_token_cancel(token);
    char error[512] = {};
    // Recovery precedes cancellation and leaves every original member usable.
    EXPECT_EQ(aicore_asset_extract_archive_members(
                      path.constData(), digest.constData(),
                      destination.constData(), nullptr, 0, nullptr, nullptr,
                      token, error, sizeof(error)),
              AICORE_ASSET_CANCELLED)
            << error;
    aicore_asset_cancel_token_destroy(token);
    EXPECT_FALSE(QFileInfo::exists(root + ".aicore-transaction.json"));
    for (const auto& member : members) {
        const auto output =
                QDir(root).filePath(QString::fromLatin1(member.name)).toUtf8();
        QFile restored(QString::fromUtf8(output));
        ASSERT_TRUE(restored.open(QIODevice::ReadOnly));
        EXPECT_EQ(restored.readAll(), old_bytes);
        ASSERT_EQ(aicore_asset_has_verified_record(
                          output.constData(), old_digest.constData(), 0, 0),
                  1)
                << output.constData();
    }
    EXPECT_EQ(aicore_asset_extract_archive_members(
                      path.constData(), digest.constData(),
                      destination.constData(), nullptr, 0, nullptr, nullptr,
                      nullptr, error, sizeof(error)),
              AICORE_ASSET_OK)
            << error;
}

TEST(AICoreAssetsCAPI, PublicationFailurePreservesPayloadAndLedger) {
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QByteArray old_bytes("previous verified payload");
    const QByteArray new_bytes("replacement payload");
    const auto destination = temp.filePath("asset.bin").toUtf8();
    QFile file(QString::fromUtf8(destination));
    ASSERT_TRUE(file.open(QIODevice::WriteOnly));
    file.write(old_bytes);
    file.close();
    // A non-file integrity destination must fail without replacing old bytes.
    ASSERT_TRUE(QDir().mkpath(QString::fromUtf8(destination) + ".cvintegrity"));
    OneShotHttpServer server(new_bytes);
    const auto url = server.url(), digest = sha256(new_bytes);
    const char* urls[] = {url.constData()};
    aicore_asset_request request = AICORE_ASSET_REQUEST_INIT;
    request.destination_path = destination.constData();
    request.urls = urls;
    request.url_count = 1;
    request.sha256 = digest.constData();
    request.maximum_attempts = 1;
    char error[512] = {};
    EXPECT_EQ(aicore_asset_prepare_file(&request, nullptr, nullptr, nullptr,
                                        error, sizeof(error)),
              AICORE_ASSET_IO_FAILED);
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    EXPECT_EQ(file.readAll(), old_bytes);
}

}  // namespace
