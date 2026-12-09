// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "aicore/assets_capi.h"

#include <curl/curl.h>
#include <ioapi.h>
#include <unzip.h>
#include <zlib.h>

#include <QByteArray>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QDirIterator>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLockFile>
#include <QSaveFile>
#include <QStorageInfo>
#include <QTemporaryFile>
#include <QUrl>
#include <QUuid>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "FileSystem.h"

struct aicore_asset_cancel_token {
    std::atomic<bool> cancelled{false};
};

namespace {

constexpr int kLedgerVersion = 1;
constexpr uint64_t kDefaultExtractBytes = UINT64_C(107374182400);
constexpr uint64_t kDefaultExtractEntries = UINT64_C(1000000);
constexpr size_t kMaxArchivePathBytes = 4096;
constexpr size_t kTransferBufferSize = 1024 * 1024;

std::once_flag g_curl_init_once;
CURLcode g_curl_init_result = CURLE_FAILED_INIT;

QString fromUtf8(const char* value) {
    return QString::fromUtf8(value ? value : "");
}

std::string toUtf8(const QString& value) {
    const QByteArray bytes = value.toUtf8();
    return std::string(bytes.constData(), static_cast<size_t>(bytes.size()));
}

void setError(char* buffer, size_t capacity, const QString& message) {
    if (!buffer || capacity == 0) return;
    const QByteArray bytes = message.toUtf8();
    const size_t count =
            std::min(capacity - 1, static_cast<size_t>(bytes.size()));
    std::memcpy(buffer, bytes.constData(), count);
    buffer[count] = '\0';
}

bool cancelled(const aicore_asset_cancel_token* token) {
    return token && token->cancelled.load(std::memory_order_relaxed);
}

QString ledgerPath(const QString& path) {
    return path + QStringLiteral(".cvintegrity");
}

QString lockPathFor(const QString& path) {
    const QFileInfo info(path);
    const QString parent = QDir(info.absolutePath()).canonicalPath();
    if (parent.isEmpty()) return {};
    return QDir(parent).filePath(info.fileName() +
                                 QStringLiteral(".download.lock"));
}

bool validSha256(const QString& digest) {
    if (digest.size() != 64) return false;
    for (const QChar character : digest) {
        const ushort code = character.unicode();
        if (!((code >= '0' && code <= '9') || (code >= 'a' && code <= 'f') ||
              (code >= 'A' && code <= 'F'))) {
            return false;
        }
    }
    return true;
}

struct LedgerEntry {
    QString digest;
    qint64 size = -1;
    qint64 mtime_ms = -1;
};

bool readLedger(const QString& path, LedgerEntry* entry) {
    QFile file(ledgerPath(path));
    if (!file.open(QIODevice::ReadOnly)) return false;
    const QJsonDocument document = QJsonDocument::fromJson(file.readAll());
    if (!document.isObject()) return false;
    const QJsonObject object = document.object();
    if (object.value(QStringLiteral("version")).toInt() != kLedgerVersion ||
        object.value(QStringLiteral("algo")).toString() !=
                QLatin1String("sha256")) {
        return false;
    }
    entry->digest = object.value(QStringLiteral("digest")).toString();
    entry->size = static_cast<qint64>(
            object.value(QStringLiteral("size")).toDouble(-1));
    entry->mtime_ms = static_cast<qint64>(
            object.value(QStringLiteral("mtime_ms")).toDouble(-1));
    return entry->size >= 0 && entry->mtime_ms >= 0;
}

bool writeLedger(const QString& path,
                 const QString& digest,
                 qint64 size,
                 qint64 mtime_ms) {
    QJsonObject object;
    object.insert(QStringLiteral("version"), kLedgerVersion);
    object.insert(QStringLiteral("algo"), QStringLiteral("sha256"));
    object.insert(QStringLiteral("digest"), digest.toLower());
    object.insert(QStringLiteral("size"), static_cast<double>(size));
    object.insert(QStringLiteral("mtime_ms"), static_cast<double>(mtime_ms));
    QSaveFile file(ledgerPath(path));
    if (!file.open(QIODevice::WriteOnly)) return false;
    const QByteArray bytes =
            QJsonDocument(object).toJson(QJsonDocument::Compact);
    return file.write(bytes) == bytes.size() && file.commit();
}

bool hasGgufMagic(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return false;
    return file.read(4) == QByteArrayLiteral("GGUF");
}

bool hashFile(const QString& path, QString* digest) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return false;
    QCryptographicHash hash(QCryptographicHash::Sha256);
    QByteArray buffer(static_cast<int>(kTransferBufferSize), Qt::Uninitialized);
    while (!file.atEnd()) {
        const qint64 count = file.read(buffer.data(), buffer.size());
        if (count < 0) return false;
        if (count == 0) break;
        hash.addData(buffer.constData(), count);
    }
    *digest = QString::fromLatin1(hash.result().toHex());
    return true;
}

bool verifiedFile(const QString& path,
                  const QString& expected_sha256,
                  uint64_t expected_size,
                  uint64_t minimum_size,
                  bool require_gguf,
                  bool deep_verify) {
    QString owner = QFileInfo(path).absoluteFilePath();
    while (!owner.isEmpty()) {
        if (QFileInfo::exists(owner +
                              QStringLiteral(".aicore-transaction.json")))
            return false;
        const QString parent = QFileInfo(owner).absolutePath();
        if (parent == owner) break;
        owner = parent;
    }
    const QFileInfo info(path);
    if (info.isSymLink() || !info.isFile() ||
        (minimum_size > 0 &&
         static_cast<uint64_t>(info.size()) < minimum_size) ||
        (expected_size > 0 &&
         static_cast<uint64_t>(info.size()) != expected_size) ||
        (require_gguf && !hasGgufMagic(path))) {
        return false;
    }

    LedgerEntry entry;
    const qint64 mtime_ms = info.lastModified().toMSecsSinceEpoch();
    if (readLedger(path, &entry) && entry.size == info.size() &&
        entry.mtime_ms == mtime_ms &&
        (expected_sha256.isEmpty() ||
         entry.digest.compare(expected_sha256, Qt::CaseInsensitive) == 0)) {
        return true;
    }

    if (expected_sha256.isEmpty()) return false;
    if (!deep_verify) return false;

    QString actual;
    if (!hashFile(path, &actual) ||
        actual.compare(expected_sha256, Qt::CaseInsensitive) != 0) {
        return false;
    }
    return writeLedger(path, expected_sha256, info.size(), mtime_ms);
}

struct TransferContext {
    QFile* file = nullptr;
    aicore_asset_progress_fn progress = nullptr;
    void* progress_user_data = nullptr;
    aicore_asset_cancel_token* cancel_token = nullptr;
    uint64_t offset = 0;
    bool callback_cancelled = false;
    QString error;
    bool disk_checked = false;
};

size_t writeTransfer(char* data, size_t size, size_t count, void* user_data) {
    auto* context = static_cast<TransferContext*>(user_data);
    if (cancelled(context->cancel_token)) return 0;
    const size_t bytes = size * count;
    const qint64 written =
            context->file->write(data, static_cast<qint64>(bytes));
    if (written != static_cast<qint64>(bytes)) {
        context->error = context->file->errorString();
        return 0;
    }
    return bytes;
}

int transferProgress(void* user_data,
                     curl_off_t total_download,
                     curl_off_t downloaded,
                     curl_off_t /*total_upload*/,
                     curl_off_t /*uploaded*/) {
    auto* context = static_cast<TransferContext*>(user_data);
    if (cancelled(context->cancel_token)) return 1;
    if (!context->disk_checked && total_download > 0) {
        context->disk_checked = true;
        const QStorageInfo volume(QFileInfo(*context->file).absolutePath());
        const auto remaining = static_cast<uint64_t>(
                std::max<curl_off_t>(0, total_download - downloaded));
        constexpr uint64_t headroom = 256 * 1024 * 1024;
        if (volume.isValid() && volume.isReady() &&
            volume.bytesAvailable() >= 0 &&
            (remaining > static_cast<uint64_t>(volume.bytesAvailable()) ||
             static_cast<uint64_t>(volume.bytesAvailable()) - remaining <
                     headroom)) {
            context->error =
                    QStringLiteral("Insufficient disk space for asset");
            return 1;
        }
    }
    if (!context->progress) return 0;
    const uint64_t completed =
            context->offset +
            static_cast<uint64_t>(std::max<curl_off_t>(0, downloaded));
    const uint64_t total =
            total_download > 0
                    ? context->offset + static_cast<uint64_t>(total_download)
                    : 0;
    if (!context->progress(context->progress_user_data, completed, total)) {
        context->callback_cancelled = true;
        return 1;
    }
    return 0;
}

struct CurlCloser {
    void operator()(CURL* handle) const {
        if (handle) curl_easy_cleanup(handle);
    }
};
using UniqueCurl = std::unique_ptr<CURL, CurlCloser>;

bool initCurl() {
    std::call_once(g_curl_init_once, [] {
        g_curl_init_result = curl_global_init(CURL_GLOBAL_DEFAULT);
    });
    return g_curl_init_result == CURLE_OK;
}

QString curlError(CURLcode code, const TransferContext& context) {
    if (!context.error.isEmpty()) return context.error;
    return QString::fromUtf8(curl_easy_strerror(code));
}

bool renamePath(const QString& from, const QString& to, QString* error) {
    std::error_code ec;
    std::filesystem::rename(std::filesystem::u8path(toUtf8(from)),
                            std::filesystem::u8path(toUtf8(to)), ec);
    if (!ec) return true;
    *error = QString::fromStdString(ec.message());
    return false;
}

bool safeArchivePath(QByteArray raw, QString* normalized, bool* directory) {
    if (raw.isEmpty() || raw.size() > static_cast<int>(kMaxArchivePathBytes) ||
        raw.contains('\0')) {
        return false;
    }
    raw.replace('\\', '/');
    *directory = raw.endsWith('/');
    while (raw.endsWith('/')) raw.chop(1);
    if (raw.isEmpty() || raw.startsWith('/') || raw.startsWith("//")) {
        return false;
    }
    const QList<QByteArray> components = raw.split('/');
    if (components.isEmpty()) return false;
    for (const QByteArray& component : components) {
        if (component.isEmpty() || component == "." || component == ".." ||
            component.contains(':') || component.endsWith('.') ||
            component.endsWith(' ') || component.contains('*') ||
            component.contains('?') || component.contains('<') ||
            component.contains('>') || component.contains('|') ||
            component.contains('"')) {
            return false;
        }
        // Use one portable archive namespace. Windows resolves these names as
        // devices even with an extension, and trims suffix dots/spaces.
        const QByteArray base = component.split('.').front().toUpper();
        if (base == "CON" || base == "PRN" || base == "AUX" || base == "NUL" ||
            (base.size() == 4 &&
             (base.startsWith("COM") || base.startsWith("LPT")) &&
             base[3] >= '1' && base[3] <= '9')) {
            return false;
        }
        for (const char value : component)
            if (static_cast<unsigned char>(value) < 32) return false;
    }
    *normalized = QString::fromUtf8(raw);
    return !normalized->contains(QChar::ReplacementCharacter);
}

bool safeArchiveMember(QByteArray raw, QString* normalized, bool* directory) {
    if (!safeArchivePath(raw, normalized, directory)) return false;
    // Only the service may publish cache records, locks and transaction files.
    // Check every component: a directory can otherwise impersonate a lock or
    // contain records that are trusted by subsequent cache operations.
    for (const QString& component : normalized->split('/')) {
        if (component.endsWith(QLatin1String(".cvintegrity"),
                               Qt::CaseInsensitive) ||
            component.endsWith(QLatin1String(".download.lock"),
                               Qt::CaseInsensitive) ||
            component.contains(QLatin1String(".aicore-"),
                               Qt::CaseInsensitive)) {
            return false;
        }
    }
    return true;
}

// The owning destination lock protects this write-ahead record. Recovery
// rolls back an interrupted publication before any cache hit can be returned.
QString transactionPath(const QString& scope) {
    return scope + QStringLiteral(".aicore-transaction.json");
}

bool removePath(const QString& path) {
    const QFileInfo info(path);
    if (!info.exists() && !info.isSymLink()) return true;
    return info.isDir() && !info.isSymLink() ? QDir(path).removeRecursively()
                                             : QFile::remove(path);
}

struct PublicationTransaction {
    struct Entry {
        QString target;
        bool existed;
        bool directory;
    };
    QString scope, token;
    bool tree = false, active = false;
    std::vector<Entry> entries;

    PublicationTransaction(QString destination, bool members)
        : scope(std::move(destination)),
          token(QUuid::createUuid().toString(QUuid::WithoutBraces)),
          tree(members) {}
    ~PublicationTransaction() {
        if (active) {
            QString ignored;
            rollback(&ignored);
        }
    }
    QString backup(const Entry& entry) const {
        return entry.target + QStringLiteral(".aicore-backup-") + token;
    }
    bool add(const QString& path, bool directory, QString* error) {
        const QFileInfo info(path);
        if (info.isSymLink() ||
            (info.exists() && (directory ? !info.isDir() : !info.isFile()))) {
            *error = QStringLiteral("invalid asset publication destination: ") +
                     path;
            return false;
        }
        entries.push_back({path, info.exists(), directory});
        return true;
    }
    bool begin(QString* error) {
        QJsonArray paths;
        for (const auto& entry : entries) {
            if (QFileInfo::exists(backup(entry))) {
                *error = QStringLiteral("asset backup already exists");
                return false;
            }
            QJsonObject item;
            item.insert(QStringLiteral("path"),
                        tree ? QDir(scope).relativeFilePath(entry.target)
                             : entry.target.mid(scope.size()));
            item.insert(QStringLiteral("existed"), entry.existed);
            item.insert(QStringLiteral("directory"), entry.directory);
            paths.append(item);
        }
        QJsonObject record;
        record.insert(QStringLiteral("version"), 1);
        record.insert(QStringLiteral("token"), token);
        record.insert(QStringLiteral("tree"), tree);
        record.insert(QStringLiteral("entries"), paths);
        QSaveFile journal(transactionPath(scope));
        const auto bytes = QJsonDocument(record).toJson(QJsonDocument::Compact);
        if (!journal.open(QIODevice::WriteOnly) ||
            journal.write(bytes) != bytes.size() || !journal.commit()) {
            *error = QStringLiteral(
                    "cannot record asset publication transaction");
            return false;
        }
        active = true;
        for (const auto& entry : entries) {
            if (entry.existed &&
                !renamePath(entry.target, backup(entry), error))
                return false;
        }
        return true;
    }
    bool rollback(QString* error) {
        for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
            const QString saved = backup(*it);
            if (QFileInfo::exists(saved)) {
                if (!removePath(it->target) ||
                    !renamePath(saved, it->target, error)) {
                    *error = QStringLiteral("cannot restore asset backup: ") +
                             saved;
                    return false;
                }
            } else if (!it->existed && !removePath(it->target)) {
                *error = QStringLiteral("cannot remove interrupted asset: ") +
                         it->target;
                return false;
            }
        }
        if (!QFile::remove(transactionPath(scope))) {
            *error =
                    QStringLiteral("cannot remove recovered asset transaction");
            return false;
        }
        active = false;
        return true;
    }
    bool commit(QString* error) {
        // Removing the journal is the commit point. Leftover backups after a
        // process exit are harmless; they must never undo a committed payload.
        if (!QFile::remove(transactionPath(scope))) {
            *error = QStringLiteral(
                    "cannot commit asset publication transaction");
            return false;
        }
        active = false;
        for (const auto& entry : entries) removePath(backup(entry));
        return true;
    }
};

bool recoverPublication(const QString& scope, bool tree, QString* error) {
    QFile file(transactionPath(scope));
    if (!file.exists()) return true;
    if (QFileInfo(file).isSymLink() || !file.open(QIODevice::ReadOnly) ||
        file.size() > 64 * 1024 * 1024) {
        *error = QStringLiteral("cannot read asset publication transaction");
        return false;
    }
    const auto record = QJsonDocument::fromJson(file.readAll()).object();
    file.close();
    PublicationTransaction transaction(scope, tree);
    transaction.token = record.value(QStringLiteral("token")).toString();
    const auto paths = record.value(QStringLiteral("entries")).toArray();
    if (record.value(QStringLiteral("version")).toInt() != 1 ||
        record.value(QStringLiteral("tree")).toBool() != tree ||
        QUuid(transaction.token).isNull() ||
        QUuid(transaction.token).toString(QUuid::WithoutBraces) !=
                transaction.token ||
        paths.isEmpty() ||
        static_cast<uint64_t>(paths.size()) > 2 * kDefaultExtractEntries) {
        *error = QStringLiteral("invalid asset publication transaction");
        return false;
    }
    std::set<QString> names;
    std::vector<std::unique_ptr<QLockFile>> locks;
    for (const auto& value : paths) {
        const auto item = value.toObject();
        const QString name = item.value(QStringLiteral("path")).toString();
        QString checked;
        bool directory = false;
        if ((tree && (!safeArchivePath(name.toUtf8(), &checked, &directory) ||
                      directory || checked != name)) ||
            (!tree && !name.isEmpty() &&
             name != QLatin1String(".cvintegrity")) ||
            !names.insert(name.toCaseFolded()).second ||
            !item.value(QStringLiteral("existed")).isBool() ||
            !item.value(QStringLiteral("directory")).isBool() ||
            (tree && item.value(QStringLiteral("directory")).toBool())) {
            *error =
                    QStringLiteral("unsafe asset publication transaction path");
            return false;
        }
        const QString target = tree ? QDir(scope).filePath(name) : scope + name;
        QString parent = target;
        do {
            if (QFileInfo(parent).isSymLink()) {
                *error = QStringLiteral("linked asset recovery destination");
                return false;
            }
            parent = QFileInfo(parent).absolutePath();
        } while (parent != (tree ? scope : QFileInfo(scope).absolutePath()) &&
                 QFileInfo(parent).absolutePath() != parent);
        PublicationTransaction::Entry entry{
                target, item.value(QStringLiteral("existed")).toBool(),
                item.value(QStringLiteral("directory")).toBool()};
        const QFileInfo saved(transaction.backup(entry));
        if (saved.isSymLink() ||
            (saved.exists() &&
             (entry.directory ? !saved.isDir() : !saved.isFile()))) {
            *error = QStringLiteral("invalid asset recovery backup");
            return false;
        }
        if (tree && !name.endsWith(QLatin1String(".cvintegrity"))) {
            auto lock = std::make_unique<QLockFile>(lockPathFor(target));
            lock->setStaleLockTime(0);
            if (!lock->tryLock(0)) {
                *error = QStringLiteral(
                        "asset recovery member is already in use");
                return false;
            }
            locks.push_back(std::move(lock));
        }
        transaction.entries.push_back(entry);
    }
    // Validation and lock acquisition above must finish before any mutation.
    return transaction.rollback(error);
}

bool replaceFile(const QString& part,
                 const QString& destination,
                 const QString& sha256,
                 QString* error) {
    PublicationTransaction transaction(destination, false);
    if (!transaction.add(destination, false, error) ||
        !transaction.add(ledgerPath(destination), false, error) ||
        !transaction.begin(error))
        return false;
    if (!renamePath(part, destination, error)) return false;
    const QFileInfo info(destination);
    if (!writeLedger(destination, sha256, info.size(),
                     info.lastModified().toMSecsSinceEpoch()) ||
        !transaction.commit(error)) {
        // Preserve verified downloaded bytes for a later publication retry.
        QString ignored;
        renamePath(destination, part, &ignored);
        if (error->isEmpty())
            *error = QStringLiteral("cannot commit integrity record");
        return false;
    }
    return true;
}

voidpf ZCALLBACK openArchiveFile(voidpf, const void* path, int mode) {
    if (!(mode & ZLIB_FILEFUNC_MODE_READ) || (mode & ZLIB_FILEFUNC_MODE_WRITE))
        return nullptr;
    return cloudViewer::utility::filesystem::FOpen(
            static_cast<const char*>(path), "rb");
}

// ZIP uses the existing minizip implementation bundled with zlib. TAR traversal
// follows zlib's contrib/untgz example, but errors return to the caller and all
// writes remain in the asset service's validated staging/publication path.
class AssetArchiveReader {
public:
    AssetArchiveReader(const QString& path,
                       uint64_t maximum_entries,
                       uint64_t maximum_bytes,
                       aicore_asset_cancel_token* token,
                       QString* error)
        : maximum_entries_(maximum_entries),
          maximum_bytes_(maximum_bytes),
          token_(token),
          error_(error) {
        zlib_filefunc64_def functions{};
        fill_fopen64_filefunc(&functions);
        functions.zopen64_file = openArchiveFile;
        const QByteArray utf8 = path.toUtf8();
        zip_ = unzOpen2_64(utf8.constData(), &functions);
        if (!zip_) {
#ifdef _WIN32
            tar_ = gzopen_w(reinterpret_cast<const wchar_t*>(path.utf16()),
                            "rb");
#else
            tar_ = gzopen(utf8.constData(), "rb");
#endif
            if (!tar_) fail("cannot open asset archive");
        }
    }

    ~AssetArchiveReader() {
        if (zip_member_open_) unzCloseCurrentFile(zip_);
        if (zip_) unzClose(zip_);
        if (tar_) gzclose(tar_);
    }

    bool failed() const { return failed_; }

    bool next(QByteArray* name, uint64_t* size, bool* directory) {
        if (failed_) return false;
        if (cancelled(token_)) return fail("extraction cancelled");
        if (zip_) {
            if (zip_member_open_) return fail("unconsumed ZIP member");
            const int status = zip_started_ ? unzGoToNextFile(zip_)
                                            : unzGoToFirstFile(zip_);
            zip_started_ = true;
            if (status == UNZ_END_OF_LIST_OF_FILE) return false;
            unz_file_info64 info{};
            if (status != UNZ_OK ||
                unzGetCurrentFileInfo64(zip_, &info, nullptr, 0, nullptr, 0,
                                        nullptr, 0) != UNZ_OK ||
                info.size_filename == 0 ||
                info.size_filename > kMaxArchivePathBytes) {
                return fail("invalid ZIP member metadata");
            }
            name->resize(static_cast<int>(info.size_filename) + 1);
            if (unzGetCurrentFileInfo64(zip_, &info, name->data(), name->size(),
                                        nullptr, 0, nullptr, 0) != UNZ_OK) {
                return fail("cannot read ZIP member name");
            }
            name->resize(static_cast<int>(info.size_filename));
            const unsigned mode = (info.external_fa >> 16) & 0170000;
            *directory = name->endsWith('/') || name->endsWith('\\') ||
                         mode == 0040000 || (info.external_fa & 0x10);
            if ((info.flag & 1) ||
                (mode != 0 && mode != 0100000 && mode != 0040000) ||
                (*directory && info.uncompressed_size != 0)) {
                return fail(
                        "unsafe archive: encrypted, linked or special ZIP "
                        "member");
            }
            *size = info.uncompressed_size;
            if (!*directory) {
                if (unzOpenCurrentFile(zip_) != UNZ_OK) {
                    return fail("cannot open ZIP member");
                }
                zip_member_open_ = true;
            }
            return true;
        }
        if (!tar_ || remaining_ != 0) return fail("unconsumed TAR member");
        QByteArray block(512, '\0');
        if (padding_ && !readExact(block.data(), padding_)) return false;
        padding_ = 0;
        for (;;) {
            if (cancelled(token_)) return fail("extraction cancelled");
            if (!readExact(block.data(), block.size())) return false;
            if (block == QByteArray(512, '\0')) {
                if (!pending_path_.isEmpty() || has_pending_size_ ||
                    !readExact(block.data(), block.size()) ||
                    block != QByteArray(512, '\0')) {
                    return fail("invalid TAR end markers");
                }
                // Read through the gzip trailer so CRC/truncation errors cannot
                // be hidden by TAR end markers. Reject concatenated TAR data.
                QByteArray tail(64 * 1024, '\0');
                int count = 0;
                uint64_t tail_bytes = 0;
                while ((count = gzread(tar_, tail.data(), tail.size())) > 0) {
                    if (cancelled(token_)) return fail("extraction cancelled");
                    tail_bytes += static_cast<uint64_t>(count);
                    if (tail_bytes > kTransferBufferSize) {
                        return fail("TAR trailing-padding limit exceeded");
                    }
                    if (std::any_of(tail.constData(), tail.constData() + count,
                                    [](char value) { return value != 0; })) {
                        return fail("unexpected data after TAR end markers");
                    }
                }
                int stream_error = Z_OK;
                gzerror(tar_, &stream_error);
                if (count < 0 ||
                    (stream_error != Z_OK && stream_error != Z_STREAM_END)) {
                    return fail("truncated or corrupt gzip stream");
                }
                return false;
            }
            if (++headers_ > maximum_entries_) {
                return fail("archive entry limit exceeded");
            }
            uint64_t expected_checksum = 0, checksum = 0, length = 0;
            if (!number(block.mid(148, 8), 8, &expected_checksum) ||
                !number(block.mid(124, 12), 8, &length)) {
                return fail("invalid TAR numeric field");
            }
            for (int i = 0; i < block.size(); ++i) {
                checksum += (i >= 148 && i < 156)
                                    ? 32
                                    : static_cast<unsigned char>(block[i]);
            }
            if (checksum != expected_checksum) {
                return fail("TAR header checksum mismatch");
            }
            const char type = block[156];
            if (type == 'x' || type == 'g' || type == 'L') {
                if (length == 0 || length > 64 * 1024 ||
                    length > maximum_bytes_) {
                    return fail("TAR extended-header size limit exceeded");
                }
                QByteArray metadata(static_cast<int>(length), '\0');
                if (!readExact(metadata.data(), metadata.size()) ||
                    !readExact(block.data(), (512 - length % 512) % 512)) {
                    return false;
                }
                if (type == 'L') {
                    const int terminator = metadata.indexOf('\0');
                    if (terminator >= 0) metadata.truncate(terminator);
                    if (metadata.isEmpty() ||
                        metadata.size() >
                                static_cast<int>(kMaxArchivePathBytes)) {
                        return fail("invalid GNU TAR long name");
                    }
                    pending_path_ = metadata;
                } else if (!pax(metadata, type == 'g')) {
                    return false;
                }
                continue;
            }
            if (type != '0' && type != '\0' && type != '5') {
                return fail("unsafe archive: linked or special TAR member");
            }
            *name = field(block, 0, 100);
            if (block.mid(257, 6) == QByteArray("ustar\0", 6)) {
                const QByteArray prefix = field(block, 345, 155);
                if (!prefix.isEmpty()) *name = prefix + '/' + *name;
            }
            if (!pending_path_.isEmpty()) *name = pending_path_;
            if (has_pending_size_) length = pending_size_;
            pending_path_.clear();
            has_pending_size_ = false;
            *directory = type == '5';
            if (*directory && length != 0)
                return fail("nonempty TAR directory");
            *size = remaining_ = length;
            padding_ = static_cast<int>((512 - length % 512) % 512);
            return true;
        }
    }

    int read(char* buffer, int capacity) {
        if (failed_) return -1;
        if (zip_) {
            if (!zip_member_open_) return 0;
            const int count = unzReadCurrentFile(zip_, buffer, capacity);
            if (count < 0) {
                fail("cannot read ZIP member");
                return -1;
            }
            if (count == 0) {
                const int status = unzCloseCurrentFile(zip_);
                zip_member_open_ = false;
                if (status != UNZ_OK) {
                    fail("ZIP member CRC mismatch");
                    return -1;
                }
            }
            return count;
        }
        if (!remaining_) return 0;
        const int count =
                static_cast<int>(std::min<uint64_t>(remaining_, capacity));
        if (!readExact(buffer, count)) return -1;
        remaining_ -= static_cast<uint64_t>(count);
        return count;
    }

private:
    bool fail(const char* message) {
        failed_ = true;
        *error_ = QString::fromLatin1(message);
        return false;
    }

    bool readExact(char* buffer, int size) {
        while (size > 0) {
            if (cancelled(token_)) return fail("extraction cancelled");
            const int count = gzread(tar_, buffer, size);
            if (count <= 0) return fail("truncated or corrupt TAR stream");
            buffer += count;
            size -= count;
        }
        return true;
    }

    static QByteArray field(const QByteArray& block, int offset, int size) {
        const QByteArray value = block.mid(offset, size);
        const int terminator = value.indexOf('\0');
        return terminator < 0 ? value : value.left(terminator);
    }

    static bool number(QByteArray bytes, unsigned base, uint64_t* result) {
        *result = 0;
        if (base == 8 && !bytes.isEmpty() &&
            (static_cast<unsigned char>(bytes[0]) & 0x80)) {
            if (static_cast<unsigned char>(bytes[0]) & 0x40) return false;
            bytes[0] = static_cast<char>(bytes[0] & 0x7f);
            for (const unsigned char value : bytes) {
                if (*result > (UINT64_MAX - value) / 256) return false;
                *result = *result * 256 + value;
            }
            return true;
        }
        bytes.replace('\0', ' ');
        bytes = bytes.trimmed();
        if (bytes.isEmpty()) return false;
        for (const char value : bytes) {
            if (value < '0' || value >= '0' + static_cast<int>(base) ||
                *result > (UINT64_MAX - (value - '0')) / base)
                return false;
            *result = *result * base + (value - '0');
        }
        return true;
    }

    bool pax(const QByteArray& metadata, bool global) {
        int offset = 0;
        while (offset < metadata.size()) {
            const int space = metadata.indexOf(' ', offset);
            uint64_t length = 0;
            if (space <= offset ||
                !number(metadata.mid(offset, space - offset), 10, &length) ||
                length > static_cast<uint64_t>(metadata.size() - offset) ||
                length <= static_cast<uint64_t>(space - offset + 2)) {
                return fail("invalid PAX record length");
            }
            const int end = offset + static_cast<int>(length);
            const int equals = metadata.indexOf('=', space + 1);
            if (equals <= space + 1 || equals >= end - 1 ||
                metadata[end - 1] != '\n')
                return fail("invalid PAX record");
            const QByteArray key = metadata.mid(space + 1, equals - space - 1);
            const QByteArray value = metadata.mid(equals + 1, end - equals - 2);
            if (key == "linkpath" || key.startsWith("GNU.sparse") ||
                key == "SCHILY.realsize" ||
                (global && (key == "path" || key == "size"))) {
                return fail("unsupported linked, sparse or global PAX member");
            }
            if (key == "path") {
                if (value.isEmpty() ||
                    value.size() > static_cast<int>(kMaxArchivePathBytes)) {
                    return fail("invalid PAX path");
                }
                pending_path_ = value;
            } else if (key == "size") {
                if (!number(value, 10, &pending_size_))
                    return fail("invalid PAX size");
                has_pending_size_ = true;
            }
            offset = end;
        }
        return true;
    }

    unzFile zip_ = nullptr;
    gzFile tar_ = nullptr;
    bool zip_started_ = false, zip_member_open_ = false, failed_ = false;
    bool has_pending_size_ = false;
    uint64_t remaining_ = 0, pending_size_ = 0, headers_ = 0;
    int padding_ = 0;
    QByteArray pending_path_;
    uint64_t maximum_entries_, maximum_bytes_;
    aicore_asset_cancel_token* token_;
    QString* error_;
};

struct StageDirectoryCleanup {
    QString path;
    ~StageDirectoryCleanup() {
        if (!path.isEmpty()) QDir(path).removeRecursively();
    }
    void release() { path.clear(); }
};

aicore_asset_status extractArchiveImpl(
        const QString& archive_path,
        const QString& archive_sha256,
        const QString& destination_directory,
        const aicore_asset_extract_options& options,
        aicore_asset_progress_fn progress,
        void* progress_user_data,
        aicore_asset_cancel_token* cancel_token,
        QString* error) {
    if (archive_path.isEmpty() || destination_directory.isEmpty() ||
        !validSha256(archive_sha256)) {
        *error = QStringLiteral(
                "archive path, destination and SHA-256 are required");
        return AICORE_ASSET_INVALID_ARGUMENT;
    }
    const uint64_t max_bytes = options.maximum_uncompressed_bytes == 0
                                       ? kDefaultExtractBytes
                                       : options.maximum_uncompressed_bytes;
    const uint64_t max_entries = options.maximum_entries == 0
                                         ? kDefaultExtractEntries
                                         : options.maximum_entries;
    const QString parent_path = QFileInfo(destination_directory).absolutePath();
    if (!QDir().mkpath(parent_path)) {
        *error = QStringLiteral("cannot create extraction parent directory");
        return AICORE_ASSET_IO_FAILED;
    }
    const QString canonical_parent = QDir(parent_path).canonicalPath();
    if (canonical_parent.isEmpty()) {
        *error = QStringLiteral("cannot resolve extraction parent directory");
        return AICORE_ASSET_IO_FAILED;
    }
    const QString target =
            QDir(canonical_parent)
                    .filePath(QFileInfo(destination_directory).fileName());
    const QFileInfo target_info(target);
    if (target_info.isSymLink() ||
        (target_info.exists() && !target_info.isDir())) {
        *error = QStringLiteral(
                "extraction destination must be a real directory");
        return AICORE_ASSET_IO_FAILED;
    }
    const QString lock_path = lockPathFor(archive_path);
    if (lock_path.isEmpty()) {
        *error = QStringLiteral("cannot resolve archive lock directory");
        return AICORE_ASSET_IO_FAILED;
    }
    QLockFile lock(lock_path);
    lock.setStaleLockTime(0);
    if (!lock.tryLock(0)) {
        *error = QStringLiteral("archive cache is already in use");
        return AICORE_ASSET_LOCKED;
    }
    QLockFile destination_lock(lockPathFor(target));
    destination_lock.setStaleLockTime(0);
    if (!destination_lock.tryLock(0)) {
        *error = QStringLiteral("extraction destination is already in use");
        return AICORE_ASSET_LOCKED;
    }
    if (!recoverPublication(target, false, error))
        return AICORE_ASSET_IO_FAILED;
    QString source_digest;
    if (!validSha256(archive_sha256) ||
        (!verifiedFile(archive_path, archive_sha256, 0, 1, false, false) &&
         (!hashFile(archive_path, &source_digest) ||
          source_digest.compare(archive_sha256, Qt::CaseInsensitive) != 0))) {
        *error = QStringLiteral("archive SHA-256 verification failed");
        return AICORE_ASSET_INTEGRITY_FAILED;
    }
    if (cancelled(cancel_token)) {
        *error = QStringLiteral("extraction cancelled");
        return AICORE_ASSET_CANCELLED;
    }

    const QString stage = target + QStringLiteral(".aicore-stage-") +
                          QUuid::createUuid().toString(QUuid::WithoutBraces);
    if (!QDir().mkpath(stage)) {
        *error = QStringLiteral("cannot create extraction staging directory");
        return AICORE_ASSET_IO_FAILED;
    }
    StageDirectoryCleanup stage_cleanup{stage};

    AssetArchiveReader reader(archive_path, max_entries, max_bytes,
                              cancel_token, error);
    if (reader.failed()) return AICORE_ASSET_ARCHIVE_FAILED;
    std::set<QString> names;
    uint64_t total_uncompressed = 0, entries = 0;
    QByteArray member;
    uint64_t entry_size = 0;
    bool directory = false;
    while (reader.next(&member, &entry_size, &directory)) {
        if (cancelled(cancel_token) ||
            (progress && !progress(progress_user_data, entries, 0))) {
            *error = QStringLiteral("extraction cancelled");
            return AICORE_ASSET_CANCELLED;
        }
        if (++entries > max_entries) {
            *error = QStringLiteral("archive entry limit exceeded");
            return AICORE_ASSET_ARCHIVE_FAILED;
        }
        while (member.startsWith("./")) member.remove(0, 2);
        if (member.isEmpty() && directory) continue;
        QString relative;
        bool path_directory = false;
        if (!safeArchiveMember(member, &relative, &path_directory)) {
            *error = QStringLiteral("unsafe archive member path");
            return AICORE_ASSET_ARCHIVE_FAILED;
        }
        if (!names.insert(relative.toCaseFolded()).second) {
            *error = QStringLiteral("duplicate archive member path");
            return AICORE_ASSET_ARCHIVE_FAILED;
        }
        if (entry_size > max_bytes - total_uncompressed) {
            *error = QStringLiteral("archive expanded-size limit exceeded");
            return AICORE_ASSET_ARCHIVE_FAILED;
        }
        const QString output_path = QDir(stage).filePath(relative);
        if (directory) {
            if (!QDir().mkpath(output_path)) {
                *error = QStringLiteral(
                        "cannot create archive directory member");
                return AICORE_ASSET_IO_FAILED;
            }
            continue;
        }
        if (!QDir().mkpath(QFileInfo(output_path).absolutePath())) {
            *error = QStringLiteral("cannot create archive member parent");
            return AICORE_ASSET_IO_FAILED;
        }
        QFile output(output_path);
        if (!output.open(QIODevice::WriteOnly | QIODevice::NewOnly)) {
            *error = QStringLiteral("cannot create extracted file");
            return AICORE_ASSET_IO_FAILED;
        }
        QByteArray buffer(64 * 1024, Qt::Uninitialized);
        uint64_t written = 0;
        int count = 0;
        while ((count = reader.read(buffer.data(), buffer.size())) > 0) {
            if (cancelled(cancel_token) ||
                (progress && !progress(progress_user_data, entries - 1, 0))) {
                *error = QStringLiteral("extraction cancelled");
                return AICORE_ASSET_CANCELLED;
            }
            if (static_cast<uint64_t>(count) > max_bytes - total_uncompressed ||
                static_cast<uint64_t>(count) >
                        static_cast<uint64_t>(entry_size) - written) {
                *error =
                        QStringLiteral("archive member exceeded declared size");
                return AICORE_ASSET_ARCHIVE_FAILED;
            }
            if (output.write(buffer.constData(), count) != count) {
                *error = QStringLiteral("cannot write extracted file");
                return AICORE_ASSET_IO_FAILED;
            }
            written += static_cast<uint64_t>(count);
            total_uncompressed += static_cast<uint64_t>(count);
        }
        if (count < 0 || written != static_cast<uint64_t>(entry_size)) {
            if (cancelled(cancel_token)) return AICORE_ASSET_CANCELLED;
            *error = QStringLiteral(
                    "archive member read, size or CRC check failed");
            return AICORE_ASSET_ARCHIVE_FAILED;
        }
        if (!output.flush()) {
            *error = QStringLiteral("cannot flush extracted file");
            return AICORE_ASSET_IO_FAILED;
        }
    }
    if (reader.failed()) {
        return cancelled(cancel_token) ? AICORE_ASSET_CANCELLED
                                       : AICORE_ASSET_ARCHIVE_FAILED;
    }

    PublicationTransaction transaction(target, false);
    if (!transaction.add(target, true, error) || !transaction.begin(error) ||
        !renamePath(stage, target, error) || !transaction.commit(error)) {
        return AICORE_ASSET_IO_FAILED;
    }
    stage_cleanup.release();
    return AICORE_ASSET_OK;
}

struct PublishedMember {
    QString target, staged, digest;
};

aicore_asset_status extractPinnedArchive(
        const QString& archive,
        const QString& digest,
        const QString& root,
        const aicore_asset_archive_member* members,
        size_t count,
        aicore_asset_progress_fn progress,
        void* user,
        aicore_asset_cancel_token* token,
        QString* error) {
    const bool all_members = !members && count == 0;
    if (root.isEmpty() || (!all_members && (!members || count == 0)) ||
        count > kDefaultExtractEntries) {
        *error = QStringLiteral(
                "pinned archive members and a destination root are required");
        return AICORE_ASSET_INVALID_ARGUMENT;
    }
    if (!QDir().mkpath(root)) {
        *error = QStringLiteral("cannot create shared extraction root");
        return AICORE_ASSET_IO_FAILED;
    }
    const QString canonical_root = QDir(root).canonicalPath();
    QLockFile lock(lockPathFor(canonical_root));
    lock.setStaleLockTime(0);
    if (!lock.tryLock(0)) {
        *error = QStringLiteral("shared extraction root is already in use");
        return AICORE_ASSET_LOCKED;
    }
    if (!recoverPublication(canonical_root, true, error))
        return AICORE_ASSET_IO_FAILED;
    const QString stage = canonical_root + QStringLiteral(".aicore-members-") +
                          QUuid::createUuid().toString(QUuid::WithoutBraces);
    StageDirectoryCleanup cleanup{stage};
    const aicore_asset_extract_options options =
            AICORE_ASSET_EXTRACT_OPTIONS_INIT;
    const auto status = extractArchiveImpl(archive, digest, stage, options,
                                           progress, user, token, error);
    if (status != AICORE_ASSET_OK) return status;
    std::vector<QByteArray> discovered;
    if (all_members) {
        QDirIterator files(stage, QDir::Files, QDirIterator::Subdirectories);
        while (files.hasNext()) {
            discovered.push_back(
                    QDir(stage).relativeFilePath(files.next()).toUtf8());
        }
        std::sort(discovered.begin(), discovered.end());
        count = discovered.size();
    }
    std::vector<std::unique_ptr<QLockFile>> member_locks;
    member_locks.reserve(count);
    PublicationTransaction transaction(canonical_root, true);
    std::vector<PublishedMember> files;
    files.reserve(count);
    std::set<QString> names;
    for (size_t i = 0; i < count; ++i) {
        QString name;
        bool directory = false;
        const QString member_digest =
                all_members ? QString() : fromUtf8(members[i].sha256);
        if (!safeArchiveMember(
                    all_members ? discovered[i]
                                : QByteArray(members[i].relative_path
                                                     ? members[i].relative_path
                                                     : ""),
                    &name, &directory) ||
            directory || (!all_members && !validSha256(member_digest)) ||
            !names.insert(name.toCaseFolded()).second) {
            *error = QStringLiteral(
                    "invalid or duplicate pinned archive member");
            return AICORE_ASSET_INVALID_ARGUMENT;
        }
        const QString source = QDir(stage).filePath(name);
        const QFileInfo source_info(source);
        QString actual_digest;
        if (!source_info.isFile() ||
            (!all_members && members[i].size_bytes &&
             static_cast<uint64_t>(source_info.size()) !=
                     members[i].size_bytes) ||
            !hashFile(source, &actual_digest) ||
            (!all_members &&
             actual_digest.compare(member_digest, Qt::CaseInsensitive) != 0)) {
            *error = QStringLiteral(
                             "pinned archive member verification failed: ") +
                     name;
            return AICORE_ASSET_INTEGRITY_FAILED;
        }
        const QString target = QDir(canonical_root).filePath(name);
        // Refuse links at every existing component before creating parents.
        QString parent = target;
        while (parent != canonical_root) {
            if (QFileInfo(parent).isSymLink()) {
                *error = QStringLiteral(
                        "linked extraction destination is forbidden");
                return AICORE_ASSET_IO_FAILED;
            }
            parent = QFileInfo(parent).absolutePath();
        }
        if (!QDir().mkpath(QFileInfo(target).absolutePath()) ||
            (QFileInfo::exists(target) && !QFileInfo(target).isFile())) {
            *error = QStringLiteral(
                             "cannot prepare archive member destination: ") +
                     name;
            return AICORE_ASSET_IO_FAILED;
        }
        auto member_lock = std::make_unique<QLockFile>(lockPathFor(target));
        member_lock->setStaleLockTime(0);
        if (!member_lock->tryLock(0)) {
            *error = QStringLiteral("extracted member is already in use: ") +
                     name;
            return AICORE_ASSET_LOCKED;
        }
        member_locks.push_back(std::move(member_lock));
        if (!transaction.add(target, false, error) ||
            !transaction.add(ledgerPath(target), false, error))
            return AICORE_ASSET_IO_FAILED;
        files.push_back({target, source, actual_digest});
    }
    if (!transaction.begin(error)) return AICORE_ASSET_IO_FAILED;
    for (size_t i = 0; i < count; ++i) {
        if (cancelled(token)) {
            *error = QStringLiteral("pinned archive publication cancelled");
            return AICORE_ASSET_CANCELLED;
        }
        auto& file = files[i];
        if (!renamePath(file.staged, file.target, error))
            return AICORE_ASSET_IO_FAILED;
        const QFileInfo info(file.target);
        if (!writeLedger(file.target, file.digest, info.size(),
                         info.lastModified().toMSecsSinceEpoch())) {
            *error = QStringLiteral(
                    "cannot commit extracted member integrity record");
            return AICORE_ASSET_IO_FAILED;
        }
        if (progress && !progress(user, i + 1, count)) {
            *error = QStringLiteral("pinned archive publication cancelled");
            return AICORE_ASSET_CANCELLED;
        }
    }
    return transaction.commit(error) ? AICORE_ASSET_OK : AICORE_ASSET_IO_FAILED;
}

}  // namespace

extern "C" {

aicore_asset_cancel_token* aicore_asset_cancel_token_create(void) {
    return new (std::nothrow) aicore_asset_cancel_token();
}

void aicore_asset_cancel_token_cancel(aicore_asset_cancel_token* token) {
    if (token) token->cancelled.store(true, std::memory_order_relaxed);
}

void aicore_asset_cancel_token_destroy(aicore_asset_cancel_token* token) {
    delete token;
}

aicore_asset_status aicore_asset_prepare_file(
        const aicore_asset_request* request,
        aicore_asset_progress_fn progress,
        void* progress_user_data,
        aicore_asset_cancel_token* cancel_token,
        char* error_buffer,
        size_t error_capacity) {
    try {
        QString error;
        const char* source_path =
                request && request->struct_size >= sizeof(aicore_asset_request)
                        ? request->source_path
                        : nullptr;
        const bool local_source = source_path && *source_path;
        if (!request ||
            request->struct_size < offsetof(aicore_asset_request, log) ||
            request->abi_version != AICORE_ASSET_REQUEST_ABI_VERSION ||
            (local_source ? request->urls || request->url_count != 0
                          : !request->urls || request->url_count == 0) ||
            !request->destination_path || !*request->destination_path ||
            request->url_count > 64 || request->maximum_attempts > 20 ||
            !request->sha256 || !*request->sha256 ||
            request->require_gguf_magic > 1 ||
            (request->expected_size_bytes > 0 &&
             request->minimum_size_bytes > request->expected_size_bytes)) {
            error = QStringLiteral(
                    "invalid asset request or missing content identity");
            setError(error_buffer, error_capacity, error);
            return AICORE_ASSET_INVALID_ARGUMENT;
        }
        const QString sha256 = fromUtf8(request->sha256);
        if (!validSha256(sha256)) {
            setError(error_buffer, error_capacity,
                     QStringLiteral(
                             "SHA-256 must contain 64 hexadecimal characters"));
            return AICORE_ASSET_INVALID_ARGUMENT;
        }
        const QString destination = fromUtf8(request->destination_path);
        auto log = [&](const QString& message) {
            if (request->struct_size >=
                        offsetof(aicore_asset_request, proxy_url) &&
                request->log) {
                const QByteArray bytes = message.toUtf8();
                request->log(request->log_user_data, bytes.constData());
            }
        };
        const char* proxy_url =
                request->struct_size >=
                                offsetof(aicore_asset_request, source_path)
                        ? request->proxy_url
                        : nullptr;
        QElapsedTimer elapsed;
        elapsed.start();
        const uint32_t timeout =
                request->timeout_seconds == 0 ? 7200 : request->timeout_seconds;
        const qint64 deadline_ms = static_cast<qint64>(timeout) * 1000;
        auto pause = [&](uint32_t attempt) {
            const int delay_ms = std::min<uint32_t>(
                    30000, 2000u << std::min<uint32_t>(attempt, 4));
            log(QStringLiteral("Asset transfer retrying in %1 ms")
                        .arg(delay_ms));
            const qint64 until =
                    std::min(deadline_ms, elapsed.elapsed() + delay_ms);
            while (!cancelled(cancel_token) && elapsed.elapsed() < until)
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            return !cancelled(cancel_token) && elapsed.elapsed() < deadline_ms;
        };
        const QString parent_path = QFileInfo(destination).absolutePath();
        if (!QDir().mkpath(parent_path)) {
            setError(error_buffer, error_capacity,
                     QStringLiteral("cannot create asset cache directory"));
            return AICORE_ASSET_IO_FAILED;
        }
        const QString lock_path = lockPathFor(destination);
        if (lock_path.isEmpty()) {
            setError(error_buffer, error_capacity,
                     QStringLiteral("cannot resolve asset lock directory"));
            return AICORE_ASSET_IO_FAILED;
        }
        QLockFile lock(lock_path);
        lock.setStaleLockTime(0);
        if (!lock.tryLock(0)) {
            setError(error_buffer, error_capacity,
                     QStringLiteral("asset destination is already in use"));
            return AICORE_ASSET_LOCKED;
        }
        QString recovery_error;
        if (!recoverPublication(destination, false, &recovery_error)) {
            setError(error_buffer, error_capacity, recovery_error);
            return AICORE_ASSET_IO_FAILED;
        }
        if (verifiedFile(destination, sha256, request->expected_size_bytes,
                         request->minimum_size_bytes,
                         request->require_gguf_magic != 0, true)) {
            setError(error_buffer, error_capacity, QString());
            return AICORE_ASSET_OK;
        }
        if (cancelled(cancel_token)) {
            setError(error_buffer, error_capacity,
                     QStringLiteral("asset preparation cancelled"));
            return AICORE_ASSET_CANCELLED;
        }
        if (local_source) {
            QFile source(fromUtf8(source_path));
            const QFileInfo info(source);
            if (info.isSymLink() || !info.isFile() ||
                !source.open(QIODevice::ReadOnly)) {
                setError(error_buffer, error_capacity,
                         QStringLiteral("cannot open regular local asset"));
                return AICORE_ASSET_IO_FAILED;
            }
            const uint64_t total = static_cast<uint64_t>(source.size());
            if ((request->expected_size_bytes &&
                 total != request->expected_size_bytes) ||
                total < request->minimum_size_bytes) {
                setError(error_buffer, error_capacity,
                         QStringLiteral("local asset size does not match"));
                return AICORE_ASSET_INTEGRITY_FAILED;
            }
            QTemporaryFile staged(destination +
                                  QStringLiteral(".aicore-local-XXXXXX"));
            if (!staged.open()) {
                setError(error_buffer, error_capacity, staged.errorString());
                return AICORE_ASSET_IO_FAILED;
            }
            QCryptographicHash hash(QCryptographicHash::Sha256);
            QByteArray buffer(static_cast<int>(kTransferBufferSize),
                              Qt::Uninitialized);
            uint64_t completed = 0;
            while (true) {
                if (cancelled(cancel_token) ||
                    (progress &&
                     !progress(progress_user_data, completed, total))) {
                    setError(error_buffer, error_capacity,
                             QStringLiteral(
                                     "local asset preparation cancelled"));
                    return AICORE_ASSET_CANCELLED;
                }
                if (elapsed.elapsed() >= deadline_ms) {
                    setError(error_buffer, error_capacity,
                             QStringLiteral(
                                     "local asset preparation timed out"));
                    return AICORE_ASSET_TRANSFER_FAILED;
                }
                const qint64 count = source.read(buffer.data(), buffer.size());
                if (count > 0 &&
                    static_cast<uint64_t>(count) > total - completed) {
                    setError(error_buffer, error_capacity,
                             QStringLiteral(
                                     "local asset changed while copying"));
                    return AICORE_ASSET_INTEGRITY_FAILED;
                }
                if (count < 0 || (count > 0 && staged.write(buffer.constData(),
                                                            count) != count)) {
                    setError(error_buffer, error_capacity,
                             QStringLiteral("cannot copy local asset"));
                    return AICORE_ASSET_IO_FAILED;
                }
                if (count == 0) break;
                hash.addData(buffer.constData(), static_cast<int>(count));
                completed += static_cast<uint64_t>(count);
            }
            const QString digest = QString::fromLatin1(hash.result().toHex());
            if (completed != total ||
                digest.compare(sha256, Qt::CaseInsensitive) != 0) {
                setError(error_buffer, error_capacity,
                         QStringLiteral("local asset SHA-256 does not match"));
                return AICORE_ASSET_INTEGRITY_FAILED;
            }
            if (!staged.flush()) {
                setError(error_buffer, error_capacity, staged.errorString());
                return AICORE_ASSET_IO_FAILED;
            }
            staged.close();
            source.close();
            if (request->require_gguf_magic &&
                !hasGgufMagic(staged.fileName())) {
                setError(error_buffer, error_capacity,
                         QStringLiteral("local asset has no GGUF signature"));
                return AICORE_ASSET_INTEGRITY_FAILED;
            }
            const bool ok =
                    replaceFile(staged.fileName(), destination, sha256, &error);
            setError(error_buffer, error_capacity, error);
            return ok ? AICORE_ASSET_OK : AICORE_ASSET_IO_FAILED;
        }
        if (!initCurl()) {
            setError(error_buffer, error_capacity,
                     QStringLiteral("libcurl initialization failed"));
            return AICORE_ASSET_TRANSFER_FAILED;
        }

        const QString part_path = destination + QStringLiteral(".part");
        QFileInfo part_info(part_path);
        const QFileInfo destination_info(destination);
        if (part_info.isSymLink() ||
            (part_info.exists() && !part_info.isFile()) ||
            destination_info.isSymLink()) {
            setError(error_buffer, error_capacity,
                     QStringLiteral(
                             "asset and partial paths must be regular files"));
            return AICORE_ASSET_IO_FAILED;
        }
        uint64_t offset = !part_info.isFile()
                                  ? 0
                                  : static_cast<uint64_t>(part_info.size());
        if (offset == 0 && part_info.exists()) QFile::remove(part_path);
        const uint32_t attempts =
                request->maximum_attempts == 0 ? 3 : request->maximum_attempts;
        QString last_error;
        bool transfer_succeeded = false;
        // A complete part may have survived a crash or a failed rename. Prove
        // its bytes before opening any network connection; do not create a
        // ledger at the temporary path.
        QString part_digest;
        if (offset >= request->minimum_size_bytes && offset > 0 &&
            (!request->expected_size_bytes ||
             offset == request->expected_size_bytes) &&
            (!request->require_gguf_magic || hasGgufMagic(part_path)) &&
            hashFile(part_path, &part_digest) &&
            part_digest.compare(sha256, Qt::CaseInsensitive) == 0) {
            transfer_succeeded = true;
        }
        QStringList candidates;
        for (uint32_t i = 0; i < request->url_count; ++i) {
            const QString supplied = fromUtf8(request->urls[i]);
            if (!candidates.contains(supplied)) candidates.append(supplied);
            const QUrl primary(supplied);
            if (primary.host() == QLatin1String("github.com")) {
                candidates.append(QStringLiteral("https://ghfast.top/") +
                                  supplied);
                candidates.append(QStringLiteral("https://gh-proxy.com/") +
                                  supplied);
            } else if (primary.host() == QLatin1String("huggingface.co")) {
                QUrl mirror(primary);
                mirror.setScheme(QStringLiteral("https"));
                mirror.setHost(QStringLiteral("hf-mirror.com"));
                mirror.setPort(-1);
                candidates.append(mirror.toString());
            }
        }
        bool proxy_unreachable = false;
        for (const QString& url : candidates) {
            // Mirroring cannot recover a connection to the same explicit
            // proxy. Give that connection one full retry budget.
            if (transfer_succeeded || proxy_unreachable) break;
            if (!url.startsWith(QStringLiteral("https://"),
                                Qt::CaseInsensitive) &&
                !url.startsWith(QStringLiteral("http://"),
                                Qt::CaseInsensitive)) {
                last_error =
                        QStringLiteral("asset URLs must use HTTP or HTTPS");
                continue;
            }
            uint32_t attempts_used = 0;
            while (attempts_used < attempts &&
                   elapsed.elapsed() < deadline_ms) {
                if (cancelled(cancel_token)) {
                    last_error = QStringLiteral("asset preparation cancelled");
                    break;
                }
                QFile output(part_path);
                const QIODevice::OpenMode mode =
                        offset > 0 ? QIODevice::WriteOnly | QIODevice::Append
                                   : QIODevice::WriteOnly | QIODevice::Truncate;
                if (!output.open(mode)) {
                    last_error = output.errorString();
                    break;
                }
                TransferContext context{&output,
                                        progress,
                                        progress_user_data,
                                        cancel_token,
                                        offset,
                                        false,
                                        {}};
                UniqueCurl curl(curl_easy_init());
                if (!curl) {
                    last_error =
                            QStringLiteral("cannot allocate libcurl request");
                    break;
                }
                char error_buffer_curl[CURL_ERROR_SIZE] = {};
                const QByteArray url_bytes = url.toUtf8();
                curl_easy_setopt(curl.get(), CURLOPT_URL,
                                 url_bytes.constData());
                if (proxy_url) {
                    curl_easy_setopt(curl.get(), CURLOPT_PROXY, proxy_url);
                    curl_easy_setopt(curl.get(), CURLOPT_NOPROXY, "");
                }
                curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
                curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 10L);
#if LIBCURL_VERSION_NUM >= 0x075500
                curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR,
                                 "http,https");
                curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR,
                                 "http,https");
#else
                curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS,
                                 CURLPROTO_HTTP | CURLPROTO_HTTPS);
                curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS,
                                 CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif
                curl_easy_setopt(curl.get(), CURLOPT_SSL_VERIFYPEER, 1L);
                curl_easy_setopt(curl.get(), CURLOPT_SSL_VERIFYHOST, 2L);
                curl_easy_setopt(curl.get(), CURLOPT_FAILONERROR, 1L);
                const uint32_t connect_timeout =
                        std::min<uint32_t>(timeout, 60);
                curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT,
                                 static_cast<long>(connect_timeout));
                curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
                curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_LIMIT, 1L);
                curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_TIME, 30L);
                curl_easy_setopt(
                        curl.get(), CURLOPT_TIMEOUT,
                        static_cast<long>(std::min<uint64_t>(
                                std::max<qint64>(
                                        1, (deadline_ms - elapsed.elapsed()) /
                                                   1000),
                                static_cast<uint64_t>(LONG_MAX))));
                curl_easy_setopt(curl.get(), CURLOPT_USERAGENT,
                                 "ACloudViewer-AICore/1");
                curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION,
                                 writeTransfer);
                curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &context);
                curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION,
                                 transferProgress);
                curl_easy_setopt(curl.get(), CURLOPT_XFERINFODATA, &context);
                curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
                curl_easy_setopt(curl.get(), CURLOPT_ERRORBUFFER,
                                 error_buffer_curl);
                if (offset > 0) {
                    curl_easy_setopt(curl.get(), CURLOPT_RESUME_FROM_LARGE,
                                     static_cast<curl_off_t>(offset));
                }
                const CURLcode result = curl_easy_perform(curl.get());
                proxy_unreachable = proxy_url && *proxy_url &&
                                    (result == CURLE_COULDNT_RESOLVE_PROXY ||
                                     result == CURLE_COULDNT_CONNECT);
                long response_code = 0;
                curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE,
                                  &response_code);
                const bool flush_succeeded = output.flush();
                const QString flush_error = output.errorString();
                output.close();

                if (cancelled(cancel_token) || context.callback_cancelled) {
                    last_error = QStringLiteral("asset preparation cancelled");
                    break;
                }
                if (!context.error.isEmpty()) {
                    last_error = context.error;
                    log(last_error);
                    setError(error_buffer, error_capacity, last_error);
                    return AICORE_ASSET_IO_FAILED;
                }
                if (offset > 0 && response_code == 416) {
                    last_error = QStringLiteral(
                            "Range not satisfiable; restarting asset");
                    log(last_error);
                    if (!QFile::remove(part_path)) break;
                    offset = 0;
                    ++attempts_used;
                    if (!pause(attempts_used)) break;
                    continue;
                }
                if (offset > 0 && response_code == 200 &&
                    (result == CURLE_OK || result == CURLE_RANGE_ERROR)) {
                    // A server that ignores Range appended a complete object to
                    // the partial file. Restart this URL from byte zero.
                    if (!QFile::remove(part_path)) {
                        last_error = QStringLiteral(
                                "cannot discard ignored-range partial file");
                        break;
                    }
                    offset = 0;
                    continue;
                }
                if (result != CURLE_OK || response_code < 200 ||
                    response_code >= 300 || !flush_succeeded) {
                    last_error = !flush_succeeded ? flush_error
                                                  : curlError(result, context);
                    if (response_code != 0) {
                        last_error +=
                                QStringLiteral(" (HTTP %1)").arg(response_code);
                    }
                    QFileInfo current_part(part_path);
                    const uint64_t previous_offset = offset;
                    offset = !current_part.isFile()
                                     ? 0
                                     : static_cast<uint64_t>(
                                               current_part.size());
                    if (offset > previous_offset &&
                        offset - previous_offset >= 1024 * 1024) {
                        attempts_used = 0;
                        log(
                                QStringLiteral("Asset attempt budget refreshed "
                                               "after progress"));
                    } else {
                        ++attempts_used;
                    }
                    if (attempts_used < attempts && !pause(attempts_used))
                        break;
                    continue;
                }
                transfer_succeeded = true;
                break;
            }
        }

        if (cancelled(cancel_token) ||
            last_error == QStringLiteral("asset preparation cancelled")) {
            setError(error_buffer, error_capacity,
                     QStringLiteral("asset preparation cancelled"));
            return AICORE_ASSET_CANCELLED;
        }
        if (!transfer_succeeded) {
            setError(error_buffer, error_capacity,
                     last_error.isEmpty()
                             ? QStringLiteral("all asset URLs failed")
                             : last_error);
            return AICORE_ASSET_TRANSFER_FAILED;
        }

        const QFileInfo part(part_path);
        if (!part.isFile() ||
            (request->minimum_size_bytes > 0 &&
             static_cast<uint64_t>(part.size()) <
                     request->minimum_size_bytes) ||
            (request->expected_size_bytes > 0 &&
             static_cast<uint64_t>(part.size()) !=
                     request->expected_size_bytes) ||
            (request->require_gguf_magic && !hasGgufMagic(part_path))) {
            QFile::remove(part_path);
            setError(error_buffer, error_capacity,
                     QStringLiteral("downloaded asset failed size or format "
                                    "validation"));
            return AICORE_ASSET_INTEGRITY_FAILED;
        }
        QString actual_sha256;
        if (!hashFile(part_path, &actual_sha256) ||
            actual_sha256.compare(sha256, Qt::CaseInsensitive) != 0) {
            QFile::remove(part_path);
            setError(error_buffer, error_capacity,
                     QStringLiteral("downloaded asset SHA-256 mismatch"));
            return AICORE_ASSET_INTEGRITY_FAILED;
        }
        QString commit_error;
        for (uint32_t attempt = 0;; ++attempt) {
            if (cancelled(cancel_token)) {
                setError(error_buffer, error_capacity,
                         QStringLiteral("asset preparation cancelled"));
                return AICORE_ASSET_CANCELLED;
            }
            if (replaceFile(part_path, destination, sha256, &commit_error))
                break;
            log(QStringLiteral("Failed to finalize asset: ") + commit_error);
            if (attempt + 1 >= attempts || !pause(attempt + 1)) {
                setError(error_buffer, error_capacity, commit_error);
                return AICORE_ASSET_IO_FAILED;
            }
        }
        setError(error_buffer, error_capacity, QString());
        return AICORE_ASSET_OK;
    } catch (const std::exception& exception) {
        setError(error_buffer, error_capacity,
                 QStringLiteral("asset operation failed: %1")
                         .arg(QString::fromUtf8(exception.what())));
        return AICORE_ASSET_IO_FAILED;
    } catch (...) {
        setError(error_buffer, error_capacity,
                 QStringLiteral("asset operation failed unexpectedly"));
        return AICORE_ASSET_IO_FAILED;
    }
}

int aicore_asset_has_verified_record(const char* path,
                                     const char* sha256,
                                     uint64_t minimum_size_bytes,
                                     int require_gguf_magic) {
    try {
        if (!path || !*path || !validSha256(fromUtf8(sha256))) return 0;
        return verifiedFile(fromUtf8(path), fromUtf8(sha256), 0,
                            minimum_size_bytes, require_gguf_magic != 0, false)
                       ? 1
                       : 0;
    } catch (...) {
        return 0;
    }
}

int aicore_asset_is_verified(const char* path,
                             const char* sha256,
                             uint64_t exact_size_bytes,
                             uint64_t minimum_size_bytes,
                             int require_gguf_magic) {
    try {
        if (!path || !*path) return 0;
        const QString digest = fromUtf8(sha256);
        if (!validSha256(digest)) {
            return 0;
        }
        const QString asset_path = fromUtf8(path);
        const QString lock_path = lockPathFor(asset_path);
        if (lock_path.isEmpty()) return 0;
        QLockFile lock(lock_path);
        lock.setStaleLockTime(0);
        if (!lock.tryLock(0)) return 0;
        return verifiedFile(asset_path, digest, exact_size_bytes,
                            minimum_size_bytes, require_gguf_magic != 0, true)
                       ? 1
                       : 0;
    } catch (...) {
        return 0;
    }
}

aicore_asset_status aicore_sample_prepare(const char* asset_id,
                                          const char* data_root,
                                          aicore_asset_progress_fn progress,
                                          void* user,
                                          aicore_asset_cancel_token* token,
                                          char* error_buffer,
                                          size_t error_capacity) {
    try {
        const aicore_sample_catalog_entry* sample = nullptr;
        const int count = aicore_sample_catalog_count();
        for (int i = 0; i < count; ++i) {
            const auto* entry = aicore_sample_catalog_at(i);
            if (entry && asset_id &&
                std::strcmp(entry->asset_id, asset_id) == 0) {
                sample = entry;
                break;
            }
        }
        if (!sample) {
            setError(error_buffer, error_capacity,
                     QStringLiteral("unknown sample asset ID"));
            return AICORE_ASSET_INVALID_ARGUMENT;
        }
        const QString root =
                data_root && *data_root
                        ? fromUtf8(data_root)
                        : fromUtf8(cloudViewer::utility::filesystem::
                                           LocateDataRoot()
                                                   .c_str());
        const QString extract = QDir(root).filePath("extract");
        bool ready = sample->member_count > 0;
        for (size_t i = 0; i < sample->member_count; ++i) {
            const auto& member = sample->members[i];
            const QByteArray path =
                    QDir(extract)
                            .filePath(fromUtf8(member.relative_path))
                            .toUtf8();
            if (!aicore_asset_is_verified(path.constData(), member.sha256,
                                          member.size_bytes, 0, 0)) {
                ready = false;
                break;
            }
        }
        if (ready) {
            setError(error_buffer, error_capacity, {});
            return AICORE_ASSET_OK;
        }
        const QString destination =
                QDir(sample->member_count ? QDir(root).filePath("download")
                                          : extract)
                        .filePath(fromUtf8(sample->relative_path));
        const QByteArray destination_utf8 = destination.toUtf8();
        aicore_asset_request request = AICORE_ASSET_REQUEST_INIT;
        request.urls = &sample->download_url;
        request.url_count = 1;
        request.destination_path = destination_utf8.constData();
        request.sha256 = sample->sha256;
        request.expected_size_bytes = sample->size_bytes;
        auto status = aicore_asset_prepare_file(&request, progress, user, token,
                                                error_buffer, error_capacity);
        if (status != AICORE_ASSET_OK || !sample->member_count) return status;
        const QByteArray extract_utf8 = extract.toUtf8();
        return aicore_asset_extract_archive_members(
                destination_utf8.constData(), sample->sha256,
                extract_utf8.constData(), sample->members, sample->member_count,
                progress, user, token, error_buffer, error_capacity);
    } catch (const std::exception& exception) {
        setError(error_buffer, error_capacity,
                 QString::fromUtf8(exception.what()));
        return AICORE_ASSET_IO_FAILED;
    } catch (...) {
        setError(error_buffer, error_capacity,
                 QStringLiteral("sample preparation failed"));
        return AICORE_ASSET_IO_FAILED;
    }
}

aicore_asset_status aicore_asset_extract_archive_members(
        const char* archive_path,
        const char* archive_sha256,
        const char* destination_root,
        const aicore_asset_archive_member* members,
        size_t member_count,
        aicore_asset_progress_fn progress,
        void* user,
        aicore_asset_cancel_token* token,
        char* error_buffer,
        size_t error_capacity) {
    try {
        QString error;
        const auto result = extractPinnedArchive(
                fromUtf8(archive_path), fromUtf8(archive_sha256),
                fromUtf8(destination_root), members, member_count, progress,
                user, token, &error);
        setError(error_buffer, error_capacity, error);
        return result;
    } catch (const std::exception& exception) {
        setError(error_buffer, error_capacity,
                 QString::fromUtf8(exception.what()));
        return AICORE_ASSET_IO_FAILED;
    } catch (...) {
        setError(error_buffer, error_capacity,
                 QStringLiteral("pinned archive extraction failed"));
        return AICORE_ASSET_IO_FAILED;
    }
}

aicore_asset_status aicore_asset_extract_archive(
        const char* archive_path,
        const char* archive_sha256,
        const char* destination_directory,
        const aicore_asset_extract_options* options,
        aicore_asset_progress_fn progress,
        void* progress_user_data,
        aicore_asset_cancel_token* cancel_token,
        char* error_buffer,
        size_t error_capacity) {
    try {
        QString error;
        if (!options ||
            options->struct_size < sizeof(aicore_asset_extract_options) ||
            options->abi_version != AICORE_ASSET_EXTRACT_OPTIONS_ABI_VERSION) {
            setError(error_buffer, error_capacity,
                     QStringLiteral("invalid archive extraction options"));
            return AICORE_ASSET_INVALID_ARGUMENT;
        }
        const aicore_asset_status status = extractArchiveImpl(
                fromUtf8(archive_path), fromUtf8(archive_sha256),
                fromUtf8(destination_directory), *options, progress,
                progress_user_data, cancel_token, &error);
        setError(error_buffer, error_capacity, error);
        return status;
    } catch (const std::exception& exception) {
        setError(error_buffer, error_capacity,
                 QStringLiteral("archive extraction failed: %1")
                         .arg(QString::fromUtf8(exception.what())));
        return AICORE_ASSET_IO_FAILED;
    } catch (...) {
        setError(error_buffer, error_capacity,
                 QStringLiteral("archive extraction failed unexpectedly"));
        return AICORE_ASSET_IO_FAILED;
    }
}

}  // extern "C"
