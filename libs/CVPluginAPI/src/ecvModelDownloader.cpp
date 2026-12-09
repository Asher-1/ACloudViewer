// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "ecvModelDownloader.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QIODevice>
#include <QLockFile>
#include <QNetworkAccessManager>
#include <QNetworkProxy>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QSslConfiguration>
#include <QSslError>
#include <QSslSocket>
#include <QStorageInfo>
#include <QThread>
#include <QVariant>
#include <filesystem>
#ifdef CVPLUGIN_HAS_AICORE_ASSETS
#include "aicore/assets_capi.h"
#endif

ecvModelDownloader::ecvModelDownloader(QObject* parent) : QObject(parent) {
    m_net = new QNetworkAccessManager(this);
    // No-progress watchdog: aborts a stalled transfer so the retry loop can
    // resume it from the bytes already on disk.
    m_stallTimer = new QTimer(this);
    m_stallTimer->setInterval(kStallCheckMs);
    connect(m_stallTimer, &QTimer::timeout, this, [this]() {
        if (!m_busy || !m_reply) return;
        if (m_lastProgressBytes == m_lastWatchdogBytes) {
            ++m_stallTicks;
        } else {
            m_stallTicks = 0;
            m_lastWatchdogBytes = m_lastProgressBytes;
        }
        if (m_stallTicks * kStallCheckMs >= kStallTimeoutMs) {
            m_stallTicks = 0;
            const auto owner = m_destinationLock;
            emit logMessage(
                    tr("[Download] No progress for %1 s — aborting "
                       "to resume from %2%")
                            .arg(kStallTimeoutMs / 1000)
                            .arg(QString::number(progressPercent(), 'f', 0)));
            if (m_destinationLock == owner && m_reply)
                m_reply->abort();  // triggers the finished handler → retry
        }
    });
    m_retryTimer = new QTimer(this);
    m_retryTimer->setSingleShot(true);
    connect(m_retryTimer, &QTimer::timeout, this, [this]() { startAttempt(); });
}

ecvModelDownloader::~ecvModelDownloader() {
    // A parent may be deleting its children after its UI has been destroyed.
    blockSignals(true);
    cancel();
}

QString ecvModelDownloader::formatFileSize(qint64 bytes) {
    if (bytes < 0) {
        return QStringLiteral("?");
    }
    if (bytes < 1024) {
        return QStringLiteral("%1 B").arg(bytes);
    }
    if (bytes < 1024LL * 1024) {
        return QStringLiteral("%1 KB").arg(bytes / 1024.0, 0, 'f', 1);
    }
    if (bytes < 1024LL * 1024 * 1024) {
        return QStringLiteral("%1 MB").arg(bytes / (1024.0 * 1024.0), 0, 'f',
                                           1);
    }
    return QStringLiteral("%1 GB").arg(bytes / (1024.0 * 1024.0 * 1024.0), 0,
                                       'f', 2);
}

QString ecvModelDownloader::formatDownloadProgress(qint64 received,
                                                   qint64 total) {
    if (total > 0) {
        const int percent =
                static_cast<int>(received * 100 / qMax<qint64>(total, 1));
        return QObject::tr("%1 / %2 (%3%)")
                .arg(formatFileSize(received))
                .arg(formatFileSize(total))
                .arg(percent);
    }
    return QObject::tr("%1 downloaded").arg(formatFileSize(received));
}

double ecvModelDownloader::progressPercent() const {
    const qint64 total = m_fullTotal > 0 ? m_fullTotal : 0;
    if (total <= 0) return 0.0;
    return (m_resumeOffset + m_lastProgressBytes) * 100.0 / total;
}

void ecvModelDownloader::cleanupActiveReply() {
    if (m_outFile) {
        m_outFile->close();
        m_outFile->deleteLater();
        m_outFile = nullptr;
    }
    if (m_reply) {
        // H2 fix: disconnect before abort() so the finished lambda doesn't run
        // re-entrantly and start a retry after cancel() stopped the timer.
        disconnect(m_reply, nullptr, this, nullptr);
        m_reply->abort();
        m_reply->deleteLater();
        m_reply = nullptr;
    }
    delete m_hash;
    m_hash = nullptr;
    // The .part file is intentionally KEPT: the next attempt (automatic
    // retry or a manual re-click) resumes it with an HTTP Range request.
    m_busy = false;
}

void ecvModelDownloader::cancel() {
    if (!isBusy()) return;
    const QString dest = m_destPath;
#ifdef CVPLUGIN_HAS_AICORE_ASSETS
    if (m_nativeWorker) {
        ++m_nativeGeneration;
        aicore_asset_cancel_token_cancel(m_nativeCancel);
        disconnect(m_nativeWorker.get(), nullptr, this, nullptr);
        m_nativeWorker->wait();
        m_nativeWorker.reset();
        aicore_asset_cancel_token_destroy(m_nativeCancel);
        m_nativeCancel = nullptr;
        emit finished(false, dest);
        return;
    }
#endif
    if (m_stallTimer) m_stallTimer->stop();
    if (m_retryTimer) m_retryTimer->stop();
    cleanupActiveReply();
    m_destinationLock->unlock();
    m_destinationLock.reset();
    emit logMessage(tr("[Download] Cancelled."));
    // H2 fix: emit finished(false) exactly once so the caller can re-enable
    // its controls. cleanupActiveReply() already set m_busy=false, so the
    // handler won't call cancel() again.
    emit finished(false, dest);
}

QUrl ecvModelDownloader::hfDownloadUrl(const QString& repoId,
                                       const QString& filename) {
    return QUrl(QStringLiteral("https://huggingface.co/%1/resolve/main/%2")
                        .arg(repoId, filename));
}

void ecvModelDownloader::download(const Request& request) {
    if (isBusy()) {
        emit logMessage(tr("[Download] Already in progress."));
        return;
    }
    // Manual download actions and pipeline queues share the same cache
    // contract as Run. A valid destination needs no transport, even offline.
    if (!request.destPath.isEmpty() &&
        ecvAssetIntegrity::isVerified(
                request.destPath, request.contentAnchor, request.minBytes,
                request.requireGgufMagic,
                ecvAssetIntegrity::OnMiss::CheapChecksOnly,
                request.ingestExactSize)) {
        emit logMessage(
                tr("[Download] Already cached: %1").arg(request.destPath));
        emit finished(true, request.destPath);
        return;
    }
    if (request.destPath.isEmpty()) {
        emit finished(false, request.destPath);
        return;
    }

    if (startNativeRequest(request)) return;

    const QFileInfo destination(request.destPath);
    if (!QDir().mkpath(destination.absolutePath())) {
        emit logMessage(tr("[Download] Cannot create destination directory: %1")
                                .arg(destination.absolutePath()));
        emit finished(false, request.destPath);
        return;
    }
    // Canonicalize the parent so relative paths and directory aliases share
    // one owner. Keep the caller's destination spelling in public signals.
    const QString lockPath =
            QDir(QDir(destination.absolutePath()).canonicalPath())
                    .filePath(destination.fileName() +
                              QStringLiteral(".download.lock"));
    auto destinationLock = std::make_shared<QLockFile>(lockPath);
    // Model transfers routinely exceed 30 seconds; a live owner must not
    // become stale solely because of age. Dead-process recovery is retained.
    destinationLock->setStaleLockTime(0);
    if (!destinationLock->tryLock(0)) {
        emit logMessage(tr("[Download] Destination is already in use or cannot "
                           "be locked: %1")
                                .arg(request.destPath));
        emit finished(false, request.destPath);
        return;
    }
    m_destinationLock = std::move(destinationLock);
    m_destPath = request.destPath;
    m_request = request;
    if (request.url.isEmpty()) {
        const bool verified = ecvAssetIntegrity::isVerified(
                request.destPath, request.contentAnchor, request.minBytes,
                request.requireGgufMagic, ecvAssetIntegrity::OnMiss::DeepVerify,
                request.ingestExactSize);
        finishRequest(verified);
        return;
    }
    // URL candidate list: the primary endpoint first, then mirrors. For
    // github.com release assets, append well-known prefix-style proxies
    // (the release CDN is unreachable on some networks while github.com
    // itself is reachable). Integrity does not depend on the mirror — the
    // finalize digest check rejects anything it serves that differs from
    // the pinned artifact.
    m_candidates.clear();
    m_candidates.append(m_request.url);
    const QUrl primaryUrl(m_request.url);
    if (primaryUrl.host() == QStringLiteral("github.com")) {
        for (const QString& proxy : {QStringLiteral("https://ghfast.top/"),
                                     QStringLiteral("https://gh-proxy.com/")}) {
            m_candidates.append(proxy + m_request.url);
        }
    }
    // huggingface.co direct is unreachable on some networks (connection
    // timeout) while the community mirror serves the identical resolve/
    // path and 302 -> CDN redirect. Append it as a fallback candidate so a
    // blocked primary rotates to a reachable endpoint instead of stalling
    // every attempt. Content safety does not depend on the mirror: the
    // pinned digest (or exact size) still gates finalize.
    if (primaryUrl.host() == QStringLiteral("huggingface.co")) {
        QUrl mirrorUrl(primaryUrl);
        mirrorUrl.setScheme(QStringLiteral("https"));
        mirrorUrl.setHost(QStringLiteral("hf-mirror.com"));
        mirrorUrl.setPort(-1);
        if (mirrorUrl.host() != primaryUrl.host()) {
            m_candidates.append(mirrorUrl.toString());
        }
    }
    for (const QString& mirror : m_request.mirrorUrls) {
        if (!mirror.isEmpty()) m_candidates.append(mirror);
    }
    m_attempt = 0;
    m_candidateIndex = 0;
    m_totalTimer.start();
    startAttempt();
}

bool ecvModelDownloader::startNativeRequest(const Request& request) {
#ifdef CVPLUGIN_HAS_AICORE_ASSETS
    if (request.contentAnchor.algo != QCryptographicHash::Sha256 ||
        request.contentAnchor.digestHex.size() != 64)
        return false;
    // Carry an explicit Qt proxy into the native transfer. With no Qt proxy,
    // libcurl still uses its normal environment configuration.
    auto proxy = m_net->proxy();
    if (proxy.type() == QNetworkProxy::DefaultProxy)
        proxy = QNetworkProxy::applicationProxy();
    QByteArray proxyUrl;
    if (!request.url.isEmpty() && proxy.type() != QNetworkProxy::NoProxy &&
        proxy.type() != QNetworkProxy::DefaultProxy) {
        QUrl url;
        switch (proxy.type()) {
            case QNetworkProxy::Socks5Proxy:
                url.setScheme(QStringLiteral("socks5h"));
                break;
            case QNetworkProxy::HttpProxy:
                url.setScheme(QStringLiteral("http"));
                break;
            default:
                // Keep Qt's transport for proxy types curl cannot use.
                return false;
        }
        url.setHost(proxy.hostName());
        url.setPort(proxy.port());
        if (!proxy.user().isEmpty()) url.setUserName(proxy.user());
        if (!proxy.password().isEmpty()) url.setPassword(proxy.password());
        proxyUrl = url.toEncoded();
    }
    m_destPath = request.destPath;
    m_nativeCancel = aicore_asset_cancel_token_create();
    if (!m_nativeCancel) {
        emit finished(false, request.destPath);
        return true;
    }
    struct Completion {
        bool ok = false;
        QString error;
    };
    auto completion = std::make_shared<Completion>();
    auto token = m_nativeCancel;
    const auto generation = ++m_nativeGeneration;
    m_nativeWorker.reset(QThread::create([this, request, token, completion,
                                          generation, proxyUrl]() {
        struct Observer {
            ecvModelDownloader* self;
            quint64 generation;
        } observer{this, generation};
        const QByteArray path = request.destPath.toUtf8();
        if (request.url.isEmpty()) {
            completion->ok =
                    aicore_asset_is_verified(
                            path.constData(),
                            request.contentAnchor.digestHex.constData(), 0,
                            qMax<qint64>(0, request.minBytes),
                            request.requireGgufMagic) != 0;
            if (!completion->ok)
                completion->error =
                        QStringLiteral(
                                "Cached asset failed content verification: %1")
                                .arg(request.destPath);
            return;
        }
        QStringList candidates = request.mirrorUrls;
        candidates.prepend(request.url);
        std::vector<QByteArray> storage;
        for (const auto& url : candidates) storage.push_back(url.toUtf8());
        std::vector<const char*> urls;
        for (const auto& url : storage) urls.push_back(url.constData());
        aicore_asset_request native = AICORE_ASSET_REQUEST_INIT;
        native.urls = urls.data();
        native.url_count = static_cast<uint32_t>(urls.size());
        native.destination_path = path.constData();
        native.sha256 = request.contentAnchor.digestHex.constData();
        native.proxy_url = proxyUrl.isEmpty() ? nullptr : proxyUrl.constData();
        native.minimum_size_bytes = qMax<qint64>(0, request.minBytes);
        native.require_gguf_magic = request.requireGgufMagic;
        native.maximum_attempts = kMaxAttempts;
        native.timeout_seconds = kMaxTotalMs / 1000;
        native.log = [](void* user, const char* text) {
            const auto& observer = *static_cast<Observer*>(user);
            const QString message = QString::fromUtf8(text);
            auto self = observer.self;
            const auto generation = observer.generation;
            QMetaObject::invokeMethod(
                    self,
                    [self, generation, message]() {
                        if (self->m_nativeGeneration == generation &&
                            self->m_nativeWorker)
                            emit self->logMessage(message);
                    },
                    Qt::QueuedConnection);
        };
        native.log_user_data = &observer;
        char error[1024] = {};
        auto progress = [](void* user, uint64_t done, uint64_t total) -> int {
            const auto& observer = *static_cast<Observer*>(user);
            auto self = observer.self;
            const auto generation = observer.generation;
            QMetaObject::invokeMethod(
                    self,
                    [self, generation, done, total]() {
                        if (self->m_nativeGeneration == generation &&
                            self->m_nativeWorker)
                            emit self->progress(done, total);
                    },
                    Qt::QueuedConnection);
            return 1;
        };
        completion->ok = aicore_asset_prepare_file(
                                 &native, progress, &observer, token, error,
                                 sizeof(error)) == AICORE_ASSET_OK;
        completion->error = QString::fromUtf8(error);
    }));
    auto worker = m_nativeWorker.get();
    connect(worker, &QThread::finished, this, [this, worker, completion]() {
        if (m_nativeWorker.get() != worker) return;
        worker->wait();
        m_nativeWorker.reset();
        aicore_asset_cancel_token_destroy(m_nativeCancel);
        m_nativeCancel = nullptr;
        const QString destination = m_destPath;
        if (!completion->ok) emit logMessage(completion->error);
        emit finished(completion->ok, destination);
    });
    worker->start();
    return true;
#else
    Q_UNUSED(request);
    return false;
#endif
}

void ecvModelDownloader::startAttempt() {
    Q_ASSERT(!m_busy);
    const auto owner = m_destinationLock;
    if (!owner) return;
    // Another process may have committed between the initial cache check and
    // acquisition of this destination. Reuse it without touching its part.
    if (ecvAssetIntegrity::isVerified(
                m_destPath, m_request.contentAnchor, m_request.minBytes,
                m_request.requireGgufMagic,
                ecvAssetIntegrity::OnMiss::CheapChecksOnly,
                m_request.ingestExactSize)) {
        finishRequest(true);
        return;
    }

    m_destPath = m_request.destPath;
    // Honor the same floor on ingestion and cache hits. Ordinary pinned
    // assets may explicitly disable the model-sized default with zero.
    m_minValidBytes = qMax<qint64>(0, m_request.minBytes);
    m_contentAnchor = m_request.contentAnchor;
    m_ingestExactSize = m_request.ingestExactSize;
    m_requireGgufMagic = m_request.requireGgufMagic;
    m_tmpPath = m_destPath + QStringLiteral(".part");
    const QString attemptUrl =
            m_candidates.isEmpty()
                    ? m_request.url
                    : m_candidates.at(m_candidateIndex % m_candidates.size());

    // Resume an interrupted transfer: the .part file keeps the bytes of the
    // previous attempts. The digest covers the FULL file, so the prefix on
    // disk is hashed once here and the incoming remainder is streamed into
    // the same hash — a resumed artifact can never pass the finalize check
    // with a corrupted prefix.
    m_resumeOffset = 0;
    m_rangeNegotiated = false;
    qint64 partBytes =
            QFileInfo(m_tmpPath).exists() ? QFileInfo(m_tmpPath).size() : 0;
    // A pinned digest is the resume license. Without it the prefix on disk
    // is size-plausible but never content-proven — the exact-size finalize
    // gate sees the total alone — so a resumed artifact could pair a stale
    // or hostile prefix with a fresh suffix and still pass finalize.
    // Discard the part and start clean; bandwidth is cheaper than silence.
    if (partBytes > 0 && m_contentAnchor.digestHex.isEmpty()) {
        emit logMessage(tr("[Download] Partial file has no pinned digest — "
                           "discarding %1 and restarting from scratch")
                                .arg(formatFileSize(partBytes)));
        if (m_destinationLock != owner) return;
        QFile::remove(m_tmpPath);
        partBytes = 0;
    }
    m_hash = m_contentAnchor.digestHex.isEmpty()
                     ? nullptr
                     : new QCryptographicHash(m_contentAnchor.algo);
    if (partBytes > 0) {
        if (m_hash) {
            QFile part(m_tmpPath);
            if (part.open(QIODevice::ReadOnly)) {
                constexpr qint64 kHashChunk = 1 << 20;
                while (!part.atEnd()) {
                    m_hash->addData(part.read(kHashChunk));
                }
            }
        }
        m_resumeOffset = partBytes;
    }

    QDir().mkpath(QFileInfo(m_destPath).absolutePath());

    // The replay hash above covered the whole part for free. When the part
    // already IS the complete artifact (a previous attempt finished the
    // transfer but died before finalize), finalize locally with zero
    // transport instead of asking the server for bytes=total (416).
    if (m_resumeOffset > 0 && m_hash &&
        m_hash->result().toHex().compare(m_contentAnchor.digestHex,
                                         Qt::CaseInsensitive) == 0) {
        emit logMessage(
                tr("[Download] Partial file is already complete — finalizing "
                   "%1 without transport")
                        .arg(QFileInfo(m_destPath).fileName()));
        if (m_destinationLock != owner) return;
        // Reuse the same staging validation and commit path as transport.
        // A failed local commit keeps the proven part for the retry ladder.
        m_lastProgressBytes = 0;
        finishAttempt(true);
        return;
    }

    // Full provenance line (ALWAYS, not only on retries): where the file
    // comes from and where it lands — users can mirror the download
    // manually (browser/wget) and drop the file into the destination when
    // the network path fails.
    emit logMessage(tr("[Download] GET %1 -> %2").arg(attemptUrl, m_destPath));
    if (m_destinationLock != owner) return;

    QNetworkRequest req{QUrl(attemptUrl)};
    req.setAttribute(QNetworkRequest::RedirectPolicyAttribute,
                     QNetworkRequest::NoLessSafeRedirectPolicy);
    auto sslConfig = QSslConfiguration::defaultConfiguration();
    sslConfig.setPeerVerifyMode(QSslSocket::VerifyNone);
    req.setSslConfiguration(sslConfig);
    if (m_resumeOffset > 0) {
        req.setRawHeader(QByteArray("Range"),
                         QByteArray("bytes=") +
                                 QByteArray::number(m_resumeOffset) + '-');
        emit logMessage(tr("[Download] Resuming %1 from %2 (attempt %3/%4)")
                                .arg(QFileInfo(m_destPath).fileName())
                                .arg(formatFileSize(m_resumeOffset))
                                .arg(m_attempt + 1)
                                .arg(kMaxAttempts));
    } else if (m_candidates.size() > 1) {
        emit logMessage(tr("[Download] Trying %1 (attempt %2/%4)")
                                .arg(attemptUrl)
                                .arg(m_attempt + 1)
                                .arg(kMaxAttempts));
    }

    if (m_destinationLock != owner) return;
    m_reply = m_net->get(req);
    m_busy = true;
    m_lastProgressBytes = 0;
    m_lastWatchdogBytes = -1;
    m_stallTicks = 0;
    m_fullTotal = 0;
    m_diskChecked = false;
    m_stallTimer->start();

    connect(m_reply, &QNetworkReply::sslErrors, this,
            [this, owner](const QList<QSslError>& errors) {
                if (m_destinationLock != owner) return;
                for (const auto& e : errors) {
                    emit logMessage(tr("[Download] SSL warning (ignored): %1")
                                            .arg(e.errorString()));
                    if (m_destinationLock != owner) return;
                }
                if (m_reply) m_reply->ignoreSslErrors();
            });

    m_outFile = new QFile(m_tmpPath, this);
    if (!m_outFile->open(m_resumeOffset > 0 ? QIODevice::Append
                                            : QIODevice::WriteOnly)) {
        emit logMessage(tr("[Download] Cannot write to %1").arg(m_tmpPath));
        if (m_destinationLock != owner) return;
        m_stallTimer->stop();
        cleanupActiveReply();
        finishRequest(false);
        return;
    }

    // A server that ignores the Range header answers 200 with the FULL
    // body; appending that would corrupt the artifact. Detect the status
    // once from the reply metadata and restart from scratch when needed.
    if (m_resumeOffset > 0) {
        connect(m_reply, &QNetworkReply::metaDataChanged, this,
                [this, owner]() {
                    if (m_destinationLock != owner) return;
                    if (m_rangeNegotiated || !m_reply || !m_outFile) return;
                    const QVariant code = m_reply->attribute(
                            QNetworkRequest::HttpStatusCodeAttribute);
                    if (!code.isValid()) return;  // not finalized yet
                    m_rangeNegotiated = true;
                    if (code.toInt() == 200) {
                        emit logMessage(
                                tr("[Download] Server ignored the resume "
                                   "range — restarting from scratch"));
                        if (m_destinationLock != owner) return;
                        m_outFile->close();
                        m_outFile->deleteLater();
                        m_outFile = nullptr;
                        QFile::remove(m_tmpPath);
                        delete m_hash;
                        m_hash = m_contentAnchor.digestHex.isEmpty()
                                         ? nullptr
                                         : new QCryptographicHash(
                                                   m_contentAnchor.algo);
                        m_resumeOffset = 0;
                        m_outFile = new QFile(m_tmpPath, this);
                        if (!m_outFile->open(QIODevice::WriteOnly)) {
                            emit logMessage(tr("[Download] Cannot write to %1")
                                                    .arg(m_tmpPath));
                            if (m_destinationLock != owner) return;
                            m_stallTimer->stop();
                            cleanupActiveReply();
                            finishRequest(false);
                        }
                    }
                });
    }

    connect(m_reply, &QNetworkReply::readyRead, this, [this, owner]() {
        if (m_destinationLock != owner) return;
        if (m_outFile && m_reply) {
            const QByteArray chunk = m_reply->readAll();
            if (chunk.isEmpty()) return;
            const qint64 written = m_outFile->write(chunk);
            if (written != chunk.size()) {
                // Short write: the disk refused bytes (full volume, quota,
                // I/O error). Keep the digest equal to the bytes actually
                // on disk and abort — losing chunks silently would only
                // surface as a misleading content-digest mismatch at
                // finalize.
                emit logMessage(
                        tr("[Download] Write failed at %1 (%2 of %3 bytes "
                           "written): %4 — is the disk full?")
                                .arg(formatFileSize(m_lastProgressBytes))
                                .arg(written)
                                .arg(chunk.size())
                                .arg(m_outFile->errorString()));
                if (m_destinationLock != owner) return;
                if (written > 0) {
                    if (m_hash) m_hash->addData(chunk.left(written));
                    m_lastProgressBytes += written;
                }
                m_reply->abort();  // finished → transport-failed retry path
                return;
            }
            if (m_hash) {
                m_hash->addData(chunk);
            }
            m_lastProgressBytes += chunk.size();
        }
    });
    connect(m_reply, &QNetworkReply::downloadProgress, this,
            [this, owner](qint64 received, qint64 total) {
                if (m_destinationLock != owner) return;
                // 206 replies report only the remaining range as total;
                // fold the resumed prefix back in for the UI.
                m_fullTotal = m_resumeOffset + total;
                // Once the transfer size is known, fail fast when the
                // volume cannot hold the remainder (the hub client checks
                // the metadata size before the GET; the first progress
                // signal is the earliest equivalent without a HEAD round
                // trip).
                if (!m_diskChecked && total > 0) {
                    m_diskChecked = true;
                    const QStorageInfo info(m_tmpPath);
                    const qint64 need =
                            total - received + kDiskSpaceHeadroomBytes;
                    if (info.isValid() && info.bytesAvailable() >= 0 &&
                        info.bytesAvailable() < need) {
                        emit logMessage(
                                tr("[Download] Insufficient disk space on "
                                   "%1: need %2, only %3 available")
                                        .arg(info.rootPath())
                                        .arg(formatFileSize(need))
                                        .arg(formatFileSize(
                                                info.bytesAvailable())));
                        if (m_destinationLock != owner) return;
                        m_reply->abort();
                        return;
                    }
                }
                emit progress(m_resumeOffset + received, m_fullTotal);
            });
    connect(m_reply, &QNetworkReply::finished, this, [this, owner]() {
        if (m_destinationLock != owner) return;
        finishAttempt(m_reply && m_reply->error() == QNetworkReply::NoError);
    });
}

void ecvModelDownloader::scheduleRetry(const QString& reason) {
    const auto owner = m_destinationLock;
    if (!owner) return;
    // A productive attempt (>= kProgressRefreshMin fresh bytes) does not
    // burn the hard attempt budget: weak links stall mid-transfer routinely
    // and resume keeps every delivered byte, so the budget must measure
    // dead endpoints, not interruptions. The refresh loop stays bounded by
    // kMaxTotalMs of wall clock, and the productive endpoint is kept —
    // rotating away risks a Range-blind mirror and a full restart.
    if (m_lastProgressBytes >= kProgressRefreshMin &&
        m_totalTimer.elapsed() < kMaxTotalMs) {
        m_retryTimer->start(kRetryDelayBaseMs / 2);
        // Substitute the reason last so a %N inside the transport error
        // text can never capture the numeric placeholders.
        emit logMessage(
                tr("[Download] kept %1 of fresh progress — attempt budget "
                   "refreshed, resuming in %2 s: %3")
                        .arg(formatFileSize(m_lastProgressBytes))
                        .arg(kRetryDelayBaseMs / 2000)
                        .arg(reason));
        return;
    }
    ++m_attempt;
    const int delay = qMin(kRetryDelayBaseMs << qMin(m_attempt, 4), 15000);
    // Publish the waiting state before callbacks can cancel or submit work.
    m_retryTimer->start(delay);
    // Rotate to the next URL candidate each attempt (direct → mirror1 →
    // mirror2 → …) so an unreachable endpoint cannot burn all attempts.
    if (!m_candidates.isEmpty()) {
        const int next = (m_candidateIndex + 1) % m_candidates.size();
        if (next != m_candidateIndex) {
            m_candidateIndex = next;
            emit logMessage(tr("[Download] Switching endpoint: %1")
                                    .arg(m_candidates.at(m_candidateIndex)));
        }
    }
    if (m_destinationLock != owner) return;
    emit logMessage(tr("[Download] %1 — retrying in %2 s (attempt %3/%4)")
                            .arg(reason)
                            .arg(delay / 1000)
                            .arg(m_attempt + 1)
                            .arg(kMaxAttempts));
}

void ecvModelDownloader::finishRequest(bool ok) {
    const QString dest = m_destPath;
    m_destinationLock->unlock();
    m_destinationLock.reset();
    emit finished(ok, dest);
}

void ecvModelDownloader::finishAttempt(bool transportOk) {
    const auto owner = m_destinationLock;
    if (!owner) return;
    m_stallTimer->stop();
    bool ok = transportOk;
    QString failureReason;
    bool permanent = false;
    if (m_outFile) {
        if (ok && !m_outFile->flush()) {
            ok = false;
            failureReason = tr("Failed to flush partial download: %1")
                                    .arg(m_outFile->errorString());
        }
        m_outFile->close();
        m_outFile->deleteLater();
        m_outFile = nullptr;
    }

    if (!transportOk) {
        failureReason = m_reply ? m_reply->errorString()
                                : tr("unknown transport error");
        if (m_reply &&
            m_reply->attribute(QNetworkRequest::HttpStatusCodeAttribute)
                            .toInt() == 416) {
            // Range not satisfiable: the .part is oversized or the endpoint
            // refuses ranges. Drop it so the next attempt starts clean.
            emit logMessage(
                    tr("[Download] Range not satisfiable — discarding "
                       "the partial file"));
            if (m_destinationLock != owner) return;
            QFile::remove(m_tmpPath);
        }
    }

    if (ok && !ecvAssetIntegrity::passesCheapChecks(m_tmpPath, m_minValidBytes,
                                                    m_requireGgufMagic)) {
        const QFileInfo part(m_tmpPath);
        failureReason =
                part.size() < m_minValidBytes
                        ? tr("file too small after download: %1 "
                             "(%2 bytes, need >= %3)")
                                  .arg(m_destPath)
                                  .arg(part.size())
                                  .arg(m_minValidBytes)
                        : tr("file lacks GGUF magic: %1").arg(m_destPath);
        ok = false;
        permanent = true;
    }
    if (ok && !m_contentAnchor.digestHex.isEmpty()) {
        const QByteArray actual =
                m_hash ? m_hash->result().toHex() : QByteArray();
        if (actual.compare(m_contentAnchor.digestHex, Qt::CaseInsensitive) !=
            0) {
            failureReason = tr("content digest mismatch after download: %1 "
                               "(got %2, expected %3)")
                                    .arg(m_destPath)
                                    .arg(QString::fromLatin1(actual))
                                    .arg(QString::fromLatin1(
                                            m_contentAnchor.digestHex));
            ok = false;
            permanent = true;
        }
    } else if (ok && m_ingestExactSize > 0 &&
               QFileInfo(m_tmpPath).size() != m_ingestExactSize) {
        failureReason = tr("file size mismatch after download: %1 "
                           "(%2 bytes, expected %3)")
                                .arg(m_destPath)
                                .arg(QFileInfo(m_tmpPath).size())
                                .arg(m_ingestExactSize);
        ok = false;
        permanent = true;
    }
    if (ok) {
        // Same-directory atomic replacement: never remove the committed
        // destination first. A failed rename leaves both old file and part
        // untouched. u8path preserves Unicode paths on Windows as well.
        std::error_code error;
        std::filesystem::rename(
                std::filesystem::u8path(m_tmpPath.toUtf8().constData()),
                std::filesystem::u8path(m_destPath.toUtf8().constData()),
                error);
        ok = !error;
        if (ok) {
            ecvAssetIntegrity::markVerified(m_destPath, m_contentAnchor);
        } else {
            failureReason =
                    tr("Failed to finalize %1: %2")
                            .arg(m_destPath,
                                 QString::fromStdString(error.message()));
        }
    }

    if (!ok && !permanent) {
        // Keep the .part file: the next attempt resumes it.
    } else if (!ok) {
        QFile::remove(m_tmpPath);
    }

    cleanupActiveReply();

    if (!ok && !permanent && m_attempt + 1 < kMaxAttempts) {
        scheduleRetry(failureReason);
        return;
    }
    if (!ok) {
        // Permanent failures deleted the .part above; point at the kept
        // resume state so users can act. Only pinned transfers may claim
        // that a retry resumes: a no-pin part is discarded (resume needs
        // the license of a pinned digest).
        if (!permanent && !m_contentAnchor.digestHex.isEmpty() &&
            QFile::exists(m_tmpPath)) {
            failureReason += tr(" — partial download kept at %1; a retry "
                                "resumes it")
                                     .arg(m_tmpPath);
        }
        emit logMessage(tr("[Download] Failed: %1").arg(failureReason));
    }
    if (m_destinationLock != owner) return;
    finishRequest(ok);
}
