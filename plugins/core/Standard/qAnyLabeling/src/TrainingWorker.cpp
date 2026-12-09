// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "TrainingWorker.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QPointer>
#include <QProcess>
#include <QProcessEnvironment>
#include <QStandardPaths>
#include <QTemporaryFile>
#include <QTimer>

#include "QtCompat.h"
#include "TrainingDataset.h"

#ifdef Q_OS_UNIX
#include <signal.h>
#include <unistd.h>
#endif

namespace {
const char kEventPrefix[] = "__XANYLABELING_WORKER_EVENT__=";
const char kWorkerResource[] =
        ":/CC/plugin/qAnyLabeling/resources/training/worker.py";
}  // namespace

namespace {
// Payload actions are probe/train/export; the protocol event families are
// environment_*/training_*/export_* (upstream worker.py emit names).
QString eventPrefix(const QString& action) {
    if (action == QLatin1String("probe")) return QStringLiteral("environment");
    if (action == QLatin1String("train")) return QStringLiteral("training");
    return QStringLiteral("export");
}
}  // namespace

TrainingWorker::TrainingWorker(const QString& action, QObject* parent)
    : QObject(parent), m_action(action) {
    m_timeoutTimer = new QTimer(this);
    m_timeoutTimer->setSingleShot(true);
    connect(m_timeoutTimer, &QTimer::timeout, this, [this]() {
        if (!m_running) return;
        terminateTree();
        if (m_terminalSeen) return;
        m_terminalSeen = true;
        emitError(tr("Environment detection timed out after %1 seconds")
                          .arg(m_timeoutMs / 1000),
                  QStringLiteral("probe_timeout"));
    });
}

TrainingWorker::~TrainingWorker() {
    if (m_running && m_process) {
        m_stopping = true;
        terminateTree();
        if (!m_process->waitForFinished(5000)) {
            m_process->kill();
            m_process->waitForFinished(1000);
        }
    }
    if (!m_payloadPath.isEmpty()) QFile::remove(m_payloadPath);
}

void TrainingWorker::setPythonExecutable(const QString& python) {
    m_python = python;
}

void TrainingWorker::setDataDirectory(const QString& directory) {
    m_dataDirectory = directory;
}

void TrainingWorker::setAutoInstallPackages(bool enabled) {
    m_autoInstall = enabled;
}

void TrainingWorker::setTimeout(int ms) { m_timeoutMs = ms; }

bool TrainingWorker::isRunning() const { return m_running; }

QString TrainingWorker::resolvePython(const QString& configured) {
    if (configured.trimmed().isEmpty()) {
        const QString found =
                QStandardPaths::findExecutable(QStringLiteral("python3"));
        return found.isEmpty() ? QStringLiteral("python") : found;
    }
    return QFileInfo(TrainingDataset::expandUserEnvPath(configured))
            .absoluteFilePath();
}

QString TrainingWorker::workerScriptPath(const QString& dataDirectory,
                                         QString* error) {
    QDir dir(dataDirectory);
    if (!dir.exists() && !dir.mkpath(QStringLiteral("."))) {
        if (error)
            *error = QObject::tr("Cannot create training data directory: %1")
                             .arg(dataDirectory);
        return {};
    }
    QFile resource(QString::fromLatin1(kWorkerResource));
    if (!resource.open(QIODevice::ReadOnly)) {
        if (error)
            *error = QObject::tr(
                    "The bundled Ultralytics worker script "
                    "was not found");
        return {};
    }
    const QByteArray content = resource.readAll();
    const QString target = dir.filePath(QStringLiteral("worker.py"));
    QFile existing(target);
    if (existing.exists()) {
        if (existing.open(QIODevice::ReadOnly) && existing.readAll() == content)
            return target;
        existing.close();
        if (!QFile::remove(target)) {
            if (error)
                *error = QObject::tr("Cannot refresh worker script: %1")
                                 .arg(target);
            return {};
        }
    }
    QFile output(target);
    if (!output.open(QIODevice::WriteOnly) ||
        output.write(content) != content.size()) {
        if (error)
            *error =
                    QObject::tr("Cannot extract worker script: %1").arg(target);
        return {};
    }
    return target;
}

bool TrainingWorker::start(const QJsonObject& args,
                           const QJsonObject& paths,
                           QString* error) {
    if (m_running) {
        if (error) *error = tr("Worker is already in progress");
        return false;
    }
    const QString script = workerScriptPath(
            m_dataDirectory.isEmpty() ? QDir::tempPath() : m_dataDirectory,
            error);
    if (script.isEmpty()) return false;

    QJsonObject payload;
    payload.insert(QStringLiteral("version"), 1);
    payload.insert(QStringLiteral("action"), m_action);
    payload.insert(QStringLiteral("args"), args);
    payload.insert(QStringLiteral("paths"), paths);
    // The vendored worker protocol only accepts auto_install_packages for
    // train/export; probe must carry an empty options object (upstream
    // create_worker_payload("probe") sends options={}).
    QJsonObject options;
    if (m_action != QLatin1String("probe"))
        options.insert(QStringLiteral("auto_install_packages"), m_autoInstall);
    payload.insert(QStringLiteral("options"), options);
    QTemporaryFile payloadFile;
    payloadFile.setAutoRemove(false);
    if (!payloadFile.open() || payloadFile.write(QJsonDocument(payload).toJson(
                                       QJsonDocument::Compact)) < 0) {
        if (error) *error = tr("Cannot write worker payload file");
        return false;
    }
    m_payloadPath = payloadFile.fileName();
    payloadFile.close();

    m_buffer.clear();
    m_diagnostics.clear();
    m_stopping = false;
    m_terminalSeen = false;
    m_pendingResult = {};
    if (m_process) {
        m_process->deleteLater();
        m_process = nullptr;
    }
    m_process = new QProcess(this);
    m_process->setProcessChannelMode(QProcess::MergedChannels);
    if (m_action == QLatin1String("export"))
        m_process->setWorkingDirectory(QFileInfo(script).absolutePath());
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert(QStringLiteral("PYTHONIOENCODING"), QStringLiteral("utf-8"));
    env.insert(
            QStringLiteral("YOLO_AUTOINSTALL"),
            m_autoInstall ? QStringLiteral("true") : QStringLiteral("false"));
    m_process->setProcessEnvironment(env);
    connect(m_process, &QProcess::readyReadStandardOutput, this, [this]() {
        m_buffer += m_process->readAllStandardOutput();
        int newline;
        while ((newline = m_buffer.indexOf('\n')) >= 0) {
            const QByteArray line = m_buffer.left(newline);
            m_buffer.remove(0, newline + 1);
            handleLine(line);
        }
    });
    connect(m_process,
            QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this](int exitCode, QProcess::ExitStatus status) {
                handleFinished(exitCode, status == QProcess::NormalExit);
            });
    connect(m_process, &QProcess::errorOccurred, this,
            [this](QProcess::ProcessError processError) {
                if (processError != QProcess::FailedToStart) return;
                m_running = false;
                m_timeoutTimer->stop();
                m_terminalSeen = true;
                emitError(tr("Failed to start training Python '%1': %2")
                                  .arg(m_python, m_process->errorString()),
                          QStringLiteral("python_start_failed"));
                if (!m_payloadPath.isEmpty()) {
                    QFile::remove(m_payloadPath);
                    m_payloadPath.clear();
                }
            });
    const QString python = resolvePython(m_python);
    m_running = true;
    // Upstream start_new_session=True: own process group so stop() can
    // signal the whole training tree, not just the interpreter.
    qtCompatProcessStartNewSession(
            m_process, python,
            {QStringLiteral("-u"), QFileInfo(script).absoluteFilePath(),
             m_payloadPath});
    if (m_timeoutMs > 0) m_timeoutTimer->start(m_timeoutMs);
    return true;
}

void TrainingWorker::stop() {
    if (!m_running) return;
    m_stopping = true;
    if (!m_terminalSeen) {
        m_terminalSeen = true;
        emit eventReceived(eventPrefix(m_action) + QStringLiteral("_stopped"),
                           QJsonObject{});
    }
    terminateTree();
}

void TrainingWorker::handleLine(const QByteArray& line) {
    const QByteArray cleaned = line.trimmed();
    if (cleaned.isEmpty()) return;
    const QByteArray prefix = QByteArray::fromRawData(
            kEventPrefix, int(sizeof(kEventPrefix) - 1));
    const QString plainEvent = m_action == QLatin1String("export")
                                       ? QStringLiteral("export_log")
                                       : QStringLiteral("training_log");
    if (!cleaned.startsWith(prefix)) {
        m_diagnostics.append(QString::fromUtf8(cleaned));
        while (m_diagnostics.size() > 20) m_diagnostics.removeFirst();
        emit eventReceived(plainEvent,
                           QJsonObject{{QStringLiteral("message"),
                                        QString::fromUtf8(cleaned)}});
        return;
    }
    const QJsonDocument parsed =
            QJsonDocument::fromJson(cleaned.mid(prefix.size()));
    if (!parsed.isObject()) {
        emit eventReceived(plainEvent,
                           QJsonObject{{QStringLiteral("message"),
                                        QString::fromUtf8(cleaned)}});
        return;
    }
    QJsonObject payload = parsed.object();
    if (payload.value(QStringLiteral("version")).toInt() != 1) {
        if (m_terminalSeen || m_stopping) return;
        m_terminalSeen = true;
        emitError(tr("Unsupported worker protocol"),
                  QStringLiteral("protocol_error"));
        return;
    }
    const QString type = payload.value(QStringLiteral("event")).toString();
    payload.remove(QStringLiteral("event"));
    payload.remove(QStringLiteral("version"));
    if (type.isEmpty()) return;
    const bool success = type == QLatin1String("environment_detected") ||
                         type.endsWith(QLatin1String("_completed"));
    const bool failure = type.endsWith(QLatin1String("_error"));
    if ((success || failure) && (m_terminalSeen || m_stopping)) return;
    // A native runtime can fail during teardown after writing its result.
    // The owning process must exit normally before the UI reports success.
    if (success) {
        if (m_pendingResult.isEmpty()) {
            m_pendingResult = payload;
            m_pendingResult.insert(QStringLiteral("event"), type);
        }
        return;
    }
    if (failure) m_terminalSeen = true;
    emit eventReceived(type, payload);
}

void TrainingWorker::handleFinished(int exitCode, bool normalExit) {
    if (!m_buffer.trimmed().isEmpty()) handleLine(m_buffer);
    m_buffer.clear();
    m_timeoutTimer->stop();
    m_running = false;
    if (!m_payloadPath.isEmpty()) {
        QFile::remove(m_payloadPath);
        m_payloadPath.clear();
    }
    if (m_terminalSeen || m_stopping) return;
    m_terminalSeen = true;
    if (normalExit && exitCode == 0 && !m_pendingResult.isEmpty()) {
        QJsonObject result = m_pendingResult;
        m_pendingResult = {};
        const QString type = result.take(QStringLiteral("event")).toString();
        emit eventReceived(type, result);
        return;
    }
    // Upstream fallbacks when the child died without a terminal event.
    if (m_action == QLatin1String("train") && normalExit && exitCode == 0) {
        emit eventReceived(
                QStringLiteral("training_completed"),
                QJsonObject{{QStringLiteral("results"), tr("Training completed "
                                                           "successfully")}});
        return;
    }
    const QString subject =
            m_action == QLatin1String("probe")
                    ? tr("Environment")
                    : (m_action == QLatin1String("export") ? tr("Export")
                                                           : tr("Training"));
    if (!normalExit || exitCode != 0) {
        QJsonObject data{
                {QStringLiteral("error"), tr("%1 process exited with code %2")
                                                  .arg(subject)
                                                  .arg(exitCode)}};
        if (!m_diagnostics.isEmpty())
            data.insert(QStringLiteral("details"),
                        m_diagnostics.join(QLatin1Char('\n')));
        emit eventReceived(eventPrefix(m_action) + QStringLiteral("_error"),
                           data);
    } else {
        emit eventReceived(
                eventPrefix(m_action) + QStringLiteral("_error"),
                QJsonObject{
                        {QStringLiteral("error"),
                         tr("%1 process returned no result").arg(subject)}});
    }
}

void TrainingWorker::terminateTree() {
    if (!m_process || m_process->state() == QProcess::NotRunning) return;
    const qint64 pid = m_process->processId();
#ifdef Q_OS_UNIX
    // The Qt5 fallback without setsid(1) leaves the child in the app's
    // process group; killpg would then target the wrong group, so signal
    // only the interpreter itself unless it leads its own group.
    const bool ownGroup = ::getpgid(static_cast<pid_t>(pid)) == pid;
    const auto signalTree = [pid, ownGroup](int sig) {
        if (ownGroup)
            ::killpg(static_cast<pid_t>(pid), sig);
        else
            ::kill(static_cast<pid_t>(pid), sig);
    };
    signalTree(SIGTERM);
    QPointer<TrainingWorker> guard(this);
    QTimer::singleShot(5000, this, [guard, pid, signalTree]() {
        if (!guard || !guard->m_process ||
            guard->m_process->state() == QProcess::NotRunning)
            return;
        signalTree(SIGKILL);
    });
#else
    QProcess::startDetached(QStringLiteral("taskkill"),
                            {QStringLiteral("/T"), QStringLiteral("/PID"),
                             QString::number(pid)});
    QPointer<TrainingWorker> guard(this);
    QTimer::singleShot(5000, this, [guard, pid]() {
        if (!guard || !guard->m_process ||
            guard->m_process->state() == QProcess::NotRunning)
            return;
        QProcess::startDetached(QStringLiteral("taskkill"),
                                {QStringLiteral("/F"), QStringLiteral("/T"),
                                 QStringLiteral("/PID"), QString::number(pid)});
    });
#endif
}

void TrainingWorker::emitError(const QString& message,
                               const QString& errorType) {
    const QString type = eventPrefix(m_action) + QStringLiteral("_error");
    emit eventReceived(type,
                       QJsonObject{{QStringLiteral("error"), message},
                                   {QStringLiteral("error_type"), errorType}});
}
