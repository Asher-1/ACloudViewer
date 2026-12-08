// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QByteArray>
#include <QJsonObject>
#include <QObject>
#include <QString>
#include <QStringList>

class QProcess;
class QTimer;

/** Drives the bundled upstream-derived Ultralytics worker script
 *  (resources/training/worker.py, adapted from X-AnyLabeling-GGML
 *  anylabeling/services/auto_training/ultralytics/worker.py, GPL-3, see
 *  UPSTREAM-LICENSE) through its stdout line protocol
 *  "__XANYLABELING_WORKER_EVENT__={json}". One instance owns one action
 *  process ("probe", "train" or "export"); the training dialog keeps three
 *  instances mirroring the upstream Environment/Training/Export managers.
 *  The child runs in its own process group so stop() can terminate the
 *  whole training tree (dataloader workers included). */
class TrainingWorker : public QObject {
    Q_OBJECT
public:
    explicit TrainingWorker(const QString& action, QObject* parent = nullptr);
    ~TrainingWorker() override;

    void setPythonExecutable(const QString& python);
    void setDataDirectory(const QString& directory);
    void setAutoInstallPackages(bool enabled);
    /** Probe-style deadline; 0 disables it (train/export run unbounded). */
    void setTimeout(int ms);
    bool isRunning() const;
    QString action() const { return m_action; }

    /** Writes the version-1 payload file and launches
     *  "<python> -u worker.py payload.json". Returns false with *error set
     *  when the script cannot be extracted or the process cannot start. */
    bool start(const QJsonObject& args,
               const QJsonObject& paths,
               QString* error);
    /** Emits "<action>_stopped" and tears down the process tree
     *  (SIGTERM, then SIGKILL after 5 s; taskkill /T on Windows). */
    void stop();

    /** Upstream resolve_training_python: empty selects the interpreter on
     *  PATH (the C++ host has no sys.executable), otherwise expand user and
     *  environment references into an absolute path. */
    static QString resolvePython(const QString& configured);
    /** Extracts the vendored worker.py next to the trainer data directory
     *  so the child interpreter can execute it from a real file path. */
    static QString workerScriptPath(const QString& dataDirectory,
                                    QString* error);

signals:
    void eventReceived(const QString& type, const QJsonObject& data);

private:
    void handleLine(const QByteArray& line);
    void handleFinished(int exitCode, bool normalExit);
    void terminateTree();
    void emitError(const QString& message, const QString& errorType);

    QString m_action;
    QString m_python;
    QString m_dataDirectory;
    QString m_payloadPath;
    bool m_autoInstall = true;
    bool m_running = false;
    bool m_stopping = false;
    bool m_terminalSeen = false;
    QJsonObject m_pendingResult;
    int m_timeoutMs = 0;
    QByteArray m_buffer;
    QStringList m_diagnostics;
    QProcess* m_process = nullptr;
    QTimer* m_timeoutTimer = nullptr;
};
