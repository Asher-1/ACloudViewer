// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "RemoteServerDialog.h"

#include <aicore/inference_log.h>

#include <QComboBox>
#include <QDialogButtonBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QVBoxLayout>

RemoteServerDialog::RemoteServerDialog(QWidget* parent) : QDialog(parent) {
    setObjectName(QStringLiteral("RemoteServerDialog"));
    setWindowTitle(tr("Remote inference service"));
    setModal(true);
    resize(520, 240);
    auto* layout = new QVBoxLayout(this);
    auto* form = new QFormLayout;
    m_url = new QLineEdit(this);
    m_url->setObjectName(QStringLiteral("RemoteServerUrl"));
    m_url->setPlaceholderText(QStringLiteral("http://127.0.0.1:8000"));
    m_apiKey = new QLineEdit(this);
    m_apiKey->setObjectName(QStringLiteral("RemoteServerApiKey"));
    m_apiKey->setEchoMode(QLineEdit::Password);
    m_timeout = new QSpinBox(this);
    m_timeout->setObjectName(QStringLiteral("RemoteServerTimeout"));
    m_timeout->setRange(5, 3600);
    m_timeout->setSuffix(tr(" s"));
    m_timeout->setValue(RemoteServerClient::Settings{}.timeoutSec);
    form->addRow(tr("Server URL"), m_url);
    form->addRow(tr("API key"), m_apiKey);
    form->addRow(tr("Timeout"), m_timeout);
    layout->addLayout(form);

    auto* modelRow = new QHBoxLayout;
    m_fetchButton = new QPushButton(tr("Fetch models"), this);
    m_fetchButton->setObjectName(QStringLiteral("RemoteServerFetchModels"));
    m_models = new QComboBox(this);
    m_models->setObjectName(QStringLiteral("RemoteServerModels"));
    modelRow->addWidget(m_fetchButton, 0);
    modelRow->addWidget(m_models, 1);
    layout->addLayout(modelRow);
    m_taskForm = new QFormLayout;
    m_tasks = new QComboBox(this);
    m_tasks->setObjectName(QStringLiteral("RemoteServerTasks"));
    m_taskForm->addRow(tr("Task"), m_tasks);
    layout->addLayout(m_taskForm);
    m_status = new QLabel(this);
    m_status->setWordWrap(true);
    layout->addWidget(m_status);

    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    layout->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(m_fetchButton, &QPushButton::clicked, this,
            &RemoteServerDialog::fetchModels);
    connect(&m_client, &RemoteServerClient::modelsFetched, this,
            [this](const QJsonObject& data, const QString& error) {
                m_fetchButton->setEnabled(true);
                const QString previous = m_models->currentData().toString();
                const QSignalBlocker blocker(m_models);
                m_models->clear();
                m_modelsData = data;
                if (!error.isEmpty()) {
                    updateTasks(QString());
                    m_status->setText(error);
                    return;
                }
                // Upstream update_remote_server_mode_ui: display_name
                // with the model id as data, first model selected.
                for (const auto& id : m_client.annotationModelIds(data))
                    m_models->addItem(
                            data.value(id)
                                    .toObject()
                                    .value(QStringLiteral("display_name"))
                                    .toString(id),
                            id);
                int index = m_models->findData(
                        previous.isEmpty() ? m_restoreModel : previous);
                if (index < 0) index = 0;
                m_models->setCurrentIndex(index);
                updateTasks(selectedModelId());
                m_status->setText(
                        tr("%1 model(s) available").arg(m_models->count()));
            });
    connect(m_models, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this](int) { updateTasks(m_models->currentData().toString()); });
}

void RemoteServerDialog::updateTasks(const QString& modelId) {
    // Upstream update_task_mode_ui: one entry per available task (name with
    // the id as data), first task selected; the row hides without tasks.
    const QJsonArray tasks = m_modelsData.value(modelId)
                                     .toObject()
                                     .value(QStringLiteral("available_tasks"))
                                     .toArray();
    const QSignalBlocker blocker(m_tasks);
    m_tasks->clear();
    for (const auto& value : tasks) {
        const QJsonObject task = value.toObject();
        const QString id = task.value(QStringLiteral("id")).toString();
        m_tasks->addItem(task.value(QStringLiteral("name")).toString(id), id);
    }
    // The row hides without tasks (combo and its form label).
    m_tasks->setVisible(!tasks.isEmpty());
    m_taskForm->labelForField(m_tasks)->setVisible(!tasks.isEmpty());
    const int restore =
            m_restoreTask.isEmpty() ? -1 : m_tasks->findData(m_restoreTask);
    m_tasks->setCurrentIndex(restore >= 0 ? restore : 0);
}

void RemoteServerDialog::accept() {
    // Persisted as the dialog's result: the task belongs to the model, so
    // a model change drops a task the new model does not declare.
    m_restoreTask = selectedTaskId();
    QDialog::accept();
}

void RemoteServerDialog::setSettings(
        const RemoteServerClient::Settings& settings) {
    m_url->setText(settings.serverUrl);
    m_apiKey->setText(settings.apiKey);
    m_timeout->setValue(settings.timeoutSec);
}

RemoteServerClient::Settings RemoteServerDialog::settings() const {
    RemoteServerClient::Settings result;
    result.serverUrl = m_url->text().trimmed();
    result.apiKey = m_apiKey->text();
    result.timeoutSec = m_timeout->value();
    return result;
}

QString RemoteServerDialog::selectedModelId() const {
    return m_models->currentData().toString();
}

void RemoteServerDialog::setSelectedModelId(const QString& modelId) {
    m_restoreModel = modelId;
    const int index = m_models->findData(modelId);
    if (index >= 0) m_models->setCurrentIndex(index);
}

QString RemoteServerDialog::selectedTaskId() const {
    return m_tasks->currentData().toString();
}

void RemoteServerDialog::setSelectedTaskId(const QString& taskId) {
    m_restoreTask = taskId;
}

void RemoteServerDialog::fetchModels() {
    m_client.applySettings(settings());
    m_fetchButton->setEnabled(false);
    m_status->setText(tr("Fetching model list..."));
    m_client.fetchModels();
}
