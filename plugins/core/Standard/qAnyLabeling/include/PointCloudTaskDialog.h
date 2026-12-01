// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QColor>
#include <QDialog>
#include <QString>
#include <QStringList>
#include <QVector>

#include "PointCloudCamera.h"
#include "PointCloudCameraPanel.h"

class QLineEdit;
class QLabel;
class QGridLayout;
class QScrollArea;
class QPushButton;
class QStackedWidget;
class QRadioButton;
class QVBoxLayout;

// Upstream pointcloud/task_dialog.py TaskConfiguration.
struct PointCloudTaskResult {
    bool detection = true;
    QVector<PointCloudTaskClass> classes;
    QStringList files;
    QString outputDirectory;
    QVector<PointCloudCameraSource> cameras;
};

// Upstream Create task wizard: Task and classes, Point clouds, Camera images
// (optional). The last step embeds the camera configuration page.
class PointCloudTaskDialog final : public QDialog {
    Q_OBJECT

public:
    explicit PointCloudTaskDialog(QWidget* parent);
    ~PointCloudTaskDialog() override;
    const PointCloudTaskResult& result() const { return m_result; }

protected:
    void accept() override;
    void showEvent(QShowEvent* event) override;

private:
    class ClassRow;
    void buildClassesPage();
    void buildDataPage();
    QVector<PointCloudTaskClass> currentClasses() const;
    void rebuildRows(const QVector<PointCloudTaskClass>& classes);
    void addClass(const PointCloudTaskClass& definition = {});
    void removeClass(ClassRow* row);
    void loadClasses();
    bool saveClasses();
    bool validateClasses();
    bool validateData();
    bool validateCameras();
    void showError(const QString& text);
    void updateStep();

    PointCloudTaskResult m_result;
    QVector<ClassRow*> m_rows;
    QVector<PointCloudTaskClass> m_drafts[2];
    // Upstream self.unlabeled: the ID 0 class a segmentation file carries.
    PointCloudTaskClass m_unlabeled{0, QStringLiteral("Unlabeled"),
                                    QColor(QStringLiteral("#808080"))};
    bool m_task = true;
    QStackedWidget* m_pages = nullptr;
    QRadioButton* m_taskButtons[2] = {nullptr, nullptr};
    class QWidget* m_rowsWidget = nullptr;
    QVBoxLayout* m_rowsLayout = nullptr;
    QLineEdit* m_directory = nullptr;
    QLineEdit* m_output = nullptr;
    // The data grid keeps its fields clear of the camera page's scrollbar.
    QGridLayout* m_dataLayout = nullptr;
    PointCloudCameraConfigurationDialog* m_cameraPage = nullptr;
    QLabel* m_error = nullptr;
    QScrollArea* m_errorScroll = nullptr;
    QPushButton* m_saveButton = nullptr;
    QPushButton* m_back = nullptr;
    QPushButton* m_next = nullptr;
    class PointCloudTaskProgress;
    PointCloudTaskProgress* m_progress = nullptr;
};
