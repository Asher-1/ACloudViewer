// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <ecvCommandLineInterface.h>

#include <QStringList>
#include <cstdlib>
#include <utility>

// Shared in-process host for native batch commands. Unused point-cloud
// interfaces must not silently take part in image batching; inference and file
// writes are all performed by the real command.
class BatchCommandHost final : public ccCommandLineInterface {
public:
    explicit BatchCommandHost(
            QString keyword = QStringLiteral("ANYLABEL_INFER"))
        : selectedKeyword(std::move(keyword)) {}
    QString selectedKeyword;
    Command::Shared command;
    QStringList argv;
    mutable QStringList messages, errors;
    bool registerCommand(Command::Shared value) override {
        if (value->m_keyword == selectedKeyword) command = value;
        return true;
    }
    QStringList& arguments() override { return argv; }
    const QStringList& arguments() const override { return argv; }
    void print(const QString& text) const override { messages.append(text); }
    void warning(const QString& text) const override { messages.append(text); }
    bool error(const QString& text) const override {
        errors.append(text);
        return false;
    }
    QString getExportFilename(const CLEntityDesc&,
                              QString,
                              QString,
                              QString*,
                              bool) const override {
        std::abort();
    }
    QString exportEntity(CLEntityDesc&,
                         const QString&,
                         QString*,
                         ExportOptions) override {
        std::abort();
    }
    bool saveClouds(QString, bool, const QString*) override { std::abort(); }
    bool saveMeshes(QString, bool, const QString*) override { std::abort(); }
    void removeClouds(bool) override { std::abort(); }
    void removeMeshes(bool) override { std::abort(); }
    bool importFile(QString,
                    const GlobalShiftOptions&,
                    FileIOFilter::Shared) override {
        std::abort();
    }
    QString cloudExportFormat() const override { std::abort(); }
    QString cloudExportExt() const override { std::abort(); }
    QString meshExportFormat() const override { std::abort(); }
    QString meshExportExt() const override { std::abort(); }
    QString hierarchyExportFormat() const override { std::abort(); }
    QString hierarchyExportExt() const override { std::abort(); }
    void setCloudExportFormat(QString, QString) override { std::abort(); }
    void setMeshExportFormat(QString, QString) override { std::abort(); }
    void setHierarchyExportFormat(QString, QString) override { std::abort(); }
    bool run(const QStringList& values) {
        argv = values;
        messages.clear();
        errors.clear();
        return command->process(*this);
    }
};
