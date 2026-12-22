// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QCoreApplication>
#include <QSettings>
#include <QString>
#include <QStringList>

#include "ecvPersistentSettings.h"

TEST(RpcSettingsGuard, RestoresChangedAndAddedKeys) {
    QSettings seed;
    seed.setValue(QStringLiteral("rpcGuard/existing"), QStringLiteral("keep"));
    seed.remove(QStringLiteral("rpcGuard/added"));
    seed.sync();

    {
        ecvRpcSettingsGuard guard;
        EXPECT_TRUE(ecvPS::persistentWritesSuppressed());

        QSettings settings;
        settings.setValue(QStringLiteral("rpcGuard/existing"),
                          QStringLiteral("mutated"));
        settings.setValue(QStringLiteral("rpcGuard/added"),
                          QStringLiteral("leaked"));
        ecvPS::saveBrowseDir(settings, QStringLiteral("rpcGuard"),
                             QStringLiteral("dir"), QStringLiteral("/tmp/x"));
        settings.sync();
    }

    EXPECT_FALSE(ecvPS::persistentWritesSuppressed());
    QSettings verify;
    EXPECT_EQ(verify.value(QStringLiteral("rpcGuard/existing")).toString(),
              QStringLiteral("keep"));
    EXPECT_FALSE(verify.contains(QStringLiteral("rpcGuard/added")));
    EXPECT_FALSE(verify.contains(QStringLiteral("rpcGuard/dir")));
    verify.remove(QStringLiteral("rpcGuard"));
    verify.sync();
}

TEST(RpcSettingsGuard, RestoresPythonRuntimeDomains) {
    const QString org = QCoreApplication::organizationName();
    const QString app = QCoreApplication::applicationName();
    const QStringList suffixes = {
            QStringLiteral(":PythonRuntime"),
            QStringLiteral(":PythonRuntime.Editor"),
    };
    for (const QString& suffix : suffixes) {
        QSettings seed(org, app + suffix);
        seed.setValue(QStringLiteral("rpcGuardExisting"),
                      QStringLiteral("keep"));
        seed.remove(QStringLiteral("rpcGuardAdded"));
        seed.sync();
        {
            ecvRpcSettingsGuard guard;
            QSettings settings(org, app + suffix);
            settings.setValue(QStringLiteral("rpcGuardExisting"),
                              QStringLiteral("mutated"));
            settings.setValue(QStringLiteral("rpcGuardAdded"),
                              QStringLiteral("leaked"));
            settings.sync();
        }
        QSettings verify(org, app + suffix);
        EXPECT_EQ(verify.value(QStringLiteral("rpcGuardExisting")).toString(),
                  QStringLiteral("keep"))
                << suffix.toStdString();
        EXPECT_FALSE(verify.contains(QStringLiteral("rpcGuardAdded")))
                << suffix.toStdString();
        verify.remove(QStringLiteral("rpcGuardExisting"));
        verify.remove(QStringLiteral("rpcGuardAdded"));
        verify.sync();
    }
}

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    QCoreApplication::setOrganizationName(
            QStringLiteral("ACloudViewerRpcSettingsGuardTest"));
    QCoreApplication::setApplicationName(QStringLiteral("Isolated"));
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
