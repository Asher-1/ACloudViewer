// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "ecvPersistentSettings.h"

#include <QCoreApplication>
#include <QMap>
#include <QSet>
#include <QSettings>
#include <QVariant>
#include <atomic>
#include <functional>
#include <memory>
#include <vector>

namespace {

QSet<QString>& registeredGroups() {
    static QSet<QString> groups;
    return groups;
}

std::atomic<int>& rpcSuppressDepth() {
    static std::atomic<int> depth{0};
    return depth;
}

std::atomic<bool>& rpcShutdownFlag() {
    static std::atomic<bool> requested{false};
    return requested;
}

using SettingsFactory = std::function<std::unique_ptr<QSettings>()>;

// Every QSettings domain used by the application. Default-domain users
// (plugins, MainWindow, ecvSettingManager) are covered by the first entry;
// the explicit-organization plugins are listed here so an RPC action that
// opens/closes those dialogs cannot leak preferences either.
const std::vector<SettingsFactory>& rpcSettingsDomains() {
    static const std::vector<SettingsFactory> domains = {
            [] { return std::make_unique<QSettings>(); },
            [] {
                return std::make_unique<QSettings>(
                        QStringLiteral("OSERen"), QStringLiteral("qG3Point"));
            },
            [] {
                return std::make_unique<QSettings>(
                        QStringLiteral("OSUR"), QStringLiteral("q3DMASC"));
            },
            [] {
                return std::make_unique<QSettings>(QStringLiteral("qCanupo"));
            },
            [] {
                return std::make_unique<QSettings>(QStringLiteral("qM3C2"));
            },
            [] {
                return std::make_unique<QSettings>(QStringLiteral("qSAM3"));
            },
            [] {
                return std::make_unique<QSettings>(QStringLiteral("qVoxFall"));
            },
            [] {
                return std::make_unique<QSettings>(QStringLiteral("save pcd"));
            },
            [] {
                return std::make_unique<QSettings>(
                        QStringLiteral("templateAlignment"));
            },
            [] {
                return std::make_unique<QSettings>(
                        QStringLiteral("anylabeling"),
                        QStringLiteral("pointcloud"));
            },
            [] {
                return std::make_unique<QSettings>(
                        QCoreApplication::organizationName(),
                        QCoreApplication::applicationName() +
                                QStringLiteral(":PythonRuntime.Settings"));
            },
            [] {
                return std::make_unique<QSettings>(
                        QCoreApplication::organizationName(),
                        QCoreApplication::applicationName() +
                                QStringLiteral(":PythonRuntime"));
            },
            [] {
                return std::make_unique<QSettings>(
                        QCoreApplication::organizationName(),
                        QCoreApplication::applicationName() +
                                QStringLiteral(":PythonRuntime.Editor"));
            },
    };
    return domains;
}

}  // namespace

void ecvPS::registerSettingsGroup(const QString& groupPrefix) {
    if (groupPrefix.isEmpty()) return;
    registeredGroups().insert(groupPrefix);
}

void ecvPS::resetAllRegistered() {
    if (persistentWritesSuppressed()) return;
    QSettings settings;
    const QSet<QString> groups = registeredGroups();
    for (const QString& prefix : groups) {
        settings.remove(prefix);
    }
}

bool ecvPS::persistentWritesSuppressed() {
    return rpcSuppressDepth().load() > 0;
}

void ecvPS::markRpcShutdown() { rpcShutdownFlag().store(true); }

bool ecvPS::rpcShutdownRequested() { return rpcShutdownFlag().load(); }

struct ecvRpcSettingsGuard::Impl {
    struct DomainSnapshot {
        SettingsFactory make;
        QMap<QString, QVariant> values;
    };
    std::vector<DomainSnapshot> snapshots;
    bool owner = false;
};

ecvRpcSettingsGuard::ecvRpcSettingsGuard()
    : m_impl(std::make_unique<Impl>()) {
    // Nested guards (an RPC handler that re-enters the dispatcher) only bump
    // the suppression depth: the outermost guard restores the pre-RPC state.
    const bool outermost = rpcSuppressDepth().fetch_add(1) == 0;
    if (!outermost) return;
    m_impl->owner = true;
    try {
        for (const SettingsFactory& make : rpcSettingsDomains()) {
            Impl::DomainSnapshot snapshot;
            snapshot.make = make;
            const std::unique_ptr<QSettings> settings = make();
            const QStringList keys = settings->allKeys();
            for (const QString& key : keys) {
                snapshot.values.insert(key, settings->value(key));
            }
            m_impl->snapshots.push_back(std::move(snapshot));
        }
    } catch (...) {
        m_impl->snapshots.clear();
        m_impl->owner = false;
        rpcSuppressDepth().fetch_sub(1);
        throw;
    }
}

ecvRpcSettingsGuard::~ecvRpcSettingsGuard() {
    if (!m_impl || !m_impl->owner) {
        rpcSuppressDepth().fetch_sub(1);
        return;
    }
    // Keep writes suppressed while restoring the changed domains.
    for (const Impl::DomainSnapshot& snapshot : m_impl->snapshots) {
        const std::unique_ptr<QSettings> settings = snapshot.make();
        bool changed = false;
        // Remove keys added during the RPC call.
        const QStringList keys = settings->allKeys();
        for (const QString& key : keys) {
            if (!snapshot.values.contains(key)) {
                settings->remove(key);
                changed = true;
            }
        }
        // Restore changed or removed keys.
        for (auto it = snapshot.values.constBegin();
             it != snapshot.values.constEnd(); ++it) {
            if (!settings->contains(it.key()) ||
                settings->value(it.key()) != it.value()) {
                settings->setValue(it.key(), it.value());
                changed = true;
            }
        }
        // Writing/syncing an untouched QSettings domain costs 10-40 ms per
        // domain (cfprefsd round-trip on macOS); read-only RPC requests must
        // not pay that. Only a domain that actually changed is persisted.
        if (changed) settings->sync();
    }
    rpcSuppressDepth().fetch_sub(1);
}
