// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "Shortcuts/ecvKeySequences.h"

#include "Shortcuts/ecvModalShortcut.h"

// app
#include <CVLog.h>

#include <QAction>
#include <QActionEvent>
#include <QApplication>
#include <QEvent>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeySequence>
#include <QMap>
#include <QPointer>
#include <QScopedValueRollback>
#include <QSet>
#include <QSettings>
#include <QShortcut>
#include <QSignalBlocker>
#include <algorithm>

namespace {

/**
 * @brief Internal structure to hold all shortcuts registered for a key
 * sequence.
 */
struct Shortcuts {
    /// All shortcuts (siblings) that share the same key sequence
    QSet<ecvModalShortcut*> Siblings;
};

/**
 * @brief Global dictionary mapping key sequences to their shortcuts.
 */
struct Dictionary {
    QMap<QKeySequence, Shortcuts> Data;
};

/// Global instance
Dictionary g_keys;

// Qt owns key-event matching (including chords and platform modifiers). The
// registry only compares potential contexts at configuration time.
QList<QWidget*> shortcutWidgets(const QAction* action) {
    QList<QWidget*> result;
#if QT_VERSION >= QT_VERSION_CHECK(6, 0, 0)
    for (QObject* object : action->associatedObjects()) {
        if (auto* widget = qobject_cast<QWidget*>(object))
            result.append(widget);
    }
#else
    result = action->associatedWidgets();
#endif
    return result;
}

QWidget* shortcutWindow(QWidget* widget) {
    // Menus are popup windows, but their actions belong to the owning window.
    while (widget && widget->windowType() == Qt::Popup &&
           widget->parentWidget())
        widget = widget->parentWidget();
    return widget ? widget->window() : nullptr;
}

bool contextsOverlap(const QList<QWidget*>& a,
                     Qt::ShortcutContext ac,
                     const QList<QWidget*>& b,
                     Qt::ShortcutContext bc) {
    // An unassociated action has no executable Qt shortcut.
    if (a.isEmpty() || b.isEmpty()) return false;
    if (ac == Qt::ApplicationShortcut || bc == Qt::ApplicationShortcut)
        return true;
    for (QWidget* aw : a) {
        for (QWidget* bw : b) {
            if (shortcutWindow(aw) != shortcutWindow(bw)) continue;
            if (ac == Qt::WindowShortcut || bc == Qt::WindowShortcut)
                return true;
            if (aw == bw ||
                (ac == Qt::WidgetWithChildrenShortcut &&
                 aw->isAncestorOf(bw)) ||
                (bc == Qt::WidgetWithChildrenShortcut && bw->isAncestorOf(aw)))
                return true;
        }
    }
    return false;
}

// Broad owners remain available outside a narrower owner's actual focus scope.
bool inactiveAgainst(const QList<QWidget*>& widgets,
                     Qt::ShortcutContext context,
                     Qt::ShortcutContext competingContext) {
    if (context == Qt::ApplicationShortcut ||
        (context == Qt::WindowShortcut &&
         competingContext != Qt::ApplicationShortcut))
        return false;
    auto* focus = QApplication::focusWidget();
    for (auto* widget : widgets)
        if (widget && focus &&
            (widget == focus ||
             (context == Qt::WindowShortcut &&
              shortcutWindow(widget) == shortcutWindow(focus)) ||
             (context == Qt::WidgetWithChildrenShortcut &&
              widget->isAncestorOf(focus))))
            return false;
    return true;
}

bool contextsOverlap(const QAction* first, const QAction* second) {
    return contextsOverlap(shortcutWidgets(first), first->shortcutContext(),
                           shortcutWidgets(second), second->shortcutContext());
}

}  // namespace

bool ecvKeySequences::sequencesOverlap(const QKeySequence& a,
                                       const QKeySequence& b) {
    return a.matches(b) != QKeySequence::NoMatch ||
           b.matches(a) != QKeySequence::NoMatch;
}

bool ecvKeySequences::isValidSequence(const QKeySequence& sequence) {
    if (sequence.isEmpty()) return false;
    for (int i = 0; i < sequence.count(); ++i) {
#if QT_VERSION >= QT_VERSION_CHECK(6, 0, 0)
        const int key = sequence[i].key();
#else
        const int key = sequence[i] & ~int(Qt::KeyboardModifierMask);
#endif
        if (key == 0 || key == Qt::Key_unknown ||
            (key >= Qt::Key_Shift && key <= Qt::Key_Meta) ||
            key == Qt::Key_AltGr)
            return false;
    }
    return true;
}

namespace {
QByteArray encodeBindingFile(const ecvKeySequences::Bindings& bindings,
                             QJsonDocument::JsonFormat format) {
    QJsonObject object;
    for (auto it = bindings.constBegin(); it != bindings.constEnd(); ++it) {
        QJsonArray keys;
        for (const auto& sequence : it.value())
            keys.append(sequence.toString(QKeySequence::PortableText));
        object.insert(it.key(), keys);
    }
    QJsonObject root;
    root.insert("version", 2);
    root.insert("bindings", object);
    return QJsonDocument(root).toJson(format);
}

bool decodeBindingFile(const QByteArray& data,
                       ecvKeySequences::Bindings& bindings,
                       bool allowLegacy,
                       bool& legacy,
                       QStringList* errors) {
    QJsonParseError parseError;
    const auto document = QJsonDocument::fromJson(data, &parseError);
    auto object = document.object();
    legacy = !object.contains("version");
    QStringList problems;
    if (parseError.error != QJsonParseError::NoError || !document.isObject() ||
        (legacy && !allowLegacy) ||
        (!legacy && (object.value("version").toDouble(-1) != 2.0 ||
                     !object.value("bindings").isObject()))) {
        if (errors)
            *errors = QStringList{
                    QObject::tr("Invalid shortcut configuration format.")};
        return false;
    }
    if (legacy) {
        if (object.contains("__vtk__")) {
            const auto vtkValue = object.take("__vtk__");
            if (!vtkValue.isObject()) {
                if (errors)
                    *errors = QStringList{
                            QObject::tr("Invalid legacy VTK bindings.")};
                return false;
            }
            const auto vtk = vtkValue.toObject();
            for (auto it = vtk.constBegin(); it != vtk.constEnd(); ++it) {
                if (object.contains(it.key()))
                    problems.append(
                            QObject::tr("Duplicate command: %1").arg(it.key()));
                object.insert(it.key(), it.value());
            }
        }
    } else
        object = object.value("bindings").toObject();
    for (auto it = object.constBegin(); it != object.constEnd(); ++it) {
        QJsonArray values;
        if (!legacy && it.value().isArray())
            values = it.value().toArray();
        else if (legacy && it.value().isString()) {
            if (!it.value().toString().isEmpty()) values.append(it.value());
        } else {
            problems.append(QObject::tr("Invalid binding: %1").arg(it.key()));
            continue;
        }
        if (it.key().isEmpty())
            problems.append(QObject::tr("Empty shortcut command ID."));
        QList<QKeySequence> keys;
        for (const auto& value : values) {
            const QKeySequence sequence(value.toString(),
                                        QKeySequence::PortableText);
            if (!value.isString() ||
                !ecvKeySequences::isValidSequence(sequence))
                problems.append(
                        QObject::tr("Invalid binding: %1").arg(it.key()));
            else
                keys.append(sequence);
        }
        bindings[it.key()] = keys;
    }
    if (errors) *errors = problems;
    return problems.isEmpty();
}

int pluginContextRank(const QAction* action) {
    if (action->property("shortcutPluginId").toString().isEmpty()) return 0;
    switch (action->shortcutContext()) {
        case Qt::WidgetShortcut:
            return 3;
        case Qt::WidgetWithChildrenShortcut:
            return 2;
        case Qt::WindowShortcut:
            return 1;
        default:
            return 0;
    }
}

bool pluginContextShadows(const QAction* narrow, const QAction* broad) {
    const QString owner = narrow->property("shortcutPluginId").toString();
    return !owner.isEmpty() &&
           owner == broad->property("shortcutPluginId").toString() &&
           pluginContextRank(narrow) >= 2 && pluginContextRank(broad) <= 1;
}

// Stable plugin identity groups its scopes. Narrow editor commands precede
// workspace commands; inactive scopes never participate in runtime exclusion.
QList<QPair<QString, QPointer<QAction>>> commandListeners(
        const QMap<QString, ecvKeySequences::Command>& commands) {
    struct Entry {
        QString group;
        int rank;
        QString id;
        QAction* action;
    };
    QList<Entry> entries;
    for (const auto& command : commands)
        for (const auto& action : command.actions)
            if (action)
                entries.append({command.pluginId.isEmpty()
                                        ? command.id
                                        : "plugin/" + command.pluginId,
                                pluginContextRank(action), command.id,
                                action.data()});
    // Sort keys are computed once per listener, not once per comparison.
    std::stable_sort(entries.begin(), entries.end(),
                     [](const Entry& a, const Entry& b) {
                         if (a.group != b.group) return a.group < b.group;
                         if (a.rank != b.rank) return a.rank > b.rank;
                         return a.id < b.id;
                     });
    QList<QPair<QString, QPointer<QAction>>> listeners;
    listeners.reserve(entries.size());
    for (const auto& entry : entries)
        listeners.append({entry.id, entry.action});
    return listeners;
}

bool commandsOverlap(const ecvKeySequences::Command& a,
                     const ecvKeySequences::Command& b) {
    for (const auto& first : a.actions)
        for (const auto& second : b.actions)
            if (first && second && contextsOverlap(first, second) &&
                !pluginContextShadows(first, second) &&
                !pluginContextShadows(second, first))
                return true;
    return false;
}

// Per-refresh listener snapshot. Widget association, visibility, enablement
// and focus cannot change while a refresh pass runs (rebinding guards
// reentrant refreshes and no events are processed), so the expensive widget
// walks are hoisted out of the pairwise exclusion checks. `keys` mirrors the
// live action shortcuts: it is updated as each listener's effective bindings
// are written, exactly what a later pairwise check reads from the action.
struct ListenerInfo {
    QString id;
    // Guarded: a changed() observer may delete another registered action
    // mid-pass, exactly what the live QPointer reads tolerated before.
    QPointer<QAction> action;
    QList<QWidget*> widgets;
    QList<QWidget*> windows;  // parallel to widgets, popup-resolved
    Qt::ShortcutContext context = Qt::WindowShortcut;
    bool enabled = false;
    bool visible = false;
    bool dispatchable = false;
    bool focusActive = false;
    QList<QKeySequence> keys;
};

// Allocation-free equivalents of contextsOverlap()/inactiveAgainst() over the
// snapshot; the decision logic is identical to the live-widget versions.
bool cachedContextsOverlap(const ListenerInfo& a, const ListenerInfo& b) {
    if (a.widgets.isEmpty() || b.widgets.isEmpty()) return false;
    if (a.context == Qt::ApplicationShortcut ||
        b.context == Qt::ApplicationShortcut)
        return true;
    for (int i = 0; i < a.widgets.size(); ++i) {
        for (int j = 0; j < b.widgets.size(); ++j) {
            if (a.windows[i] != b.windows[j]) continue;
            if (a.context == Qt::WindowShortcut ||
                b.context == Qt::WindowShortcut)
                return true;
            QWidget* aw = a.widgets[i];
            QWidget* bw = b.widgets[j];
            if (aw == bw ||
                (a.context == Qt::WidgetWithChildrenShortcut &&
                 aw->isAncestorOf(bw)) ||
                (b.context == Qt::WidgetWithChildrenShortcut &&
                 bw->isAncestorOf(aw)))
                return true;
        }
    }
    return false;
}

bool cachedInactiveAgainst(const ListenerInfo& listener,
                           Qt::ShortcutContext competingContext) {
    if (listener.context == Qt::ApplicationShortcut ||
        (listener.context == Qt::WindowShortcut &&
         competingContext != Qt::ApplicationShortcut))
        return false;
    return !listener.focusActive;
}

}  // anonymous namespace

//-----------------------------------------------------------------------------
ecvKeySequences& ecvKeySequences::instance() {
    static ecvKeySequences inst(nullptr);
    return inst;
}

//-----------------------------------------------------------------------------
ecvKeySequences::ecvKeySequences(QObject* parent)
    : QObject(parent), m_silence(false) {
    CVLog::PrintVerbose("[ecvKeySequences] Modal shortcut manager initialized");
    if (auto* app = qobject_cast<QApplication*>(QCoreApplication::instance())) {
        app->installEventFilter(this);
        connect(app, &QApplication::focusChanged, this,
                [this](QWidget*, QWidget*) {
                    if (!g_keys.Data.isEmpty() || !m_commands.isEmpty()) {
                        reconcileModalShortcuts();
                        refreshCommandShortcuts();
                    }
                });
    }
}

bool ecvKeySequences::eventFilter(QObject* watched, QEvent* event) {
    // QWidget ownership and QAction associations can change without a binding
    // transaction (dock, fullscreen and plugin lifecycles). Qt still owns key
    // dispatch; reconcile scope and availability before subsequent key events.
    // Only events that can change a registered owner's availability or scope
    // are relevant: reconciling every widget lifecycle event against all
    // commands makes unrelated UI construction quadratic in command count.
    auto* widget = qobject_cast<QWidget*>(watched);
    if (!widget) return QObject::eventFilter(watched, event);
    bool relevant = false;
    switch (event->type()) {
        case QEvent::ActionAdded:
        case QEvent::ActionRemoved: {
            // Association changes can alter scope overlap between owners.
            m_configDirty = true;
            auto* action = static_cast<QActionEvent*>(event)->action();
            relevant =
                    action &&
                    !action->property("shortcutCommandId").toString().isEmpty();
            if (!relevant && action) {
                for (const auto& guarded : m_modalPriority)
                    if (guarded && guarded->m_action == action) {
                        relevant = true;
                        break;
                    }
            }
            break;
        }
        case QEvent::ParentChange:
            // Reparenting changes the window scope and ancestor availability
            // of every descendant owner, and does not propagate to children.
            m_configDirty = true;
            relevant = hostsShortcutOwner(widget);
            if (!relevant) {
                const auto children = widget->children();
                for (auto* child : children) {
                    auto* childWidget = qobject_cast<QWidget*>(child);
                    if (childWidget && hostsShortcutOwnerInTree(childWidget)) {
                        relevant = true;
                        break;
                    }
                }
            }
            break;
        case QEvent::Show:
        case QEvent::Hide:
        case QEvent::EnabledChange:
            // Qt propagates these events to child widgets, so an affected
            // owner receives its own event; only direct owners matter here.
            relevant = hostsShortcutOwner(widget);
            break;
        default:
            break;
    }
    if (relevant) {
        reconcileModalShortcuts();
        refreshCommandShortcuts();
    }
    return QObject::eventFilter(watched, event);
}

bool ecvKeySequences::hostsShortcutOwner(QWidget* widget) const {
    // actions() is a const reference: no allocation on the common empty case.
    const auto& actions = widget->actions();
    for (auto* action : actions)
        if (!action->property("shortcutCommandId").toString().isEmpty())
            return true;
    for (const auto& guarded : m_modalPriority) {
        if (!guarded || !guarded->m_shortcut) continue;
        if (guarded->m_shortcut->parent() == widget) return true;
    }
    return false;
}

bool ecvKeySequences::hostsShortcutOwnerInTree(QWidget* widget) const {
    if (hostsShortcutOwner(widget)) return true;
    const auto children = widget->children();
    for (auto* child : children) {
        auto* childWidget = qobject_cast<QWidget*>(child);
        if (childWidget && hostsShortcutOwnerInTree(childWidget)) return true;
    }
    return false;
}

bool ecvKeySequences::registerCommand(const QString& id,
                                      QAction* action,
                                      const QString& category) {
    if (id.isEmpty() || !action) return false;
    const QString previousId = action->property("shortcutCommandId").toString();
    if (!previousId.isEmpty()) return previousId == id;
    m_configDirty = true;
    // Registration validation may refresh this newly appended instance before
    // its changed() connection is installed. Capture owner text first.
    action->setProperty("shortcutOriginalToolTip", action->toolTip());
    action->setProperty("shortcutOriginalStatusTip", action->statusTip());
    auto it = m_commands.find(id);
    const bool newCommand = it == m_commands.end();
    if (newCommand) {
        Command command;
        command.id = id;
        command.category = category;
        command.pluginId = action->property("shortcutPluginId").toString();
        command.pluginName = action->property("shortcutPluginName").toString();
        command.label = action->text().isEmpty() ? id : action->text();
        command.defaults = action->shortcuts();
        it = m_commands.insert(id, command);
        m_bindings[id] = command.defaults;
    }
    for (const auto& existing : it->actions) {
        if (existing && contextsOverlap(existing, action)) {
            action->setShortcuts({});
            CVLog::Warning(tr("Overlapping instances of shortcut command: %1")
                                   .arg(id));
            return false;
        }
    }
    it->actions.append(action);
    {
        // Factory defaults are executable bindings too: validate even before
        // the first settings restore, not only for late-created commands.
        Bindings candidate = m_bindings;
        // Existing instances always consume the live committed binding. Only
        // a newly loaded command consults a previously unloaded plugin's data.
        if (m_bindingsRestored && newCommand && m_savedBindings.contains(id))
            candidate[id] = m_savedBindings.value(id);
        QStringList errors;
        if (!applyBindings(candidate, &errors, false)) {
            if (newCommand) {
                // Keep the new command editable, but do not introduce an
                // ambiguous dispatcher. Its declared factory key is retained.
                candidate[id] = {};
                if (applyBindings(candidate, nullptr, false)) {
                    CVLog::Warning(
                            tr("Command %1 registered without a shortcut:\n%2")
                                    .arg(id, errors.join("\n")));
                } else {
                    m_commands[id].actions.removeAll(action);
                    m_commands.remove(id);
                    m_bindings.remove(id);
                    action->setShortcuts({});
                    CVLog::Warning(errors.join("\n"));
                    return false;
                }
            } else {
                m_commands[id].actions.removeAll(action);
                action->setShortcuts({});
                CVLog::Warning(errors.join("\n"));
                return false;
            }
        }
    }
    action->setProperty("shortcutCommandId", id);
    connect(action, &QAction::changed, this, [this, action]() {
        // Writes made by our own refresh pass never change context or
        // topology; any other change may, even while refreshes are silenced.
        if (!m_rebindingCommands) m_configDirty = true;
        if (m_rebindingCommands || m_silence) return;
        // External text updates become the base, never our generated suffix.
        if (action->toolTip() !=
            action->property("shortcutRenderedToolTip").toString())
            action->setProperty("shortcutOriginalToolTip", action->toolTip());
        if (action->statusTip() !=
            action->property("shortcutRenderedStatusTip").toString())
            action->setProperty("shortcutOriginalStatusTip",
                                action->statusTip());
        // Context and availability changes reconcile both persistent and modal
        // owners before Qt processes the next key event.
        reconcileModalShortcuts();
        refreshCommandShortcuts();
    });
    connect(action, &QObject::destroyed, this, [this, id]() {
        m_configDirty = true;
        auto& actions = m_commands[id].actions;
        for (int i = actions.size() - 1; i >= 0; --i)
            if (!actions[i]) actions.removeAt(i);
        refreshCommandShortcuts();
        // Action teardown runs inside QWidget::deleteChildren, while the
        // owner's child list is mid-mutation. Notify observers after the
        // teardown unwinds so they never traverse a half-deleted tree;
        // queued events to a dying receiver are dropped by QObject.
        QMetaObject::invokeMethod(
                this, [this]() { emit commandsChanged(); },
                Qt::QueuedConnection);
    });
    refreshCommandShortcuts();
    emit commandsChanged();
    return true;
}

bool ecvKeySequences::registerPluginCommand(const QString& pluginId,
                                            const QString& command,
                                            QAction* action,
                                            const QString& category,
                                            const QString& pluginName) {
    if (!action || pluginId.isEmpty() || command.isEmpty()) return false;
    const auto previousOwner = action->property("shortcutPluginId").toString();
    if (!previousOwner.isEmpty() && previousOwner != pluginId) return false;
    action->setProperty("shortcutPluginId", pluginId);
    const QString name =
            pluginName.isEmpty() ? pluginId.section('.', -1) : pluginName;
    action->setProperty("shortcutPluginName", name);
    QString id = action->property("shortcutCommandId").toString();
    if (id.isEmpty()) id = QStringLiteral("plugin/") + pluginId + "/" + command;
    if (!registerCommand(id, action, category)) return false;
    auto& entry = m_commands[id];
    if (entry.pluginId != pluginId || entry.pluginName != name ||
        entry.category != category) {
        entry.pluginId = pluginId;
        entry.pluginName = name;
        entry.category = category;
        m_configDirty = true;
        emit commandsChanged();
    }
    return true;
}

void ecvKeySequences::refreshCommandShortcuts() {
    if (m_rebindingCommands || m_silence) return;
    bool changed = false;
    {
        QScopedValueRollback<bool> rebinding(m_rebindingCommands, true);
        // Order, stroke buckets and conflicts only depend on configuration
        // and topology; rebuild them when a mutation marked them dirty.
        if (m_configDirty) {
            m_orderedListeners = commandListeners(m_commands);
            m_strokeBuckets.clear();
            m_listenerCache.clear();
            m_listenerCache.reserve(m_orderedListeners.size());
            for (int i = 0; i < m_orderedListeners.size(); ++i) {
                ListenerCache cache;
                cache.configured =
                        m_bindings.value(m_orderedListeners[i].first);
                for (const auto& key : cache.configured)
                    if (!key.isEmpty()) {
                        const QString stroke = QKeySequence(key[0]).toString(
                                QKeySequence::PortableText);
                        cache.strokes.append(stroke);
                        m_strokeBuckets[stroke].append(i);
                    }
                m_listenerCache.append(cache);
            }
        }
        QWidget* focus = QApplication::focusWidget();
        QWidget* focusWindow = focus ? shortcutWindow(focus) : nullptr;
        // Focus and modal suspension feed every listener's exclusion decision;
        // a change in either invalidates all cross-pass skip decisions.
        const bool focusChanged = focus != m_lastFocus;
        m_lastFocus = focus;
        // Modal suspension may have flipped since the previous pass (the
        // reconcile that precedes this refresh) or flip mid-pass through a
        // reentrant changed() observer; both invalidate skip decisions.
        // Enabled-state flips alone are not enough: a modal's suppression
        // eligibility also depends on its owner widget, dispatch context and
        // action availability, which can move without an enable flip
        // (setContextWidget, owner reparent/visibility). Fingerprint the
        // landscape once per pass; modal counts are small.
        quint64 modalFingerprint = 0;
        for (auto it = g_keys.Data.constBegin(); it != g_keys.Data.constEnd();
             ++it) {
            for (const auto* modal : it->Siblings) {
                if (!modal || !modal->isEnabled() || !modal->m_shortcut)
                    continue;
                auto* widget =
                        qobject_cast<QWidget*>(modal->m_shortcut->parent());
                if (!widget || !widget->isVisible() || !widget->isEnabled())
                    continue;
                if (modal->m_action && (!modal->m_action->isEnabled() ||
                                        !modal->m_action->isVisible()))
                    continue;
                modalFingerprint =
                        modalFingerprint * 31 +
                        reinterpret_cast<quintptr>(widget) +
                        static_cast<quint64>(modal->m_shortcut->context()) *
                                104729;
            }
        }
        const bool modalChanged =
                modalFingerprint != m_lastModalFingerprint ||
                m_modalGeneration != m_lastRefreshModalGeneration;
        m_lastModalFingerprint = modalFingerprint;
        const quint64 modalGeneration = m_modalGeneration;
        QList<ListenerInfo> infos;
        infos.reserve(m_orderedListeners.size());
        for (const auto& listener : m_orderedListeners) {
            QAction* action = listener.second;
            if (!action) continue;
            ListenerInfo info;
            info.id = listener.first;
            info.action = action;
            info.context = action->shortcutContext();
            info.enabled = action->isEnabled();
            info.visible = action->isVisible();
            info.widgets = shortcutWidgets(action);
            for (QWidget* widget : info.widgets) {
                info.windows.append(shortcutWindow(widget));
                if (widget && widget->isVisible() && widget->isEnabled())
                    info.dispatchable = true;
                if (widget && focus &&
                    (widget == focus ||
                     (info.context == Qt::WindowShortcut &&
                      shortcutWindow(widget) == focusWindow) ||
                     (info.context == Qt::WidgetWithChildrenShortcut &&
                      widget->isAncestorOf(focus))))
                    info.focusActive = true;
            }
            info.keys = action->shortcuts();
            infos.append(info);
        }
        // Strokes whose earlier suppressors changed availability or keys in
        // this pass; later members must recompute even if themselves unchanged.
        QSet<QString> dirtyStrokes;
        for (int i = 0; i < infos.size(); ++i) {
            ListenerInfo& self = infos[i];
            QAction* action = self.action;
            if (!action) continue;
            ListenerCache& cache = m_listenerCache[i];
            // A listener is unchanged when its own availability and live keys
            // match the previous pass, no earlier same-stroke suppressor
            // changed, and neither focus nor modal suspension moved. Its
            // effective bindings and rendered hints are then provably
            // identical, so suppression and rendering are skipped entirely.
            bool dirty = m_configDirty || focusChanged || modalChanged ||
                         !cache.valid || cache.enabled != self.enabled ||
                         cache.visible != self.visible ||
                         cache.focusActive != self.focusActive ||
                         cache.keys != self.keys;
            if (!dirty)
                for (const auto& stroke : cache.strokes)
                    if (dirtyStrokes.contains(stroke)) {
                        dirty = true;
                        break;
                    }
            if (!dirty && m_modalGeneration != modalGeneration) dirty = true;
            // A skipped listener keeps its previous effective bindings: the
            // configured set may be larger (suspended keys), and later
            // listeners read this mirror as the live suppressor keys.
            auto effective = dirty ? cache.configured : cache.keys;
            if (dirty) {
                // Reparenting may merge previously disjoint scopes. Keep the
                // committed configuration intact and suspend only ambiguous
                // effective keys, using stable command-ID order then instance
                // registration order. Splitting the scopes again restores the
                // keys without a settings write.
                if (!effective.isEmpty()) {
                    // Only listeners sharing a first stroke can overlap a key
                    // (matches() is prefix equality), so the bucket union is a
                    // superset of the possible suppressors; live keys and scope
                    // are still checked per candidate.
                    QList<int> candidates;
                    for (const auto& stroke : cache.strokes) {
                        const auto bucket = m_strokeBuckets.value(stroke);
                        for (int j : bucket)
                            if (j < i) candidates.append(j);
                    }
                    std::sort(candidates.begin(), candidates.end());
                    candidates.erase(
                            std::unique(candidates.begin(), candidates.end()),
                            candidates.end());
                    for (int j : candidates) {
                        const ListenerInfo& earlier = infos[j];
                        if (!earlier.action || !earlier.enabled ||
                            !earlier.visible || earlier.keys.isEmpty() ||
                            !cachedContextsOverlap(earlier, self))
                            continue;
                        if (!earlier.dispatchable) continue;
                        if (cachedInactiveAgainst(earlier, self.context) ||
                            cachedInactiveAgainst(self, earlier.context))
                            continue;
                        // Earlier instances have already been reconciled in
                        // this pass; a suspended key must not suppress another
                        // disjoint instance.
                        for (const auto& key : earlier.keys)
                            for (int k = effective.size() - 1; k >= 0; --k)
                                if (ecvKeySequences::sequencesOverlap(
                                            effective[k], key))
                                    effective.removeAt(k);
                    }
                }
                // Modal owners stay live: a reentrant reconcile during this
                // pass can suspend or restore them between listeners.
                for (auto it = g_keys.Data.constBegin();
                     it != g_keys.Data.constEnd(); ++it) {
                    for (const auto* modal : it->Siblings) {
                        if (!modal || !modal->isEnabled() || !modal->m_shortcut)
                            continue;
                        auto* widget = qobject_cast<QWidget*>(
                                modal->m_shortcut->parent());
                        if (!widget || !widget->isVisible() ||
                            !widget->isEnabled())
                            continue;
                        const auto context = modal->m_shortcut->context();
                        const bool ownsFocus =
                                context == Qt::ApplicationShortcut ||
                                (context == Qt::WindowShortcut && focus &&
                                 shortcutWindow(widget) == focusWindow) ||
                                (context == Qt::WidgetShortcut &&
                                 widget->hasFocus()) ||
                                (context == Qt::WidgetWithChildrenShortcut &&
                                 focus &&
                                 (widget == focus ||
                                  widget->isAncestorOf(focus)));
                        if (!ownsFocus ||
                            !contextsOverlap(self.widgets, self.context,
                                             {widget}, context))
                            continue;
                        for (int k = effective.size() - 1; k >= 0; --k)
                            if (ecvKeySequences::sequencesOverlap(effective[k],
                                                                  it.key()))
                                effective.removeAt(k);
                    }
                }
                changed |= action->shortcuts() != effective;
                action->setShortcuts(effective);
            }
            self.keys = effective;
            // The write above may have deleted this action through a
            // changed() observer; the original pass re-checked the guarded
            // pointer before rendering its hints.
            if (!self.action) {
                // Its suppression disappeared mid-pass; later same-stroke
                // listeners must recompute against the live (null) pointer.
                for (const auto& stroke : cache.strokes)
                    dirtyStrokes.insert(stroke);
                continue;
            }
            if (dirty) {
                // Native-text rendering is only needed for the bound state;
                // the availability states dominate visibility storms.
                QString state;
                if (!action->isEnabled() || !action->isVisible())
                    state = tr("Unavailable");
                else if (cache.configured.isEmpty())
                    state = tr("Unbound");
                else if (effective.isEmpty())
                    state = tr("Suspended");
                else {
                    QStringList keys;
                    for (const auto& key : effective)
                        keys.append(key.toString(QKeySequence::NativeText));
                    state = keys.join("; ");
                }
                changed |=
                        action->property("shortcutRenderedState").toString() !=
                        state;
                action->setProperty("shortcutRenderedState", state);
                auto updateHint = [&](const char* original,
                                      const char* rendered, bool status) {
                    const QString base = action->property(original).toString();
                    const QString hint = base +
                                         (base.isEmpty() ? QString() : "\n") +
                                         tr("Shortcut: %1").arg(state);
                    if (action->property(rendered).toString() == hint) return;
                    action->setProperty(rendered, hint);
                    if (status)
                        action->setStatusTip(hint);
                    else
                        action->setToolTip(hint);
                };
                updateHint("shortcutOriginalToolTip", "shortcutRenderedToolTip",
                           false);
                updateHint("shortcutOriginalStatusTip",
                           "shortcutRenderedStatusTip", true);
            }
            // Record this pass's outcome for the next skip decision, and flag
            // strokes whose suppressor state moved for later listeners.
            if (cache.enabled != self.enabled ||
                cache.visible != self.visible ||
                cache.dispatchable != self.dispatchable ||
                cache.focusActive != self.focusActive ||
                cache.keys != effective)
                for (const auto& stroke : cache.strokes)
                    dirtyStrokes.insert(stroke);
            cache.valid = true;
            cache.enabled = self.enabled;
            cache.visible = self.visible;
            cache.dispatchable = self.dispatchable;
            cache.focusActive = self.focusActive;
            cache.keys = effective;
        }
        // Record the pass-start generation: a mid-pass bump must force the
        // next pass to recompute listeners reconciled before the bump.
        m_lastRefreshModalGeneration = modalGeneration;
    }
    if (m_configDirty) {
        QStringList conflictsNow;
        for (const auto& conflict : conflicts(m_bindings))
            conflictsNow.append(
                    conflict.first + "\n" + conflict.second + "\n" +
                    conflict.sequence.toString(QKeySequence::PortableText));
        changed |= conflictsNow != m_runtimeConflicts;
        m_runtimeConflicts = conflictsNow;
        m_configDirty = false;
    }
    if (changed) emit commandsChanged();
}

void ecvKeySequences::reconcileModalShortcuts(ecvModalShortcut* preferred) {
    if (m_silence) return;
    QScopedValueRollback<bool> silence(m_silence, true);
    if (preferred) {
        m_modalPriority.removeAll(preferred);
        m_modalPriority.prepend(preferred);
    }
    m_modalPriority.removeAll(nullptr);
    const auto ordered = m_modalPriority;
    QList<ecvModalShortcut*> accepted;
    for (const auto& guarded : ordered) {
        auto* candidate = guarded.data();
        if (!candidate || !candidate->isRequestedEnabled() ||
            !candidate->m_shortcut)
            continue;
        auto* owner = qobject_cast<QWidget*>(candidate->m_shortcut->parent());
        if (!owner || !owner->isEnabled() || !owner->isVisible() ||
            (candidate->m_action && (!candidate->m_action->isEnabled() ||
                                     !candidate->m_action->isVisible())))
            continue;
        bool conflict = false;
        for (auto* winner : accepted) {
            if (!sequencesOverlap(candidate->keySequence(),
                                  winner->keySequence()))
                continue;
            auto* other = qobject_cast<QWidget*>(winner->m_shortcut->parent());
            if (inactiveAgainst({owner}, candidate->m_shortcut->context(),
                                winner->m_shortcut->context()) ||
                inactiveAgainst({other}, winner->m_shortcut->context(),
                                candidate->m_shortcut->context()))
                continue;
            if (contextsOverlap({owner}, candidate->m_shortcut->context(),
                                {other}, winner->m_shortcut->context())) {
                conflict = true;
                break;
            }
        }
        if (!conflict) accepted.append(candidate);
    }
    // Retain owner intent and activation order through suspension and scope
    // changes. Disable displaced listeners before enabling their replacements.
    QList<bool> wasEnabled;
    wasEnabled.reserve(ordered.size());
    for (const auto& sibling : ordered)
        wasEnabled.append(sibling && sibling->isEnabled());
    for (const auto& sibling : ordered)
        if (sibling && !accepted.contains(sibling)) sibling->setSuspended(true);
    for (const auto& sibling : ordered)
        if (sibling && accepted.contains(sibling)) sibling->setSuspended(false);
    // A refresh pass in progress uses this to detect that modal suppression
    // moved under it (a changed() observer can reconcile reentrantly).
    for (int i = 0; i < ordered.size(); ++i)
        if (ordered[i] && wasEnabled[i] != ordered[i]->isEnabled()) {
            ++m_modalGeneration;
            break;
        }
}

QList<ecvKeySequences::Command> ecvKeySequences::commands() const {
    return m_commands.values();
}

QList<QKeySequence> ecvKeySequences::effectiveBindings(
        const QString& id) const {
    QList<QKeySequence> result;
    const auto it = m_commands.constFind(id);
    if (it == m_commands.constEnd()) return result;
    for (const auto& action : it->actions) {
        if (!action || !action->isEnabled() || !action->isVisible()) continue;
        for (const auto& sequence : action->shortcuts())
            if (!result.contains(sequence)) result.append(sequence);
    }
    return result;
}

ecvKeySequences::Bindings ecvKeySequences::defaultBindings() const {
    Bindings result;
    for (const auto& command : m_commands)
        result[command.id] = command.defaults;
    return result;
}

QList<ecvKeySequences::Conflict> ecvKeySequences::conflicts(
        const Bindings& candidate) const {
    struct Entry {
        QString id;
        QKeySequence sequence;
    };
    // Only sequences with the same first stroke can conflict. This runs on
    // configuration changes, not on the key-event/rendering hot path.
    QMap<QString, QList<Entry>> buckets;
    QList<Conflict> result;
    for (auto it = candidate.constBegin(); it != candidate.constEnd(); ++it) {
        if (!m_commands.contains(it.key())) continue;
        for (const auto& sequence : it.value()) {
            if (sequence.isEmpty()) continue;
            auto& bucket =
                    buckets[QKeySequence(sequence[0])
                                    .toString(QKeySequence::PortableText)];
            for (const auto& previous : bucket) {
                if (!ecvKeySequences::sequencesOverlap(sequence,
                                                       previous.sequence))
                    continue;
                if (commandsOverlap(m_commands.value(previous.id),
                                    m_commands.value(it.key())))
                    result.append({previous.id, it.key(), sequence});
            }
            bucket.append({it.key(), sequence});
        }
    }
    return result;
}

bool ecvKeySequences::applyBindings(const Bindings& candidate,
                                    QStringList* errors,
                                    bool persist) {
    if (m_rebindingCommands) {
        if (errors)
            *errors = QStringList{tr("Shortcut bindings are being updated.")};
        return false;
    }
    QStringList problems;
    for (const auto& id : m_commands.keys()) {
        if (!candidate.contains(id))
            problems.append(tr("Missing shortcut command: %1").arg(id));
    }
    for (auto it = candidate.constBegin(); it != candidate.constEnd(); ++it) {
        if (!m_commands.contains(it.key()))
            problems.append(tr("Unknown shortcut command: %1").arg(it.key()));
        for (const auto& sequence : it.value()) {
            if (!ecvKeySequences::isValidSequence(sequence))
                problems.append(
                        tr("Invalid binding in command: %1").arg(it.key()));
        }
    }
    for (const auto& conflict : conflicts(candidate))
        problems.append(tr("Shortcut conflict: %1 / %2 (%3)")
                                .arg(conflict.first, conflict.second,
                                     conflict.sequence.toString()));
    if (!problems.isEmpty()) {
        if (errors) *errors = problems;
        return false;
    }

    if (persist) {
        // One versioned value is the commit record; unknown plugin commands
        // retained from an earlier session survive while the plugin is
        // unloaded.
        Bindings saved = m_savedBindings;
        for (auto it = candidate.constBegin(); it != candidate.constEnd(); ++it)
            saved[it.key()] = it.value();
        QSettings settings;
        const QString key = QStringLiteral("Shortcuts/commands-v2");
        const bool hadPrevious = settings.contains(key);
        const QVariant previous = settings.value(key);
        settings.setValue(key,
                          encodeBindingFile(saved, QJsonDocument::Compact));
        settings.sync();
        if (settings.status() != QSettings::NoError) {
            // QSettings caches pending writes across instances. Revert that
            // cache as well, so a failed save cannot leak into a later restore.
            if (hadPrevious)
                settings.setValue(key, previous);
            else
                settings.remove(key);
            settings.sync();
            if (errors)
                *errors =
                        QStringList{tr("Cannot save shortcut settings; live "
                                       "bindings were not changed.")};
            return false;
        }
        m_savedBindings = saved;
    }
    m_bindings = candidate;
    m_configDirty = true;
    {
        // A transaction has one public notification, including effective scope
        // changes. Runtime-only refreshes still notify independently.
        QSignalBlocker blocker(this);
        refreshCommandShortcuts();
    }
    emit commandsChanged();
    if (errors) errors->clear();
    return true;
}

QByteArray ecvKeySequences::exportBindings() const {
    Bindings profile = m_savedBindings;
    for (auto it = m_bindings.constBegin(); it != m_bindings.constEnd(); ++it)
        profile[it.key()] = it.value();
    return encodeBindingFile(profile, QJsonDocument::Indented);
}

bool ecvKeySequences::importBindings(const QByteArray& data,
                                     QStringList* errors,
                                     QStringList* unavailable) {
    if (unavailable) unavailable->clear();
    Bindings imported;
    bool legacy = false;
    if (!decodeBindingFile(data, imported, true, legacy, errors)) return false;
    Bindings candidate = m_bindings;
    Bindings saved = m_savedBindings;
    QStringList problems, missing;
    QSet<QString> resolved;
    for (auto it = imported.constBegin(); it != imported.constEnd(); ++it) {
        QString id = it.key();
        if (legacy && !m_commands.contains(id)) {
            QSet<QString> matches;
            for (const auto& command : m_commands) {
                QStringList aliases{command.label};
                for (const auto& action : command.actions)
                    if (action)
                        aliases << action->objectName() << action->text();
                for (auto alias : aliases) {
                    if (alias == id || alias.remove('&') == id)
                        matches.insert(command.id);
                }
            }
            if (matches.size() != 1) {
                problems.append(
                        tr("Unknown or ambiguous legacy command: %1").arg(id));
                continue;
            }
            id = *matches.constBegin();
        }
        if (resolved.contains(id)) {
            problems.append(tr("Duplicate shortcut command: %1").arg(id));
            continue;
        }
        resolved.insert(id);
        if (m_commands.contains(id))
            candidate[id] = it.value();
        else {
            // A versioned plugin/window profile may arrive before its owner.
            // Retain it explicitly, but never execute or claim it is validated
            // against a context until registerCommand() admits that owner.
            saved[id] = it.value();
            missing.append(id);
        }
    }
    if (!problems.isEmpty()) {
        if (errors) *errors = problems;
        return false;
    }
    const Bindings previousSaved = m_savedBindings;
    m_savedBindings = saved;
    if (!applyBindings(candidate, errors)) {
        m_savedBindings = previousSaved;
        return false;
    }
    m_bindingsRestored = true;
    if (unavailable) *unavailable = missing;
    return true;
}

bool ecvKeySequences::migrateLegacyBindings(
        const QString& group,
        const QMap<QString, QString>& commandIds,
        QStringList* errors) {
    if (!m_bindingsRestored && !restoreBindings(errors)) return false;
    QSettings settings;
    settings.beginGroup(group);
    QJsonObject imported;
    for (auto it = commandIds.constBegin(); it != commandIds.constEnd(); ++it) {
        if (m_savedBindings.contains(it.value()) ||
            !settings.contains(it.key()))
            continue;
        const auto value = settings.value(it.key());
        if (value.type() != QVariant::String &&
            value.type() != QVariant::StringList) {
            if (errors)
                *errors = QStringList{
                        tr("Invalid legacy plugin shortcut: %1").arg(it.key())};
            return false;
        }
        const QStringList keys = value.type() == QVariant::StringList
                                         ? value.toStringList()
                                         : QStringList{value.toString()};
        QJsonArray array;
        for (const auto& key : keys)
            if (!key.isEmpty()) array.append(key);
        if (imported.contains(it.value()) &&
            imported.value(it.value()).toArray() != array) {
            if (errors)
                *errors = QStringList{
                        tr("Conflicting legacy aliases for command: %1")
                                .arg(it.value())};
            return false;
        }
        imported[it.value()] = array;
    }
    settings.endGroup();
    if (settings.status() != QSettings::NoError) {
        if (errors)
            *errors = QStringList{
                    tr("Cannot read legacy plugin shortcut settings.")};
        return false;
    }
    if (imported.isEmpty()) {
        if (errors) errors->clear();
        return true;
    }
    return importBindings(
            QJsonDocument(QJsonObject{{"version", 2}, {"bindings", imported}})
                    .toJson(),
            errors);
}

bool ecvKeySequences::restoreBindings(QStringList* errors) {
    QSettings settings;
    Bindings candidate = m_bindings;
    Bindings saved;
    if (settings.contains("Shortcuts/commands-v2")) {
        bool legacy = false;
        if (!decodeBindingFile(
                    settings.value("Shortcuts/commands-v2").toByteArray(),
                    saved, false, legacy, errors))
            return false;
    } else {
        // Read legacy keys once, but never use translated labels as new IDs.
        for (const auto& command : m_commands) {
            const QString group = command.id.startsWith("vtk_")
                                          ? "VtkShortcuts/"
                                          : "Shortcuts/";
            QStringList keys{group + command.id};
            for (const auto& action : command.actions) {
                if (!action) continue;
                if (!action->objectName().isEmpty())
                    keys.append(group + action->objectName());
                QString label = action->text();
                label.remove('&');
                keys.append(group + label);
                keys.append(group + action->text());
                break;
            }
            for (const auto& key : keys) {
                if (!settings.contains(key)) continue;
                const auto sequence = settings.value(key).value<QKeySequence>();
                saved[command.id] = sequence.isEmpty()
                                            ? QList<QKeySequence>()
                                            : QList<QKeySequence>{sequence};
                break;
            }
        }
    }
    for (auto it = saved.constBegin(); it != saved.constEnd(); ++it)
        if (candidate.contains(it.key())) candidate[it.key()] = it.value();
    if (!applyBindings(candidate, errors, false)) return false;
    m_savedBindings = saved;
    m_bindingsRestored = true;
    return true;
}

//-----------------------------------------------------------------------------
ecvModalShortcut* ecvKeySequences::active(
        const QKeySequence& keySequence) const {
    ecvModalShortcut* active = nullptr;
    QMap<QKeySequence, Shortcuts>::iterator iter =
            g_keys.Data.find(keySequence);
    if (iter == g_keys.Data.end()) {
        return active;
    }

    for (auto& sibling : iter->Siblings) {
        if (sibling && sibling->isEnabled()) {
            if (!active) active = sibling;
        }
    }
    return active;
}

//-----------------------------------------------------------------------------
ecvModalShortcut* ecvKeySequences::addModalShortcut(
        const QKeySequence& keySequence,
        QAction* action,
        QWidget* parent,
        Qt::ShortcutContext context) {
    if (keySequence.isEmpty()) {
        CVLog::Warning(
                "[ecvKeySequences] Attempted to register empty key sequence");
        return nullptr;
    }

    // Create the modal shortcut
    auto shortcut = new ecvModalShortcut(keySequence, action, parent);

    // Add to siblings list
    auto& keyData = g_keys.Data[keySequence];
    keyData.Siblings.insert(shortcut);

    // Initially disable (will be enabled below)
    shortcut->setEnabled(false);
    shortcut->setContextWidget(parent, context);

    m_modalPriority.prepend(shortcut);
    // A new suppressor exists even when no existing owner was displaced;
    // refresh passes must not skip listeners it may suppress.
    ++m_modalGeneration;
    connect(shortcut, &ecvModalShortcut::ownershipChanged, this,
            [this, shortcut](bool claimPriority) {
                if (m_silence) return;
                reconcileModalShortcuts(claimPriority ? shortcut : nullptr);
                refreshCommandShortcuts();
            });
    connect(shortcut, &ecvModalShortcut::unregister, this,
            &ecvKeySequences::removeModalShortcut);
    if (action)
        connect(action, &QAction::changed, shortcut, [this]() {
            reconcileModalShortcuts();
            refreshCommandShortcuts();
        });

    // Claim priority over overlapping, currently executable temporary owners.
    shortcut->setEnabled(true);

    CVLog::PrintVerbose(
            QString("[ecvKeySequences] Registered modal shortcut: %1 (ID: %2)")
                    .arg(keySequence.toString())
                    .arg(shortcut->objectName().isEmpty()
                                 ? "unnamed"
                                 : shortcut->objectName()));

    return shortcut;
}

//-----------------------------------------------------------------------------
void ecvKeySequences::reorder(ecvModalShortcut* target) {
    if (target && target->isRequestedEnabled()) {
        reconcileModalShortcuts(target);
        refreshCommandShortcuts();
    }
}

//-----------------------------------------------------------------------------
void ecvKeySequences::dumpShortcuts(const QKeySequence& keySequence) const {
    QMap<QKeySequence, Shortcuts>::iterator iter =
            g_keys.Data.find(keySequence);
    if (iter == g_keys.Data.end()) {
        CVLog::Print(
                QString("[ecvKeySequences] No shortcuts registered for: %1")
                        .arg(keySequence.toString()));
        return;
    }

    CVLog::PrintVerbose(QString("[ecvKeySequences] Shortcuts for %1:")
                                .arg(keySequence.toString()));
    for (auto& sibling : iter->Siblings) {
        if (sibling) {
            CVLog::PrintVerbose(QString("  - %1: %2")
                                        .arg(sibling->objectName().isEmpty()
                                                     ? "unnamed"
                                                     : sibling->objectName())
                                        .arg(sibling->isEnabled()
                                                     ? "enabled"
                                                     : "disabled"));
        }
    }
}

//-----------------------------------------------------------------------------
QMap<QString, QStringList> ecvKeySequences::allRegisteredSequences() const {
    QMap<QString, QStringList> result;
    for (auto it = g_keys.Data.constBegin(); it != g_keys.Data.constEnd();
         ++it) {
        QStringList names;
        for (auto* sibling : it.value().Siblings) {
            if (!sibling) continue;
            QString name;
            if (sibling->parent()) {
                auto* widget = qobject_cast<QWidget*>(sibling->parent());
                if (widget && !widget->objectName().isEmpty())
                    name = widget->objectName();
            }
            if (name.isEmpty()) name = sibling->objectName();
            if (name.isEmpty()) name = QStringLiteral("modal");
            names.append(name);
        }
        result[it.key().toString()] = names;
    }
    return result;
}

//-----------------------------------------------------------------------------
void ecvKeySequences::removeModalShortcut() {
    auto* shortcut = qobject_cast<ecvModalShortcut*>(this->sender());
    if (!shortcut) {
        return;
    }

    QMap<QKeySequence, Shortcuts>::iterator iter =
            g_keys.Data.find(shortcut->keySequence());
    if (iter == g_keys.Data.end()) {
        return;
    }

    // Remove the shortcut from the key sequence list
    iter->Siblings.remove(shortcut);
    m_modalPriority.removeAll(shortcut);
    QObject::disconnect(shortcut);
    // The suppressor set changed without a suspension flip; refresh passes
    // must not skip listeners this modal used to suppress.
    ++m_modalGeneration;

    CVLog::PrintVerbose(
            QString("[ecvKeySequences] Unregistered modal shortcut: %1")
                    .arg(shortcut->keySequence().toString()));

    // If no more siblings, remove the key sequence entry
    if (iter->Siblings.empty()) {
        g_keys.Data.erase(iter);
    }
    reconcileModalShortcuts();
    refreshCommandShortcuts();
}
