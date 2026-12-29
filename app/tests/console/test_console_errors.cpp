// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QApplication>
#include <QFontInfo>
#include <QFontMetrics>
#include <QListWidgetItem>
#include <QMessageBox>
#include <QTimer>
#include <QWidget>
#include <thread>

#include "ecvConsole.h"

namespace {

class ConsoleErrors : public testing::Test {
protected:
    void SetUp() override {
        ASSERT_EQ(ecvConsole::TheInstance(false), nullptr);
        // No text widget: do not install a Qt handler or touch user
        // log/settings.
        ecvConsole::Init(nullptr, &parent);
    }

    void TearDown() override { ecvConsole::ReleaseInstance(false); }

    QWidget parent;
};

TEST_F(ConsoleErrors, MainThreadErrorKeepsSynchronousModalDialog) {
    const QString message = QStringLiteral("Console error contract \u2026");
    bool returned = false;
    bool observed = false;
    QTimer observer;
    QObject::connect(&observer, &QTimer::timeout, &parent, [&] {
        for (auto* widget : QApplication::topLevelWidgets()) {
            auto* dialog = qobject_cast<QMessageBox*>(widget);
            if (!dialog || !dialog->isVisible()) continue;
            observed = true;
            EXPECT_FALSE(returned);
            EXPECT_TRUE(dialog->isModal());
            EXPECT_EQ(dialog->parentWidget(), &parent);
#ifndef Q_OS_MACOS
            // macOS renders QMessageBox as a native alert without a window
            // title, so the "Error" caption is not observable there.
            EXPECT_EQ(dialog->windowTitle(), QStringLiteral("Error"));
#endif
            EXPECT_EQ(dialog->text(), message);
            EXPECT_EQ(dialog->icon(), QMessageBox::Warning);
            dialog->done(QMessageBox::Ok);
        }
    });
    observer.start(1);
    EXPECT_FALSE(CVLog::Error(message));
    returned = true;
    observer.stop();
    EXPECT_TRUE(observed);
}

TEST_F(ConsoleErrors, WorkerErrorDoesNotOpenGuiDialog) {
    bool result = true;
    std::thread worker([&] {
        result = CVLog::Error(QStringLiteral("Worker error contract"));
    });
    worker.join();
    EXPECT_FALSE(result);
    QApplication::processEvents();
    for (auto* widget : QApplication::topLevelWidgets()) {
        EXPECT_EQ(qobject_cast<QMessageBox*>(widget), nullptr);
    }
}

TEST_F(ConsoleErrors, WarningDoesNotBecomeModal) {
    bool observed = false;
    QTimer observer;
    QObject::connect(&observer, &QTimer::timeout, &parent, [&] {
        for (auto* widget : QApplication::topLevelWidgets()) {
            if (auto* dialog = qobject_cast<QMessageBox*>(widget)) {
                observed = true;
                dialog->reject();
            }
        }
    });
    observer.start(1);
    EXPECT_FALSE(CVLog::Warning(QStringLiteral("Nonmodal warning contract")));
    QApplication::processEvents();
    observer.stop();
    EXPECT_FALSE(observed);
}

// MultiViewRecon evaluation tables rely on the console's fixed font giving
// every glyph inside aligned columns the same advance. `✓` (U+2713) is
// intentionally absent here: it only closes the LoopMap K_stop row.
TEST_F(ConsoleErrors, FixedFontKeepsEvaluationColumnsAligned) {
    ecvCustomQListWidget consoleList;
    const QFont fixed = consoleList.font();
    EXPECT_TRUE(QFontInfo(fixed).fixedPitch())
            << QFontInfo(fixed).family().toStdString();
    const QFontMetrics fm(fixed);
    const qreal advance = fm.horizontalAdvance(QLatin1Char('M'));
    ASSERT_GT(advance, 0.0);
    for (uint cp : {0x03b4u, 0x00b2u, 0x00b3u, 0x03c4u, 0x2500u, 0x2550u,
                    0x2014u, 0x2191u, 0x2193u}) {
        const qreal width = fm.horizontalAdvance(QString(QChar(cp)));
        EXPECT_NEAR(width, advance, 0.51)
                << "U+" << QString::number(cp, 16).toStdString()
                << " advance differs from ASCII";
    }

    // Prefixes up to the meaning column (38 characters) and the value column
    // end (36 characters) must have identical rendered width for every metric
    // row, so the numeric column stays right-aligned on screen.
    const auto metricRow = [](const QString& label, const QString& value,
                              const QString& meaning) -> QString {
        QString row;
        row.reserve(38 + meaning.size());
        row += QStringLiteral("  ");
        row += label.leftJustified(22, QLatin1Char(' '));
        row += value.rightJustified(12, QLatin1Char(' '));
        row += QStringLiteral("  ");
        row += meaning;
        return row;
    };
    QStringList rows;
    rows << metricRow(QString::fromUtf8("AbsRel \u2193"),
                      QStringLiteral("0.007153"),
                      QStringLiteral("mean |pred-gt|/gt (lower is better)"));
    rows << metricRow(QString::fromUtf8("\u03b4<1.25\u00b2 \u2191"),
                      QStringLiteral("0.9986"),
                      QStringLiteral("fraction max(g/p,p/g) < 1.5625"));
    rows << metricRow(QString::fromUtf8("F-Score@\u03c4 \u2191"),
                      QStringLiteral("0.9807"),
                      QStringLiteral("0.5*(inlier_gt + inlier_pred), "
                                     "\u03c4=0.05 norm"));
    rows << metricRow(QString::fromUtf8("Normal Consistency \u2191"),
                      QStringLiteral("0.9624"),
                      QStringLiteral("mean |cos(n_gt, n_pred)|"));
    const qreal prefixWidth = fm.horizontalAdvance(rows.front().left(38));
    const qreal labelWidth = fm.horizontalAdvance(rows.front().left(24));
    for (const QString& row : rows) {
        ASSERT_GT(row.size(), 38) << row.toStdString();
        EXPECT_EQ(row.mid(36, 2), QStringLiteral("  ")) << row.toStdString();
        EXPECT_NEAR(fm.horizontalAdvance(row.left(38)), prefixWidth, 0.51)
                << row.toStdString();
        EXPECT_NEAR(fm.horizontalAdvance(row.left(24)), labelWidth, 0.51)
                << row.toStdString();
        // Values are right-justified: the last non-space sits at column 35.
        EXPECT_NE(row.at(35), QLatin1Char(' ')) << row.toStdString();
    }

    // The section separator fills 88 terminal cells.
    const QString prefix = QString::fromUtf8(
            "\u2500\u2500 Depth (scale-normalized by GT average distance) ");
    const QString section = prefix + QString(88 - prefix.size(), QChar(0x2500));
    EXPECT_EQ(section.size(), 88);
}

TEST_F(ConsoleErrors, ConsoleWidgetPreservesEvaluationRows) {
    class TestList : public ecvCustomQListWidget {
    public:
        using ecvCustomQListWidget::sizeHintForColumn;
    };
    TestList widget;
    widget.resize(900, 400);
    const QStringList rows = {
            QString::fromUtf8("\u2550\u2550\u2550\u2550\u2550\u2550 "
                              "MultiViewRecon Evaluation \u2014 courtyard "
                              "(loopmap-q8_0, offload, crop_resize) "
                              "\u2550\u2550\u2550\u2550\u2550\u2550"),
            QString::fromUtf8(
                    "LoopMap pass 5/32 (signal\u2193=0.1473): "
                    "AbsRel\u2193=0.007153 "
                    "RMSE\u2193=0.02117  \u03b41\u2191=0.9983   "
                    "ATE\u2193=0.001349 "
                    "Cham\u2193=0.008041 FS\u2191=0.9807 [K_stop \u2713] "
                    "[memory=offload, chunks=1]"),
            QString::fromUtf8("  AbsRel \u2193                  0.007153  mean "
                              "|pred-gt|/gt (lower is better)"),
            QString::fromUtf8(
                    "  F-Score@\u03c4 \u2191                 0.9807  "
                    "0.5*(inlier_gt + inlier_pred), \u03c4=0.05 norm")};
    for (const QString& row : rows) {
        widget.addItem(new QListWidgetItem(row));
    }
    ASSERT_EQ(widget.count(), rows.size());
    for (int i = 0; i < rows.size(); ++i) {
        // Each console message is one item: multi-line wrapping/splitting
        // would break the fixed-column table.
        EXPECT_EQ(widget.item(i)->text(), rows.at(i));
        EXPECT_FALSE(widget.item(i)->text().contains(QLatin1Char('\n')));
    }
    const QFontMetrics fm(widget.font());
    int widest = 0;
    for (const QString& row : rows) {
        widest = qMax(widest, fm.horizontalAdvance(row));
    }
    // The horizontal scroll range must cover the full table width so no
    // right-hand column is clipped in a narrow console dock.
    EXPECT_GE(widget.sizeHintForColumn(0), widest + 40);
}

}  // namespace

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
