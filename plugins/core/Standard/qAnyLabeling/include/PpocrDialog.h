// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once
#include <QColor>
#include <QDialog>
#include <QIcon>
#include <QJsonObject>
#include <QPointer>
#include <QStringList>
#include <QVector>
#include <functional>

#include "PpocrDocument.h"

class QCloseEvent;
class QComboBox;
class QDragEnterEvent;
class QDropEvent;
class QFrame;
class QLabel;
class QLineEdit;
class QListWidget;
class QPlainTextEdit;
class QPushButton;
class QResizeEvent;
class QShowEvent;
class QSplitter;
class QStackedWidget;
class QTimer;
class PpocrFilterDialog;
class PpocrPreview;
class PpocrServiceClient;

// Upstream PPOCRDialog: a sidebar, then the source preview panel (left) and
// the parsing result panel (right) share a workspace splitter.
class PpocrDialog final : public QDialog {
    Q_OBJECT
public:
    explicit PpocrDialog(QWidget* parent = nullptr,
                         const QString& workDirectory = {});
    ~PpocrDialog() override;
    QStringList importFiles(const QStringList& paths);

protected:
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dropEvent(QDropEvent* event) override;
    void closeEvent(QCloseEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void showEvent(QShowEvent* event) override;

private:
    enum class Banner { Empty, Pending, Parsing, Error, Parsed };

    QIcon tinted(const QString& name, const QColor& color) const;
    QString recordState(const QString& name, QString* error) const;
    QPushButton* iconButton(const QString& name,
                            const QString& tip,
                            const char* objectName,
                            const QColor& color,
                            std::function<void()> callback,
                            const char* style = "icon_button");
    QWidget* buildSidebar();
    QWidget* buildPreviewPanel();
    QWidget* buildResultPanel();

    QString jsonPath(const QString& name) const;
    QJsonObject load(const QString& path) const;
    bool saveCurrent();
    int pageCount() const;
    void refresh(const QString& selected = {});
    void selectRecord();
    void selectBlock(const QString& key);
    void toggleFavorite(const QString& name);
    void deleteRecord(const QString& name);
    void render();
    void renderPreviewPage();
    void setPage(int page);
    void rebuildCards();
    void addCard(const PpocrDocument::Block& block);
    void addPageDivider(int page);
    void renderRightPanel();
    void updateActions();
    void updateCardSelection();
    void setBanner(Banner banner, const QString& description);
    void applyBanner();
    void updatePageControl();
    void updatePageControlPosition();
    void updateModelComboWidth();
    void enforceSplitterRatio();
    void switchResultMode(bool json);
    void copyResult();
    void parseCurrent();
    void startParsing(const QStringList& names);
    void confirmImport(const QStringList& paths);
    void nextQueued();
    void editBlock(const QString& key);
    void commitBlockEdit(const QString& key, const QString& content);
    void settings();
    void probeService();
    void saveSettings();
    void exportResult();

    QString m_root, m_name, m_active;
    QStringList m_queue;
    QJsonObject m_document, m_state, m_settings;
    QVector<PpocrDocument::Block> m_blocksData;
    bool m_dark = false, m_favorites = false, m_jsonMode = false;
    bool m_cancelling = false, m_probed = false, m_reportProbeFailure = false;
    QColor m_text, m_textSecondary, m_primary;
    QString m_progress;
    // Sidebar
    QListWidget* m_records = nullptr;
    QLineEdit* m_search = nullptr;
    QPushButton *m_tabRecents = nullptr, *m_tabFavorites = nullptr;
    PpocrFilterDialog* m_filter = nullptr;
    // Workspace
    QSplitter* m_splitter = nullptr;
    QWidget* m_resultPanel = nullptr;
    // Result panel
    QComboBox* m_model = nullptr;
    QFrame* m_modelHeader = nullptr;
    QLabel* m_modelTitle = nullptr;
    QPushButton *m_modeDocument = nullptr, *m_modeJson = nullptr;
    QPushButton *m_parse = nullptr, *m_copy = nullptr, *m_download = nullptr;
    QStackedWidget *m_contentStack = nullptr, *m_documentStack = nullptr;
    QListWidget* m_blocks = nullptr;
    QPlainTextEdit* m_json = nullptr;
    QLabel *m_bannerTitle = nullptr, *m_bannerDescription = nullptr;
    QPushButton *m_copyLog = nullptr, *m_bannerReparse = nullptr;
    QPushButton* m_cancel = nullptr;
    QWidget* m_bannerWidget = nullptr;
    Banner m_banner = Banner::Empty;
    QString m_bannerDetail;
    int m_pendingDots = 0;
    QTimer* m_pendingTimer = nullptr;
    // Preview panel
    QFrame* m_contentFrame = nullptr;
    QWidget* m_pageControl = nullptr;
    PpocrPreview* m_preview = nullptr;
    QLabel *m_fileIcon = nullptr, *m_fileName = nullptr, *m_fileSize = nullptr;
    QLabel* m_pageTotal = nullptr;
    QPushButton* m_resetZoom = nullptr;
    QLineEdit* m_page = nullptr;
    QPushButton *m_prevPage = nullptr, *m_nextPage = nullptr;
    int m_pageNo = 1;
    bool m_resizingSplitter = false;

    PpocrServiceClient* m_client = nullptr;
    QPointer<QWidget> m_editor;
    quint64 m_renderGeneration = 0, m_cardsGeneration = 0;
};
