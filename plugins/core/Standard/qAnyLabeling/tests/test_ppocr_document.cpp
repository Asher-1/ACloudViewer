// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QApplication>
#include <QClipboard>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QGraphicsView>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMouseEvent>
#include <QPageSize>
#include <QPainter>
#include <QPdfWriter>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QTableWidget>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QTextEdit>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>
#include <cstdio>
#include <functional>

#include "AnnotationArchive.h"
#include "PpocrDialog.h"
#include "PpocrDocument.h"
#include "PpocrRichTextEditor.h"
#include "PpocrServiceClient.h"
#include "PpocrTableEditor.h"

#define REQUIRE(...) ASSERT_TRUE((__VA_ARGS__))
namespace {
int probeArgc = 0;
char** probeArgv = nullptr;
bool waitFor(const std::function<bool()>& predicate, int timeout = 4000) {
    QElapsedTimer elapsed;
    elapsed.start();
    while (!predicate() && elapsed.elapsed() < timeout)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
    return predicate();
}
struct Request {
    QByteArray headers, body;
};
QByteArray httpHeaderValue(const QByteArray& headers, const QByteArray& name) {
    for (const QByteArray& line : headers.split('\n')) {
        const int separator = line.indexOf(':');
        if (separator >= 0 && line.left(separator).trimmed().compare(
                                      name, Qt::CaseInsensitive) == 0)
            return line.mid(separator + 1).trimmed();
    }
    return {};
}
}  // namespace

TEST(PpocrDocumentTest, DocumentServiceAndEditors) {
    int argc = probeArgc;
    char** argv = probeArgv;
    QApplication application(argc, argv);
    QTemporaryDir temporary;
    REQUIRE(temporary.isValid());
    const QJsonObject block{{"block_id", 4},
                            {"block_label", "Text"},
                            {"block_content", "old text"},
                            {"block_bbox", QJsonArray{10, 20, 50, 80}},
                            {"unrecognized_attribute", 17}};
    const QJsonObject page{
            {"prunedResult",
             QJsonObject{{"width", 100},
                         {"height", 120},
                         {"parsing_res_list", QJsonArray{block, block}}}},
            {"markdown", QJsonObject{{"text", "old text"}}}};
    const QJsonObject original{{"layoutParsingResults", QJsonArray{page}},
                               {"future_schema", "preserved"}};
    QString error;
    auto document =
            PpocrDocument::parse(QJsonDocument(original).toJson(), &error);
    REQUIRE(error.isEmpty() && document.value("future_schema") == "preserved");
    const auto blocks = PpocrDocument::blocks(document);
    REQUIRE(blocks.size() == 2 && blocks[0].key == "page_1:block_4" &&
            blocks[1].key == "page_1:block_4__dup_2");
    REQUIRE(blocks[0].polygon.size() == 4 &&
            blocks[0].polygon[2] == QPointF(50, 80));
    auto imageDocument = document;
    auto imagePage = page;
    auto imagePruned = page.value("prunedResult").toObject();
    auto chartBlock = block;
    chartBlock.insert("block_label", "chart");
    imagePruned.insert("parsing_res_list",
                       QJsonArray{chartBlock, chartBlock, block});
    imagePage.insert("prunedResult", imagePruned);
    imageDocument.insert("layoutParsingResults", QJsonArray{imagePage});
    imageDocument.insert(
            "_ppocr_meta",
            QJsonObject{{"block_image_paths",
                         QJsonObject{{"page_1:block_4", "files/crop.png"},
                                     {"page_1:block_4__dup_2",
                                      "files/second.png"}}}});
    auto imageBlocks = PpocrDocument::blocks(imageDocument);
    REQUIRE(imageBlocks[0].imagePath == "files/crop.png" &&
            imageBlocks[1].imagePath == "files/second.png" &&
            imageBlocks[2].imagePath.isEmpty());
    imageDocument.insert("_ppocr_meta",
                         QJsonObject{{"block_image_paths",
                                      QJsonObject{{"page_1:block_4",
                                                   "files/fallback.png"}}}});
    REQUIRE(PpocrDocument::blocks(imageDocument)[1].imagePath ==
            "files/fallback.png");
    REQUIRE(PpocrDocument::edit(&document, blocks[1].key,
                                QString::fromUtf8("修订内容")));
    REQUIRE(!PpocrDocument::edit(&document, "missing", "bad"));
    const auto edited = PpocrDocument::blocks(document);
    REQUIRE(edited[0].text == "old text" &&
            edited[1].text == QString::fromUtf8("修订内容") &&
            edited[1].edited);
    REQUIRE(PpocrDocument::markdown(document).contains(
            QString::fromUtf8("修订内容")));
    const auto unchanged = document.value("layoutParsingResults")
                                   .toArray()[0]
                                   .toObject()
                                   .value("prunedResult")
                                   .toObject()
                                   .value("parsing_res_list")
                                   .toArray()[1]
                                   .toObject();
    REQUIRE(unchanged.value("unrecognized_attribute") == 17);
    REQUIRE(PpocrDocument::save(temporary.path() + "/document.json", document,
                                &error));
    QFile saved(temporary.path() + "/document.json");
    REQUIRE(saved.open(QIODevice::ReadOnly));
    REQUIRE(PpocrDocument::parse(saved.readAll(), &error) == document);
    REQUIRE(!PpocrDocument::save(temporary.path() + "/missing/invalid.json",
                                 document, &error));
    REQUIRE(!error.isEmpty());
    const QByteArray jsonl = QJsonDocument(QJsonObject{{"result", page}})
                                     .toJson(QJsonDocument::Compact) +
                             '\n' +
                             QJsonDocument(QJsonObject{{"result", original}})
                                     .toJson(QJsonDocument::Compact);
    REQUIRE(PpocrDocument::parse(jsonl, &error)
                            .value("layoutParsingResults")
                            .toArray()
                            .size() == 2 &&
            error.isEmpty());
    REQUIRE(PpocrDocument::parse(jsonl + "\n{bad}", &error).isEmpty() &&
            error.contains("3"));
    REQUIRE(PpocrDocument::parse("{}", &error).isEmpty() && !error.isEmpty());
    auto polygonBlock = block;
    polygonBlock.insert("block_polygon_points",
                        QJsonArray{QJsonArray{1, 2}, QJsonArray{90, 3},
                                   QJsonArray{88, 100}});
    polygonBlock.insert("block_order", 3);
    auto firstBlock = block;
    firstBlock.insert("block_order", 1);
    auto orderedPage = page;
    auto orderedPruned = orderedPage.value("prunedResult").toObject();
    orderedPruned.insert("parsing_res_list",
                         QJsonArray{polygonBlock, firstBlock});
    orderedPage.insert("prunedResult", orderedPruned);
    const auto ordered = PpocrDocument::blocks(
            QJsonObject{{"layoutParsingResults", QJsonArray{orderedPage}}});
    REQUIRE(ordered.size() == 2 && ordered[0].index == 1 &&
            ordered[1].index == 0 && ordered[1].polygon.size() == 3 &&
            ordered[1].polygon[0] == QPointF(1, 2));

    QTcpServer server;
    REQUIRE(server.listen(QHostAddress::LocalHost));
    int mode = 0, polls = 0;
    QVector<Request> requests;
    const auto base =
            QStringLiteral("http://127.0.0.1:%1").arg(server.serverPort());
    QObject::connect(&server, &QTcpServer::newConnection, &server, [&]() {
        auto* socket = server.nextPendingConnection();
        QObject::connect(socket, &QTcpSocket::disconnected, socket,
                         &QObject::deleteLater);
        QObject::connect(socket, &QTcpSocket::readyRead, socket, [&, socket]() {
            QByteArray buffer = socket->property("buffer").toByteArray() +
                                socket->readAll();
            socket->setProperty("buffer", buffer);
            const int split = buffer.indexOf("\r\n\r\n");
            if (split < 0 || socket->property("answered").toBool()) return;
            int length = 0;
            for (const auto& line : buffer.left(split).split('\n'))
                if (line.toLower().startsWith("content-length:"))
                    length = line.mid(15).trimmed().toInt();
            if (buffer.size() < split + 4 + length) return;
            socket->setProperty("answered", true);
            Request request{buffer.left(split), buffer.mid(split + 4, length)};
            requests.append(request);
            if (mode == 2)
                return;  // Server never answers: cancellation/timeout.
            QByteArray body;
            if (request.headers.startsWith("POST")) {
                if (mode == 1)
                    body = "{\"errorCode\":401,\"errorMsg\":\"wrong key\"}";
                else if (mode == 3)
                    body = "{\"errorCode\":\"invalid\"}";
                else
                    body = "{\"data\":{\"job_id\":\"test-job\"}}";
            } else if (request.headers.startsWith("GET /jobs/test-job")) {
                ++polls;
                if (mode == 5 || (mode == 6 && polls == 1))
                    body = "{\"data\":{\"status\":\"queued\"}}";
                else if (mode == 4)
                    body = "{\"job\":{\"state\":\"failed\",\"error\":{"
                           "\"message\":\"bad document\"}}}";
                else
                    body = QJsonDocument(
                                   QJsonObject{
                                           {"job",
                                            QJsonObject{
                                                    {"state", "completed"},
                                                    {"resultUrl",
                                                     QJsonObject{
                                                             {"jsonUrl",
                                                              QStringLiteral(
                                                                      "%1/"
                                                                      "result")
                                                                      .arg(base)}}}}}})
                                   .toJson();
            } else if (request.headers.startsWith("GET /result"))
                body = jsonl;
            else
                body = "invalid json";
            socket->write(
                    "HTTP/1.1 200 OK\r\nContent-Type: "
                    "application/json\r\nContent-Length: " +
                    QByteArray::number(body.size()) +
                    "\r\nConnection: close\r\n\r\n" + body);
            socket->disconnectFromHost();
        });
    });
    const QString imagePath = temporary.path() + "/input.png";
    QImage image(100, 120, QImage::Format_RGB32);
    image.fill(Qt::white);
    REQUIRE(image.save(imagePath));
    auto imageBlock = block;
    imageBlock.insert("block_label", "image");
    imageBlock.insert("block_content", "");
    auto exportPage = page;
    auto exportPruned = exportPage.value("prunedResult").toObject();
    exportPruned.insert("parsing_res_list", QJsonArray{imageBlock, imageBlock});
    exportPage.insert("prunedResult", exportPruned);
    auto exportDocument = document;
    auto exportPages = exportDocument.value("layoutParsingResults").toArray();
    exportPages.append(exportPage);
    exportDocument.insert("layoutParsingResults", exportPages);
    const QString bundlePath =
            temporary.path() + QString::fromUtf8("/文档.zip");
    REQUIRE(PpocrDocument::exportBundle(exportDocument, temporary.path(),
                                        {imagePath, imagePath}, bundlePath,
                                        &error));
    QFile bundle(bundlePath);
    REQUIRE(bundle.open(QIODevice::ReadOnly));
    const auto bundleBytes = bundle.readAll();
    bundle.close();
    REQUIRE(bundleBytes.startsWith("PK\003\004") &&
            bundleBytes.contains("doc_0.md") &&
            bundleBytes.contains("layout_det_res_0.jpg") &&
            bundleBytes.contains("layout_det_res_1.jpg") &&
            bundleBytes.contains("imgs/img_in_image_box_10_20_50_80.jpg") &&
            bundleBytes.contains("imgs/img_in_image_box_10_20_50_80_1.jpg"));
    // An input failure must preserve the previous complete output byte for
    // byte.
    REQUIRE(!PpocrDocument::exportBundle(exportDocument, temporary.path(),
                                         {"/missing/page.png"}, bundlePath,
                                         &error));
    REQUIRE(bundle.open(QIODevice::ReadOnly) &&
            bundle.readAll() == bundleBytes);
    bundle.close();
    auto invalidImages = exportDocument;
    auto invalidMeta = invalidImages.value("_ppocr_meta").toObject();
    invalidMeta.insert("block_image_paths",
                       QJsonObject{{"page_2:block_4", "../outside.png"}});
    invalidImages.insert("_ppocr_meta", invalidMeta);
    REQUIRE(!PpocrDocument::exportBundle(invalidImages, temporary.path(),
                                         {imagePath}, bundlePath, &error));
    // The shared video writer retains its enclosing directory and NewOnly
    // contract. OCR opts out of that prefix to match upstream's ZIP layout.
    REQUIRE(writeZipDirectory(temporary.path() + "/absent",
                              temporary.path() + "/empty.zip",
                              &error) == false);
    const QString videoDirectory = temporary.path() + "/video_dataset";
    REQUIRE(QDir().mkpath(videoDirectory));
    QFile videoText(videoDirectory + "/label.txt");
    REQUIRE(videoText.open(QIODevice::WriteOnly) &&
            videoText.write("video labels") == 12);
    videoText.close();
    const QString videoArchive = temporary.path() + "/video.zip";
    REQUIRE(writeZipDirectory(videoDirectory, videoArchive, &error));
    QFile videoZip(videoArchive);
    REQUIRE(videoZip.open(QIODevice::ReadOnly) &&
            videoZip.readAll().contains("video_dataset/label.txt"));
    REQUIRE(!writeZipDirectory(videoDirectory, videoArchive, &error));
    if (argc == 2) {
        const QString artifact =
                QFileInfo(QString::fromLocal8Bit(argv[1])).absolutePath() +
                "/document-bundle.zip";
        QFile::remove(artifact);
        REQUIRE(QFile::copy(bundlePath, artifact));
        QFile expected(QFileInfo(artifact).absolutePath() +
                       "/bundle-input.json");
        REQUIRE(expected.open(QIODevice::WriteOnly));
        const auto bytes = QJsonDocument(exportDocument).toJson();
        REQUIRE(expected.write(bytes) == bytes.size());
    }
    PpocrServiceClient client;
    PpocrServiceClient::Settings settings;
    REQUIRE(settings.model == "PaddleOCR-VL-1.6" &&
            settings.timeoutMs == 180000);
    settings.jobsUrl = QUrl(base + "/jobs");
    settings.apiKey = "secret-test";
    settings.timeoutMs = 3000;
    int finished = 0;
    QJsonObject received;
    QString failure;
    QObject::connect(&client, &PpocrServiceClient::finished, &client,
                     [&](const QJsonObject& value, const QString& message) {
                         ++finished;
                         received = value;
                         failure = message;
                     });
    client.parseFile(imagePath, settings);
    REQUIRE(waitFor([&]() { return finished == 1; }));
    REQUIRE(!client.busy() && failure.isEmpty() && polls == 1 &&
            requests.size() == 3);
    REQUIRE(received.value("layoutParsingResults").toArray().size() == 2);
    REQUIRE(received.value("_ppocr_meta").toObject().value("api_job_id") ==
            "test-job");
    REQUIRE(httpHeaderValue(requests[0].headers, "Authorization") ==
            "bearer secret-test");
    REQUIRE(requests[0].headers.contains("multipart/form-data"));
    REQUIRE(requests[0].body.contains("PaddleOCR-VL-1.6") &&
            requests[0].body.contains("147384") &&
            requests[0].body.contains("useLayoutDetection"));
    REQUIRE(!PpocrServiceClient::optionalPayload().contains("fileType"));
    REQUIRE(httpHeaderValue(requests[2].headers, "Authorization").isNull());
    mode = 1;
    client.parseFile(imagePath, settings);
    REQUIRE(waitFor([&]() { return finished == 2; }) && failure == "wrong key");
    mode = 3;
    client.parseFile(imagePath, settings);
    REQUIRE(waitFor([&]() { return finished == 3; }) && !failure.isEmpty());
    mode = 4;
    client.parseFile(imagePath, settings);
    REQUIRE(waitFor([&]() { return finished == 4; }) &&
            failure == "bad document");
    mode = 2;
    client.parseFile(imagePath, settings);
    const int count = requests.size();
    REQUIRE(waitFor([&]() { return requests.size() > count; }));
    client.cancel();
    REQUIRE(finished == 5 && !client.busy() && !failure.isEmpty());
    settings.timeoutMs = 30;
    client.parseFile(imagePath, settings);
    REQUIRE(waitFor([&]() { return finished == 6; }) &&
            failure.contains("timed out"));
    // A cancelled/timed-out reply cannot complete the next generation.
    mode = 0;
    settings.timeoutMs = 3000;
    client.parseFile(imagePath, settings);
    REQUIRE(waitFor([&]() { return finished == 7; }) && failure.isEmpty());
    settings.apiKey.clear();
    client.parseFile(imagePath, settings);
    REQUIRE(finished == 8 && !failure.isEmpty() && !client.busy());
    settings.apiKey = "secret-test";
    settings.timeoutMs = 500;
    mode = 5;
    polls = 0;
    client.parseFile(imagePath, settings);
    REQUIRE(waitFor([&]() { return finished == 9; }) &&
            failure.contains("deadline") && polls == 1);
    mode = 6;
    polls = 0;
    settings.timeoutMs = 3000;
    client.parseFile(imagePath, settings);
    REQUIRE(waitFor([&]() { return finished == 10; }) && failure.isEmpty() &&
            polls == 2);
    // User cancellation from a progress callback must also stop scheduled
    // polls.
    mode = 5;
    polls = 0;
    const auto cancelOnProgress =
            QObject::connect(&client, &PpocrServiceClient::progress, &client,
                             [&](const QString& text) {
                                 if (text.contains("queued")) client.cancel();
                             });
    client.parseFile(imagePath, settings);
    REQUIRE(waitFor([&]() { return finished == 11; }) && !client.busy() &&
            polls == 1);
    QObject::disconnect(cancelOnProgress);

    // Remote pipeline discovery/prediction uses the same owner and generations
    // as official asynchronous jobs, but a distinct Token auth contract.
    QTcpServer remoteServer;
    REQUIRE(remoteServer.listen(QHostAddress::LocalHost, 0));
    const QString remoteBase = QStringLiteral("http://127.0.0.1:%1")
                                       .arg(remoteServer.serverPort());
    QVector<Request> remoteRequests;
    QByteArray modelResponse =
            R"({"data":{"z-first":{"display_name":"First OCR","capabilities":{"ppocr_pipeline":true}},"not-ocr":{"capabilities":{"ppocr_pipeline":false}},"empty-map":{"capabilities":{"ppocr_pipeline":{}}},"disabled":{"capabilities":{"ppocr_pipeline":{"enabled":false}}},"a-last":{"display_name":" Last OCR ","capabilities":{"ppocr_pipeline":"TRUE"}},"numeric":{"capabilities":{"ppocr_pipeline":1}}}})";
    auto rawRemoteBlock = block;
    rawRemoteBlock.insert("block_bbox", QJsonArray{10.5, 20.5, 50.5, 80.5});
    rawRemoteBlock.insert("block_label", " Header-Image ");
    rawRemoteBlock.insert("points", QJsonArray{QJsonArray{10.5, 20.5},
                                               QJsonArray{50.5, 80.5}});
    auto rawRemotePage = page;
    auto rawRemotePruned = rawRemotePage.value("prunedResult").toObject();
    rawRemotePruned.insert("parsing_res_list",
                           QJsonArray{rawRemoteBlock, 42, rawRemoteBlock});
    rawRemotePage.insert("prunedResult", rawRemotePruned);
    rawRemotePage.insert("markdown", QJsonObject());
    const QJsonObject remoteData{
            {"layoutParsingResults", QJsonArray{false, rawRemotePage}}};
    QByteArray prediction =
            QJsonDocument(QJsonObject{{"success", true}, {"data", remoteData}})
                    .toJson();
    // Joint document inference (upstream 66ef84a0) answers one request with
    // one layout result per page plus a document-level markdown.
    QByteArray documentResponse;
    const QJsonObject documentData{
            {"layoutParsingResults", QJsonArray{rawRemotePage, rawRemotePage}},
            {"markdown", QJsonObject{{"text", "whole document"}}}};
    documentResponse = QJsonDocument(QJsonObject{{"success", true},
                                                 {"data", documentData}})
                               .toJson();
    int remoteMode = 0;
    QObject::connect(
            &remoteServer, &QTcpServer::newConnection, &remoteServer, [&]() {
                auto* socket = remoteServer.nextPendingConnection();
                QObject::connect(socket, &QTcpSocket::disconnected, socket,
                                 &QObject::deleteLater);
                QObject::connect(
                        socket, &QTcpSocket::readyRead, socket, [&, socket]() {
                            const QByteArray bytes =
                                    socket->property("buffer").toByteArray() +
                                    socket->readAll();
                            socket->setProperty("buffer", bytes);
                            const int split = bytes.indexOf("\r\n\r\n");
                            if (split < 0 ||
                                socket->property("answered").toBool())
                                return;
                            int length = 0;
                            for (const auto& line :
                                 bytes.left(split).split('\n'))
                                if (line.toLower().startsWith(
                                            "content-length:"))
                                    length = line.mid(15).trimmed().toInt();
                            if (bytes.size() < split + 4 + length) return;
                            socket->setProperty("answered", true);
                            Request request{bytes.left(split),
                                            bytes.mid(split + 4, length)};
                            remoteRequests.append(request);
                            if (remoteMode == 1) return;
                            const bool models = request.headers.startsWith(
                                    "GET /v1/models ");
                            const bool predict = request.headers.startsWith(
                                    "POST /v1/predict ");
                            const bool document = request.headers.startsWith(
                                    "POST /v1/predict/document ");
                            const auto body = models     ? modelResponse
                                              : predict  ? prediction
                                              : document ? documentResponse
                                                         : QByteArray("{}");
                            const QByteArray status =
                                    models || predict || document
                                            ? "200 OK"
                                            : "404 Not Found";
                            socket->write(
                                    "HTTP/1.1 " + status +
                                    "\r\nContent-Type: "
                                    "application/json\r\nContent-Length: " +
                                    QByteArray::number(body.size()) +
                                    "\r\nConnection: close\r\n\r\n" + body);
                            socket->disconnectFromHost();
                        });
            });
    PpocrServiceClient::RemoteSettings remote;
    REQUIRE(remote.timeoutMs == 180000 &&
            remote.serverUrl == "http://127.0.0.1:8000");
    remote.serverUrl = remoteBase + "/v1/predict";
    remote.apiKey = "remote-secret";
    remote.timeoutMs = 3000;
    int probes = 0;
    QJsonArray discovered;
    QString selectedModel, discoveredBase, probeError;
    QObject::connect(&client, &PpocrServiceClient::serviceProbed, &client,
                     [&](const QJsonArray& models, const QString& selected,
                         const QString& url, const QString& message) {
                         ++probes;
                         discovered = models;
                         selectedModel = selected;
                         discoveredBase = url;
                         probeError = message;
                     });
    client.probeService(remote, "missing");
    REQUIRE(waitFor([&]() { return probes == 1; }) && !client.busy());
    REQUIRE(probeError.isEmpty() && finished == 11 &&
            remoteRequests.size() == 2);
    REQUIRE(discovered.size() == 3 && selectedModel == "z-first" &&
            discoveredBase == remoteBase);
    REQUIRE(discovered[1].toObject().value("model_id") == "empty-map");
    REQUIRE(discovered[2].toObject().value("display_name") == "Last OCR");
    REQUIRE(remoteRequests[0].headers.startsWith("GET /v1/predict/v1/models "));
    REQUIRE(httpHeaderValue(remoteRequests[1].headers, "Token") ==
                    "remote-secret" &&
            httpHeaderValue(remoteRequests[1].headers, "Authorization")
                    .isNull());
    remote.serverUrl = remoteBase + "/v1/models";
    client.probeService(remote, "a-last");
    REQUIRE(waitFor([&]() { return probes == 2; }) &&
            selectedModel == "a-last");
    const QString remoteWork = temporary.path() + "/remote-work";
    REQUIRE(QDir().mkpath(remoteWork + "/files"));
    const QString transparentPath = remoteWork + "/files/transparent.png";
    QImage transparent(100, 120, QImage::Format_ARGB32);
    transparent.fill(Qt::transparent);
    transparent.setPixelColor(20, 30, QColor(255, 0, 0, 128));
    REQUIRE(transparent.save(transparentPath));
    client.parseRemoteFile(transparentPath, remote, "a-last");
    REQUIRE(waitFor([&]() { return finished == 12; }) && failure.isEmpty());
    REQUIRE(probes == 3 && !client.busy());
    const auto remoteDocument = received;
    const auto sent =
            QJsonDocument::fromJson(remoteRequests.last().body).object();
    REQUIRE(sent.value("model") == "a-last" &&
            sent.value("params").toObject() ==
                    (QJsonObject{{"page_no", 1},
                                 {"source_file_type", "image"}}));
    const auto encoded =
            sent.value("image").toString().section(',', 1).toLatin1();
    const auto decoded =
            QImage::fromData(QByteArray::fromBase64(encoded), "PNG");
    REQUIRE(decoded.size() == QSize(100, 120) &&
            decoded.pixelColor(0, 0) == QColor(Qt::white));
    REQUIRE(decoded.pixelColor(20, 30) == QColor(255, 127, 127));
    REQUIRE(remoteDocument.value("_ppocr_meta")
                    .toObject()
                    .value("pipeline_model") == "a-last");
    const auto normalized = remoteDocument.value("layoutParsingResults")
                                    .toArray()
                                    .first()
                                    .toObject();
    const auto normalizedBlocks = normalized.value("prunedResult")
                                          .toObject()
                                          .value("parsing_res_list")
                                          .toArray();
    REQUIRE(normalizedBlocks.size() == 2 &&
            normalized.value("inputImage") == "files/transparent.png");
    REQUIRE(normalizedBlocks[0].toObject().value("block_bbox").toArray() ==
            (QJsonArray{10, 20, 50, 80}));
    REQUIRE(normalizedBlocks[0].toObject().value("block_label") ==
            "header_image");
    REQUIRE(normalizedBlocks[0].toObject().value("block_order") == 1 &&
            normalizedBlocks[1].toObject().value("block_order") == 3);
    REQUIRE(!normalizedBlocks[0].toObject().contains("unrecognized_attribute"));
    const auto cropPaths = remoteDocument.value("_ppocr_meta")
                                   .toObject()
                                   .value("block_image_paths")
                                   .toObject();
    REQUIRE(cropPaths.size() == 2 &&
            cropPaths.contains("page_1:global_block_1") &&
            cropPaths.contains("page_1:global_block_3"));
    for (auto it = cropPaths.begin(); it != cropPaths.end(); ++it)
        REQUIRE(QImage(remoteWork + '/' + it.value().toString()).size() ==
                QSize(40, 60));
    // A discovery-only cancel emits no document completion or empty record.
    remoteMode = 1;
    client.probeService(remote, "a-last");
    const int beforeProbe = remoteRequests.size();
    REQUIRE(waitFor([&]() { return remoteRequests.size() > beforeProbe; }));
    client.cancel();
    REQUIRE(probes == 4 && !probeError.isEmpty() && finished == 12 &&
            !client.busy());
    remote.timeoutMs = 25;
    client.parseRemoteFile(transparentPath, remote, "a-last");
    REQUIRE(waitFor([&]() { return finished == 13; }) &&
            failure.contains("timed out"));
    remote.timeoutMs = 3000;
    remoteMode = 0;
    prediction = R"({"success":false,"error":{"message":"remote failure"}})";
    client.parseRemoteFile(transparentPath, remote, "a-last");
    REQUIRE(waitFor([&]() { return finished == 14; }) &&
            failure == "remote failure");
    prediction = QJsonDocument(QJsonObject{{"data", remoteData}}).toJson();
    // Cached PDF pages are sent in source order and retain PDF/page_no params.
    const QString pdfPath = remoteWork + "/files/document.pdf";
    {
        QPdfWriter writer(pdfPath);
        writer.setResolution(72);
        writer.setPageSize(QPageSize(QSizeF(50, 60), QPageSize::Point));
        writer.setPageMargins(QMarginsF(), QPageLayout::Point);
        QPainter painter(&writer);
        painter.fillRect(QRect(0, 0, 50, 60), Qt::red);
        REQUIRE(writer.newPage());
        painter.fillRect(QRect(0, 0, 50, 60), Qt::blue);
    }
    REQUIRE(QDir().mkpath(remoteWork + "/files/__PDF_document"));
    REQUIRE(transparent.save(remoteWork +
                             "/files/__PDF_document/page_001.png"));
    REQUIRE(transparent.save(remoteWork +
                             "/files/__PDF_document/page_002.png"));
    client.parseRemoteFile(pdfPath, remote, "a-last");
    REQUIRE(waitFor([&]() { return finished == 15; }) && failure.isEmpty());
    REQUIRE(received.value("layoutParsingResults").toArray().size() == 2 &&
            received.value("dataInfo").toObject().value("numPages") == 2);
    const auto pdfSent =
            QJsonDocument::fromJson(remoteRequests.last().body).object();
    REQUIRE(pdfSent.value("params").toObject() ==
            (QJsonObject{{"page_no", 2}, {"source_file_type", "pdf"}}));
#ifdef QANYLABELING_HAS_QTPDF
    // Parsing refreshes stale preview pages, as upstream force=True does.
    REQUIRE(QImage(remoteWork + "/files/__PDF_document/page_001.png")
                    .pixelColor(50, 60) == QColor(Qt::red));
    REQUIRE(QImage(remoteWork + "/files/__PDF_document/page_002.png")
                    .pixelColor(50, 60) == QColor(Qt::blue));
#endif
    client.parseRemoteFile(remoteWork + "/files/uncached.pdf", remote,
                           "a-last");
    REQUIRE(waitFor([&]() { return finished == 16; }) && !failure.isEmpty());
    REQUIRE(!QDir(remoteWork + "/files/__PDF_uncached").exists());
    const auto goodModels = modelResponse;
    const auto goodDiscovered = discovered;
    modelResponse =
            R"({"data":{"ordinary":{"capabilities":{"ppocr_pipeline":false}}}})";
    client.probeService(remote);
    const int previousProbes = probes;
    REQUIRE(waitFor([&]() { return probes > previousProbes; }) &&
            probeError.contains("No PPOCR pipeline model"));
    modelResponse = goodModels;
    // Joint multi-page document inference: a model whose
    // capabilities.document_inference is exactly true sends every page in one
    // POST /v1/predict/document request with empty params.
    modelResponse =
            R"({"data":{"unlimited":{"display_name":"Unlimited-OCR-2","capabilities":{"ppocr_pipeline":true,"document_inference":true}},"truthy":{"capabilities":{"ppocr_pipeline":true,"document_inference":"true"}}}})";
    client.parseRemoteFile(pdfPath, remote, "unlimited");
    REQUIRE(waitFor([&]() { return finished == 17; }) && failure.isEmpty());
    REQUIRE(remoteRequests.last().headers.startsWith(
            "POST /v1/predict/document "));
    const auto joint =
            QJsonDocument::fromJson(remoteRequests.last().body).object();
    REQUIRE(joint.value("model") == "unlimited" &&
            joint.value("images").toArray().size() == 2 &&
            joint.value("params").toObject().isEmpty());
    REQUIRE(received.value("markdown").toObject().value("text") ==
            "whole document");
    const auto jointMeta = received.value("_ppocr_meta").toObject();
    REQUIRE(jointMeta.value("api_mode") == "document" &&
            jointMeta.value("api_job_id") == "" &&
            jointMeta.value("pipeline_model") == "unlimited");
    const auto jointPages = received.value("layoutParsingResults").toArray();
    REQUIRE(jointPages.size() == 2 &&
            received.value("dataInfo").toObject().value("numPages") == 2);
    for (const auto& value : jointPages)
        REQUIRE(value.toObject()
                        .value("prunedResult")
                        .toObject()
                        .value("model_settings")
                        .toObject()
                        .value("api_mode") == "document");
    // Upstream tests `is True`: any other spelling keeps the per-page path.
    client.parseRemoteFile(transparentPath, remote, "truthy");
    REQUIRE(waitFor([&]() { return finished == 18; }) && failure.isEmpty());
    REQUIRE(remoteRequests.last().headers.startsWith("POST /v1/predict "));
    REQUIRE(!received.contains("markdown"));
    // A page count mismatch is not saved.
    documentResponse =
            QJsonDocument(
                    QJsonObject{
                            {"success", true},
                            {"data", QJsonObject{{"layoutParsingResults",
                                                  QJsonArray{rawRemotePage}}}}})
                    .toJson();
    client.parseRemoteFile(pdfPath, remote, "unlimited");
    REQUIRE(waitFor([&]() { return finished == 19; }) &&
            failure.contains("page count"));
    documentResponse = QJsonDocument(QJsonObject{{"success", true},
                                                 {"data", documentData}})
                               .toJson();
    modelResponse = goodModels;
    // A real two-page PDF with fractional point sizes exercises the cold
    // cache. Its page dimensions hit both directions of Python's even tie.
    const QString coldPdf = remoteWork + "/files/cold.pdf";
    QByteArray pdf = "%PDF-1.4\n";
    QList<qint64> offsets{0};
    const QList<QByteArray> objects{
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10.25 12.75] "
            "/Contents 5 0 R /Resources << >> >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 13.75 15.25] "
            "/Contents 6 0 R /Resources << >> >>",
            "<< /Length 23 >>\nstream\n1 0 0 rg 1 1 5 5 re f\n\nendstream",
            "<< /Length 23 >>\nstream\n0 0 1 rg 1 1 5 5 re f\n\nendstream"};
    for (const auto& object : objects) {
        offsets.append(pdf.size());
        pdf += QByteArray::number(offsets.size() - 1) + " 0 obj\n" + object +
               "\nendobj\n";
    }
    const auto xref = pdf.size();
    pdf += "xref\n0 7\n0000000000 65535 f \n";
    for (int i = 1; i < offsets.size(); ++i)
        pdf += QByteArray::number(offsets[i]).rightJustified(10, '0') +
               " 00000 n \n";
    pdf += "trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n" +
           QByteArray::number(xref) + "\n%%EOF\n";
    QFile coldFile(coldPdf);
    REQUIRE(coldFile.open(QIODevice::WriteOnly) &&
            coldFile.write(pdf) == pdf.size());
    coldFile.close();
    const auto coldStart = remoteRequests.size();
    client.parseRemoteFile(coldPdf, remote, "a-last");
    REQUIRE(waitFor([&]() { return finished == 20; }));
#ifdef QANYLABELING_HAS_QTPDF
    REQUIRE(failure.isEmpty());
    const auto coldPages = PpocrDocument::ensurePdfPages(coldPdf, &error);
    REQUIRE(error.isEmpty() && coldPages.size() == 2);
    REQUIRE(QImage(coldPages[0]).size() == QSize(20, 26));
    REQUIRE(QImage(coldPages[1]).size() == QSize(28, 30));
    REQUIRE(remoteRequests.size() == coldStart + 3);
    for (int i = 0; i < 2; ++i) {
        const auto request =
                QJsonDocument::fromJson(remoteRequests[coldStart + i + 1].body)
                        .object();
        REQUIRE(request.value("params").toObject().value("page_no") == i + 1);
        REQUIRE(request.value("params").toObject().value("source_file_type") ==
                "pdf");
        const auto sentPage = QImage::fromData(QByteArray::fromBase64(
                request.value("image").toString().section(',', 1).toLatin1()));
        REQUIRE(sentPage.size() == QImage(coldPages[i]).size());
        REQUIRE(sentPage.pixelColor(0, 0) == QColor(Qt::white));
    }
    // Reopening uses the complete cache without requiring the source file.
    REQUIRE(QFile::remove(coldPdf));
    REQUIRE(PpocrDocument::ensurePdfPages(coldPdf, &error) == coldPages &&
            error.isEmpty());
    REQUIRE(PpocrDocument::ensurePdfPages(coldPdf, &error, true).isEmpty() &&
            !error.isEmpty());
    REQUIRE(QImage(coldPages[0]).size() == QSize(20, 26) &&
            QImage(coldPages[1]).size() == QSize(28, 30));
    REQUIRE(coldFile.open(QIODevice::WriteOnly) &&
            coldFile.write(pdf) == pdf.size());
    coldFile.close();
    if (argc == 2) {
        const QString artifactRoot =
                QFileInfo(QString::fromLocal8Bit(argv[1])).absolutePath();
        QFile input(artifactRoot + "/cold.pdf");
        REQUIRE(input.open(QIODevice::WriteOnly) &&
                input.write(pdf) == pdf.size());
        for (int i = 0; i < coldPages.size(); ++i) {
            const QString output =
                    artifactRoot +
                    QStringLiteral("/cold-page-%1.png").arg(i + 1);
            QFile::remove(output);
            REQUIRE(QFile::copy(coldPages[i], output));
        }
    }
#else
    REQUIRE(failure.contains("QtPdf is not available"));
    REQUIRE(remoteRequests.size() == coldStart + 1);
    REQUIRE(!QDir(remoteWork + "/files/__PDF_cold").exists());
#endif
    if (argc == 2) {
        const QString artifactRoot =
                QFileInfo(QString::fromLocal8Bit(argv[1])).absolutePath();
        REQUIRE(PpocrDocument::save(
                artifactRoot + "/remote-pipeline-contract.json",
                {{"models_response", QString::fromUtf8(modelResponse)},
                 {"models", goodDiscovered},
                 {"raw_result", remoteData},
                 {"document", remoteDocument}},
                &error));
    }

    // Real dialog with an isolated upstream-compatible on-disk workspace.
    const QString work = temporary.path() + "/workspace";
    for (bool dark : {false, true}) {
        QWidget owner;
        QPalette palette = owner.palette();
        palette.setColor(QPalette::Window,
                         dark ? QColor("#1c1c1e") : QColor("#ffffff"));
        owner.setPalette(palette);
        PpocrDialog empty(&owner, temporary.path() + (dark ? "/empty-dark"
                                                           : "/empty-light"));
        auto* preview = empty.findChild<QGraphicsView*>("PpocrPreview");
        REQUIRE(preview && preview->backgroundBrush().color() ==
                                   palette.color(QPalette::Window));
    }
    auto* dialog = new PpocrDialog(nullptr, work);
    REQUIRE(dialog->size() == QSize(1560, 920) &&
            dialog->minimumSize() == QSize(1200, 760));
    bool editedSettings = false;
    QTimer::singleShot(0, dialog, [&]() {
        auto* settingsDialog = dialog->findChild<QDialog*>("PpocrApiSettings");
        if (!settingsDialog) return;
        settingsDialog->findChild<QLineEdit*>("PpocrApiUrl")
                ->setText(base + "/jobs");
        settingsDialog->findChild<QLineEdit*>("PpocrApiKey")
                ->setText("secret-test");
        settingsDialog->findChild<QLineEdit*>("PpocrServerUrl")
                ->setText(remoteBase);
        settingsDialog->findChild<QLineEdit*>("PpocrServerToken")
                ->setText("remote-secret");
        editedSettings = true;
        settingsDialog->findChild<QPushButton*>("PpocrSettingsSave")->click();
    });
    dialog->findChild<QPushButton*>("PpocrSettings")->click();
    REQUIRE(editedSettings);
    // Saving an intentionally empty credential must remove the old secret.
    bool clearedKey = false;
    QTimer::singleShot(0, dialog, [&]() {
        auto* settingsDialog = dialog->findChild<QDialog*>("PpocrApiSettings");
        if (!settingsDialog) return;
        settingsDialog->findChild<QLineEdit*>("PpocrApiKey")->clear();
        clearedKey = true;
        settingsDialog->findChild<QPushButton*>("PpocrSettingsSave")->click();
    });
    dialog->findChild<QPushButton*>("PpocrSettings")->click();
    QFile apiConfig(work + "/xanylabeling_data/paddleocr/api_settings.json");
    REQUIRE(clearedKey && apiConfig.open(QIODevice::ReadOnly) &&
            QJsonDocument::fromJson(apiConfig.readAll())
                            .object()
                            .value("api_key") == "");
    apiConfig.close();
    QTimer::singleShot(0, dialog, [&]() {
        auto* settingsDialog = dialog->findChild<QDialog*>("PpocrApiSettings");
        if (!settingsDialog) return;
        settingsDialog->findChild<QLineEdit*>("PpocrApiKey")
                ->setText("secret-test");
        settingsDialog->findChild<QPushButton*>("PpocrSettingsSave")->click();
    });
    dialog->findChild<QPushButton*>("PpocrSettings")->click();
    dialog->importFiles({imagePath, imagePath});
    auto* records = dialog->findChild<QListWidget*>("PpocrRecords");
    // Upstream tail item ("No Data" / "No More Data") is always present and
    // never selectable, so the record count includes one extra row.
    REQUIRE(records && records->count() == 3);
    auto* typeFilter = dialog->findChild<QComboBox*>("PpocrTypeFilter");
    typeFilter->setCurrentIndex(typeFilter->findData("pdf"));
    REQUIRE(records->count() == 1);
    typeFilter->setCurrentIndex(typeFilter->findData("image"));
    REQUIRE(records->count() == 3);
    typeFilter->setCurrentIndex(0);
    auto* sort = dialog->findChild<QComboBox*>("PpocrSort");
    REQUIRE(sort && sort->currentData() == "newest");
    sort->setCurrentIndex(sort->findData("oldest"));
    REQUIRE(records->count() == 3);
    const auto name = records->currentItem()->data(Qt::UserRole).toString();
    REQUIRE(PpocrDocument::save(
            work + "/xanylabeling_data/paddleocr/jsons/" + name + ".json",
            document, &error));
    records->setCurrentRow(-1);
    for (int i = 0; i < records->count(); ++i)
        if (records->item(i)->data(Qt::UserRole).toString() == name)
            records->setCurrentRow(i);
    auto* list = dialog->findChild<QListWidget*>("PpocrBlocks");
    REQUIRE(list && list->count() == 2);
    list->setCurrentRow(1);
    dialog->findChild<QPushButton*>("PpocrCopy")->click();
    REQUIRE(QApplication::clipboard()->text() == QString::fromUtf8("修订内容"));
    dialog->findChild<QPushButton*>("PpocrFavorite")->click();
    QFile state(work + "/xanylabeling_data/paddleocr/ui_state.json");
    REQUIRE(state.open(QIODevice::ReadOnly));
    REQUIRE(QJsonDocument::fromJson(state.readAll())
                    .object()
                    .value("favorites")
                    .toArray()
                    .contains(name));
    // Parse through the dialog's saved URL and credentials. No real service is
    // contacted. Switching the selected record must not redirect the result.
    mode = 0;
    requests.clear();
    dialog->findChild<QPushButton*>("PpocrParse")->click();
    records->setCurrentRow(records->currentRow() == 0 ? 1 : 0);
    const auto otherName =
            records->currentItem()->data(Qt::UserRole).toString();
    REQUIRE(waitFor([&]() {
        QFile result(work + "/xanylabeling_data/paddleocr/jsons/" + name +
                     ".json");
        if (!result.open(QIODevice::ReadOnly)) return false;
        return QJsonDocument::fromJson(result.readAll())
                       .object()
                       .value("_ppocr_meta")
                       .toObject()
                       .value("api_job_id") == "test-job";
    }));
    REQUIRE(requests.size() == 3 &&
            requests[0].headers.startsWith("POST /jobs") &&
            httpHeaderValue(requests[0].headers, "Authorization") ==
                    "bearer secret-test");
    REQUIRE(!QFileInfo::exists(work + "/xanylabeling_data/paddleocr/jsons/" +
                               otherName + ".json"));
    auto* modelCombo = dialog->findChild<QComboBox*>("PpocrModel");
    REQUIRE(modelCombo->currentData() == "__ppocr_api__:PaddleOCR-VL-1.6");
    dialog->findChild<QPushButton*>("PpocrRefreshService")->click();
    REQUIRE(waitFor([&]() { return modelCombo->findData("z-first") >= 0; }));
    REQUIRE(modelCombo->currentData() == "z-first" && modelCombo->count() == 5);
    REQUIRE(!QFileInfo::exists(work +
                               "/xanylabeling_data/paddleocr/jsons/.json"));
    dialog->findChild<QPushButton*>("PpocrParse")->click();
    REQUIRE(waitFor([&]() {
        QFile result(work + "/xanylabeling_data/paddleocr/jsons/" + otherName +
                     ".json");
        return result.open(QIODevice::ReadOnly) &&
               QJsonDocument::fromJson(result.readAll())
                               .object()
                               .value("_ppocr_meta")
                               .toObject()
                               .value("pipeline_model") == "z-first";
    }));
    // Restore the edited document used by the persistence/screenshot checks.
    REQUIRE(PpocrDocument::save(
            work + "/xanylabeling_data/paddleocr/jsons/" + name + ".json",
            document, &error));
    delete dialog;
    auto* reopened = new PpocrDialog(nullptr, work);
    auto* reopenedRecords = reopened->findChild<QListWidget*>("PpocrRecords");
    REQUIRE(reopenedRecords->count() == 3);
    // Upstream initially selects the newest file; select the saved document
    // by identity, independently of filesystem timestamp granularity.
    for (int i = 0; i < reopenedRecords->count(); ++i)
        if (reopenedRecords->item(i)->data(Qt::UserRole).toString() == name)
            reopenedRecords->setCurrentRow(i);
    REQUIRE(reopened->findChild<QListWidget*>("PpocrBlocks")->count() == 2);
    REQUIRE(reopened->findChild<QGraphicsView*>("PpocrPreview")
                    ->backgroundBrush()
                    .color() == QColor(Qt::white));
    if (argc == 2) {
        reopened->show();
        QCoreApplication::processEvents();
        auto* preview = reopened->findChild<QGraphicsView*>("PpocrPreview");
        REQUIRE(preview && preview->mapFromScene(QRectF(0, 0, 100, 120))
                                           .boundingRect()
                                           .width() > 200);
        REQUIRE(reopened->grab().save(QString::fromLocal8Bit(argv[1])));
    }
    // Real inline rich-text Save/Cancel, strikeout serialization and stale
    // callbacks use the same atomic document boundary as the table editor.
    for (bool accept : {false, true}) {
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        auto* richBlocks = reopened->findChild<QListWidget*>("PpocrBlocks");
        richBlocks->setCurrentRow(0);
        const QString before =
                richBlocks->currentItem()->data(Qt::UserRole + 1).toString();
        reopened->findChild<QPushButton*>("PpocrEdit")->click();
        auto* editor = reopened->findChild<PpocrRichTextEditor*>(
                "PPOCRRichTextBlockEditor");
        REQUIRE(editor && !editor->isWindow() &&
                richBlocks->itemWidget(richBlocks->item(0)) == editor);
        auto* content = editor->findChild<QTextEdit*>("PpocrRichContent");
        REQUIRE(content);
        content->setPlainText("corrected rich text");
        content->selectAll();
        editor->findChild<QToolButton*>("PpocrRichStrike")->click();
        const QString corrected = editor->content();
        REQUIRE(corrected.contains("line-through") &&
                corrected.contains("corrected rich text"));
        editor->findChild<QPushButton*>(accept ? "PpocrRichSave"
                                               : "PpocrRichCancel")
                ->click();
        REQUIRE(richBlocks->currentRow() == 0);
        REQUIRE(richBlocks->currentItem()->data(Qt::UserRole + 1).toString() ==
                (accept ? corrected : before));
    }
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    reopened->findChild<QPushButton*>("PpocrEdit")->click();
    auto* staleRich = reopened->findChild<PpocrRichTextEditor*>(
            "PPOCRRichTextBlockEditor");
    REQUIRE(staleRich);
    const QString richPath =
            work + "/xanylabeling_data/paddleocr/jsons/" + name + ".json";
    QFile richBefore(richPath);
    REQUIRE(richBefore.open(QIODevice::ReadOnly));
    const auto richBytes = richBefore.readAll();
    richBefore.close();
    reopenedRecords->setCurrentRow(-1);
    REQUIRE(QMetaObject::invokeMethod(
            staleRich, "saveRequested", Qt::DirectConnection,
            Q_ARG(QString, QString("stale rich edit"))));
    QFile richAfter(richPath);
    REQUIRE(richAfter.open(QIODevice::ReadOnly) &&
            richAfter.readAll() == richBytes);
    richAfter.close();

    // Stored upstream image-block metadata reaches the actual inline editor.
    auto previewDocument = original;
    previewDocument.insert("layoutParsingResults", QJsonArray{exportPage});
    previewDocument.insert(
            "_ppocr_meta",
            QJsonObject{{"block_image_paths",
                         QJsonObject{{"page_1:block_4",
                                      QString("files/%1").arg(name)}}}});
    REQUIRE(PpocrDocument::save(richPath, previewDocument, &error));
    for (int i = 0; i < reopenedRecords->count(); ++i)
        if (reopenedRecords->item(i)->data(Qt::UserRole).toString() == name)
            reopenedRecords->setCurrentRow(i);
    auto* previewBlocks = reopened->findChild<QListWidget*>("PpocrBlocks");
    REQUIRE(previewBlocks->count() == 2);
    previewBlocks->setCurrentRow(1);  // The duplicate key uses its base path.
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    reopened->findChild<QPushButton*>("PpocrEdit")->click();
    auto* previewEditor = reopened->findChild<PpocrRichTextEditor*>(
            "PPOCRRichTextBlockEditor");
    REQUIRE(previewEditor);
    auto* cropPreview =
            previewEditor->findChild<QLabel*>("PPOCRRichTextBlockEditorImage");
    REQUIRE(cropPreview && !cropPreview->isHidden() &&
            !cropPreview->property("pixmap").value<QPixmap>().isNull());
    if (argc == 2) {
        for (int i = 0; i < 4; ++i) QCoreApplication::processEvents();
        REQUIRE(reopened->grab().save(QString::fromLocal8Bit(argv[1]) +
                                      ".inline-rich-image.png"));
    }
    previewEditor->findChild<QPushButton*>("PpocrRichCancel")->click();
    reopenedRecords->setCurrentRow(-1);

    // Formula blocks use the official validated inline source/preview editor.
    // Close the old modal input path so this regression also fails unattended.
    for (const auto& label : {"display_formula", "formula_number", "algorithm",
                              "formula", " Formula "})
        REQUIRE(PpocrLatexPreview::isFormula(label));
    REQUIRE(!PpocrLatexPreview::isFormula("inline_formula"));
    // A desktop without a renderer gets an explicit error, never a valid edit.
    {
        const auto path = qgetenv("PATH");
        qputenv("PATH", QByteArray());
        PpocrLatexPreview unavailable;
        unavailable.setSource("a+b", Qt::black);
        const bool finished =
                waitFor([&] { return !unavailable.toolTip().isEmpty(); });
        qputenv("PATH", path);
        REQUIRE(finished && !unavailable.valid() &&
                unavailable.text().contains("requires Matplotlib"));
    }
    auto formulaBlock = block;
    formulaBlock["block_label"] = "display_formula";
    formulaBlock["block_content"] = QStringLiteral("\\frac{a}{b}");
    auto formulaPage = page;
    auto formulaPruned = formulaPage.value("prunedResult").toObject();
    formulaPruned["parsing_res_list"] = QJsonArray{formulaBlock};
    formulaPage["prunedResult"] = formulaPruned;
    auto formulaDocument = original;
    formulaDocument["layoutParsingResults"] = QJsonArray{formulaPage};
    REQUIRE(PpocrDocument::save(richPath, formulaDocument, &error));
    for (int i = 0; i < reopenedRecords->count(); ++i)
        if (reopenedRecords->item(i)->data(Qt::UserRole).toString() == name)
            reopenedRecords->setCurrentRow(i);
    auto* formulaBlocks = reopened->findChild<QListWidget*>("PpocrBlocks");
    formulaBlocks->setCurrentRow(0);
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    QTimer::singleShot(0, reopened, [&]() {
        if (auto* modal =
                    qobject_cast<QDialog*>(QApplication::activeModalWidget()))
            modal->reject();
    });
    reopened->findChild<QPushButton*>("PpocrEdit")->click();
    auto* formulaEditor =
            reopened->findChild<QWidget*>("PPOCRLatexBlockEditor");
    REQUIRE(formulaEditor);
    REQUIRE(!formulaEditor->isWindow());
    REQUIRE(formulaBlocks->itemWidget(formulaBlocks->item(0)) == formulaEditor);
    auto* formulaSource =
            formulaEditor->findChild<QPlainTextEdit*>("PpocrLatexSource");
    auto* formulaPreview =
            formulaEditor->findChild<PpocrLatexPreview*>("PPOCRLatexPreview");
    auto* formulaSave =
            formulaEditor->findChild<QPushButton*>("PpocrLatexSave");
    REQUIRE(formulaSource && formulaPreview && formulaSave);
    reopened->show();
    QCoreApplication::processEvents();
    REQUIRE(formulaSource->height() == 132);
    auto* resizeHandle =
            formulaSource->findChild<QWidget*>("PpocrLatexResizeHandle");
    REQUIRE(resizeHandle && resizeHandle->isVisible());
    REQUIRE(resizeHandle->size() == QSize(14, 14));
    REQUIRE(resizeHandle->cursor().shape() == Qt::SizeVerCursor);
    const auto dragSource = [&](int delta) {
        const QPoint origin =
                resizeHandle->mapToGlobal(resizeHandle->rect().center());
        const auto send = [&](QEvent::Type type, const QPoint& position,
                              Qt::MouseButton button,
                              Qt::MouseButtons buttons) {
            QMouseEvent event(type, resizeHandle->mapFromGlobal(position),
                              position, button, buttons, Qt::NoModifier);
            QApplication::sendEvent(resizeHandle, &event);
        };
        send(QEvent::MouseButtonPress, origin, Qt::LeftButton, Qt::LeftButton);
        send(QEvent::MouseMove, origin + QPoint(0, delta), Qt::NoButton,
             Qt::LeftButton);
        send(QEvent::MouseButtonRelease, origin + QPoint(0, delta),
             Qt::LeftButton, Qt::NoButton);
        QCoreApplication::processEvents();
    };
    dragSource(80);
    REQUIRE(formulaSource->height() == 212);
    formulaSource->setPlainText("x");
    QCoreApplication::processEvents();
    REQUIRE(formulaSource->height() == 212);
    dragSource(1000);
    REQUIRE(formulaSource->height() == 360);
    dragSource(-1000);
    REQUIRE(formulaSource->height() == 132);
    formulaSource->setPlainText("\\frac{a}{b}");
    REQUIRE(!formulaSave->isEnabled());
    REQUIRE(waitFor(
            [&] {
                return formulaPreview->valid() ||
                       !formulaPreview->toolTip().isEmpty();
            },
            30000));
    if (qEnvironmentVariableIsSet("CLOUDVIEWER_TEST_RUN_HEAVY"))
        REQUIRE(formulaPreview->valid());
    if (formulaPreview->valid()) {
        REQUIRE(formulaSave->isEnabled());
        if (argc == 2) {
            const QString prefix = QString::fromLocal8Bit(argv[1]) + ".latex";
            REQUIRE(formulaEditor->grab().save(prefix + ".png"));
            QJsonObject geometry;
            const auto record = [&](const QString& name, QWidget* widget) {
                const QPoint position = widget->mapTo(formulaEditor, QPoint());
                geometry[name] = QJsonArray{position.x(), position.y(),
                                            widget->width(), widget->height()};
            };
            record("editor", formulaEditor);
            record("source", formulaSource);
            record("viewport", formulaSource->viewport());
            record("handle", resizeHandle);
            record("preview", formulaPreview);
            record("preview_title",
                   formulaEditor->findChild<QLabel*>("PPOCRLatexPreviewTitle"));
            record("save", formulaSave);
            record("cancel",
                   formulaEditor->findChild<QPushButton*>("PpocrLatexCancel"));
            QFile output(prefix + ".json");
            REQUIRE(output.open(QIODevice::WriteOnly));
            REQUIRE(output.write(QJsonDocument(geometry).toJson()) > 0);
            QWidget darkParent;
            auto darkPalette = darkParent.palette();
            darkPalette.setColor(QPalette::Window, QColor("#1c1c1e"));
            darkPalette.setColor(QPalette::Text, QColor("#f5f5f7"));
            darkParent.setPalette(darkPalette);
            PpocrLatexBlockEditor darkEditor("\\frac{a}{b}", &darkParent);
            auto* darkLayout = new QVBoxLayout(&darkParent);
            darkLayout->setContentsMargins(0, 0, 0, 0);
            darkLayout->addWidget(&darkEditor);
            darkEditor.resize(formulaEditor->size());
            darkParent.resize(darkEditor.size());
            darkParent.show();
            darkEditor.show();
            REQUIRE(waitFor(
                    [&] {
                        return darkEditor
                                .findChild<PpocrLatexPreview*>(
                                        "PPOCRLatexPreview")
                                ->valid();
                    },
                    30000));
            REQUIRE(darkEditor.grab().save(prefix + ".dark.png"));
            const auto captureStates = [&](QWidget* editor,
                                           const QString& suffix) {
                auto* source =
                        editor->findChild<QPlainTextEdit*>("PpocrLatexSource");
                auto* preview = editor->findChild<PpocrLatexPreview*>(
                        "PPOCRLatexPreview");
                source->setPlainText("\\badcommand");
                REQUIRE(preview->text() == "Rendering preview...");
                REQUIRE(editor->grab().save(prefix + suffix + ".pending.png"));
                REQUIRE(waitFor(
                        [&] { return preview->text().contains("badcommand"); },
                        10000));
                REQUIRE(editor->grab().save(prefix + suffix + ".error.png"));
                source->setPlainText(
                        "\\frac{a}{b}\n\n\\frac{c}{d}\n\n"
                        "\\frac{e}{f}\n\n\\frac{g}{h}");
                REQUIRE(waitFor([&] { return preview->valid(); }, 10000));
                REQUIRE(waitFor([&] {
                    return editor->height() >=
                                   preview->mapTo(editor, QPoint()).y() +
                                           preview->height() &&
                           preview->visibleRegion().boundingRect().height() ==
                                   preview->height();
                }));
                REQUIRE(editor->grab().save(prefix + suffix +
                                            ".multiline.png"));
            };
            captureStates(&darkEditor, ".dark");
            captureStates(formulaEditor, "");
        }
        formulaSource->setPlainText("\\badcommand");
        REQUIRE(!formulaSave->isEnabled());
        REQUIRE(formulaPreview->text() == "Rendering preview...");
        REQUIRE(formulaPreview->font().pixelSize() == 13);
        REQUIRE(waitFor(
                [&] { return formulaPreview->text().contains("badcommand"); },
                10000));
        REQUIRE(!formulaSave->isEnabled() && !formulaPreview->valid());
        REQUIRE(formulaPreview->palette().color(QPalette::WindowText) ==
                QColor(255, 77, 79));
        formulaSource->setPlainText("\\frac{a}{b}\n\n\\badcommand");
        REQUIRE(waitFor(
                [&] { return formulaPreview->text().contains("Line 3:"); },
                10000));
        const QString multiline = QStringList{"\\frac{a}{b}", "\\frac{c}{d}",
                                              "\\frac{e}{f}", "\\frac{g}{h}"}
                                          .join("\n\n");
        formulaSource->setPlainText(multiline);
        REQUIRE(waitFor([&] { return formulaPreview->valid(); }, 10000));
        REQUIRE(formulaPreview->height() > 72 && formulaSave->isEnabled());
        reopened->show();
        QCoreApplication::processEvents();
        const bool visiblePreview = waitFor([&] {
            const int bottom =
                    formulaPreview->mapTo(formulaEditor, QPoint()).y() +
                    formulaPreview->height();
            return formulaEditor->height() >= bottom &&
                   formulaBlocks->visualItemRect(formulaBlocks->item(0))
                                   .height() >= bottom &&
                   formulaPreview->visibleRegion().boundingRect().height() ==
                           formulaPreview->height();
        });
        REQUIRE(visiblePreview);
        // Inline formulas share the renderer and escape surrounding user text.
        const QString inlineSource = "before < & $\\frac{a}{b}$ after \\$9";
        QTextEdit lightInline, darkInline;
        lightInline.setPlainText(inlineSource);
        darkInline.setPlainText(inlineSource);
        PpocrLatexPreview::setInlineContent(&lightInline, inlineSource,
                                            QColor("#1d1d1f"));
        PpocrLatexPreview::setInlineContent(&darkInline, inlineSource,
                                            QColor("#f5f5f7"));
        REQUIRE(waitFor(
                [&] {
                    return lightInline.toHtml().contains(
                                   "data:image/png;base64,") &&
                           darkInline.toHtml().contains(
                                   "data:image/png;base64,");
                },
                10000));
        REQUIRE(lightInline.toHtml() != darkInline.toHtml());
        REQUIRE(lightInline.toPlainText().startsWith("before < & ") &&
                lightInline.toPlainText().endsWith(" after \\$9"));
        REQUIRE(formulaEditor->height() >=
                formulaPreview->mapTo(formulaEditor, QPoint()).y() +
                        formulaPreview->height());
        if (argc == 2)
            REQUIRE(reopened->grab().save(QString::fromLocal8Bit(argv[1]) +
                                          ".inline-latex.png"));
    } else {
        REQUIRE(formulaPreview->toolTip().contains("requires Matplotlib"));
        REQUIRE(!formulaSave->isEnabled());
    }
    formulaEditor->findChild<QPushButton*>("PpocrLatexCancel")->click();
    REQUIRE(formulaBlocks->currentItem()->data(Qt::UserRole + 1).toString() ==
            QStringLiteral("\\frac{a}{b}"));
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    reopened->findChild<QPushButton*>("PpocrEdit")->click();
    auto* latex = reopened->findChild<PpocrLatexBlockEditor*>(
            "PPOCRLatexBlockEditor");
    REQUIRE(latex);
    formulaSource = latex->findChild<QPlainTextEdit*>("PpocrLatexSource");
    formulaPreview = latex->findChild<PpocrLatexPreview*>("PPOCRLatexPreview");
    formulaSave = latex->findChild<QPushButton*>("PpocrLatexSave");
    const QString rawSource =
            "  $$\\frac{x}{y}$$  "
            "\n\n\\frac{a}{b}\n\n\\frac{c}{d}\n\n\\frac{e}{f}\n";
    formulaSource->setPlainText(rawSource);
    REQUIRE(!formulaSave->isEnabled());
    REQUIRE(waitFor(
            [&] {
                return formulaPreview->valid() ||
                       !formulaPreview->toolTip().isEmpty();
            },
            30000));
    if (formulaPreview->valid()) {
        formulaSave->click();
        QFile formulaFile(richPath);
        REQUIRE(formulaFile.open(QIODevice::ReadOnly));
        const auto savedFormula =
                PpocrDocument::parse(formulaFile.readAll(), &error);
        formulaFile.close();
        REQUIRE(error.isEmpty());
        REQUIRE(PpocrDocument::blocks(savedFormula)[0].text == rawSource);
        REQUIRE(savedFormula.value("future_schema") == "preserved");
        REQUIRE(savedFormula.value("layoutParsingResults")
                        .toArray()[0]
                        .toObject()
                        .value("prunedResult")
                        .toObject()
                        .value("parsing_res_list")
                        .toArray()[0]
                        .toObject()
                        .value("unrecognized_attribute") == 17);
        // Card previews use the same renderer after saving the untouched
        // source.
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        auto* cardPreview =
                reopened->findChild<PpocrLatexPreview*>("PPOCRLatexPreview");
        REQUIRE(cardPreview &&
                waitFor([&] { return cardPreview->valid(); }, 10000));
        REQUIRE(waitFor([&] {
            auto* card = formulaBlocks->itemWidget(formulaBlocks->item(0));
            const int bottom = cardPreview->mapTo(card, QPoint()).y() +
                               cardPreview->height();
            return card->height() >= bottom &&
                   cardPreview->visibleRegion().boundingRect().height() ==
                           cardPreview->height();
        }));
        reopened->findChild<QPushButton*>("PpocrEdit")->click();
        latex = reopened->findChild<PpocrLatexBlockEditor*>(
                "PPOCRLatexBlockEditor");
        REQUIRE(latex);
        QFile before(richPath);
        REQUIRE(before.open(QIODevice::ReadOnly));
        const auto bytes = before.readAll();
        before.close();
        reopenedRecords->setCurrentRow(-1);
        REQUIRE(QMetaObject::invokeMethod(
                latex, "saveRequested", Qt::DirectConnection,
                Q_ARG(QString, QString("stale formula edit"))));
        REQUIRE(before.open(QIODevice::ReadOnly) && before.readAll() == bytes);
    } else {
        latex->findChild<QPushButton*>("PpocrLatexCancel")->click();
    }
    reopenedRecords->setCurrentRow(-1);

    // Exercise the real document -> inline table editor -> atomic save path.
    // Unknown block attributes and cancellation must survive that round trip.
    auto tableBlock = block;
    tableBlock["block_label"] = "table";
    tableBlock["block_content"] = "<fcel>original<ecel><nl>";
    auto tablePage = page;
    auto pruned = tablePage.value("prunedResult").toObject();
    pruned["parsing_res_list"] = QJsonArray{tableBlock};
    tablePage["prunedResult"] = pruned;
    auto tableDocument = original;
    tableDocument["layoutParsingResults"] = QJsonArray{tablePage};
    const QString tablePath =
            work + "/xanylabeling_data/paddleocr/jsons/" + name + ".json";
    REQUIRE(PpocrDocument::save(tablePath, tableDocument, &error));
    reopenedRecords->setCurrentRow(-1);
    for (int i = 0; i < reopenedRecords->count(); ++i)
        if (reopenedRecords->item(i)->data(Qt::UserRole).toString() == name)
            reopenedRecords->setCurrentRow(i);
    auto* reopenedBlocks = reopened->findChild<QListWidget*>("PpocrBlocks");
    REQUIRE(reopenedBlocks->count() == 1);
    reopenedBlocks->setCurrentRow(0);
    for (bool accept : {false, true}) {
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        reopenedBlocks->setCurrentRow(0);
        reopened->findChild<QPushButton*>("PpocrEdit")->click();
        auto* editor =
                reopened->findChild<PpocrTableEditor*>("PPOCRTableBlockEditor");
        REQUIRE(editor && !editor->isWindow() &&
                reopenedBlocks->itemWidget(reopenedBlocks->item(0)) == editor);
        auto* grid = editor->findChild<QTableWidget*>("PpocrTableGrid");
        REQUIRE(grid && grid->item(0, 0));
        grid->item(0, 0)->setText("corrected table");
        if (argc == 2 && !accept) {
            for (int i = 0; i < 4; ++i) QCoreApplication::processEvents();
            REQUIRE(reopened->grab().save(QString::fromLocal8Bit(argv[1]) +
                                          ".inline-table.png"));
        }
        editor->findChild<QPushButton*>(accept ? "PpocrTableSave"
                                               : "PpocrTableCancel")
                ->click();
        REQUIRE(reopenedBlocks->currentRow() == 0);
        QFile persisted(tablePath);
        REQUIRE(persisted.open(QIODevice::ReadOnly));
        const auto result = PpocrDocument::parse(persisted.readAll(), &error);
        REQUIRE(error.isEmpty() &&
                result.value("future_schema") == "preserved");
        const auto savedBlocks = PpocrDocument::blocks(result);
        REQUIRE(savedBlocks.size() == 1 &&
                savedBlocks[0].text ==
                        (accept ? "<fcel>corrected table<ecel><nl>"
                                : "<fcel>original<ecel><nl>"));
        REQUIRE(result.value("layoutParsingResults")
                        .toArray()[0]
                        .toObject()
                        .value("prunedResult")
                        .toObject()
                        .value("parsing_res_list")
                        .toArray()[0]
                        .toObject()
                        .value("unrecognized_attribute") == 17);
    }
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    reopenedBlocks->setCurrentRow(0);
    reopened->findChild<QPushButton*>("PpocrEdit")->click();
    auto* staleEditor =
            reopened->findChild<PpocrTableEditor*>("PPOCRTableBlockEditor");
    REQUIRE(staleEditor);
    QFile beforeStale(tablePath);
    REQUIRE(beforeStale.open(QIODevice::ReadOnly));
    const auto beforeStaleBytes = beforeStale.readAll();
    beforeStale.close();
    reopenedRecords->setCurrentRow(-1);
    // QListWidget defers deleting item widgets. Even a queued signal from that
    // still-live old editor must not write into the newly selected document.
    REQUIRE(QMetaObject::invokeMethod(
            staleEditor, "saveRequested", Qt::DirectConnection,
            Q_ARG(QString, QString("<fcel>stale<nl>"))));
    QFile afterStale(tablePath);
    REQUIRE(afterStale.open(QIODevice::ReadOnly) &&
            afterStale.readAll() == beforeStaleBytes);
    delete reopened;
    // Importing a PDF with no workspace cache must immediately populate the
    // preview and page controls, before any OCR service has returned results.
    const QString pdfWork = temporary.path() + "/pdf-workspace";
    {
        PpocrDialog pdfDialog(nullptr, pdfWork);
        REQUIRE(pdfDialog.importFiles({coldPdf}) == QStringList{"cold.pdf"});
        auto* preview = pdfDialog.findChild<QGraphicsView*>("PpocrPreview");
        auto* total = pdfDialog.findChild<QLabel*>("PpocrPageTotal");
        REQUIRE(preview && total);
#ifdef QANYLABELING_HAS_QTPDF
        REQUIRE(preview->sceneRect().size() == QSizeF(20, 26));
        REQUIRE(total->text().contains('2'));
        pdfDialog.findChild<QPushButton*>("PpocrNext")->click();
        REQUIRE(preview->sceneRect().size() == QSizeF(28, 30));
#else
        REQUIRE(preview->sceneRect().isEmpty());
        REQUIRE(preview->toolTip().contains("QtPdf is not available"));
#endif
    }
#ifdef QANYLABELING_HAS_QTPDF
    PpocrDialog restoredPdf(nullptr, pdfWork);
    REQUIRE(restoredPdf.findChild<QGraphicsView*>("PpocrPreview")
                    ->sceneRect()
                    .size() == QSizeF(20, 26));
#endif
    std::puts(
            "PASS: OCR document editing, JSONL, service "
            "success/error/cancel/timeout/restart, workspace persistence");
}

int main(int argc, char** argv) {
    probeArgc = argc;
    probeArgv = argv;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
