// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Offscreen test for the remote inference client: an in-process QTcpServer
// mocks the /v1/models, /v1/predict and /v1/video/* endpoints and the client
// must round-trip the upstream protocol (data-URI frame in, shapes out,
// session id in, SSE propagation stream back) without any external service.

#include <gtest/gtest.h>

#include <QApplication>
#include <QBuffer>
#include <QComboBox>
#include <QDir>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QHostAddress>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QPushButton>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QTimer>
#include <cstdio>

#include "RemoteServerClient.h"
#include "RemoteServerDialog.h"

namespace {

bool cleanupSeen = false;
bool predictResetTracker = false;
bool promptCarriedObjId = false;
QByteArray lastPredictBody;
QByteArray lastPromptBody;
QJsonObject predictReply;
QJsonObject modelsReply;
QByteArray pngBytes(const QImage& image) {
    QByteArray bytes;
    QBuffer buffer(&bytes);
    buffer.open(QIODevice::WriteOnly);
    image.save(&buffer, "PNG");
    return bytes;
}
QJsonArray cutoutArtifacts(const QList<QImage>& cutouts) {
    QJsonArray artifacts;
    for (const QImage& cutout : cutouts)
        artifacts.append(QJsonObject{
                {"kind", "cutout"},
                {"png_base64",
                 QString::fromLatin1(pngBytes(cutout).toBase64())}});
    return artifacts;
}
QJsonObject cutoutPixels(int alpha0, int alpha1) {
    QImage image(2, 1, QImage::Format_RGBA8888);
    image.setPixelColor(0, 0, QColor(10, 20, 30, alpha0));
    image.setPixelColor(1, 0, QColor(40, 50, 60, alpha1));
    return QJsonObject{{"artifacts", cutoutArtifacts({image})}};
}
void writeJson(QTcpSocket* socket, const QByteArray& body) {
    // Keep-alive: QNetworkAccessManager reuses the connection for follow-up
    // requests, so the mock answers repeatedly on one socket.
    socket->write(
            "HTTP/1.1 200 OK\r\nContent-Type: "
            "application/json\r\nContent-Length: " +
            QByteArray::number(body.size()) +
            "\r\nConnection: keep-alive\r\n\r\n" + body);
    socket->flush();
}

// HTTP keep-alive mock: requests accumulate in socket properties and every
// fully-arrived request (header + Content-Length body) is dispatched in
// order; TCP segmentation never duplicates or drops a response.
void handleConnection(QTcpSocket* socket) {
    QByteArray buffer = socket->property("req").toByteArray();
    buffer += socket->readAll();
    socket->setProperty("req", buffer);
    int processed = socket->property("processed").toInt();
    for (;;) {
        const int headEnd = buffer.indexOf("\r\n\r\n", processed);
        if (headEnd < 0) break;
        int contentLength = 0;
        const QList<QByteArray> headers =
                buffer.mid(processed, headEnd - processed).split('\n');
        for (const QByteArray& header : headers) {
            const QByteArray trimmed = header.trimmed();
            if (trimmed.toLower().startsWith("content-length:"))
                contentLength = trimmed.mid(15).trimmed().toInt();
        }
        const int bodyEnd = headEnd + 4 + contentLength;
        if (buffer.size() < bodyEnd) break;
        const int lineEnd = buffer.indexOf('\r', processed);
        const QByteArray line = buffer.mid(processed, lineEnd - processed);
        const QByteArray request = buffer.mid(processed, bodyEnd - processed);
        processed = bodyEnd;
        if (line.contains("/v1/models")) {
            writeJson(
                    socket,
                    modelsReply.isEmpty()
                            ? QByteArrayLiteral("{\"data\":{\"demo-seg\":{"
                                                "\"classes\":[]},"
                                                "\"demo-det\":{\"classes\":["
                                                "\"cat\"],"
                                                "\"filter_classes\":[\"cat\"],"
                                                "\"batch_processing_mode\":"
                                                "\"default\"}}}")
                            : QJsonDocument(QJsonObject{{"data", modelsReply}})
                                      .toJson(QJsonDocument::Compact));
        } else if (line.contains("/v1/predict")) {
            lastPredictBody = request;
            predictResetTracker = request.contains("\"reset_tracker\":true");
            writeJson(
                    socket,
                    predictReply.isEmpty()
                            ? QByteArrayLiteral(
                                      "{\"data\":{\"shapes\":[{\"label\":"
                                      "\"cat\","
                                      "\"shape_type\":\"rectangle\","
                                      "\"points\":[[10,20],[110,120]],"
                                      "\"score\":0.9,"
                                      "\"group_id\":3,\"difficult\":false}]}}")
                            : QJsonDocument(QJsonObject{{"data", predictReply}})
                                      .toJson(QJsonDocument::Compact));
        } else if (line.contains("/v1/video/init")) {
            writeJson(socket,
                      QByteArrayLiteral(
                              "{\"data\":{\"session_id\":\"sess-1\"}}"));
        } else if (line.contains("/v1/video/prompt")) {
            lastPromptBody = request;
            promptCarriedObjId = request.contains("\"obj_id\":10000");
            writeJson(socket,
                      QByteArrayLiteral(
                              "{\"data\":{\"masks\":[{\"label\":\"car\","
                              "\"shape_type\":\"rectangle\","
                              "\"points\":[[5,5],[60,80]],\"score\":0.8}]}}"));
        } else if (line.contains("/v1/video/cleanup/")) {
            cleanupSeen = true;
            writeJson(socket, QByteArrayLiteral("{\"ok\":true}"));
        } else if (line.contains("/v1/video/propagate/stream")) {
            // SSE stream: header without content length, then events, and
            // the connection closes after the stream.
            socket->write(
                    "HTTP/1.1 200 OK\r\nContent-Type: "
                    "text/event-stream\r\nConnection: close\r\n\r\n");
            socket->write(
                    "data: {\"type\":\"started\",\"total_frames\":2,"
                    "\"start_frame_index\":0}\n\n"
                    "data: {\"type\":\"progress\",\"current_frame\":0}\n\n"
                    "data: {\"type\":\"completed\",\"results\":"
                    "{\"0\":{\"masks\":[{\"label\":\"car\","
                    "\"shape_type\":\"rectangle\","
                    "\"points\":[[1,2],[30,40]]}]},"
                    "\"1\":{\"masks\":[]}}}");
            socket->flush();
            socket->disconnectFromHost();
            socket->setProperty("processed", processed);
            return;
        } else {
            writeJson(socket, QByteArrayLiteral("{}"));
        }
    }
    socket->setProperty("processed", processed);
}

}  // namespace

class RemoteServerTest : public ::testing::Test {
protected:
    QTcpServer server;
    RemoteServerClient client;
    void SetUp() override {
        cleanupSeen = predictResetTracker = promptCarriedObjId = false;
        lastPredictBody.clear();
        lastPromptBody.clear();
        predictReply = QJsonObject();
        modelsReply = QJsonObject();
        ASSERT_TRUE(server.listen(QHostAddress::LocalHost));
        QObject::connect(&server, &QTcpServer::newConnection, &server, [&]() {
            QTcpSocket* socket = server.nextPendingConnection();
            QObject::connect(socket, &QTcpSocket::readyRead, socket,
                             [socket]() { handleConnection(socket); });
            QObject::connect(socket, &QTcpSocket::disconnected, socket,
                             &QTcpSocket::deleteLater);
        });
        RemoteServerClient::Settings settings;
        settings.serverUrl =
                QStringLiteral("http://127.0.0.1:%1").arg(server.serverPort());
        settings.apiKey = QStringLiteral("test-key");
        settings.timeoutSec = 10;
        client.applySettings(settings);
    }
};

TEST_F(RemoteServerTest, ModelListRoundTrips) {
    // /v1/models round trip.
    QJsonObject modelData;
    QString modelError;
    QEventLoop modelsLoop;
    QObject::connect(&client, &RemoteServerClient::modelsFetched, &modelsLoop,
                     [&](const QJsonObject& data, const QString& error) {
                         modelData = data;
                         modelError = error;
                         modelsLoop.quit();
                     });
    client.fetchModels();
    QTimer::singleShot(5000, &modelsLoop, &QEventLoop::quit);
    modelsLoop.exec();
    EXPECT_TRUE((modelError.isEmpty())) << "model list must succeed";
    EXPECT_TRUE((modelData.contains(QStringLiteral("demo-det"))))
            << "model list must carry demo-det";
    EXPECT_EQ(client.modelIds(), (QStringList{"demo-seg", "demo-det"}));
}

TEST_F(RemoteServerTest, ModelSelectionPreservesWireOrderAndSavedSelection) {
    RemoteServerDialog dialog;
    dialog.setSettings(client.settings());
    auto* models = dialog.findChild<QComboBox*>("RemoteServerModels");
    auto* fetch = dialog.findChild<QPushButton*>("RemoteServerFetchModels");
    ASSERT_TRUE(models && fetch);
    const auto refresh = [&]() {
        QEventLoop loop;
        QTimer poll;
        QObject::connect(&poll, &QTimer::timeout, &loop, [&]() {
            if (fetch->isEnabled()) loop.quit();
        });
        poll.start(10);
        QTimer::singleShot(5000, &loop, &QEventLoop::quit);
        fetch->click();
        loop.exec();
        EXPECT_TRUE(fetch->isEnabled());
    };
    refresh();
    ASSERT_EQ(models->count(), 2);
    EXPECT_EQ(models->itemData(0).toString(), "demo-seg");
    EXPECT_EQ(models->itemData(1).toString(), "demo-det");
    EXPECT_EQ(dialog.selectedModelId(), "demo-seg");
    models->setCurrentIndex(1);
    refresh();
    EXPECT_EQ(dialog.selectedModelId(), "demo-det");
    models->clear();
    dialog.setSelectedModelId("demo-det");
    refresh();
    EXPECT_EQ(dialog.selectedModelId(), "demo-det");
}

TEST_F(RemoteServerTest, AnnotationModelsExcludeDocumentCapabilities) {
    const QJsonArray excluded{true,
                              QJsonObject{},
                              QJsonObject{{"enabled", true}},
                              QJsonObject{{"enabled", "false"}},
                              "TRUE",
                              "yes",
                              "Enabled",
                              "1"};
    const QJsonArray included{false,
                              QJsonObject{{"enabled", false}},
                              "false",
                              " true ",
                              1,
                              0,
                              QJsonValue::Null};
    for (const auto& choices : {excluded, included}) {
        for (const auto& capability : choices) {
            modelsReply = QJsonObject{
                    {"demo",
                     QJsonObject{{"capabilities", QJsonObject{{"ppocr_pipeline",
                                                               capability}}}}}};
            QEventLoop loop;
            QJsonObject models;
            const auto connection = QObject::connect(
                    &client, &RemoteServerClient::modelsFetched, &loop,
                    [&](const QJsonObject& data, const QString&) {
                        models = data;
                        loop.quit();
                    });
            client.fetchModels();
            QTimer::singleShot(5000, &loop, &QEventLoop::quit);
            loop.exec();
            QObject::disconnect(connection);
            ASSERT_TRUE(models.contains("demo"));
            EXPECT_EQ(client.annotationModelIds(models).contains("demo"),
                      choices == included);
        }
    }
}

TEST_F(RemoteServerTest, CancelledMetadataDoesNotSettleTheNextRequest) {
    int settlements = 0;
    QEventLoop loop;
    QObject::connect(&client, &RemoteServerClient::modelsFetched, &loop,
                     [&](const QJsonObject&, const QString& error) {
                         ++settlements;
                         EXPECT_TRUE(error.isEmpty());
                         loop.quit();
                     });
    client.fetchModels();
    client.cancelModelFetch();
    client.fetchModels();
    QTimer::singleShot(5000, &loop, &QEventLoop::quit);
    loop.exec();
    EXPECT_EQ(settlements, 1);
    EXPECT_EQ(client.modelIds(), (QStringList{"demo-seg", "demo-det"}));
}

TEST_F(RemoteServerTest, PredictionRoundTripsShapeFields) {
    // /v1/predict round trip with a real image payload.
    const QImage frame(64, 48, QImage::Format_RGB888);
    QJsonArray shapes;
    QString predictError;
    QEventLoop predictLoop;
    QObject::connect(&client, &RemoteServerClient::predictFinished,
                     &predictLoop,
                     [&](const QJsonArray& result, const QString& error) {
                         shapes = result;
                         predictError = error;
                         predictLoop.quit();
                     });
    client.predict(frame, QString(), QStringLiteral("demo-det"),
                   QVariantMap{{QStringLiteral("conf_threshold"), 0.25}});
    QTimer::singleShot(5000, &predictLoop, &QEventLoop::quit);
    predictLoop.exec();
    EXPECT_TRUE((predictError.isEmpty())) << "prediction must succeed";
    EXPECT_TRUE((shapes.size() == 1)) << "prediction must return one shape";
    if (shapes.size() == 1) {
        const QJsonObject shape = shapes.at(0).toObject();
        EXPECT_TRUE((shape.value(QStringLiteral("label")).toString() ==
                     QStringLiteral("cat")))
                << "shape label must round-trip";
        EXPECT_TRUE((shape.value(QStringLiteral("shape_type")).toString() ==
                     QStringLiteral("rectangle")))
                << "shape type must round-trip";
        EXPECT_TRUE(
                (shape.value(QStringLiteral("points")).toArray().size() == 2))
                << "shape points must round-trip";
        EXPECT_TRUE((shape.value(QStringLiteral("score")).toDouble() > 0.89))
                << "shape score must round-trip";
    }
}

TEST_F(RemoteServerTest, UnsavedImageUsesRgbPngDataUri) {
    bool finished = false;
    QEventLoop loop;
    QObject::connect(&client, &RemoteServerClient::predictFinished, &loop,
                     [&](const QJsonArray&, const QString& error) {
                         EXPECT_TRUE(error.isEmpty());
                         finished = true;
                         loop.quit();
                     });

    QImage image(1, 1, QImage::Format_ARGB32);
    image.setPixelColor(0, 0, QColor(12, 34, 56, 78));
    client.predict(image, QString(), QStringLiteral("demo-det"), {});
    QTimer::singleShot(5000, &loop, &QEventLoop::quit);
    loop.exec();

    ASSERT_TRUE(finished);
    const int bodyStart = lastPredictBody.indexOf("\r\n\r\n");
    ASSERT_GE(bodyStart, 0);
    const QJsonObject request =
            QJsonDocument::fromJson(lastPredictBody.mid(bodyStart + 4))
                    .object();
    const QString uri = request.value(QStringLiteral("image")).toString();
    const QString prefix = QStringLiteral("data:image/png;base64,");
    ASSERT_TRUE(uri.startsWith(prefix));
    QImage decoded;
    ASSERT_TRUE(decoded.loadFromData(
            QByteArray::fromBase64(uri.mid(prefix.size()).toLatin1()), "PNG"));
    const QColor pixel = decoded.pixelColor(0, 0);
    EXPECT_EQ(pixel.red(), 12);
    EXPECT_EQ(pixel.green(), 34);
    EXPECT_EQ(pixel.blue(), 56);
    EXPECT_EQ(pixel.alpha(), 255);

    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    const QString path = folder.filePath(QStringLiteral("image.longextension"));
    const QByteArray original = pngBytes(image);
    QFile file(path);
    ASSERT_TRUE(file.open(QIODevice::WriteOnly));
    ASSERT_EQ(file.write(original), original.size());
    file.close();
    finished = false;
    client.predict(image, path, QStringLiteral("demo-det"), {});
    QTimer::singleShot(5000, &loop, &QEventLoop::quit);
    loop.exec();
    ASSERT_TRUE(finished);
    const int secondBody = lastPredictBody.indexOf("\r\n\r\n");
    ASSERT_GE(secondBody, 0);
    EXPECT_EQ(QJsonDocument::fromJson(lastPredictBody.mid(secondBody + 4))
                      .object()
                      .value(QStringLiteral("image"))
                      .toString(),
              QStringLiteral("data:image/jpeg;base64,") +
                      QString::fromLatin1(original.toBase64()));
}

TEST_F(RemoteServerTest, InvalidPredictionSettlesBothResultConsumersOnce) {
    int results = 0;
    int finished = 0;
    QString resultError;
    QString finishedError;
    QObject::connect(&client, &RemoteServerClient::predictResult, &client,
                     [&](const QJsonObject&, const QString& error) {
                         ++results;
                         resultError = error;
                     });
    QObject::connect(&client, &RemoteServerClient::predictFinished, &client,
                     [&](const QJsonArray&, const QString& error) {
                         ++finished;
                         finishedError = error;
                     });
    const auto configured = client.settings();
    for (int invalid = 0; invalid < 3; ++invalid) {
        auto settings = configured;
        if (invalid == 0) settings.serverUrl.clear();
        client.applySettings(settings);
        const QImage image =
                invalid == 2 ? QImage() : QImage(8, 8, QImage::Format_RGB888);
        client.predict(image, {}, invalid == 1 ? QString() : QString("demo"),
                       {});
        EXPECT_EQ(results, invalid + 1);
        EXPECT_EQ(finished, invalid + 1);
        EXPECT_FALSE(resultError.isEmpty());
        EXPECT_EQ(resultError, finishedError);
    }
}

TEST_F(RemoteServerTest, VideoSessionPromptsSseAndCleanupRoundTrip) {
    // /v1/video/init + prompt + SSE propagation + cleanup round trip.
    QString sessionId;
    QString initError;
    QEventLoop initLoop;
    QObject::connect(&client, &RemoteServerClient::videoInitFinished, &initLoop,
                     [&](const QString& id, const QString& error) {
                         sessionId = id;
                         initError = error;
                         initLoop.quit();
                     });
    client.videoInit(QStringList{QStringLiteral("data:image/png;base64,AAAA")},
                     QStringLiteral("demo-video"));
    QTimer::singleShot(5000, &initLoop, &QEventLoop::quit);
    initLoop.exec();
    EXPECT_TRUE((initError.isEmpty()))
            << "video init must succeed" << ": " << initError.toStdString();
    EXPECT_TRUE((sessionId == QStringLiteral("sess-1")))
            << "video init must carry the session id";
    EXPECT_TRUE((client.hasVideoSession())) << "video session must be tracked";

    QJsonArray masks;
    QString promptError;
    QEventLoop promptLoop;
    QObject::connect(&client, &RemoteServerClient::videoPromptFinished,
                     &promptLoop,
                     [&](const QJsonArray& result, const QString& error) {
                         masks = result;
                         promptError = error;
                         promptLoop.quit();
                     });
    client.videoPromptText(
            QStringLiteral("a person."), 0, QStringLiteral("demo-video"),
            QVariantMap{{QStringLiteral("conf_threshold"), 0.25}});
    QTimer::singleShot(5000, &promptLoop, &QEventLoop::quit);
    promptLoop.exec();
    EXPECT_TRUE((promptError.isEmpty())) << "video text prompt must succeed"
                                         << ": " << promptError.toStdString();
    EXPECT_TRUE((masks.size() == 1)) << "video prompt must return one mask";
    client.videoPromptText(QStringLiteral("  a person..."), 0,
                           QStringLiteral("wevisone_vl"), {});
    QTimer::singleShot(5000, &promptLoop, &QEventLoop::quit);
    promptLoop.exec();
    const int promptBodyStart = lastPromptBody.indexOf("\r\n\r\n");
    ASSERT_GE(promptBodyStart, 0);
    EXPECT_EQ(QJsonDocument::fromJson(lastPromptBody.mid(promptBodyStart + 4))
                      .object()
                      .value(QStringLiteral("text_prompt"))
                      .toString(),
              QStringLiteral("  a person"));

    // Point prompt carries the upstream obj_id sentinel.
    QEventLoop pointLoop;
    QObject::connect(
            &client, &RemoteServerClient::videoPromptFinished, &pointLoop,
            [&](const QJsonArray&, const QString&) { pointLoop.quit(); });
    client.videoPromptPoints(QVariantList{QVariantList{0.5, 0.5}},
                             QVariantList{1}, 1, QStringLiteral("demo-video"),
                             QVariantMap{});
    QTimer::singleShot(5000, &pointLoop, &QEventLoop::quit);
    pointLoop.exec();
    EXPECT_TRUE((promptCarriedObjId)) << "point prompt must carry obj_id 10000";

    // SSE propagation: started/progress/completed events, results keyed by
    // frame index.
    QJsonObject propagateResults;
    QString propagateError;
    int propagateTotal = -1;
    QEventLoop propagateLoop;
    QObject::connect(
            &client, &RemoteServerClient::videoPropagateStarted, &propagateLoop,
            [&](int totalFrames, int) { propagateTotal = totalFrames; });
    QObject::connect(&client, &RemoteServerClient::videoPropagateFinished,
                     &propagateLoop,
                     [&](const QJsonObject& results, const QString& error) {
                         propagateResults = results;
                         propagateError = error;
                         propagateLoop.quit();
                     });
    client.videoPropagate(QStringLiteral("demo-video"), 0, -1);
    QTimer::singleShot(5000, &propagateLoop, &QEventLoop::quit);
    propagateLoop.exec();
    EXPECT_TRUE((propagateError.isEmpty()))
            << "propagation must succeed" << ": "
            << propagateError.toStdString();
    EXPECT_TRUE((propagateTotal == 2))
            << "propagation must report total frames";
    EXPECT_TRUE((propagateResults.contains(QStringLiteral("0"))))
            << "propagation results must carry frame 0";
    if (propagateResults.contains(QStringLiteral("0"))) {
        const QJsonArray frameMasks =
                propagateResults.value(QStringLiteral("0"))
                        .toObject()
                        .value(QStringLiteral("masks"))
                        .toArray();
        EXPECT_TRUE((frameMasks.size() == 1)) << "frame 0 must carry one mask";
    }
    // Cleanup resets the local session and notifies the server.
    QEventLoop cleanupLoop;
    QTimer::singleShot(300, &cleanupLoop, &QEventLoop::quit);
    client.resetVideoSession();
    cleanupLoop.exec();
    EXPECT_TRUE((!client.hasVideoSession()))
            << "cleanup must clear the local session";
    EXPECT_TRUE((cleanupSeen)) << "cleanup must reach the server";
}

TEST_F(RemoteServerTest, TrackerResetIsConsumedByOnePrediction) {
    const QImage frame(64, 48, QImage::Format_RGB888);
    // One-shot tracker reset rides the next predict params and clears —
    // the second predict must NOT carry the flag again.
    QEventLoop resetLoop;
    QObject::connect(
            &client, &RemoteServerClient::predictFinished, &resetLoop,
            [&](const QJsonArray&, const QString&) { resetLoop.quit(); });
    client.setResetTracker();
    client.predict(frame, QString(), QStringLiteral("demo-det"), QVariantMap{});
    QTimer::singleShot(5000, &resetLoop, &QEventLoop::quit);
    resetLoop.exec();
    EXPECT_TRUE((predictResetTracker))
            << "reset_tracker must ride the next predict params";
    client.predict(frame, QString(), QStringLiteral("demo-det"), QVariantMap{});
    QTimer::singleShot(5000, &resetLoop, &QEventLoop::quit);
    resetLoop.exec();
    EXPECT_TRUE((!predictResetTracker)) << "reset_tracker must be one-shot";
}

TEST_F(RemoteServerTest, PredictionCarriesTaskFilterClassesAndModelPromptRule) {
    // Upstream predict_shapes params: current_task when a task is selected,
    // filter_classes when the model declares it, and a text prompt stripped
    // of trailing periods unless the model is wevisone_vl.
    const QImage frame(64, 48, QImage::Format_RGB888);
    QEventLoop loop;
    QObject::connect(&client, &RemoteServerClient::predictFinished, &loop,
                     [&](const QJsonArray&, const QString&) { loop.quit(); });
    modelsReply = QJsonObject{
            {"wevisone_vl",
             QJsonObject{{"available_tasks",
                          QJsonArray{QJsonObject{{"id", "matting"},
                                                 {"name", "Matting"},
                                                 {"batch_processing_mode",
                                                  "text_prompt"}},
                                     QJsonObject{{"id", "detection"},
                                                 {"name", "Detection"}}}},
                         {"batch_processing_mode", "default"}}},
            {"demo-det", QJsonObject{{"filter_classes", QJsonArray{"cat"}},
                                     {"classes", QJsonArray{"cat", "dog"}}}}};
    QJsonObject data;
    QObject::connect(&client, &RemoteServerClient::modelsFetched, &client,
                     [&](const QJsonObject& value, const QString& error) {
                         data = value;
                         loop.quit();
                     });
    client.fetchModels();
    QTimer::singleShot(5000, &loop, &QEventLoop::quit);
    loop.exec();
    ASSERT_FALSE(data.isEmpty());
    client.setModelId(QStringLiteral("wevisone_vl"),
                      data.value(QStringLiteral("wevisone_vl")).toObject());
    // No task selected: the model-level mode applies.
    EXPECT_TRUE((client.batchProcessingMode() == QStringLiteral("default")))
            << "no task must fall back to the model-level mode";
    client.setTask(QStringLiteral("detection"));
    EXPECT_TRUE((client.batchProcessingMode() == QStringLiteral("default")))
            << "a task without its own mode falls back to the model mode";
    client.setTask(QStringLiteral("matting"));
    EXPECT_TRUE((client.batchProcessingMode() == QStringLiteral("text_prompt")))
            << "a task-level mode wins over the model mode";
    auto predict = [&](const QString& prompt, const QString& modelId) {
        QVariantMap params;
        if (!prompt.isEmpty())
            params.insert(QStringLiteral("text_prompt"), prompt);
        client.predict(frame, QString(), modelId, params);
        QTimer::singleShot(5000, &loop, &QEventLoop::quit);
        loop.exec();
        // The mock records the whole HTTP request: skip the headers.
        return QJsonDocument::fromJson(
                       lastPredictBody.mid(lastPredictBody.indexOf('{')))
                .object();
    };
    QJsonObject payload = predict(QStringLiteral("a person..."),
                                  QStringLiteral("wevisone_vl"));
    QJsonObject params = payload.value(QStringLiteral("params")).toObject();
    EXPECT_TRUE((params.value(QStringLiteral("text_prompt")).toString() ==
                 QStringLiteral("a person...")))
            << "wevisone_vl keeps its prompt verbatim";
    EXPECT_TRUE((params.value(QStringLiteral("current_task")).toString() ==
                 QStringLiteral("matting")))
            << "current_task must ride the params";
    EXPECT_TRUE((!params.contains(QStringLiteral("filter_classes"))))
            << "no filter_classes when the model declares none";
    payload =
            predict(QStringLiteral("a person..."), QStringLiteral("demo-det"));
    params = payload.value(QStringLiteral("params")).toObject();
    EXPECT_TRUE((params.value(QStringLiteral("text_prompt")).toString() ==
                 QStringLiteral("a person")))
            << "other models strip trailing periods";
    EXPECT_TRUE((params.value(QStringLiteral("current_task")).toString() ==
                 QStringLiteral("matting")))
            << "current_task is model-independent state (upstream "
               "set_task)";
    // setModelId is the only owner of filter_classes.
    client.setModelId(QStringLiteral("demo-det"),
                      data.value(QStringLiteral("demo-det")).toObject());
    payload = predict(QString(), QStringLiteral("demo-det"));
    params = payload.value(QStringLiteral("params")).toObject();
    EXPECT_TRUE((params.value(QStringLiteral("filter_classes")).toArray() ==
                 QJsonArray{QStringLiteral("cat")}))
            << "filter_classes must ride the params";
    client.setFilterClasses({QStringLiteral("dog")});
    payload = predict(QString(), QStringLiteral("demo-det"));
    EXPECT_EQ(payload.value("params")
                      .toObject()
                      .value("filter_classes")
                      .toArray(),
              QJsonArray{QStringLiteral("dog")});
    client.setFilterClasses({QStringLiteral("cat"), QStringLiteral("dog")});
    EXPECT_TRUE(client.filterClasses().toArray().isEmpty());
    client.setFilterClasses({});
    EXPECT_TRUE(client.filterClasses().toArray().isEmpty());
    // Re-selecting the source model intentionally restores its default.
    client.setModelId(QStringLiteral("demo-det"),
                      data.value(QStringLiteral("demo-det")).toObject());
    EXPECT_EQ(client.filterClasses().toArray(),
              QJsonArray{QStringLiteral("cat")});
}

TEST_F(RemoteServerTest, ArtifactsExportPreviewsScopedAndClearedOnEmptyResult) {
    // Upstream test_preview_is_scoped_to_image_model_and_task_...
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    const QString source = folder.filePath(QStringLiteral("image.png"));
    ASSERT_TRUE(QImage(4, 4, QImage::Format_RGB32).save(source, "PNG"));
    client.setModelId(QStringLiteral("wevisone_vl"), QJsonObject());
    client.setTask(QStringLiteral("matting"));
    QEventLoop loop;
    QObject::connect(&client, &RemoteServerClient::predictFinished, &loop,
                     [&](const QJsonArray&, const QString&) { loop.quit(); });
    predictReply = cutoutPixels(128, 128);
    QImage frame(source);
    QString preview;
    QObject::connect(&client, &RemoteServerClient::predictResult, &client,
                     [&](const QJsonObject&, const QString&) {
                         preview = client.previewPath(source);
                     });
    auto predict = [&]() {
        client.predict(frame, source, QStringLiteral("wevisone_vl"),
                       QVariantMap{});
        QTimer::singleShot(5000, &loop, &QEventLoop::quit);
        loop.exec();
    };
    predict();
    EXPECT_TRUE((!preview.isEmpty() && QFileInfo(preview).isFile()))
            << "a result with artifacts exports preview.png";
    ASSERT_FALSE(preview.isEmpty());
    EXPECT_TRUE(
            (QFileInfo(preview).fileName() == QStringLiteral("preview.png") &&
             QFileInfo(preview).absolutePath().startsWith(
                     folder.path() + QStringLiteral("/image_outputs_"))))
            << "exports land in <stem>_outputs_XXXX next to the image";
    EXPECT_TRUE((client.previewPath(source) == preview))
            << "get_preview_path resolves the exported preview";
    EXPECT_TRUE(
            (client.previewPath(folder.filePath(QStringLiteral("other.png")))
                     .isEmpty()))
            << "no preview for another image";
    client.setTask(QStringLiteral("detection"));
    EXPECT_TRUE((client.previewPath(source).isEmpty()))
            << "preview is scoped to the task";
    client.setTask(QStringLiteral("matting"));
    client.setModelId(QStringLiteral("other_model"), QJsonObject());
    EXPECT_TRUE((client.previewPath(source).isEmpty()))
            << "preview is scoped to the model";
    client.setModelId(QStringLiteral("wevisone_vl"), QJsonObject());
    EXPECT_TRUE((client.previewPath(source) == preview))
            << "the other model key keeps the export";
    predictReply = QJsonObject{{"shapes", QJsonArray{}}};
    predict();
    EXPECT_TRUE((client.previewPath(source).isEmpty()))
            << "a result without artifacts clears the preview";

    // Selection may change while the asynchronous reply is still in flight.
    // Its artifacts belong to the dispatched model/task, including a later
    // empty result that clears that key without erasing another task's export.
    predictReply = cutoutPixels(128, 128);
    client.predict(frame, source, QStringLiteral("wevisone_vl"), {});
    client.setModelId(QStringLiteral("other_model"), QJsonObject());
    client.setTask(QStringLiteral("detection"));
    QTimer::singleShot(5000, &loop, &QEventLoop::quit);
    loop.exec();
    EXPECT_TRUE(client.previewPath(source).isEmpty())
            << "an old reply cannot attach a preview to the new selection";
    client.setModelId(QStringLiteral("wevisone_vl"), QJsonObject());
    client.setTask(QStringLiteral("matting"));
    const QString dispatchedPreview = client.previewPath(source);
    EXPECT_TRUE(QFileInfo(dispatchedPreview).isFile())
            << "the dispatched model and task own their preview";

    client.setTask(QStringLiteral("detection"));
    predict();
    const QString otherTaskPreview = client.previewPath(source);
    ASSERT_TRUE(QFileInfo(otherTaskPreview).isFile());
    client.setTask(QStringLiteral("matting"));
    predictReply = QJsonObject{{"shapes", QJsonArray{}}};
    client.predict(frame, source, QStringLiteral("wevisone_vl"), {});
    client.setTask(QStringLiteral("detection"));
    QTimer::singleShot(5000, &loop, &QEventLoop::quit);
    loop.exec();
    EXPECT_EQ(client.previewPath(source), otherTaskPreview)
            << "a stale empty result cannot clear another task's preview";
    client.setTask(QStringLiteral("matting"));
    EXPECT_TRUE(client.previewPath(source).isEmpty());
}

TEST_F(RemoteServerTest, MultipleCutoutsPreviewUsesMaximumAlpha) {
    // Upstream test_multiple_cutouts_preview_uses_maximum_alpha.
    QImage first(1, 2, QImage::Format_RGBA8888);
    first.setPixelColor(0, 0, QColor(10, 20, 30, 200));
    first.setPixelColor(0, 1, QColor(40, 50, 60, 0));
    QImage second(1, 2, QImage::Format_RGBA8888);
    second.setPixelColor(0, 0, QColor(10, 20, 30, 100));
    second.setPixelColor(0, 1, QColor(40, 50, 60, 170));
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    const QString previewPath = RemoteServerClient::saveArtifacts(
            cutoutArtifacts({first, second}),
            folder.filePath(QStringLiteral("image.jpg")));
    ASSERT_FALSE(previewPath.isEmpty());
    const QImage preview(previewPath);
    ASSERT_FALSE(preview.isNull());
    EXPECT_TRUE((QFileInfo(previewPath)
                         .absolutePath()
                         .startsWith(folder.path() +
                                     QStringLiteral("/image_outputs_"))));
    EXPECT_TRUE((preview.pixelColor(0, 0) == QColor(10, 20, 30, 200)));
    EXPECT_TRUE((preview.pixelColor(0, 1) == QColor(40, 50, 60, 170)));
    EXPECT_TRUE((QFileInfo(previewPath)
                         .dir()
                         .entryList({QStringLiteral("0*.png")}, QDir::Files)
                         .size() == 2))
            << "every artifact is written as NNN_kind.png";
    // Repeated exports never collide and preserve the PNG alpha.
    const QString again = RemoteServerClient::saveArtifacts(
            cutoutArtifacts({first}),
            folder.filePath(QStringLiteral("image.jpg")));
    ASSERT_FALSE(again.isEmpty());
    EXPECT_TRUE((QFileInfo(again).absolutePath() !=
                 QFileInfo(previewPath).absolutePath()));
    const QImage exported(QFileInfo(again).absolutePath() +
                          QStringLiteral("/000_cutout.png"));
    ASSERT_FALSE(exported.isNull());
    EXPECT_TRUE((exported.pixelColor(0, 1) == QColor(40, 50, 60, 0)))
            << "a fully transparent pixel keeps its RGB";
}

TEST_F(RemoteServerTest, InvalidArtifactsDoNotCreateOutput) {
    // Upstream test_invalid_artifacts_do_not_create_output.
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    const QString source = folder.filePath(QStringLiteral("image.jpg"));
    QByteArray base64WithInvalidCharacter =
            pngBytes(QImage(2, 2, QImage::Format_RGB32)).toBase64();
    base64WithInvalidCharacter.insert(8, '!');
    const QJsonArray invalid{
            QJsonObject{{"kind", "../outside"}, {"png_base64", ""}},
            QJsonObject{
                    {"kind", "alpha"},
                    {"png_base64",
                     QString::fromLatin1(QByteArray("invalid").toBase64())}},
            QJsonObject{{"kind", "alpha"},
                        {"png_base64",
                         QString::fromLatin1(base64WithInvalidCharacter)}},
            cutoutArtifacts({QImage(2, 2, QImage::Format_RGB32)}).at(0)};
    for (const auto& artifact : invalid)
        EXPECT_TRUE((RemoteServerClient::saveArtifacts({artifact}, source)
                             .isEmpty()));
    EXPECT_TRUE(RemoteServerClient::saveArtifacts(
                        cutoutArtifacts({QImage(2, 2, QImage::Format_ARGB32),
                                         QImage(3, 2, QImage::Format_ARGB32)}),
                        source)
                        .isEmpty());
    EXPECT_TRUE((QDir(folder.path())
                         .entryList(QDir::AllEntries | QDir::NoDotAndDotDot)
                         .isEmpty()))
            << "invalid artifacts must not create an output folder";
}

// Opt-in real-service evidence: the caller starts the frozen official server
// and supplies independent original-framework predictions for the same assets.
TEST(RemoteServerLiveTest, DISABLED_OfficialDetectionMatchesOriginalFramework) {
    QFile file(qEnvironmentVariable("QANYLABELING_REMOTE_ACCEPTANCE"));
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    const auto fixture = QJsonDocument::fromJson(file.readAll()).object();
    const QString model = fixture.value("model").toString();
    const auto cases = fixture.value("cases").toArray();
    ASSERT_FALSE(model.isEmpty());
    ASSERT_FALSE(cases.isEmpty());
    RemoteServerClient client;
    client.applySettings({fixture.value("url").toString(),
                          fixture.value("token").toString(), 30});
    QEventLoop modelLoop;
    QJsonObject models;
    QString modelError;
    bool fetched = false;
    QObject::connect(&client, &RemoteServerClient::modelsFetched, &modelLoop,
                     [&](const QJsonObject& data, const QString& error) {
                         fetched = true;
                         models = data;
                         modelError = error;
                         modelLoop.quit();
                     });
    client.fetchModels();
    QTimer::singleShot(35000, &modelLoop, &QEventLoop::quit);
    modelLoop.exec();
    ASSERT_TRUE(fetched);
    ASSERT_TRUE(modelError.isEmpty()) << modelError.toStdString();
    ASSERT_TRUE(models.value(model).isObject());
    client.setModelId(model, models.value(model).toObject());
    for (const auto& value : cases) {
        const auto item = value.toObject();
        SCOPED_TRACE(item.value("name").toString().toStdString());
        const QString path = item.value("image").toString();
        const QImage image(path);
        ASSERT_FALSE(image.isNull());
        auto info = models.value(model).toObject();
        info.insert("filter_classes", item.value("filter_classes"));
        client.setModelId(model, info);
        const auto expected = item.value("expected").toArray();
        for (int repeat = 0; repeat < 2; ++repeat) {
            QEventLoop loop;
            QJsonArray shapes;
            QString error;
            bool received = false;
            QObject::connect(
                    &client, &RemoteServerClient::predictFinished, &loop,
                    [&](const QJsonArray& data, const QString& failure) {
                        received = true;
                        shapes = data;
                        error = failure;
                        loop.quit();
                    });
            client.predict(image, path, model,
                           item.value("params").toObject().toVariantMap());
            QTimer::singleShot(35000, &loop, &QEventLoop::quit);
            loop.exec();
            ASSERT_TRUE(received);
            ASSERT_TRUE(error.isEmpty()) << error.toStdString();
            ASSERT_EQ(shapes.size(), expected.size());
            for (int i = 0; i < shapes.size(); ++i) {
                const auto actual = shapes[i].toObject();
                const auto reference = expected[i].toObject();
                EXPECT_EQ(actual.value("label"), reference.value("label"));
                EXPECT_EQ(actual.value("shape_type").toString(),
                          QStringLiteral("rectangle"));
                EXPECT_NEAR(actual.value("score").toDouble(),
                            reference.value("score").toDouble(), 1e-5);
                const auto points = actual.value("points").toArray();
                const auto truth = reference.value("points").toArray();
                ASSERT_EQ(points.size(), truth.size());
                for (int j = 0; j < points.size(); ++j) {
                    const auto xy = points[j].toArray();
                    const auto target = truth[j].toArray();
                    ASSERT_EQ(xy.size(), 2);
                    ASSERT_EQ(target.size(), 2);
                    for (int axis = 0; axis < 2; ++axis)
                        EXPECT_NEAR(xy[axis].toDouble(),
                                    target[axis].toDouble(), 1e-4);
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
