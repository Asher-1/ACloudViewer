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
#include <QDir>
#include <QEventLoop>
#include <QFileInfo>
#include <QHostAddress>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QTimer>
#include <cstdio>

#include "RemoteServerClient.h"

namespace {

bool cleanupSeen = false;
bool predictResetTracker = false;
bool promptCarriedObjId = false;
QByteArray lastPredictBody;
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
                            ? QByteArrayLiteral(
                                      "{\"data\":{\"demo-det\":{\"classes\":["
                                      "\"cat\"],"
                                      "\"filter_classes\":[\"cat\"],"
                                      "\"batch_processing_mode\":\"default\"},"
                                      "\"demo-seg\":{\"classes\":[]}}}")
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
                    "\"1\":{\"masks\":[]}}}"
                    "\n\n");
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
            {"demo-det", QJsonObject{{"filter_classes", QJsonArray{"cat"}}}}};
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
    const QJsonArray invalid{
            QJsonObject{{"kind", "../outside"}, {"png_base64", ""}},
            QJsonObject{
                    {"kind", "alpha"},
                    {"png_base64",
                     QString::fromLatin1(QByteArray("invalid").toBase64())}},
            cutoutArtifacts({QImage(2, 2, QImage::Format_RGB32)}).at(0)};
    for (const auto& artifact : invalid)
        EXPECT_TRUE((RemoteServerClient::saveArtifacts({artifact}, source)
                             .isEmpty()));
    EXPECT_TRUE((QDir(folder.path())
                         .entryList(QDir::AllEntries | QDir::NoDotAndDotDot)
                         .isEmpty()))
            << "invalid artifacts must not create an output folder";
}

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
