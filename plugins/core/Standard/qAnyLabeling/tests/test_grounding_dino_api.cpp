// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Offscreen test for the Grounding DINO cloud client: an in-process
// QTcpServer mocks the task-detection and task-status endpoints and the
// client must speak the upstream protocol (data-URI frame in, polling out,
// four-point rectangles back) without the real service.

#include <gtest/gtest.h>

#include <QBuffer>
#include <QCoreApplication>
#include <QEventLoop>
#include <QHostAddress>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QList>
#include <QSettings>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QTimer>

#include "GroundingDinoApiClient.h"

namespace {

QList<QByteArray> requestLines;
QList<QByteArray> tokenHeaders;
QList<QByteArray> contentTypeHeaders;
QList<QJsonObject> bodies;
QByteArray initiateReply;
QList<QByteArray> statusReplies;

void writeJson(QTcpSocket* socket, const QByteArray& body) {
    // Keep-alive: QNetworkAccessManager reuses the connection for the
    // follow-up status polls, so the mock answers repeatedly on one socket.
    socket->write(
            "HTTP/1.1 200 OK\r\nContent-Type: "
            "application/json\r\nContent-Length: " +
            QByteArray::number(body.size()) +
            "\r\nConnection: keep-alive\r\n\r\n" + body);
    socket->flush();
}

// HTTP keep-alive mock: a request is parsed and recorded only once its
// header and Content-Length body have fully arrived, so TCP segmentation
// never records a header twice.
void handleConnection(QTcpSocket* socket) {
    QByteArray buffer = socket->property("req").toByteArray();
    buffer += socket->readAll();
    socket->setProperty("req", buffer);
    int processed = socket->property("processed").toInt();
    for (;;) {
        const int headEnd = buffer.indexOf("\r\n\r\n", processed);
        if (headEnd < 0) break;
        int contentLength = 0;
        QByteArray token;
        QByteArray contentType;
        const QList<QByteArray> headers =
                buffer.mid(processed, headEnd - processed).split('\n');
        for (const QByteArray& header : headers) {
            const QByteArray trimmed = header.trimmed();
            if (trimmed.toLower().startsWith("content-length:"))
                contentLength = trimmed.mid(15).trimmed().toInt();
            if (trimmed.toLower().startsWith("token:"))
                token = trimmed.mid(6).trimmed();
            if (trimmed.toLower().startsWith("content-type:"))
                contentType = trimmed.mid(13).trimmed();
        }
        const int bodyEnd = headEnd + 4 + contentLength;
        if (buffer.size() < bodyEnd) break;
        const int lineEnd = buffer.indexOf("\r", processed);
        const QByteArray line = buffer.mid(processed, lineEnd - processed);
        const QByteArray body = buffer.mid(headEnd + 4, contentLength);
        processed = bodyEnd;
        requestLines.append(line);
        tokenHeaders.append(token);
        contentTypeHeaders.append(contentType);
        if (line.startsWith("POST ")) {
            bodies.append(QJsonDocument::fromJson(body).object());
            writeJson(socket,
                      initiateReply.isEmpty()
                              ? QByteArrayLiteral("{\"code\":0,\"data\":{"
                                                  "\"task_uuid\":\"task-1\"}}")
                              : initiateReply);
        } else if (line.contains("/v2/task_status/")) {
            const QByteArray reply =
                    statusReplies.isEmpty() ? QByteArrayLiteral(
                                                      "{\"code\":0,\"data\":{"
                                                      "\"status\":\"success\","
                                                      "\"result\":{\"objects\":"
                                                      "[]}}}")
                                            : statusReplies.takeFirst();
            writeJson(socket, reply);
        } else {
            writeJson(socket, QByteArrayLiteral("{}"));
        }
    }
    socket->setProperty("processed", processed);
}

struct Outcome {
    QJsonArray shapes;
    QString error;
    int finishedCalls = 0;
    bool done = false;
};

}  // namespace

class GroundingDinoApiTest : public ::testing::Test {
protected:
    QTcpServer server;
    GroundingDinoApiClient client;

    void SetUp() override {
        requestLines.clear();
        tokenHeaders.clear();
        contentTypeHeaders.clear();
        bodies.clear();
        initiateReply.clear();
        statusReplies.clear();
        ASSERT_TRUE(server.listen(QHostAddress::LocalHost));
        QObject::connect(&server, &QTcpServer::newConnection, &server, [&]() {
            QTcpSocket* socket = server.nextPendingConnection();
            QObject::connect(socket, &QTcpSocket::readyRead, socket,
                             [socket]() { handleConnection(socket); });
            QObject::connect(socket, &QTcpSocket::disconnected, socket,
                             &QTcpSocket::deleteLater);
        });
        // The upstream second-long poll only exists to spare the real
        // service; the mock answers immediately.
        client.setBaseUrl(
                QStringLiteral("http://127.0.0.1:%1").arg(server.serverPort()));
        client.setToken(QStringLiteral("secret-token"));
        client.pollIntervalMs = 10;
    }

    Outcome predict(
            const QString& prompt,
            const QImage& image = frame(),
            const QString& mode = QStringLiteral("GroundingDino_1_6_Pro"),
            float conf = 0.35f,
            float iou = 0.8f) {
        Outcome outcome;
        QEventLoop loop;
        QObject::connect(&client, &GroundingDinoApiClient::finished, &loop,
                         [&](const QJsonArray& shapes, const QString& error) {
                             outcome.shapes = shapes;
                             outcome.error = error;
                             ++outcome.finishedCalls;
                             outcome.done = true;
                             loop.quit();
                         });
        client.predict(image, prompt, conf, iou, mode);
        // Input validation fails synchronously inside predict().
        if (!outcome.done) {
            QTimer::singleShot(5000, &loop, &QEventLoop::quit);
            loop.exec();
        }
        return outcome;
    }

    static QImage frame() {
        QImage image(8, 6, QImage::Format_ARGB32);
        image.fill(QColor(200, 100, 50, 128));
        return image;
    }
};

TEST_F(GroundingDinoApiTest, ModelNamesFollowTheUpstreamMapping) {
    EXPECT_TRUE((GroundingDinoApiClient::modes().size() == 4))
            << "the mode combo offers the four upstream keys";
    const QStringList names = {
            "GroundingDino-1.6-Pro", "GroundingDino-1.6-Edge",
            "GroundingDino-1.5-Pro", "GroundingDino-1.5-Edge"};
    const QStringList modes = GroundingDinoApiClient::modes();
    for (int i = 0; i < modes.size(); ++i)
        EXPECT_EQ(GroundingDinoApiClient::apiModelName(modes.at(i)),
                  names.at(i));
    EXPECT_EQ(GroundingDinoApiClient::apiModelName(QStringLiteral("custom")),
              QStringLiteral("custom"))
            << "an unknown mode is sent verbatim";
}

TEST_F(GroundingDinoApiTest, DetectionRoundTripsRequestAndShapes) {
    // POST the frame, poll waiting -> running -> success and map the objects
    // to four-point rectangles.
    statusReplies = {
            QByteArrayLiteral("{\"code\":0,\"data\":{\"status\":\"waiting\"}}"),
            QByteArrayLiteral("{\"code\":0,\"data\":{\"status\":\"running\"}}"),
            QByteArrayLiteral(
                    "{\"code\":0,\"data\":{\"status\":\"success\",\"result\":{"
                    "\"objects\":["
                    "{\"bbox\":[10.9,20,110,120.5],\"category\":\"cat\","
                    "\"score\":0.9},"
                    "{\"bbox\":[\"1\",\"2\",\"3\",\"4\"],"
                    "\"category\":\"numeric strings\",\"score\":\"0.75\"},"
                    "{\"bbox\":[1,2,3],\"category\":\"short\",\"score\":0.5},"
                    "{\"bbox\":[1,2,3,4,5],\"category\":\"long\","
                    "\"score\":0.5},"
                    "{\"bbox\":[],\"category\":\"empty\",\"score\":0.5},"
                    "{\"bbox\":[1,2,3,4],\"category\":\"noscore\"},"
                    "{\"bbox\":[1,2,\"x\",4],\"category\":\"text\","
                    "\"score\":0.5},"
                    "{\"bbox\":[0,0,7,5],\"category\":7,\"score\":0}]}}}")};
    const Outcome outcome =
            predict(QStringLiteral("cat.dog..."), frame(),
                    QStringLiteral("GroundingDino_1_6_Edge"), 0.35f, 0.8f);
    EXPECT_TRUE((outcome.error.isEmpty())) << outcome.error.toStdString();
    EXPECT_TRUE((outcome.finishedCalls == 1)) << "finished is emitted once";
    EXPECT_TRUE((outcome.shapes.size() == 3))
            << "numeric and numeric-string objects are valid";
    EXPECT_TRUE((requestLines.size() == 4)) << "one POST and three polls";
    EXPECT_TRUE((bodies.size() == 1)) << "exactly one detection request";
    EXPECT_TRUE((tokenHeaders.size() == 4));
    for (const QByteArray& token : tokenHeaders)
        EXPECT_TRUE((token == QByteArrayLiteral("secret-token")))
                << "every request carries the Token header";
    for (const QByteArray& type : contentTypeHeaders)
        EXPECT_TRUE((type == QByteArrayLiteral("application/json")))
                << "every request declares JSON";
    EXPECT_TRUE((requestLines.first().startsWith(
            "POST /v2/task/grounding_dino/detection ")))
            << requestLines.first().toStdString();
    for (int i = 1; i < requestLines.size(); ++i)
        EXPECT_TRUE(
                (requestLines.at(i).startsWith("GET /v2/task_status/task-1 ")))
                << requestLines.at(i).toStdString();

    const QJsonObject body = bodies.first();
    EXPECT_EQ(body.value(QStringLiteral("model")).toString(),
              QStringLiteral("GroundingDino-1.6-Edge"));
    const QString image = body.value(QStringLiteral("image")).toString();
    EXPECT_TRUE(image.startsWith(QStringLiteral("data:image/png;base64,")));
    const QImage decoded = QImage::fromData(QByteArray::fromBase64(
            image.mid(QStringLiteral("data:image/png;base64,").size())
                    .toLatin1()));
    EXPECT_FALSE(decoded.isNull()) << "the payload is a decodable PNG";
    EXPECT_EQ(decoded.width(), 8) << "the frame keeps its size";
    EXPECT_EQ(decoded.height(), 6) << "the frame keeps its size";
    EXPECT_EQ(decoded.pixelColor(0, 0), QColor(50, 100, 200))
            << "frozen RGB-to-OpenCV PNG encoding exchanges red and blue";
    const QJsonObject prompt = body.value(QStringLiteral("prompt")).toObject();
    EXPECT_EQ(prompt.value(QStringLiteral("type")).toString(),
              QStringLiteral("text"));
    EXPECT_EQ(prompt.value(QStringLiteral("text")).toString(),
              QStringLiteral("cat.dog"))
            << "trailing dots are removed";
    const QJsonArray targets = body.value(QStringLiteral("targets")).toArray();
    ASSERT_EQ(targets.size(), 1);
    EXPECT_EQ(targets.at(0).toString(), QStringLiteral("bbox"));
    EXPECT_FLOAT_EQ(
            float(body.value(QStringLiteral("bbox_threshold")).toDouble()),
            0.35f);
    EXPECT_FLOAT_EQ(
            float(body.value(QStringLiteral("iou_threshold")).toDouble()),
            0.8f);

    ASSERT_EQ(outcome.shapes.size(), 3);
    const QJsonObject shape = outcome.shapes.at(0).toObject();
    EXPECT_EQ(shape.value(QStringLiteral("label")).toString(),
              QStringLiteral("cat"));
    EXPECT_EQ(shape.value(QStringLiteral("shape_type")).toString(),
              QStringLiteral("rectangle"));
    EXPECT_FLOAT_EQ(float(shape.value(QStringLiteral("score")).toDouble()),
                    0.9f);
    const QJsonArray points = shape.value(QStringLiteral("points")).toArray();
    ASSERT_EQ(points.size(), 4) << "the rectangle carries four corners";
    const int expected[4][2] = {{10, 20}, {110, 20}, {110, 120}, {10, 120}};
    for (int i = 0; i < 4; ++i) {
        const QJsonArray xy = points.at(i).toArray();
        ASSERT_EQ(xy.size(), 2);
        EXPECT_EQ(xy.at(0).toInt(), expected[i][0]) << "toward zero";
        EXPECT_EQ(xy.at(1).toInt(), expected[i][1]);
    }
    const QJsonObject stringShape = outcome.shapes.at(1).toObject();
    EXPECT_EQ(stringShape.value(QStringLiteral("label")).toString(),
              QStringLiteral("numeric strings"));
    EXPECT_TRUE(stringShape.value(QStringLiteral("score")).isDouble());
    EXPECT_DOUBLE_EQ(stringShape.value(QStringLiteral("score")).toDouble(),
                     0.75);
    const QJsonArray stringPoints =
            stringShape.value(QStringLiteral("points")).toArray();
    ASSERT_EQ(stringPoints.size(), 4);
    const int expectedStringPoints[4][2] = {{1, 2}, {3, 2}, {3, 4}, {1, 4}};
    for (int i = 0; i < 4; ++i) {
        const QJsonArray xy = stringPoints.at(i).toArray();
        ASSERT_EQ(xy.size(), 2);
        EXPECT_EQ(xy.at(0).toInt(), expectedStringPoints[i][0]);
        EXPECT_EQ(xy.at(1).toInt(), expectedStringPoints[i][1]);
    }
    // A zero score is not None, so the object is kept.
    EXPECT_FLOAT_EQ(float(outcome.shapes.at(2)
                                  .toObject()
                                  .value(QStringLiteral("score"))
                                  .toDouble()),
                    0.0f);
}

TEST_F(GroundingDinoApiTest, FailedStatusSurfacesTheServiceError) {
    statusReplies = {
            QByteArrayLiteral("{\"code\":0,\"data\":{\"status\":\"failed\","
                              "\"error\":\"bad image\"}}")};
    const Outcome outcome = predict(QStringLiteral("cat"));
    EXPECT_TRUE((outcome.error.contains(QStringLiteral("task-1 failed"))))
            << outcome.error.toStdString();
    EXPECT_TRUE((outcome.error.contains(QStringLiteral("bad image"))))
            << outcome.error.toStdString();
    EXPECT_TRUE((outcome.shapes.isEmpty()));
    EXPECT_TRUE((requestLines.size() == 2)) << "polling stops at failed";
}

TEST_F(GroundingDinoApiTest, PollingTimesOutAfterTheAttemptBudget) {
    client.maxPollAttempts = 2;
    statusReplies = {
            QByteArrayLiteral("{\"code\":0,\"data\":{\"status\":\"running\"}}"),
            QByteArrayLiteral("{\"code\":0,\"data\":{\"status\":\"waiting\"}}"),
            QByteArrayLiteral(
                    "{\"code\":0,\"data\":{\"status\":\"success\"}}")};
    const Outcome outcome = predict(QStringLiteral("cat"));
    EXPECT_EQ(outcome.error, QStringLiteral("Task timed out."));
    EXPECT_TRUE((requestLines.size() == 3))
            << "one POST and exactly maxPollAttempts polls";
    EXPECT_TRUE((outcome.shapes.isEmpty()));
}

TEST_F(GroundingDinoApiTest, InitiateErrorCodeStopsBeforePolling) {
    // The service may echo a task id with a failed code: the code alone must
    // stop the flow.
    initiateReply = QByteArrayLiteral(
            "{\"code\":401,\"msg\":\"invalid token\","
            "\"data\":{\"task_uuid\":\"task-1\"}}");
    const Outcome outcome = predict(QStringLiteral("cat"));
    EXPECT_TRUE((outcome.error.contains(
            QStringLiteral("Unknown error initiating task."))))
            << outcome.error.toStdString();
    EXPECT_TRUE((outcome.error.contains(QStringLiteral("invalid token"))))
            << outcome.error.toStdString();
    EXPECT_TRUE((requestLines.size() == 1)) << "no status poll is sent";
}

TEST_F(GroundingDinoApiTest, PollErrorCodeStopsPolling) {
    statusReplies = {QByteArrayLiteral("{\"code\":500,\"msg\":\"boom\"}")};
    const Outcome outcome = predict(QStringLiteral("cat"));
    EXPECT_TRUE((outcome.error.contains(
            QStringLiteral("Unknown error checking status."))))
            << outcome.error.toStdString();
    EXPECT_TRUE((outcome.error.contains(QStringLiteral("boom"))))
            << outcome.error.toStdString();
    EXPECT_TRUE((requestLines.size() == 2)) << "the failure ends the poll";
}

TEST_F(GroundingDinoApiTest, InvalidInputSendsNothing) {
    // Upstream raises before the request: no token, empty prompt, a prompt
    // outside the English dotted pattern, a non-image and an image that
    // cannot be encoded.
    client.setToken(QString());
    EXPECT_EQ(
            predict(QStringLiteral("cat")).error,
            QStringLiteral("API Token is not configured. Please set it before "
                           "calling."));
    client.setToken(QStringLiteral("secret-token"));
    EXPECT_TRUE((predict(QStringLiteral("")).error ==
                 QStringLiteral("Empty text prompt.")));
    EXPECT_TRUE((predict(QStringLiteral("cat dog"))
                         .error.startsWith(QStringLiteral(
                                 "Invalid text prompt format."))))
            << "a space is outside the upstream pattern";
    EXPECT_TRUE((predict(QStringLiteral("."))
                         .error.startsWith(QStringLiteral(
                                 "Invalid text prompt format."))))
            << "dots only leave an empty prompt";
    EXPECT_TRUE((predict(QString::fromUtf8("\u732b"))
                         .error.startsWith(QStringLiteral(
                                 "Invalid text prompt format."))))
            << "the pattern is ASCII letters only";
    EXPECT_EQ(predict(QStringLiteral("cat"), QImage()).error,
              QStringLiteral("Failed to encode image."));
    EXPECT_TRUE((requestLines.isEmpty())) << "nothing reaches the service";
}

TEST_F(GroundingDinoApiTest, EmptySuccessReturnsNoShapesWithoutError) {
    const Outcome outcome = predict(QStringLiteral("cat"));
    EXPECT_TRUE((outcome.error.isEmpty())) << outcome.error.toStdString();
    EXPECT_TRUE((outcome.shapes.isEmpty()));
    EXPECT_TRUE((requestLines.size() == 2)) << "one POST and one poll";
}

TEST(GroundingDinoCredentialsTest,
     ExplicitSettingOverridesEnvironmentFallback) {
    QTemporaryDir directory;
    ASSERT_TRUE(directory.isValid());
    const QByteArray previous = qgetenv("GROUNDING_DINO_API_TOKEN");
    const bool present = qEnvironmentVariableIsSet("GROUNDING_DINO_API_TOKEN");
    struct Restore {
        QByteArray previous;
        bool present;
        ~Restore() {
            if (present)
                qputenv("GROUNDING_DINO_API_TOKEN", previous);
            else
                qunsetenv("GROUNDING_DINO_API_TOKEN");
        }
    } restore{previous, present};
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       directory.path());
    QSettings settings;
    const QString key = QStringLiteral("qAnyLabeling/groundingDinoToken");
    qputenv("GROUNDING_DINO_API_TOKEN", "environment-test-token");
    EXPECT_EQ(GroundingDinoApiClient::configuredToken(),
              QStringLiteral("environment-test-token"));
    settings.setValue(key, "settings-test-token");
    EXPECT_EQ(GroundingDinoApiClient::configuredToken(),
              QStringLiteral("settings-test-token"));
    settings.setValue(key, "");
    EXPECT_TRUE(GroundingDinoApiClient::configuredToken().isEmpty());
    settings.remove(key);
    qunsetenv("GROUNDING_DINO_API_TOKEN");
    EXPECT_TRUE(GroundingDinoApiClient::configuredToken().isEmpty());
}

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    QCoreApplication::setOrganizationName("qAnyLabelingTests");
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
