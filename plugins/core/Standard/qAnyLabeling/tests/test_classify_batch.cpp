// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Offscreen headless contract of ANYLABEL_INFER TASK classify-vlm against an
// in-process OpenAI-compatible mock: the saved GUI chat selection is the
// default, URL/API_KEY/MODEL override it, results are validated strictly,
// flags persist into the sidecar and credentials never reach the manifest.
// No model is loaded.

#include <ecvStdPluginInterface.h>
#include <gtest/gtest.h>

#include <QApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHostAddress>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QPluginLoader>
#include <QSettings>
#include <QStringList>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <initializer_list>
#include <memory>

#include "AnnotationChatConfig.h"
#include "AnnotationDocument.h"
#include "BatchCommandHost.h"

#define REQUIRE(...) ASSERT_TRUE((__VA_ARGS__))

namespace {
int probeArgc = 0;
char** probeArgv = nullptr;

QJsonObject readJson(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    return QJsonDocument::fromJson(file.readAll()).object();
}
bool writeJson(const QString& path, const QJsonObject& object) {
    QDir().mkpath(QFileInfo(path).absolutePath());
    QFile file(path);
    return file.open(QIODevice::WriteOnly) &&
           file.write(QJsonDocument(object).toJson()) > 0;
}

// HTTP keep-alive mock: QNetworkAccessManager reuses the connection, so
// every fully arrived request (header + Content-Length body) is answered in
// order on one socket. Request lines, bearer headers and chat bodies are
// recorded for the assertions.
class ChatMock {
public:
    explicit ChatMock(QString answer) : answer(std::move(answer)) {
        EXPECT_TRUE(server.listen(QHostAddress::LocalHost));
        QObject::connect(&server, &QTcpServer::newConnection, &server, [&]() {
            QTcpSocket* socket = server.nextPendingConnection();
            QObject::connect(socket, &QTcpSocket::readyRead, socket,
                             [this, socket]() { handle(socket); });
            QObject::connect(socket, &QTcpSocket::disconnected, socket,
                             &QTcpSocket::deleteLater);
        });
    }
    QString url() const {
        return QStringLiteral("http://127.0.0.1:%1/v1")
                .arg(server.serverPort());
    }
    QTcpServer server;
    QString answer;
    QStringList requests, authorizations, models;
    QJsonObject lastBody;

private:
    static void reply(QTcpSocket* socket, const QByteArray& body) {
        socket->write(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Content-Length: " +
                QByteArray::number(body.size()) +
                "\r\nConnection: keep-alive\r\n\r\n" + body);
        socket->flush();
    }
    void handle(QTcpSocket* socket) {
        QByteArray buffer = socket->property("req").toByteArray();
        buffer += socket->readAll();
        for (;;) {
            const int headEnd = buffer.indexOf("\r\n\r\n");
            if (headEnd < 0) break;
            int length = 0;
            const QByteArray head = buffer.left(headEnd);
            for (const QByteArray& line : head.split('\n')) {
                const QByteArray trimmed = line.trimmed();
                if (trimmed.startsWith("Content-Length:"))
                    length = trimmed.mid(15).trimmed().toInt();
            }
            // The body (base64 image) arrives in a later segment: record the
            // headers only once the complete request is buffered.
            if (buffer.size() < headEnd + 4 + length) break;
            for (const QByteArray& line : head.split('\n')) {
                const QByteArray trimmed = line.trimmed();
                if (trimmed.startsWith("Authorization:"))
                    authorizations
                            << QString::fromLatin1(trimmed.mid(14).trimmed());
            }
            const QByteArray line = head.left(head.indexOf("\r\n"));
            const QByteArray body = buffer.mid(headEnd + 4, length);
            buffer.remove(0, headEnd + 4 + length);
            requests << QString::fromLatin1(line);
            if (line.contains("/models")) {
                reply(socket,
                      R"({"data":[{"id":"mock-vlm"},{"id":"mock-other"}]})");
            } else {
                const QJsonDocument document = QJsonDocument::fromJson(body);
                lastBody = document.object();
                models << lastBody.value("model").toString();
                const QJsonObject message{{"content", answer}};
                const QJsonObject envelope{
                        {"choices",
                         QJsonArray{QJsonObject{{"message", message}}}}};
                reply(socket,
                      QJsonDocument(envelope).toJson(QJsonDocument::Compact));
            }
        }
        socket->setProperty("req", buffer);
    }
};

class ClassifyBatchTest : public ::testing::Test {
protected:
    void SetUp() override {
        REQUIRE(temp.isValid());
        REQUIRE(probeArgc == 2);
        QCoreApplication::setOrganizationName("ACloudViewerTests");
        QCoreApplication::setApplicationName("qAnyLabelingClassifyBatch");
        QSettings::setDefaultFormat(QSettings::IniFormat);
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                           temp.path());
        QSettings saved;
        saved.setValue("qAnyLabeling/workDirectory", temp.path());
        // Saved GUI selection (ServicePanel::loadProvider): provider custom
        // pointing at the mock, with its own key, model and generation.
        QJsonObject providers = AnnotationChatConfig::defaultProviders();
        QJsonObject custom = providers.value("custom").toObject();
        custom.insert("api_address", mock->url());
        custom.insert("api_key", "secret-key");
        custom.insert("model_name", "mock-vlm");
        providers.insert("custom", custom);
        QJsonObject models = AnnotationChatConfig::defaultModels();
        QJsonObject settings = models.value("settings").toObject();
        settings.insert("provider", "custom");
        settings.insert("temperature", 5);
        settings.insert("max_length", 64);
        settings.insert("system_prompt", "You are a classifier.");
        models.insert("settings", settings);
        REQUIRE(writeJson(AnnotationChatConfig::path("providers.json"),
                          providers));
        REQUIRE(writeJson(AnnotationChatConfig::path("models.json"), models));

        QPluginLoader loader(QString::fromLocal8Bit(probeArgv[1]));
        plugin = qobject_cast<ccStdPluginInterface*>(loader.instance());
        REQUIRE(plugin != nullptr) << loader.errorString().toStdString();
        plugin->registerCommands(&host);
        REQUIRE(host.command != nullptr);
    }
    static void SetUpTestSuite() {
        int argc = probeArgc;
        char** argv = probeArgv;
        static QApplication app(argc, argv);
    }
    QString writeImage(const QString& relative) {
        const QString path = temp.filePath(relative);
        QImage image(8, 6, QImage::Format_RGB32);
        image.fill(Qt::gray);
        EXPECT_TRUE(QDir().mkpath(QFileInfo(path).absolutePath()));
        EXPECT_TRUE(image.save(path, "JPEG"));
        return path;
    }
    QString join(const QString& name) const { return temp.filePath(name); }

    QTemporaryDir temp;
    std::unique_ptr<ChatMock> mock = std::make_unique<ChatMock>(
            "```json\n{\"cat\": true, \"dog\": false}\n```");
    BatchCommandHost host;
    ccStdPluginInterface* plugin = nullptr;
};

TEST_F(ClassifyBatchTest, SavedSelectionIsTheDefaultAndPersistsSidecar) {
    const QString image = writeImage("in/photo.jpg");
    const QString out = join("out");
    const QString result = join("result.json");
    ASSERT_TRUE(host.run({"TASK", "classify-vlm", "TEXT", "cat, dog", "IMAGE",
                          image, "OUT_DIR", out, "RESULT_JSON", result}))
            << host.errors.join('\n').toStdString();
    // Service address, bearer key and model come from the saved selection;
    // temperature, max tokens and system prompt come from models.json only.
    EXPECT_EQ(mock->requests,
              QStringList{"POST /v1/chat/completions HTTP/1.1"});
    EXPECT_EQ(mock->authorizations, QStringList{"Bearer secret-key"});
    EXPECT_EQ(mock->models, QStringList{"mock-vlm"});
    EXPECT_DOUBLE_EQ(mock->lastBody.value("temperature").toDouble(), 0.5);
    EXPECT_EQ(mock->lastBody.value("max_tokens").toInt(), 64);
    const QJsonArray messages = mock->lastBody.value("messages").toArray();
    ASSERT_EQ(messages.size(), 2);
    EXPECT_EQ(messages.at(0).toObject().value("role").toString(), "system");
    EXPECT_EQ(messages.at(0).toObject().value("content").toString(),
              "You are a classifier.");
    const QJsonArray content =
            messages.at(1).toObject().value("content").toArray();
    ASSERT_EQ(content.size(), 2);
    EXPECT_TRUE(content.at(0).toObject().value("image_url").isObject());
    const QString prompt = content.at(1).toObject().value("text").toString();
    EXPECT_TRUE(prompt.contains(QStringLiteral("\"cat\"")));
    EXPECT_TRUE(prompt.contains(QStringLiteral("\"dog\"")));

    // Sidecar: OUT_DIR/<stem>.json carrying the flags, marked unchecked,
    // with the image geometry of the real input.
    const QJsonObject data = readJson(QDir(out).filePath("photo.json"));
    EXPECT_EQ(data.value("flags").toObject(),
              QJsonObject({{"cat", true}, {"dog", false}}));
    EXPECT_EQ(data.value("checked"), QJsonValue(false));
    EXPECT_EQ(data.value("imagePath").toString(), "photo.jpg");
    EXPECT_EQ(data.value("imageWidth").toInt(), 8);
    EXPECT_EQ(data.value("imageHeight").toInt(), 6);
    EXPECT_EQ(data.value("version").toString(), annotationFormatVersion());

    const QJsonObject manifest = readJson(result);
    EXPECT_EQ(manifest.value("task_name").toString(), "classify-vlm");
    EXPECT_EQ(manifest.value("model").toString(), "mock-vlm");
    EXPECT_EQ(manifest.value("url").toString(), mock->url());
    EXPECT_EQ(manifest.value("ok").toInt(), 1);
    const QJsonArray items = manifest.value("items").toArray();
    ASSERT_EQ(items.size(), 1);
    EXPECT_EQ(items.at(0).toObject().value("status").toString(), "ok");
    EXPECT_EQ(items.at(0).toObject().value("flags").toObject(),
              data.value("flags").toObject());
    EXPECT_EQ(items.at(0)
                      .toObject()
                      .value("outputs")
                      .toObject()
                      .value("annotation")
                      .toString(),
              QDir(out).filePath("photo.json"));
}

TEST_F(ClassifyBatchTest, ExplicitUrlAndKeyOverrideAndAreRedacted) {
    const QString result = join("redacted.json");
    ASSERT_TRUE(host.run({"TASK", "classify-vlm", "TEXT", "cat,dog", "URL",
                          mock->url(), "API_KEY", "explicit-key", "MODEL",
                          "mock-other", "IMAGE", writeImage("b.jpg"), "OUT_DIR",
                          join("out"), "RESULT_JSON", result}))
            << host.errors.join('\n').toStdString();
    EXPECT_EQ(mock->authorizations, QStringList{"Bearer explicit-key"});
    EXPECT_EQ(mock->models, QStringList{"mock-other"});
    // No explicit key: the explicit URL keeps the built-in placeholder
    // instead of leaking the saved key to another service.
    ASSERT_TRUE(host.run({"TASK", "classify-vlm", "TEXT", "cat,dog", "URL",
                          mock->url(), "MODEL", "mock-vlm", "IMAGE",
                          temp.filePath("b.jpg"), "OUT_DIR", join("out")}));
    EXPECT_EQ(mock->authorizations.last(), QStringLiteral("Bearer ollama"));
    QFile file(result);
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    const QString text = QString::fromUtf8(file.readAll());
    EXPECT_FALSE(text.contains("explicit-key"));
    EXPECT_FALSE(text.contains("secret-key"));
    EXPECT_EQ(readJson(result)
                      .value("options")
                      .toObject()
                      .value("API_KEY")
                      .toString(),
              QStringLiteral("***"));
}

TEST_F(ClassifyBatchTest, StrictValidationFailsTheItemWithoutWriting) {
    const QString image = writeImage("strict.jpg");
    const QString result = join("strict-result.json");
    // single-label classification with two true categories is rejected
    // exactly like the GUI batch (ClassificationBatch.result).
    mock->answer = "```json\n{\"cat\": true, \"dog\": true}\n```";
    ASSERT_FALSE(host.run({"TASK", "classify-vlm", "SINGLE_LABEL", "1", "TEXT",
                           "cat,dog", "IMAGE", image, "OUT_DIR", join("out")}));
    EXPECT_TRUE(host.errors.join(' ').contains("failed"));
    EXPECT_FALSE(QFileInfo::exists(join("out/strict.json")));
    ASSERT_FALSE(host.run({"TASK", "classify-vlm", "SINGLE_LABEL", "1", "TEXT",
                           "cat,dog", "URL", mock->url(), "API_KEY",
                           "explicit-key", "IMAGE", image, "OUT_DIR",
                           join("out"), "RESULT_JSON", result}));
    EXPECT_FALSE(QFileInfo::exists(join("out/strict.json")));
    const QJsonObject manifest = readJson(result);
    EXPECT_EQ(manifest.value("ok").toInt(), 0);
    EXPECT_EQ(manifest.value("failed").toInt(), 1);
    const QJsonArray items = manifest.value("items").toArray();
    ASSERT_EQ(items.size(), 1);
    EXPECT_EQ(items.at(0).toObject().value("status").toString(), "failed");
    EXPECT_EQ(items.at(0).toObject().value("error").toString(),
              QStringLiteral("Failed to parse AI result"));
    EXPECT_EQ(mock->models.size(), 2);
}

TEST_F(ClassifyBatchTest, MissingClassesDuplicateClassesAndModelFailEarly) {
    const QString image = writeImage("early.jpg");
    const auto fails = [&](std::initializer_list<QString> extra) {
        QStringList args{"TASK", "classify-vlm", "IMAGE",
                         image,  "OUT_DIR",      join("out")};
        for (const QString& value : extra) args << value;
        return !host.run(args) && !host.errors.isEmpty();
    };
    EXPECT_TRUE((fails({"TEXT", ""})));
    EXPECT_TRUE(host.errors.last().contains("needs TEXT"));
    EXPECT_TRUE((fails({"TEXT", "cat,, cat"})));
    EXPECT_TRUE(host.errors.last().contains("duplicate"));
    EXPECT_TRUE((fails({"TEXT", "cat", "MODEL", ""})));
    EXPECT_TRUE(host.errors.last().contains("needs MODEL"));
    // Validation never reaches the service.
    EXPECT_TRUE(mock->requests.isEmpty());
    EXPECT_FALSE(QFileInfo::exists(join("out/early.json")));
}

TEST_F(ClassifyBatchTest, ModelListAsksTheServiceWithoutOutDir) {
    const QString result = join("models.json.result");
    ASSERT_TRUE(host.run({"TASK", "classify-vlm", "LIST_MODELS", "1",
                          "RESULT_JSON", result}))
            << host.errors.join('\n').toStdString();
    EXPECT_EQ(mock->requests, QStringList{"GET /v1/models HTTP/1.1"});
    EXPECT_EQ(mock->authorizations, QStringList{"Bearer secret-key"});
    const QJsonObject out = readJson(result);
    EXPECT_EQ(out.value("task").toString(), "anylabel");
    QStringList ids;
    for (const QJsonValue& value : out.value("models").toArray())
        ids << value.toObject().value("id").toString();
    EXPECT_EQ(ids, (QStringList{"mock-vlm", "mock-other"}));
}

}  // namespace

int main(int argc, char** argv) {
    probeArgc = argc;
    probeArgv = argv;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
