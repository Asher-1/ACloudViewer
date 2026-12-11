// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QByteArray>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMap>
#include <QRegularExpression>
#include <QSet>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "aicore/anycalib_capi.h"
#include "aicore/asset_digests.h"
#include "aicore/assets_capi.h"
#include "aicore/attribute_capi.h"
#include "aicore/dfine_capi.h"
#include "aicore/facedetect_capi.h"
#include "aicore/gkd_capi.h"
#include "aicore/grounding_capi.h"
#include "aicore/instantmesh_capi.h"
#include "aicore/lingbot_capi.h"
#include "aicore/llm_capi.h"
#include "aicore/loma_capi.h"
#include "aicore/model_catalog_capi.h"
#include "aicore/multi_view_recon_capi.h"
#include "aicore/ocr_capi.h"
#include "aicore/openpcdet_capi.h"
#include "aicore/querysplat_capi.h"
#include "aicore/relation_capi.h"
#include "aicore/rfdetr_capi.h"
#include "aicore/rmbg_capi.h"
#include "aicore/sam3_capi.h"
#include "aicore/sam3d_capi.h"
#include "aicore/table_capi.h"
#include "aicore/tagging_capi.h"
#include "aicore/trellis_capi.h"
#include "aicore/vision_language_capi.h"
#include "aicore/vlx_seek_capi.h"
#include "aicore/wevisone_capi.h"
#include "aicore/yolo_capi.h"
#include "sample_catalog_json.hpp"

namespace {

QByteArray sampleCatalogJson() {
    static_assert(sizeof(kAICoreSampleCatalogBytes) <= INT_MAX);
    return QByteArray::fromRawData(
            reinterpret_cast<const char*>(kAICoreSampleCatalogBytes),
            static_cast<int>(sizeof(kAICoreSampleCatalogBytes)));
}

struct OwnedCatalogEntry {
    std::string task;
    std::string asset_id;
    std::string relative_path;
    std::string download_url;
    std::string sha256;
    uint64_t size_bytes = 0;
    aicore_asset_catalog_entry public_entry{};

    void bind() {
        public_entry = {sizeof(aicore_asset_catalog_entry),
                        AICORE_ASSET_CATALOG_ENTRY_ABI_VERSION,
                        task.c_str(),
                        asset_id.c_str(),
                        relative_path.c_str(),
                        download_url.c_str(),
                        sha256.c_str(),
                        size_bytes};
    }
};

struct CatalogBuilder {
    std::vector<OwnedCatalogEntry> entries;

    void emitAsset(const char* task,
                   const char* folder,
                   const char* filename,
                   const char* url,
                   long long size_bytes = 0,
                   const char* catalog_digest = nullptr) {
        if (filename == nullptr) return;
        const char* digest = catalog_digest
                                     ? catalog_digest
                                     : aicore::AssetDigestForFile(filename);
        const std::string relative = std::string(folder) + "/" + filename;
        entries.push_back(
                {task ? task : "",
                 relative,
                 relative,
                 url ? url : "",
                 digest ? digest : "",
                 size_bytes > 0 ? static_cast<uint64_t>(size_bytes) : 0,
                 {}});
    }

    void emitSharedCatalog(aicore_model_family family,
                           const char* task,
                           const char* folder) {
        for (int i = 0; i < aicore_model_count(family); ++i) {
            const aicore_model_entry* entry = aicore_model_at(family, i);
            if (entry) {
                emitAsset(task, folder, entry->filename, entry->download_url);
            }
        }
    }

    void emitFixedCatalogs() {
        emitSharedCatalog(AICORE_MODEL_FAMILY_DEPTH, "depth", "da3_models");
        emitSharedCatalog(AICORE_MODEL_FAMILY_GAUSSIAN, "gaussian",
                          "freesplatter_models");
        emitSharedCatalog(AICORE_MODEL_FAMILY_ALIKED, "aliked",
                          "lightglue_models");
        emitSharedCatalog(AICORE_MODEL_FAMILY_LIGHTGLUE, "lightglue",
                          "lightglue_models");
        emitSharedCatalog(AICORE_MODEL_FAMILY_DEEPLSD, "deeplsd",
                          "deeplsd_models");
    }

    void emitRuntimeCatalogs() {
        for (int i = 0; i < aicore_attribute_preset_count(); ++i) {
            const auto* e = aicore_attribute_preset_at(i);
            if (e)
                emitAsset("attribute", "attribute_models", e->filename,
                          e->download_url, e->size_bytes, e->sha256);
        }
        for (int i = 0; i < aicore_vision_language_preset_count(); ++i) {
            const auto* e = aicore_vision_language_preset_at(i);
            emitAsset("florence2", "florence2_models", e->filename,
                      e->download_url, e->size_bytes, e->sha256);
        }
        for (int i = 0; i < aicore_grounding_preset_count(); ++i) {
            const auto* e = aicore_grounding_preset_at(i);
            emitAsset("grounding", "grounding_models", e->filename,
                      e->download_url, e->size_bytes, e->sha256);
        }
        for (int i = 0; i < aicore_relation_model_count(); ++i) {
            const auto* e = aicore_relation_model_at(i);
            emitAsset("relation", "relation_models", e->filename,
                      e->download_url, e->size_bytes);
        }
        for (int i = 0; i < aicore_tagging_model_count(); ++i) {
            const auto* e = aicore_tagging_model_at(i);
            emitAsset("tagging", "ram_models", e->filename, e->download_url,
                      e->size_bytes);
        }
        for (int i = 0; i < aicore_llm_model_count(); ++i) {
            const auto* e = aicore_llm_model_at(i);
            emitAsset("llm", "llm_models", e->filename, e->download_url,
                      e->size_bytes);
        }
        for (int i = 0; i < aicore_vlx_seek_model_count(); ++i) {
            const auto* e = aicore_vlx_seek_model_at(i);
            if (e)
                emitAsset("vlx_seek", "vlx_seek_models", e->filename,
                          e->download_url, e->size_bytes);
        }
        for (int i = 0; i < aicore_wevisone_model_count(); ++i) {
            const auto* e = aicore_wevisone_model_at(i);
            if (e)
                emitAsset("wevisone", "wevisone_models", e->filename,
                          e->download_url, e->size_bytes);
        }

        for (int i = 0; i < aicore_loma_model_count(); ++i) {
            const aicore_loma_model_entry* e = aicore_loma_model_at(i);
            if (e)
                emitAsset("loma", "loma_models", e->filename, e->download_url);
        }
        for (int i = 0; i < aicore_facedetect_model_count(); ++i) {
            const aicore_facedetect_model_entry* e =
                    aicore_facedetect_model_at(i);
            if (e)
                emitAsset("facedetect", "facedetect_models", e->filename,
                          e->download_url);
        }
        for (int i = 0; i < aicore_rfdetr_model_count(); ++i) {
            const aicore_rfdetr_model_entry* e = aicore_rfdetr_model_at(i);
            if (e)
                emitAsset("rfdetr", "rfdetr_models", e->filename,
                          e->download_url);
        }
        for (int i = 0; i < aicore_dfine_model_count(); ++i) {
            const aicore_dfine_model_entry* e = aicore_dfine_model_at(i);
            if (e)
                emitAsset("dfine", "dfine_models", e->filename,
                          e->download_url);
        }
        for (int i = 0; i < aicore_openpcdet_model_count(); ++i) {
            const aicore_openpcdet_model_entry* e =
                    aicore_openpcdet_model_at(i);
            if (e) {
                emitAsset("openpcdet", "openpcdet_models", e->filename,
                          e->download_url);
            }
        }
        for (int i = 0; i < aicore_rmbg_model_count(); ++i) {
            const aicore_rmbg_model_entry* e = aicore_rmbg_model_at(i);
            if (e)
                emitAsset("rmbg", "rmbg_models", e->filename, e->download_url);
        }
        for (int i = 0; i < aicore_ocr_model_count(); ++i) {
            const aicore_ocr_model_entry* e = aicore_ocr_model_at(i);
            if (e) emitAsset("ocr", "ocr_models", e->filename, e->download_url);
        }
        for (int i = 0; i < aicore_anycalib_model_count(); ++i) {
            const aicore_anycalib_model_entry* e = aicore_anycalib_model_at(i);
            if (e)
                emitAsset("anycalib", "anycalib_models", e->filename,
                          e->download_url);
        }
        for (int i = 0; i < aicore_table_model_count(); ++i) {
            const aicore_table_model_entry* e = aicore_table_model_at(i);
            if (e)
                emitAsset("table", "ocr_models", e->filename, e->download_url);
        }
        for (int i = 0; i < aicore_sam3_model_count(); ++i) {
            const aicore_sam3_model_entry* e = aicore_sam3_model_at(i);
            if (e)
                emitAsset("sam3", "sam3_models", e->filename, e->download_url,
                          static_cast<long long>(e->size_bytes));
        }
        for (int i = 0; i < aicore_sam3d_model_count(); ++i) {
            const aicore_sam3d_model_entry* e = aicore_sam3d_model_at(i);
            if (e)
                emitAsset("sam3d", "sam3d_models", e->filename, e->download_url,
                          static_cast<long long>(e->size_bytes));
        }
        for (int i = 0; i < aicore_trellis_model_count(); ++i) {
            const aicore_trellis_model_entry* e = aicore_trellis_model_at(i);
            // RMBG is a Trellis runtime dependency but its one physical cache
            // and regression ownership belong to the RMBG task above.
            if (e && !(e->role && std::strcmp(e->role, "rmbg") == 0))
                emitAsset("trellis", "trellis_models", e->filename,
                          e->download_url,
                          static_cast<long long>(e->size_bytes));
        }
        for (int i = 0; i < aicore_instantmesh_model_count(); ++i) {
            const aicore_instantmesh_model_entry* e =
                    aicore_instantmesh_model_at(i);
            if (e)
                emitAsset("instantmesh", "instantmesh_models", e->filename,
                          e->download_url,
                          static_cast<long long>(e->size_bytes), e->sha256);
        }
        const int yolo_count = aicore_yolo_model_count(AICORE_YOLO_ROLE_ANY);
        for (int i = 0; i < yolo_count; ++i) {
            const aicore_yolo_model_entry* e =
                    aicore_yolo_model_at(i, AICORE_YOLO_ROLE_ANY);
            if (e)
                emitAsset("yolo", "yolo_models", e->filename, e->download_url,
                          static_cast<long long>(e->size_bytes), e->sha256);
        }
        // ReID consumes the classify-task YOLO GGUFs (aicore/reid_capi.h wraps
        // them as appearance encoders). These rows declare the consumption
        // only: url/digest/size must match the yolo rows above, and the
        // physical cache and regression ownership stay with the yolo task.
        const int reid_encoder_count =
                aicore_yolo_model_count(AICORE_YOLO_ROLE_CLASSIFY);
        for (int i = 0; i < reid_encoder_count; ++i) {
            const aicore_yolo_model_entry* e =
                    aicore_yolo_model_at(i, AICORE_YOLO_ROLE_CLASSIFY);
            if (e)
                emitAsset("reid", "yolo_models", e->filename, e->download_url,
                          static_cast<long long>(e->size_bytes), e->sha256);
        }
        for (int i = 0; i < aicore_gkd_model_count(); ++i) {
            const aicore_gkd_model_entry* e = aicore_gkd_model_at(i);
            if (e)
                emitAsset("gkd", "gkd_models", e->filename, e->download_url,
                          static_cast<long long>(e->size_bytes));
        }
        for (int i = 0; i < aicore_lingbot_model_count(); ++i) {
            const aicore_lingbot_model_entry* e = aicore_lingbot_model_at(i);
            if (e)
                emitAsset("lingbot", "lingbot_models", e->filename,
                          e->download_url,
                          static_cast<long long>(e->size_bytes));
        }
        for (int i = 0; i < aicore_multi_view_recon_model_count(); ++i) {
            const aicore_multi_view_recon_model_entry* e =
                    aicore_multi_view_recon_model_at(i);
            if (e)
                emitAsset("multi_view_recon", "multi_view_recon_models",
                          e->filename, e->download_url,
                          static_cast<long long>(e->size_bytes));
        }
        for (int i = 0; i < aicore_querysplat_model_count(); ++i) {
            const aicore_querysplat_model_entry* e =
                    aicore_querysplat_model_at(i);
            if (e)
                emitAsset("querysplat", "querysplat_models", e->filename,
                          e->download_url,
                          static_cast<long long>(e->size_bytes));
        }
    }
};

}  // namespace

namespace {

const std::vector<OwnedCatalogEntry>& catalog() {
    static const std::vector<OwnedCatalogEntry> entries = [] {
        CatalogBuilder builder;
        builder.emitFixedCatalogs();
        builder.emitRuntimeCatalogs();
        auto result = std::move(builder.entries);
        for (OwnedCatalogEntry& entry : result) entry.bind();
        return result;
    }();
    return entries;
}

struct OwnedSample {
    std::string id, path, url, digest;
    uint64_t size = 0;
    std::vector<std::string> tasks;
    std::vector<const char*> task_names;
    std::vector<std::pair<std::string, std::string>> member_strings;
    std::vector<aicore_asset_archive_member> members;
    aicore_sample_catalog_entry entry{};

    void bind() {
        for (const auto& task : tasks) task_names.push_back(task.c_str());
        for (size_t i = 0; i < members.size(); ++i) {
            members[i].relative_path = member_strings[i].first.c_str();
            members[i].sha256 = member_strings[i].second.c_str();
        }
        entry = {sizeof(entry),
                 AICORE_SAMPLE_CATALOG_ENTRY_ABI_VERSION,
                 id.c_str(),
                 path.c_str(),
                 url.c_str(),
                 digest.c_str(),
                 size,
                 task_names.data(),
                 task_names.size(),
                 members.data(),
                 members.size()};
    }
};

const std::vector<OwnedSample>& samples() {
    static const auto result = [] {
        const auto document = QJsonDocument::fromJson(sampleCatalogJson());
        if (!document.isObject() ||
            document.object().value("schema").toInt() != 1)
            throw std::runtime_error("invalid compiled AICore sample catalog");
        std::vector<OwnedSample> records;
        for (const auto value : document.object().value("assets").toArray()) {
            const auto object = value.toObject();
            OwnedSample sample;
            sample.id = object.value("id").toString().toStdString();
            sample.path =
                    object.value("relative_path").toString().toStdString();
            sample.url = object.value("url").toString().toStdString();
            sample.digest = object.value("sha256").toString().toStdString();
            sample.size = static_cast<uint64_t>(
                    object.value("size_bytes").toDouble());
            for (const auto task : object.value("tasks").toArray())
                sample.tasks.push_back(task.toString().toStdString());
            for (const auto member :
                 object.value("extracted_files").toArray()) {
                const auto item = member.toObject();
                sample.member_strings.emplace_back(
                        item.value("relative_path").toString().toStdString(),
                        item.value("sha256").toString().toStdString());
                sample.members.push_back(
                        {nullptr, nullptr,
                         static_cast<uint64_t>(
                                 item.value("size_bytes").toDouble())});
            }
            if (sample.id.empty() || sample.path.empty() ||
                sample.digest.size() != 64 ||
                object.value("archive").toBool() != !sample.members.empty())
                throw std::runtime_error("incomplete compiled sample identity");
            records.push_back(std::move(sample));
        }
        for (auto& record : records) record.bind();
        return records;
    }();
    return result;
}

}  // namespace

extern "C" {

int aicore_sample_catalog_count(void) {
    try {
        return static_cast<int>(samples().size());
    } catch (...) {
        return -1;
    }
}

const aicore_sample_catalog_entry* aicore_sample_catalog_at(int index) {
    try {
        const auto& records = samples();
        return index >= 0 && static_cast<size_t>(index) < records.size()
                       ? &records[static_cast<size_t>(index)].entry
                       : nullptr;
    } catch (...) {
        return nullptr;
    }
}

int aicore_asset_catalog_count(void) {
    try {
        const size_t count = catalog().size();
        return count <= static_cast<size_t>(INT_MAX) ? static_cast<int>(count)
                                                     : -1;
    } catch (...) {
        return -1;
    }
}

const aicore_asset_catalog_entry* aicore_asset_catalog_at(int index) {
    try {
        const auto& entries = catalog();
        if (index < 0 || static_cast<size_t>(index) >= entries.size()) {
            return nullptr;
        }
        return &entries[static_cast<size_t>(index)].public_entry;
    } catch (...) {
        return nullptr;
    }
}

}  // extern "C"

namespace {
void validateExampleModels(const QJsonObject& models,
                           const QSet<QString>& identities) {
    if (models.isEmpty()) throw std::runtime_error("empty example model set");
    for (auto it = models.begin(); it != models.end(); ++it) {
        if (it.value().isObject()) {
            validateExampleModels(it.value().toObject(), identities);
        } else if (!it.value().isString() ||
                   !identities.contains(it.value().toString())) {
            throw std::runtime_error("unknown example model dependency");
        }
    }
}

QJsonValue resolveExampleValue(const QJsonValue& value,
                               const QMap<QString, QString>& variables) {
    if (value.isString()) {
        QString text = value.toString();
        for (auto it = variables.cbegin(); it != variables.cend(); ++it)
            text.replace("{" + it.key() + "}", it.value());
        return text;
    }
    if (value.isArray()) {
        QJsonArray result;
        for (const auto item : value.toArray())
            result.append(resolveExampleValue(item, variables));
        return result;
    }
    if (value.isObject()) {
        QJsonObject result;
        const auto object = value.toObject();
        for (auto it = object.begin(); it != object.end(); ++it)
            result.insert(it.key(), resolveExampleValue(it.value(), variables));
        return result;
    }
    return value;
}
}  // namespace
extern "C" AICORE_CAPI const char* aicore_example_catalog_json(void) {
    try {
        static const QByteArray json = [] {
            const auto document =
                    QJsonDocument::fromJson(sampleCatalogJson()).object();
            QJsonArray recipes;
            QSet<QString> model_ids, recipe_ids;
            QMap<QString, QSet<QString>> sample_paths;
            for (const auto& asset : catalog())
                model_ids.insert(QString::fromStdString(asset.asset_id));
            for (const auto& sample : samples()) {
                QSet<QString> paths;
                if (sample.member_strings.empty())
                    paths.insert(QString::fromStdString(sample.path));
                else
                    for (const auto& member : sample.member_strings)
                        paths.insert(QString::fromStdString(member.first));
                sample_paths.insert(QString::fromStdString(sample.id), paths);
            }
            for (const auto value : document.value("examples").toArray()) {
                const auto source = value.toObject();
                const QRegularExpression selector(
                        QRegularExpression::anchoredPattern(
                                source.value("selector").toString()));
                if (!selector.isValid())
                    throw std::runtime_error("invalid example model selector");
                const auto groups = selector.namedCaptureGroups();
                int default_index = -1;
                int batch_default_index = -1;
                bool explicit_default_found = false;
                const bool default_enabled =
                        source.value("default_enabled").toBool(true);
                const bool batch_default_enabled =
                        source.value("batch_default_enabled")
                                .toBool(default_enabled);
                const QString explicit_default =
                        source.value("default_model").toString();
                QJsonArray expanded;
                for (const auto& asset : catalog()) {
                    if (QString::fromStdString(asset.task) !=
                        source.value("task").toString())
                        continue;
                    const QString model =
                            QString::fromStdString(asset.asset_id);
                    const auto match = selector.match(model);
                    if (!match.hasMatch()) continue;
                    QMap<QString, QString> variables;
                    variables.insert("model", model);
                    for (const auto& name : groups)
                        if (!name.isEmpty())
                            variables.insert(name, match.captured(name));
                    auto recipe =
                            resolveExampleValue(source, variables).toObject();
                    const QString label_set =
                            recipe.take("label_set").toString();
                    if (!label_set.isEmpty()) {
                        const auto names = document.value("label_sets")
                                                   .toObject()
                                                   .value(label_set)
                                                   .toObject();
                        if (names.isEmpty())
                            throw std::runtime_error(
                                    "unknown example label set");
                        recipe.insert("class_names", names);
                    }
                    recipe.remove("selector");
                    recipe.remove("default_model");
                    recipe.remove("default_enabled");
                    recipe.remove("batch_default_enabled");
                    recipe.insert("primary_model", model);
                    recipe.insert("id", QString(source.value("id").toString() +
                                                "/" + model.section('/', -1)));
                    const QString id = recipe.value("id").toString();
                    if (id.isEmpty() || recipe_ids.contains(id) ||
                        recipe.value("session").toString().isEmpty() ||
                        recipe.value("method").toString().isEmpty())
                        throw std::runtime_error(
                                "invalid example recipe identity");
                    recipe_ids.insert(id);
                    validateExampleModels(recipe.value("models").toObject(),
                                          model_ids);
                    for (const auto input : recipe.value("inputs").toArray()) {
                        const auto object = input.toObject();
                        if (!sample_paths
                                     .value(object.value("asset").toString())
                                     .contains(object.value("path").toString()))
                            throw std::runtime_error(
                                    "unknown example sample member");
                    }
                    recipe.insert("default", false);
                    expanded.append(recipe);
                    if (model == explicit_default) {
                        explicit_default_found = true;
                        if (default_enabled)
                            default_index = expanded.size() - 1;
                        if (batch_default_enabled)
                            batch_default_index = expanded.size() - 1;
                    }
                }
                if (expanded.isEmpty())
                    throw std::runtime_error(
                            "example selector has no native model");
                if (!explicit_default.isEmpty() && !explicit_default_found)
                    throw std::runtime_error("unknown default example model");
                // Select the first catalog row unless the recipe names a
                // default.
                if (default_enabled && explicit_default.isEmpty() &&
                    !expanded.isEmpty())
                    default_index = 0;
                if (batch_default_enabled && explicit_default.isEmpty() &&
                    !expanded.isEmpty())
                    batch_default_index = 0;
                for (int i = 0; i < expanded.size(); ++i) {
                    auto recipe = expanded[i].toObject();
                    recipe.insert("default", i == default_index);
                    recipe.insert("batch_default", i == batch_default_index);
                    recipes.append(recipe);
                }
            }
            return QJsonDocument(recipes).toJson(QJsonDocument::Compact);
        }();
        return json.constData();
    } catch (...) {
        return nullptr;
    }
}
