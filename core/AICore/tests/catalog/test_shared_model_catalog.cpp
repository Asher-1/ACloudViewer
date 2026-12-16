// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <cstring>
#include <map>
#include <set>
#include <string>

#include "aicore/assets_capi.h"
#include "aicore/model_catalog_capi.h"

namespace {
class SharedModelCatalog : public testing::TestWithParam<aicore_model_family> {
};

TEST_P(SharedModelCatalog, PublishedRowsHaveUniquePinnedHttpsAssets) {
    const auto family = GetParam();
    const int count = aicore_model_count(family);
    ASSERT_GT(count, 0);
    std::set<std::string> filenames;
    for (int i = 0; i < count; ++i) {
        SCOPED_TRACE(i);
        const auto* entry = aicore_model_at(family, i);
        ASSERT_NE(entry, nullptr);
        ASSERT_NE(entry->filename, nullptr);
        EXPECT_NE(*entry->filename, '\0');
        ASSERT_NE(entry->display_name, nullptr);
        EXPECT_NE(*entry->display_name, '\0');
        ASSERT_NE(entry->download_url, nullptr);
        EXPECT_EQ(std::strncmp(entry->download_url, "https://", 8), 0);
        ASSERT_NE(entry->sha256, nullptr);
        EXPECT_EQ(std::strlen(entry->sha256), 64u);
        EXPECT_TRUE(filenames.insert(entry->filename).second);
    }
}

TEST_P(SharedModelCatalog, RejectsInvalidIndicesAndLooksUpFirstFilename) {
    const auto family = GetParam();
    const int count = aicore_model_count(family);
    ASSERT_GT(count, 0);
    EXPECT_EQ(aicore_model_at(family, -1), nullptr);
    EXPECT_EQ(aicore_model_at(family, count), nullptr);
    const auto* first = aicore_model_at(family, 0);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(first->filename, nullptr);
    const std::string filename = first->filename;
    const auto* found = aicore_model_by_filename(family, filename.c_str());
    ASSERT_NE(found, nullptr);
    ASSERT_NE(found->filename, nullptr);
    EXPECT_EQ(filename, found->filename);
}

INSTANTIATE_TEST_SUITE_P(Families,
                         SharedModelCatalog,
                         testing::Values(AICORE_MODEL_FAMILY_DEPTH,
                                         AICORE_MODEL_FAMILY_DEEPLSD,
                                         AICORE_MODEL_FAMILY_LIGHTGLUE,
                                         AICORE_MODEL_FAMILY_GAUSSIAN,
                                         AICORE_MODEL_FAMILY_ALIKED));

TEST(SharedModelCatalogLookup, RejectsUnknownFilename) {
    EXPECT_EQ(
            aicore_model_by_filename(AICORE_MODEL_FAMILY_DEPTH, "missing.gguf"),
            nullptr);
}
TEST(AICoreAssetsCAPI, ExposesStableTaskOwnedModelCatalog) {
    const int count = aicore_asset_catalog_count();
    ASSERT_GT(count, 0);
    const auto* first = aicore_asset_catalog_at(0);
    ASSERT_NE(first, nullptr);
    ASSERT_EQ(first->abi_version, AICORE_ASSET_CATALOG_ENTRY_ABI_VERSION);
    ASSERT_NE(first->task, nullptr);
    ASSERT_NE(first->asset_id, nullptr);
    ASSERT_NE(first->relative_path, nullptr);
    ASSERT_NE(first->download_url, nullptr);
    const std::string stable_id = first->asset_id;
    for (int i = 0; i < count; ++i) {
        const auto* entry = aicore_asset_catalog_at(i);
        ASSERT_NE(entry, nullptr);
        EXPECT_EQ(entry->struct_size, sizeof(aicore_asset_catalog_entry));
        EXPECT_NE(entry->task[0], '\0');
        EXPECT_NE(entry->asset_id[0], '\0');
        EXPECT_NE(entry->relative_path[0], '\0');
        const std::string url = entry->download_url;
        EXPECT_TRUE(url.empty() || url.rfind("https://", 0) == 0 ||
                    url.rfind("http://", 0) == 0);
    }
    EXPECT_EQ(std::string(aicore_asset_catalog_at(0)->asset_id), stable_id);
    EXPECT_EQ(aicore_asset_catalog_at(-1), nullptr);
    EXPECT_EQ(aicore_asset_catalog_at(count), nullptr);
}

TEST(AICoreAssetsCAPI,
     ExampleRecipesReferenceNativeModelsAndPinnedSampleMembers) {
    const char* json = aicore_example_catalog_json();
    ASSERT_NE(json, nullptr);
    EXPECT_EQ(json, aicore_example_catalog_json());
    const auto document = QJsonDocument::fromJson(json);
    ASSERT_TRUE(document.isArray());
    const auto recipes = document.array();
    ASSERT_FALSE(recipes.isEmpty());
    std::set<std::string> tasks, recipe_ids;
    std::map<std::string, std::set<std::string>> consumed;
    std::map<std::string, std::set<std::string>> sample_tasks;
    std::map<std::string, int> default_recipes;
    for (int i = 0; i < aicore_sample_catalog_count(); ++i) {
        const auto* sample = aicore_sample_catalog_at(i);
        ASSERT_NE(sample, nullptr);
        for (size_t j = 0; j < sample->task_count; ++j)
            sample_tasks[sample->asset_id].insert(sample->tasks[j]);
    }
    const auto collect = [&](const auto& self, const QJsonObject& models,
                             std::set<std::string>& ids) -> void {
        for (auto it = models.begin(); it != models.end(); ++it) {
            if (it.value().isObject())
                self(self, it.value().toObject(), ids);
            else
                ids.insert(it.value().toString().toStdString());
        }
    };
    for (const auto value : recipes) {
        const auto recipe = value.toObject();
        EXPECT_TRUE(
                recipe_ids.insert(recipe.value("id").toString().toStdString())
                        .second);
        const auto task = recipe.value("task").toString().toStdString();
        tasks.insert(task);
        const auto identity = recipe.value("id").toString().toStdString();
        if (recipe.value("default").toBool())
            ++default_recipes[identity.substr(0, identity.find('/'))];
        EXPECT_FALSE(recipe.contains("default_enabled"));
        collect(collect, recipe.value("models").toObject(), consumed[task]);
        EXPECT_FALSE(recipe.value("models").toObject().isEmpty());
        EXPECT_FALSE(recipe.contains("selector"));
        EXPECT_FALSE(recipe.contains("url"));
        for (const auto input : recipe.value("inputs").toArray()) {
            const auto object = input.toObject();
            EXPECT_FALSE(object.value("asset").toString().isEmpty());
            EXPECT_FALSE(object.value("path").toString().isEmpty());
            const auto asset = object.value("asset").toString().toStdString();
            EXPECT_TRUE(sample_tasks[asset].count(task))
                    << task << ": " << asset;
        }
    }
    for (int i = 0; i < aicore_asset_catalog_count(); ++i) {
        const auto* model = aicore_asset_catalog_at(i);
        EXPECT_TRUE(tasks.count(model->task));
        EXPECT_TRUE(consumed[model->task].count(model->asset_id))
                << model->task << ": " << model->asset_id;
    }
    for (const auto& [template_id, count] : default_recipes)
        EXPECT_EQ(count, 1) << template_id;
    for (const auto value : recipes) {
        const auto recipe = value.toObject();
        const auto id = recipe.value("id").toString();
        if (id.startsWith(QStringLiteral("querysplat-tto/"))) {
            EXPECT_FALSE(recipe.value("default").toBool());
            EXPECT_EQ(recipe.value("vram_estimate_mib").toInt(), 24600);
        }
        if (id.startsWith(
                    QStringLiteral("deeplsd/deeplsd_wireframe-f16.gguf")) ||
            id == QStringLiteral("loma-b128/loma_matcher_B128.f32.gguf") ||
            id == QStringLiteral("aliked/aliked-n16rot-f16.gguf")) {
            EXPECT_TRUE(recipe.value("default").toBool());
        }
        if (id.startsWith(QStringLiteral("deeplsd/")) &&
            id.contains(QStringLiteral("q8_0"))) {
            EXPECT_FALSE(recipe.value("default").toBool());
        }
        if (id == QStringLiteral("aliked/aliked-n16rot-q8_0.gguf")) {
            EXPECT_FALSE(recipe.value("default").toBool());
        }
        if (id.startsWith(QStringLiteral("lightglue/"))) {
            EXPECT_EQ(
                    recipe.value("models")
                            .toObject()
                            .value("detector")
                            .toString(),
                    QStringLiteral("lightglue_models/aliked-n16rot-f16.gguf"));
        }
        if (recipe.value("task").toString() == QStringLiteral("lightglue")) {
            EXPECT_EQ(recipe.value("default").toBool(),
                      recipe.value("primary_model").toString() ==
                              QStringLiteral("lightglue_models/"
                                             "sift-lightglue-f32.gguf"));
        }
        if (id == QStringLiteral("loma-b128/loma_matcher_B128.f32.gguf")) {
            EXPECT_EQ(recipe.value("models")
                              .toObject()
                              .value("descriptor")
                              .toString(),
                      QStringLiteral(
                              "loma_models/loma_descriptor_dedode_b.f32.gguf"));
            EXPECT_EQ(recipe.value("models")
                              .toObject()
                              .value("detector")
                              .toString(),
                      QStringLiteral("loma_models/loma_detector.f32.gguf"));
        }
        if (recipe.value("task").toString() == QStringLiteral("openpcdet")) {
            const auto names = recipe.value("class_names").toObject();
            ASSERT_FALSE(names.isEmpty()) << id.toStdString();
            EXPECT_FALSE(names.value("1").toString().isEmpty());
            for (auto entry = names.begin(); entry != names.end(); ++entry) {
                EXPECT_GT(entry.key().toInt(), 0);
                EXPECT_FALSE(entry.value().toString().isEmpty());
            }
        }
        if (id.startsWith(QStringLiteral("vlx_seek/"))) {
            EXPECT_EQ(recipe.value("default").toBool(),
                      id.endsWith(QStringLiteral("vlx-vision-10b-q8_0.gguf")));
        }
        if (id.startsWith(QStringLiteral("instantmesh/"))) {
            EXPECT_EQ(recipe.value("default").toBool(),
                      id == QStringLiteral("instantmesh/dino_f16.gguf"));
        }
        if (id == QStringLiteral("loma-b128/loma_matcher_B128.f16.gguf") ||
            id.startsWith(QStringLiteral("loma-b128-q8/")) ||
            id.startsWith(QStringLiteral("loma-g/")) ||
            id.startsWith(QStringLiteral("instantmesh-f32-diffusion/")) ||
            id.startsWith(QStringLiteral("trellis-f32-decoder/"))) {
            EXPECT_FALSE(recipe.value("default").toBool());
        }
    }
}

}  // namespace
