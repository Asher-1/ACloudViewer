// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <Logging.h>

#include <string>
#include <vector>

#include "cloudViewer/data/Dataset.h"

namespace cloudViewer {
namespace data {

namespace {

const DataDescriptor& GetDataDescriptor() {
    static const DataDescriptor data_descriptor = {
            CloudViewerDownloadsPrefix() + "20220301-data/AvocadoModel.glb",
            "829f96a0a3a7d5556e0a263ea0699217"};
    return data_descriptor;
}

}  // namespace

AvocadoModel::AvocadoModel(const std::string& data_root)
    : DownloadDataset("AvocadoModel", GetDataDescriptor(), data_root) {
    path_ = GetExtractDir() + "/AvocadoModel.glb";
}

}  // namespace data
}  // namespace cloudViewer
