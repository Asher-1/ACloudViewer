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
            CloudViewerDownloadsPrefix() +
                    "20220301-data/DamagedHelmetModel.glb",
            "a3af6ad5a8329f22ba08b7f16e4a97d8"};
    return data_descriptor;
}

}  // namespace

DamagedHelmetModel::DamagedHelmetModel(const std::string& data_root)
    : DownloadDataset("DamagedHelmetModel", GetDataDescriptor(), data_root) {
    path_ = GetExtractDir() + "/DamagedHelmetModel.glb";
}

}  // namespace data
}  // namespace cloudViewer
