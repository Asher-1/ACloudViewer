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
            CloudViewerDownloadsPrefix() + "20220201-data/fragment.ply",
            "831ecffd4d7cbbbe02494c5c351aa6e5"};
    return data_descriptor;
}

}  // namespace

PLYPointCloud::PLYPointCloud(const std::string& data_root)
    : DownloadDataset("PLYPointCloud", GetDataDescriptor(), data_root) {
    path_ = GetExtractDir() + "/fragment.ply";
}

}  // namespace data
}  // namespace cloudViewer
