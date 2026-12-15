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
                    "20220301-data/point_cloud_sample1.pts",
            "5c2c618b703d0161e6e333fcbf55a1e9"};
    return data_descriptor;
}

}  // namespace

PTSPointCloud::PTSPointCloud(const std::string& data_root)
    : DownloadDataset("PTSPointCloud", GetDataDescriptor(), data_root) {
    path_ = GetExtractDir() + "/point_cloud_sample1.pts";
}

}  // namespace data
}  // namespace cloudViewer
