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
                    "20220201-data/DemoPoseGraphOptimization.zip",
            "af085b28d79dea7f0a50aef50c96b62c"};
    return data_descriptor;
}

}  // namespace

DemoPoseGraphOptimization::DemoPoseGraphOptimization(
        const std::string& data_root)
    : DownloadDataset(
              "DemoPoseGraphOptimization", GetDataDescriptor(), data_root) {
    const std::string extract_dir = GetExtractDir();
    pose_graph_fragment_path_ =
            extract_dir + "/pose_graph_example_fragment.json";
    pose_graph_global_path_ = extract_dir + "/pose_graph_example_global.json";
}

}  // namespace data
}  // namespace cloudViewer
