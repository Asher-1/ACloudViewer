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
            CloudViewerDownloadsPrefix() + "20220201-data/ArmadilloMesh.ply",
            "9e68ff1b1cc914ed88cd84f6a8235021"};
    return data_descriptor;
}

}  // namespace

ArmadilloMesh::ArmadilloMesh(const std::string& data_root)
    : DownloadDataset("ArmadilloMesh", GetDataDescriptor(), data_root) {
    path_ = GetExtractDir() + "/" + "ArmadilloMesh.ply";
}

}  // namespace data
}  // namespace cloudViewer
