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
            CloudViewerDownloadsPrefix() + "20220201-data/BunnyMesh.ply",
            "568f871d1a221ba6627569f1e6f9a3f2"};
    return data_descriptor;
}

}  // namespace

BunnyMesh::BunnyMesh(const std::string& data_root)
    : DownloadDataset("BunnyMesh", GetDataDescriptor(), data_root) {
    path_ = GetExtractDir() + "/BunnyMesh.ply";
}

}  // namespace data
}  // namespace cloudViewer
