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
                    "20220201-data/SampleNYURGBDImage.zip",
            "b0baaf892c7ff9b202eb5fb40c5f7b58"};
    return data_descriptor;
}

}  // namespace

SampleNYURGBDImage::SampleNYURGBDImage(const std::string& data_root)
    : DownloadDataset("SampleNYURGBDImage", GetDataDescriptor(), data_root) {
    color_path_ = GetExtractDir() + "/NYU_color.ppm";
    depth_path_ = GetExtractDir() + "/NYU_depth.pgm";
}

}  // namespace data
}  // namespace cloudViewer
