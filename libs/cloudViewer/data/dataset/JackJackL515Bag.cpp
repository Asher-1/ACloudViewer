// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <Logging.h>

#include <string>

#include "cloudViewer/data/Dataset.h"

namespace cloudViewer {
namespace data {

namespace {

const DataDescriptor& GetDataDescriptor() {
    static const DataDescriptor data_descriptor = {
            CloudViewerDownloadsPrefix() + "20220301-data/JackJackL515Bag.bag",
            "9f670dc92569b986b739c4179a659176"};
    return data_descriptor;
}

}  // namespace

JackJackL515Bag::JackJackL515Bag(const std::string& data_root)
    : DownloadDataset("JackJackL515Bag", GetDataDescriptor(), data_root) {
    path_ = GetExtractDir() + "/JackJackL515Bag.bag";
}

}  // namespace data
}  // namespace cloudViewer
