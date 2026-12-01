// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#if defined(_WIN32)
#if defined(CV_CORE_LIB_LIBRARY_BUILD)
#define CV_CORE_LIB_API __declspec(dllexport)
#else
#define CV_CORE_LIB_API __declspec(dllimport)
#endif
#else
#define CV_CORE_LIB_API __attribute__((visibility("default")))
#endif
