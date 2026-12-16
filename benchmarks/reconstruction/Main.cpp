// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <benchmark/benchmark.h>

#include <cstdlib>

int main(int argc, char** argv) {
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    const char* host = std::getenv("HOSTNAME");
    if (!host) host = std::getenv("COMPUTERNAME");
    benchmark::AddCustomContext("host", host ? host : "unknown");
    benchmark::AddCustomContext("suite", "reconstruction");
    benchmark::AddCustomContext("mode", "headless");
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
