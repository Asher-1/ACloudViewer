# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Hermetic public AICore API benchmarks against an installed wheel."""
import pytest
from cloudViewer_benchmark import runtime_operations

cv = pytest.importorskip("cloudViewer")
if not cv._build_config.get("AICore_ENABLED"):
    pytest.skip("Installed cloudViewer wheel has no AICore",
                allow_module_level=True)


@pytest.mark.parametrize("name,operation",
                         runtime_operations(cv.aicore),
                         ids=lambda value: value
                         if isinstance(value, str) else None)
def test_aicore_runtime(benchmark, name, operation):
    benchmark.extra_info["api"] = name
    try:
        result = benchmark(operation)
        assert result is not None
    finally:
        if hasattr(operation, "close"):
            operation.close()
