# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Use pytest-benchmark when installed; otherwise use the stdlib fixture."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloudViewer_benchmark import SimpleBenchmarkFixture


def pytest_configure(config):
    if not config.pluginmanager.hasplugin("benchmark"):
        config.pluginmanager.register(_Fallback(),
                                      "cloudviewer-benchmark-fallback")


class _Fallback:

    @pytest.fixture
    def benchmark(self):
        return SimpleBenchmarkFixture()
