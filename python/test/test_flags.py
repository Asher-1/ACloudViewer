# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

from importlib.machinery import PathFinder
from pathlib import Path

import cloudViewer as cv3d


def test_global_flags():
    assert cv3d.pybind._GLIBCXX_USE_CXX11_ABI in (True, False)
    assert cv3d.pybind._GLIBCXX_USE_CXX11_ABI == cv3d._build_config[
        'GLIBCXX_USE_CXX11_ABI']
    assert cv3d._build_config['GLIBCXX_USE_CXX11_ABI'] in (True, False)
    assert cv3d._build_config['ENABLE_HEADLESS_RENDERING'] in (True, False)
    assert cv3d._build_config['BUILD_CUDA_MODULE'] in (True, False)


def test_binding_architectures():
    package = Path(cv3d.__file__).parent
    for backend in ('cpu', 'cuda'):
        module = PathFinder.find_spec('pybind', [str(package / backend)])
        expected = backend == 'cpu' or cv3d._build_config['BUILD_CUDA_MODULE']
        assert (module is not None) == expected
