# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

from importlib.machinery import PathFinder
from pathlib import Path
import os
import subprocess
import sys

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


def test_missing_cpu_extension_reports_import_error(tmp_path):
    package = tmp_path / 'cloudViewer'
    package.mkdir()
    (package / '__init__.py').write_bytes(Path(cv3d.__file__).read_bytes())
    config = dict(cv3d._build_config, BUILD_CUDA_MODULE=False)
    (package / '_build_config.py').write_text('_build_config = ' + repr(config))
    env = os.environ.copy()
    env.pop('LD_LIBRARY_PATH', None)
    result = subprocess.run([
        sys.executable, '-I', '-c',
        f'import sys; sys.path.insert(0, {str(tmp_path)!r}); import cloudViewer'
    ],
                            env=env,
                            capture_output=True,
                            text=True)
    assert result.returncode != 0
    assert "ModuleNotFoundError: No module named 'cloudViewer.cpu'" in result.stderr
    assert 'NameError' not in result.stderr
