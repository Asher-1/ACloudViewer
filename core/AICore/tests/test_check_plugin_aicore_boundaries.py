#!/usr/bin/env python3

import importlib.util
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("check_plugin_aicore_boundaries.py")
SPEC = importlib.util.spec_from_file_location("aicore_plugin_boundaries",
                                               MODULE_PATH)
assert SPEC and SPEC.loader
BOUNDARIES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BOUNDARIES)


class PluginBoundaryTests(unittest.TestCase):
    def plugin_source(self, root: Path, text: str,
                      relative: str = "src/Dialog.cpp") -> Path:
        path = root / "plugins/core/Standard/qDemo" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_protocols_escaped_text_hashing_and_comments_are_not_debt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.plugin_source(root, r'''
#include "aicore/depth_capi.h"
const char* uri = "db://models/current";
const char* message = "missing:\n";
const char* kitti_entry = "velodyne_points/data/%1.pcd";
const char* archive_entry = "archive/home/example.json";
const char* remote_entry = "https://example.org/data/model.gguf";
auto digest = QCryptographicHash::hash(bytes, QCryptographicHash::Sha256);
const char* formula_pattern = R"((?<!\\)(\${1,2})(.+?)(?<!\\)\1)";
const char* line_pattern = "\\r\\n|[\\n\\r\\x{b}\\x{c}]";
const char* number_pattern = "^[+-]?(\\d+\\.?\\d*|\\.\\d+)$";
// Source: https://github.com/Asher-1/cloudViewer_downloads/releases/download/X/y
''')
            issues, warnings = BOUNDARIES.check_plugin_root(root)
        self.assertEqual(issues, [])
        self.assertEqual(warnings, [])

    def test_root_paths_still_fail_when_relative_archive_paths_are_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.plugin_source(root, r'''
#include "aicore/depth_capi.h"
const char* first = "/data/models/a.gguf";
const char* second = "/tmp/example.json";
const char* relative = "velodyne_points/data/frame.pcd";
const char* unc = R"(\\build-host\models\a.gguf)";
const char* escaped_unc = "\\\\build-host\\models\\a.gguf";
''')
            issues, warnings = BOUNDARIES.check_plugin_root(root, strict=True)
        self.assertEqual(len(issues), 4)
        self.assertEqual(warnings, [])

    def test_production_model_ownership_and_absolute_paths_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.plugin_source(root, r'''
#include "aicore/depth_capi.h"
#include "aicore/asset_digests.h"
QNetworkAccessManager manager;
const char* model = "/home/developer/model.gguf";
const char* second_model = "/opt/local/model.gguf";
const char* url = "https://github.com/Asher-1/cloudViewer_downloads/releases/download/X/y";
''')
            issues, warnings = BOUNDARIES.check_plugin_root(root)
            strict_issues, strict_warnings = BOUNDARIES.check_plugin_root(
                root, strict=True)
        self.assertEqual(issues, [])
        self.assertEqual(len(warnings), 5)
        self.assertEqual(len(strict_issues), 5)
        self.assertEqual(strict_warnings, [])

    def test_test_fixture_model_literals_do_not_create_migration_debt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.plugin_source(root, '#include "aicore/depth_capi.h"\n')
            self.plugin_source(root, r'''
const char* model = "/home/fixture/model.gguf";
QNetworkAccessManager manager;
''', "tests/TestDialog.cpp")
            issues, warnings = BOUNDARIES.check_plugin_root(root)
        self.assertEqual(issues, [])
        self.assertEqual(warnings, [])

    def test_qthread_worker_destructor_must_wait_for_run(self):
        header = '''#include "aicore/yolo_capi.h"
class DemoWorker : public QThread {
    ~DemoWorker() override;
};
'''
        cases = {
            "DemoWorker::~DemoWorker() { aicore_cancel_token_free(t); }": 1,
            "DemoWorker::~DemoWorker() {\n    if (isRunning()) { wait(); }\n}": 0,
            "": 1,  # implicit ~QThread aborts the same way
        }
        for source, expected in cases.items():
            with self.subTest(source=source), \
                    tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.plugin_source(root, header, "include/DemoWorker.h")
                self.plugin_source(root, source, "src/DemoWorker.cpp")
                issues, _ = BOUNDARIES.check_plugin_root(root)
                self.assertEqual(
                    sum("DemoWorker destructor" in i for i in issues),
                    expected, issues)

    def test_remote_auth_exception_does_not_allow_task_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.plugin_source(root, '#include "aicore/depth_capi.h"\n',
                               "include/Task.h")
            source = '''// aicore-boundary: remote-inference-transport
auto token = qEnvironmentVariable("GROUNDING_DINO_API_TOKEN");
auto backend = qEnvironmentVariable("AICORE_BACKEND");
'''
            self.plugin_source(root, source, "src/GroundingDinoApiClient.cpp")
            issues, warnings = BOUNDARIES.check_plugin_root(root, strict=True)
            self.assertEqual(len(issues), 1)
            self.assertIn(":3: environment-controlled", issues[0])
            self.assertEqual(warnings, [])
            self.plugin_source(root, source, "src/Dialog.cpp")
            issues, _ = BOUNDARIES.check_plugin_root(root, strict=True)
            self.assertEqual(len(issues), 3)


if __name__ == "__main__":
    unittest.main()
