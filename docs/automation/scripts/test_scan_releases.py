#!/usr/bin/env python3
"""Offline regressions for release inventory and the workflow's real filters."""
import importlib.util
import io
import itertools
import json
import os
import shutil
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

import yaml

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('scan_releases',
                                              HERE / 'scan_releases.py')
scanner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scanner)
WORKFLOW = HERE.parents[2] / '.github/workflows/update-downloads.yml'


def response(rows):
    result = io.BytesIO(json.dumps(rows).encode())
    return result


class ReleaseInventoryTests(unittest.TestCase):

    def test_linux_wheel_versions_keep_separate_download_slots(self):
        assets = []
        for minor in ('27', '31', '35', '39', '43'):
            for python in ('310', '311', '312', '313'):
                for package in ('cloudviewer', 'cloudviewer_cpu'):
                    name = (f'{package}-3.9.5+01234567-cp{python}-cp{python}-'
                            f'manylinux_2_{minor}_x86_64.whl')
                    assets.append({'name': name, 'browser_download_url': name,
                                   'size': 1024})
        for order in (assets, list(reversed(assets))):
            with patch('sys.stdout', new=io.StringIO()):
                info = scanner.analyze_releases([{
                    'tag_name': scanner.BETA_RELEASE_TAG, 'assets': order,
                    'published_at': '2026-12-09T00:00:00Z'
                }])
                linux = scanner.build_download_structure(info)[
                    scanner.BETA_RELEASE_TAG]['linux']
            for minor, ubuntu in zip(('27', '31', '35', '39', '43'),
                                     ('18.04', '20.04', '22.04', '24.04', '26.04')):
                for cuda in ('cpu', 'cuda'):
                    wheels = linux['ubuntu' + ubuntu]['wheel'][cuda]['amd64']
                    self.assertEqual(set(wheels), {'3.10', '3.11', '3.12', '3.13'})
                    for wheel in wheels.values():
                        self.assertIn(f'manylinux_2_{minor}_x86_64', wheel['url'])

    def test_unknown_manylinux_version_is_not_labeled_as_ubuntu22(self):
        for version in ('2_99', '3_35'):
            with self.subTest(version=version):
                self.assertIsNone(scanner.parse_wheel_asset(
                    'cloudviewer_cpu-3.9.5-cp313-cp313-'
                    f'manylinux_{version}_x86_64.whl'))

    def test_beta_current_commit_wins_even_when_old_build_is_uploaded_later(self):
        for template in [
                'ACloudViewer-3.9.5+{}-win-cpu-amd64.exe',
                'ACloudViewer-3.9.5+{}-ubuntu22.04-cuda-amd64.run',
                'ACloudViewer-3.9.5+{}-mac-cpu-arm64.dmg',
                'cloudviewer-3.9.5+{}-cp311-cp311-win_amd64.whl',
                'cloudviewer_cpu-3.9.5+{}-cp311-cp311-manylinux_2_35_x86_64.whl',
                'cloudviewer-3.9.5+{}-cp311-cp311-macosx_11_0_universal2.whl',
        ]:
            assets = [{
                'name': template.format(sha), 'id': index,
                'browser_download_url': 'https://example.org/' + template.format(sha),
                'size': 1024, 'created_at': timestamp,
            } for index, (sha, timestamp) in enumerate([
                ('abcdef01', '2026-11-23T00:00:00Z'),
                ('01234567', '2026-11-24T00:00:00Z'),
                ('fedcba98', '2026-11-25T00:00:00Z'),
            ])]
            expected = None
            for order in itertools.permutations(assets):
                with self.subTest(template=template, order=[a['id'] for a in order]):
                    info = scanner.analyze_releases([{
                        'tag_name': scanner.BETA_RELEASE_TAG, 'assets': list(order),
                        'published_at': '2026-11-24T00:00:00Z'
                    }])
                    data = scanner.build_download_structure(info, '01234567' + '0' * 32)
                    encoded = json.dumps(data, sort_keys=True)
                    self.assertIn('3.9.5+01234567', encoded)
                    self.assertNotIn('abcdef01', encoded)
                    self.assertNotIn('fedcba98', encoded)
                    if expected is not None:
                        self.assertEqual(data, expected)
                    expected = data
            fallback = scanner.build_download_structure(info)
            self.assertIn('3.9.5+fedcba98', json.dumps(fallback))

    def test_fetches_beyond_default_api_page_size(self):
        with patch.object(scanner,
                          'urlopen',
                          return_value=response([{
                              'id': i
                          } for i in range(75)])) as get:
            self.assertEqual(len(scanner.fetch_releases(100)), 75)
        self.assertIn('per_page=100&page=1', get.call_args.args[0].full_url)

    def test_paginates_and_honors_limit(self):
        with patch.object(scanner,
                          'urlopen',
                          side_effect=[
                              response([{
                                  'id': i
                              } for i in range(100)]),
                              response([{
                                  'id': i
                              } for i in range(100, 170)])
                          ]) as get:
            rows = scanner.fetch_releases(150)
        self.assertEqual(len(rows), 150)
        self.assertEqual(rows[-1]['id'], 149)
        self.assertIn('page=2', get.call_args.args[0].full_url)

    def test_partial_inventory_is_not_success(self):
        with patch.object(
                scanner,
                'urlopen',
                side_effect=[response([{}] * 100),
                             URLError('offline')]):
            with self.assertRaises(URLError):
                scanner.fetch_releases(150)

    def test_invalid_api_shape_fails(self):
        with patch.object(scanner,
                          'urlopen',
                          return_value=response({'message': 'error'})):
            with self.assertRaises(ValueError):
                scanner.fetch_releases(100)

    def test_failed_generation_preserves_existing_download_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'docs').mkdir()
            output = root / 'docs/downloads_data.json'
            output.write_text('existing catalogue')
            previous = Path.cwd()
            try:
                os.chdir(root)
                with patch.object(scanner,
                                  'fetch_releases',
                                  side_effect=URLError('offline')):
                    self.assertEqual(scanner.main(), 1)
                self.assertEqual(output.read_text(), 'existing catalogue')
            finally:
                os.chdir(previous)

    def test_metadata_date_is_utc_and_does_not_change_release_inclusion(self):
        info = {
            tag: {
                'display_name': tag,
                'published_at': '2026-01-02T01:00:00+02:00',
                'assets': []
            } for tag in ['v3.9.4', 'main-devel', 'linux-prebuild-deps']
        }
        metadata = scanner.generate_version_metadata(info)
        self.assertEqual([x['value'] for x in metadata], list(info))
        self.assertTrue(all(
            x['release_date'] == '2026-01-01' for x in metadata))


class WorkflowFiltersTests(unittest.TestCase):

    def run_filters(self, cleanup='0', maximum='0'):
        workflow = yaml.safe_load(WORKFLOW.read_text())
        step = next(
            x for x in workflow['jobs']['update-downloads-data']['steps']
            if x['name'] == 'Generate latest downloads_data.json')
        script = step['run']
        self.assertNotIn('${{', script)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = root / 'docs/automation/scripts/scan_releases.py'
            stub.parent.mkdir(parents=True)
            metadata = [{
                'value': value,
                'release_date': date
            } for value, date in [('old', '2000-01-01'), (
                'new', '2999-01-01'), ('unknown', None)]]
            data = {
                'generated_at': 'fixture',
                'version_metadata': metadata,
                'download_data': {
                    x['value']: {
                        'fixture': x['value']
                    } for x in metadata
                }
            }
            stub.write_text(
                'from pathlib import Path\nPath("docs/downloads_data.json").write_text('
                + repr(json.dumps(data)) + ')\n')
            env = {
                **os.environ, 'EVENT_NAME': 'workflow_dispatch',
                'FORCE_UPDATE': 'false',
                'TRIGGER_DOCS_DEPLOY': 'false',
                'DRY_RUN': 'true',
                'CLEANUP_DAYS': cleanup,
                'MAX_VERSIONS': maximum
            }
            result = subprocess.run(['bash', '-euo', 'pipefail', '-c', script],
                                    cwd=root,
                                    env=env,
                                    capture_output=True,
                                    text=True)
            return result, json.loads(
                (root / 'downloads_data.json.new').read_text())

    def test_max_versions_keeps_array_and_matching_data_keys(self):
        result, data = self.run_filters(maximum='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([x['value'] for x in data['version_metadata']],
                         ['new'])
        self.assertEqual(list(data['download_data']), ['new'])
        self.assertNotIn('download_links', data)

    def test_cleanup_removes_dated_old_release_and_keeps_unknown(self):
        result, data = self.run_filters(cleanup='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([x['value'] for x in data['version_metadata']],
                         ['new', 'unknown'])
        self.assertEqual(set(data['download_data']), {'new', 'unknown'})

    def test_input_is_validated_as_data_not_executed(self):
        for value in ['-1', '1.5', '$(false)', '1; false']:
            with self.subTest(value=value):
                result, _ = self.run_filters(maximum=value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('non-negative integers', result.stderr)


class DocumentationWorkflowTests(unittest.TestCase):

    def step(self, name):
        path = WORKFLOW.with_name('documentation.yml')
        workflow = yaml.safe_load(path.read_text())
        return next(s for s in workflow['jobs']['build-docs']['steps']
                    if s.get('name') == name)

    def test_release_tag_is_data_and_rejected_before_path_use(self):
        step = self.step('Determine version and build mode')
        self.assertNotIn('${{', step['run'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / 'injected'
            tag = 'v1.2.3$(touch${IFS}' + str(marker) + ')'
            result = subprocess.run(
                ['bash', '-euo', 'pipefail', '-c', step['run']],
                env={
                    **os.environ, 'EVENT_NAME': 'release',
                    'EVENT_REF': 'refs/tags/' + tag,
                    'EVENT_RELEASE_TAG': tag,
                    'SOURCE_SHA': 'a' * 40,
                    'DEVELOPER_BUILD': 'OFF',
                    'REUSE_DOCS': 'false',
                    'GITHUB_OUTPUT': str(root / 'output')
                },
                capture_output=True,
                text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(marker.exists())

    def test_valid_configuration_keeps_release_and_branch_deploy_contracts(
            self):
        script = self.step('Determine version and build mode')['run']
        for event, ref, tag, release, deploy in [
            ('release', 'refs/tags/v3.9.4', 'v3.9.4', 'true', 'true'),
            ('workflow_dispatch', 'refs/heads/main', '', 'false', 'true'),
            ('workflow_dispatch', 'refs/heads/feature', '', 'false', 'false'),
            ('push', 'refs/heads/main', '', 'false', 'false'),
            ('pull_request', 'refs/heads/main', '', 'false', 'false')
        ]:
            with self.subTest(
                    event=event,
                    ref=ref), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'output'
                result = subprocess.run(
                    ['bash', '-euo', 'pipefail', '-c', script],
                    env={
                        **os.environ, 'EVENT_NAME': event,
                        'EVENT_REF': ref,
                        'EVENT_RELEASE_TAG': tag,
                        'SOURCE_SHA': 'a' * 40,
                        'DEVELOPER_BUILD': 'ON',
                        'REUSE_DOCS': 'false',
                        'GITHUB_OUTPUT': str(output)
                    },
                    capture_output=True,
                    text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                values = dict(
                    line.split('=', 1)
                    for line in output.read_text().splitlines())
                self.assertEqual(values['is_release'], release)
                self.assertEqual(values['should_deploy'], deploy)
                self.assertEqual(values['doc_version'], tag or 'latest')

        # Main push still creates the same-SHA native docs archive used by
        # the all-uploaders completion gate; it simply cannot publish it early.
        self.assertEqual(
            self.step('Update main-devel release').get('if'),
            "github.ref == 'refs/heads/main' && inputs.reuse_docs != true")

    def test_main_dev_archive_name_is_unique_per_run_attempt(self):
        script = self.step('Update main-devel release')['run']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = root / 'gh'
            stub.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args=sys.argv[1:]
if args[:2]==['release','upload']:
    path=Path(args[3])
    if not path.is_file() or path.read_bytes()!=b'archive fixture':
        raise SystemExit(3)
    with open(os.environ['TEST_LOG'],'a') as stream: stream.write(path.name+'\\n')
    raise SystemExit(0)
if args[:2]==['release','view']:
    expected='acloudviewer-%s-%s-%s-docs.tar.gz' % (os.environ['SOURCE_SHA'],os.environ['SOURCE_RUN_ID'],os.environ['SOURCE_RUN_ATTEMPT'])
    print(json.dumps({'assets':[{'name':expected},{'name':'acloudviewer-oldsha-docs.tar.gz'}]}))
if args[:2]==['release','delete-asset']:
    raise SystemExit(0)
''')
            stub.chmod(0o755)
            (root / ('acloudviewer-' + 'a' * 40 + '-docs.tar.gz')
            ).write_bytes(b'archive fixture')
            names = []
            for attempt in ['1', '2']:
                result = subprocess.run(
                    ['bash', '-euo', 'pipefail', '-c', script],
                    cwd=root,
                    env={
                        **os.environ, 'PATH':
                            str(root) + os.pathsep + os.environ['PATH'],
                        'SOURCE_SHA':
                            'a' * 40,
                        'SOURCE_RUN_ID':
                            '12345',
                        'SOURCE_RUN_ATTEMPT':
                            attempt,
                        'TEST_LOG':
                            str(root / 'uploads')
                    },
                    capture_output=True,
                    text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                names.append('acloudviewer-' + 'a' * 40 + '-12345-' + attempt +
                             '-docs.tar.gz')
            self.assertNotEqual(*names)
            self.assertEqual((root / 'uploads').read_text().splitlines(), names)

    def test_deploy_sparse_checkout_supplies_archived_api_styles(self):
        workflow = yaml.safe_load(
            WORKFLOW.with_name('documentation.yml').read_text())
        steps = workflow['jobs']['deploy-docs']['steps']
        checkout = next(s for s in steps
                        if s.get('uses', '').startswith('actions/checkout@'))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            for entry in checkout['with']['sparse-checkout'].splitlines():
                path = HERE.parents[2] / entry
                destination = source / entry
                destination.parent.mkdir(parents=True, exist_ok=True)
                if path.is_dir():
                    shutil.copytree(path, destination)
                else:
                    shutil.copyfile(path, destination)
            for version in ['docs-output',
                            'preserved-versions/documentation/v3.9.4']:
                tree = root / version
                (tree / 'cpp_api/api').mkdir(parents=True)
                (tree / 'index.html').write_text('<html>fixture</html>')
                (tree / 'cpp_api/api/doxygen.css').write_text('/* theme */')
            (root / 'website-deploy').mkdir()
            (root / 'website-deploy/index.html').write_text('<html>site</html>')
            result = subprocess.run(
                ['bash', str(source / 'docs/automation/scripts/deploy_unified_docs.sh')],
                cwd=root,
                env={**os.environ, 'IS_RELEASE': 'false',
                     'RELEASE_VERSION': '', 'DOC_VERSION': ''},
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            css = HERE.parents[1] / 'source/_static/css/doxygen_overrides.css'
            for version in ['dev', 'v3.9.4']:
                api = root / 'unified-deploy/documentation' / version / 'cpp_api/api'
                self.assertEqual((api / css.name).read_bytes(), css.read_bytes())
                self.assertIn('@import url("doxygen_overrides.css");',
                              (api / 'doxygen.css').read_text())

    def test_pages_artifact_name_is_unique_for_each_workflow_attempt(self):
        workflow = yaml.safe_load(
            WORKFLOW.with_name('documentation.yml').read_text())
        steps = workflow['jobs']['deploy-docs']['steps']
        upload = next(
            s for s in steps if s.get('name') == 'Upload Pages artifact')
        deploy = next(
            s for s in steps if s.get('name') == 'Deploy to GitHub Pages')
        expected = 'github-pages-${{ github.run_id }}-${{ github.run_attempt }}'
        self.assertEqual(upload['with']['name'], expected)
        self.assertEqual(deploy['with']['artifact_name'], expected)

    def test_archive_source_fetch_is_narrow_and_fail_closed(self):
        workflow = yaml.safe_load(
            WORKFLOW.with_name('documentation.yml').read_text())
        step = next(s for s in workflow['jobs']['deploy-docs']['steps']
                    if s.get('name') == 'Restore archived source revisions')
        for state in [
                'missing', 'exists', 'fetch-fails', 'fetch-omits-ref',
                'no-history', 'invalid-version'
        ]:
            with self.subTest(
                    state=state), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                versions = root / 'preserved-versions/documentation'
                versions.mkdir(parents=True)
                if state != 'no-history':
                    name = ('v3.9.4$(touch injected)'
                            if state == 'invalid-version' else 'v3.9.4')
                    (versions / name).mkdir()
                stub = root / 'git'
                stub.write_text('''#!/usr/bin/env python3
import os, sys
from pathlib import Path
args = sys.argv[1:]
with open('calls', 'a') as stream: stream.write(' '.join(args) + '\\n')
state = os.environ['SOURCE_TEST_STATE']
if args[0] == 'rev-parse':
    if args[-1] != 'refs/tags/v3.9.4^{commit}': raise SystemExit(90)
    if state == 'exists' or Path('tag-ready').is_file():
        print('a' * 40)
        raise SystemExit(0)
    raise SystemExit(1)
if args == ['fetch', '--depth=1', '--no-tags', 'origin',
            'refs/tags/v3.9.4:refs/tags/v3.9.4']:
    if state == 'fetch-fails': raise SystemExit(13)
    if state != 'fetch-omits-ref': Path('tag-ready').touch()
    raise SystemExit(0)
raise SystemExit(91)
''')
                stub.chmod(0o755)
                result = subprocess.run(
                    ['bash', '-euo', 'pipefail', '-c', step['run']],
                    cwd=root,
                    env={
                        **os.environ, 'PATH':
                            str(root) + os.pathsep + os.environ['PATH'],
                        'SOURCE_TEST_STATE':
                            state
                    },
                    capture_output=True,
                    text=True)
                calls = ((root / 'calls').read_text().splitlines() if
                         (root / 'calls').exists() else [])
                if state in ['fetch-fails', 'fetch-omits-ref']:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn('Archived source', result.stdout)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                fetches = [call for call in calls if call.startswith('fetch ')]
                if state in ['missing', 'fetch-fails', 'fetch-omits-ref']:
                    self.assertEqual(fetches, [
                        'fetch --depth=1 --no-tags origin refs/tags/v3.9.4:refs/tags/v3.9.4'
                    ])
                else:
                    self.assertEqual(fetches, [])
                if state in ['no-history', 'invalid-version']:
                    self.assertEqual(calls, [])
                self.assertFalse((root / 'injected').exists())

    def test_failed_upload_retains_last_backup(self):
        self.run_backup(upload_fails=True)

    def test_successful_upload_only_prunes_previous_docs_backups(self):
        self.run_backup(upload_fails=False)

    def test_asset_verification_failure_preserves_old_backups(self):
        self.run_backup(upload_fails=False, fault='missing')
        self.run_backup(upload_fails=False, fault='view')

    def test_delete_failure_stops_pruning(self):
        self.run_backup(upload_fails=False, fault='delete')

    def run_backup(self, upload_fails, fault=''):
        script = self.step('Update main-devel release')['run']
        self.assertNotIn('${{', script)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = root / 'gh'
            stub.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args=sys.argv[1:]
log=Path(os.environ['TEST_LOG'])
with log.open('a') as f: f.write(' '.join(args)+'\\n')
if args[:2]==['release','upload']:
    if not Path(args[3]).is_file() or Path(args[3]).read_bytes()!=b'archive fixture':
        raise SystemExit(3)
    raise SystemExit(int(os.environ['FAIL_UPLOAD']))
if args[:2]==['release','view']:
    if os.environ['FAULT']=='view': raise SystemExit(4)
    archive='acloudviewer-%s-%s-%s-docs.tar.gz' % (os.environ['SOURCE_SHA'],os.environ['SOURCE_RUN_ID'],os.environ['SOURCE_RUN_ATTEMPT'])
    names=['acloudviewer-bbbbbbbb-docs.tar.gz','downloads_data.json','other.zip']
    if os.environ['FAULT']=='delete': names.append('acloudviewer-cccccccc-docs.tar.gz')
    if os.environ['FAULT']!='missing': names.insert(0,archive)
    print(json.dumps({'assets':[{'name':name} for name in names]}))
if args[:2]==['release','delete-asset'] and os.environ['FAULT']=='delete': raise SystemExit(5)
''')
            stub.chmod(0o755)
            (root / ('acloudviewer-' + 'a' * 40 + '-docs.tar.gz')
            ).write_bytes(b'archive fixture')
            result = subprocess.run(
                ['bash', '-euo', 'pipefail', '-c', script],
                cwd=root,
                env={
                    **os.environ, 'PATH':
                        str(root) + os.pathsep + os.environ['PATH'],
                    'SOURCE_SHA':
                        'a' * 40,
                    'SOURCE_RUN_ID':
                        '12345',
                    'SOURCE_RUN_ATTEMPT':
                        '2',
                    'TEST_LOG':
                        str(root / 'calls'),
                    'FAIL_UPLOAD':
                        '1' if upload_fails else '0',
                    'FAULT':
                        fault
                },
                capture_output=True,
                text=True)
            calls = (root / 'calls').read_text().splitlines()
            self.assertTrue(calls[0].startswith('release upload '))
            self.assertNotIn('--clobber', calls[0])
            deleted = [
                c for c in calls if c.startswith('release delete-asset ')
            ]
            if upload_fails or fault in ('missing', 'view'):
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(deleted, [])
            elif fault == 'delete':
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(deleted, [
                    'release delete-asset main-devel acloudviewer-bbbbbbbb-docs.tar.gz --yes'
                ])
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(deleted, [
                    'release delete-asset main-devel acloudviewer-bbbbbbbb-docs.tar.gz --yes'
                ])


class PlatformReleaseCleanupTests(unittest.TestCase):
    CURRENT = 'dddcdb92657254f9fe1ecb01351d458d489f8fa2'
    RECENT = [
        CURRENT, '4a6e4bb85f8368f959a8e4341d9548b3fb20a542',
        'fc450c9a53290558119a71c16c41bcc6ff72048b'
    ]

    def step(self):
        workflow = yaml.safe_load(
            WORKFLOW.with_name('update-release.yml').read_text())
        job = workflow['jobs']['clean-release']
        checkout = next(
            s for s in job['steps'] if s.get('uses') == 'actions/checkout@v4')
        self.assertEqual(checkout['with']['fetch-depth'], 3)
        return next(s['run']
                    for s in job['steps']
                    if s.get('name') == 'Clean old release assets')

    def run_cleanup(self,
                    names,
                    fault='',
                    commits=None,
                    payload=None,
                    published=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'inventory').write_text(
                json.dumps({'assets': [{
                    'name': n
                } for n in names]}) if payload is None else payload)
            (root / 'commits').write_text(
                '\n'.join(self.RECENT if commits is None else commits) + '\n')
            default_catalogue = {
                'version_metadata': [{
                    'value': 'main-devel'
                }],
                'download_data': {
                    'main-devel': {
                        'windows': {
                            'app': {
                                'url':
                                    'https://github.com/Asher-1/ACloudViewer/releases/download/main-devel/'
                                    'ACloudViewer-3.9.5%2Bdddcdb92-win-cpu-amd64.exe'
                            }
                        }
                    }
                }
            }
            (root / 'published').write_text(
                json.dumps(default_catalogue if published is
                           None else published))
            for tool in ['gh', 'git', 'curl']:
                stub = root / tool
                stub.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open('calls', 'a') as stream: stream.write(json.dumps([Path(sys.argv[0]).name] + args) + '\\n')
fault = os.environ['CLEANUP_TEST_FAULT']
if Path(sys.argv[0]).name == 'curl':
    if args[-1] != 'https://asher-1.github.io/ACloudViewer/downloads_data.json': raise SystemExit(94)
    if fault == 'pages-http': raise SystemExit(22)
    if fault == 'pages-json': print('<html>unavailable</html>')
    else: print(Path('published').read_text())
    raise SystemExit(0)
if Path(sys.argv[0]).name == 'git':
    if args != ['log', '--format=%H', '-n', '3']: raise SystemExit(91)
    if fault == 'git': raise SystemExit(12)
    print(Path('commits').read_text(), end='')
    raise SystemExit(0)
if args == ['release', 'view', 'main-devel', '--json', 'assets']:
    if fault == 'inventory': raise SystemExit(13)
    print(Path('inventory').read_text())
    raise SystemExit(0)
if args[:3] == ['release', 'delete-asset', 'main-devel']:
    if len(args) != 5 or args[-1] != '--yes': raise SystemExit(92)
    raise SystemExit(14 if fault == 'delete' else 0)
if args == ['release', 'view', 'main-devel']: raise SystemExit(0)
raise SystemExit(93)
''')
                stub.chmod(0o755)
            result = subprocess.run(
                ['bash', '-euo', 'pipefail', '-c',
                 self.step()],
                cwd=root,
                env={
                    **os.environ, 'PATH':
                        str(root) + os.pathsep + os.environ['PATH'],
                    'RUNNER_TEMP':
                        str(root),
                    'CLEANUP_TEST_FAULT':
                        fault
                },
                capture_output=True,
                text=True)
            calls = [
                json.loads(line)
                for line in (root / 'calls').read_text().splitlines()
            ]
            deleted = [
                args[4]
                for args in calls
                if args[:4] == ['gh', 'release', 'delete-asset', 'main-devel']
            ]
            self.assertFalse(list(root.glob('release-cleanup.*')))
            return result, deleted, calls

    def test_doc_only_commits_cannot_prune_currently_published_build(self):
        served = 'ACloudViewer-3.9.5+dddcdb92-win-cpu-amd64.exe'
        old = 'ACloudViewer-3.9.5+6c3f6650-win-cpu-amd64.exe'
        recent = [
            '19fae64887fd4adfd1913e974417bcfa31521b1f',
            'f2d17f73aa032effd9bcacf3de97e209a17fad31',
            'e5941ae27e1faca90daeb9101a556dbb509c8a5f'
        ]
        result, deleted, calls = self.run_cleanup([served, old], commits=recent)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(deleted, [old])
        self.assertTrue(any(call[0] == 'curl' for call in calls))

    def test_published_urls_absent_from_inventory_do_not_create_delete_targets(
            self):
        result, deleted, _ = self.run_cleanup(['downloads_data.json'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(deleted, [])

    def test_other_release_reference_cannot_protect_main_devel_same_name(self):
        name = 'ACloudViewer-3.9.5+6c3f6650-win-cpu-amd64.exe'
        published = {
            'version_metadata': [{
                'value': 'main-devel'
            }, {
                'value': 'v3.9.4'
            }],
            'download_data': {
                'main-devel': {
                    'url':
                        'https://github.com/Asher-1/ACloudViewer/releases/download/main-devel/current-asset.exe'
                },
                'v3.9.4': {
                    'url':
                        'https://github.com/Asher-1/ACloudViewer/releases/download/v3.9.4/'
                        + name
                }
            }
        }
        result, deleted, _ = self.run_cleanup([name], published=published)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(deleted, [name])

    def test_failed_or_invalid_published_lookup_never_deletes(self):
        name = 'ACloudViewer-3.9.5+6c3f6650-win-cpu-amd64.exe'
        for fault in ['pages-http', 'pages-json']:
            with self.subTest(fault=fault):
                result, deleted, _ = self.run_cleanup([name], fault=fault)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(deleted, [])
        for catalogue in [
            {
                'version_metadata': [],
                'download_data': {}
            },
            {
                'version_metadata': [{
                    'value': 'main-devel'
                }],
                'download_data': {}
            },
            {
                'version_metadata': [{
                    'value': 'main-devel'
                }],
                'download_data': {
                    'main-devel': {
                        'url':
                            'https://github.com/other/ACloudViewer/releases/download/main-devel/'
                            + name
                    }
                }
            },
            {
                'version_metadata': [{
                    'value': 'main-devel'
                }],
                'download_data': {
                    'main-devel': {
                        'url':
                            'https://github.com/Asher-1/ACloudViewer/releases/download/main-devel/bad%2Fname.exe'
                    }
                }
            },
        ]:
            with self.subTest(catalogue=catalogue):
                result, deleted, _ = self.run_cleanup([name],
                                                      published=catalogue)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(deleted, [])

    def test_cleanup_protects_metadata_docs_shared_and_current_assets(self):
        protected = [
            'downloads_data.json', 'shared-assets.zip', 'notes with spaces.txt',
            'acloudviewer-' + self.CURRENT + '-45020940979-1-docs.tar.gz',
            'acloudviewer-6c3f6650-docs.tar.gz',
            'acloudviewer-v3.9.4-docs.tar.gz',
            'ACloudViewer-3.9.5-win-cpu-amd64.exe',
            'ACloudViewer-3.9.5+dddcdb92-win-cpu-amd64.exe',
            'ACloudViewer-3.9.5+' + self.CURRENT + '-mac-cpu-ARM64.dmg',
            'cloudviewer-3.9.5+dddcdb92-cp312-cp312-win_amd64.whl',
            'cloudviewer_cpu-3.9.5+4a6e4bb8-cp313-cp313-manylinux_2_35_x86_64.whl',
            'ACloudViewer-3.9.5+fc450c9a-ubuntu22.04-cuda-amd64.run'
        ]
        old = [
            'ACloudViewer-3.9.5+6c3f6650-win-cpu-amd64.exe',
            'ACloudViewer-3.9.5+6c3f6650-mac-cpu-ARM64.dmg',
            'ACloudViewer-3.9.5+6c3f6650-ubuntu20.04-cuda-amd64.run',
            'cloudviewer-3.9.5+6c3f6650-cp310-cp310-macosx_11_0_arm64.whl',
            'cloudviewer-3.9.5+6c3f6650-cp312-cp312-win_amd64.whl',
            'cloudviewer_cpu-3.9.5+6c3f6650-cp313-cp313-manylinux_2_35_x86_64.whl'
        ]
        result, deleted, _ = self.run_cleanup(protected + old)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(deleted, old)

    def test_cleanup_uses_stamp_boundaries_not_arbitrary_sha_substrings(self):
        wrong_place = 'ACloudViewer-3.9.5+6c3f6650-win-cpu-amd64-dddcdb92.exe'
        unknown = [
            'ACloudViewer-3.9.5+6c3f6650-win-cpu-amd64.exe.sha256', wrong_place,
            'unrelated-dddcdb92.zip',
            'cloudviewer-3.9.5+6c3f6650-cp312-abi3-win_amd64.whl'
        ]
        result, deleted, _ = self.run_cleanup(unknown)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(deleted, [])

    def test_cleanup_failures_cannot_delete_from_partial_or_invalid_inventory(
            self):
        asset = 'ACloudViewer-3.9.5+6c3f6650-win-cpu-amd64.exe'
        for fault in ['inventory', 'git']:
            with self.subTest(fault=fault):
                result, deleted, _ = self.run_cleanup([asset], fault=fault)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(deleted, [])
        for payload in [
                'not-json', '{"assets":null}',
                '{"assets":[{"name":"x"},{"name":"x"}]}',
                '{"assets":[{"name":123}]}'
        ]:
            with self.subTest(payload=payload):
                result, deleted, _ = self.run_cleanup([], payload=payload)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(deleted, [])
        for commits in [self.RECENT[:1], ['dddcdb92'] * 3]:
            with self.subTest(commits=commits):
                result, deleted, _ = self.run_cleanup([asset], commits=commits)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(deleted, [])

    def test_cleanup_delete_failure_stops_before_later_candidates(self):
        first = 'ACloudViewer-3.9.5+6c3f6650-win-cpu-amd64.exe'
        second = 'cloudviewer-3.9.5+6c3f6650-cp310-cp310-win_amd64.whl'
        result, deleted, calls = self.run_cleanup([first, second],
                                                  fault='delete')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(deleted, [first])
        self.assertNotIn(['gh', 'release', 'view', 'main-devel'], calls)


class UploaderPublicationGateTests(unittest.TestCase):
    SHA = 'a' * 40

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            'check_uploaders_complete',
            HERE.parents[2] / 'util/check_uploaders_complete.py')
        cls.gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.gate)
        cls.workflow = yaml.safe_load(WORKFLOW.read_text())

    def runs(self):
        return [
            dict(name=name,
                 id=i + 1,
                 run_attempt=1,
                 head_sha=self.SHA,
                 head_branch='main',
                 event='push',
                 status='completed',
                 conclusion='success')
            for i, name in enumerate(self.gate.UPLOADERS + ('Documentation',))
        ]

    def invoke(self, rows, strict=True):
        args = ['gate', '--sha', self.SHA, '--repo', 'Asher-1/ACloudViewer']
        if strict:
            args += ['--require-success', '--require-docs']
        with patch.object(self.gate, 'gh_api', return_value={'workflow_runs': rows}), \
                patch('sys.stdout', new=io.StringIO()), \
                patch('sys.stderr', new=io.StringIO()):
            return self.gate.main(args)

    def test_strict_requires_all_six_successful_main_pushes(self):
        self.assertEqual(self.invoke(self.runs()), 0)
        for i in range(6):
            rows = self.runs()
            rows[i].update(status='in_progress', conclusion=None)
            self.assertEqual(self.invoke(rows), 2)
            rows[i].update(status='completed', conclusion='failure')
            self.assertEqual(self.invoke(rows), 1)
            self.assertEqual(self.invoke(rows[:i] + rows[i + 1:]), 1)

    def test_cancelled_skipped_or_missing_conclusions_are_not_success(self):
        for conclusion in ['cancelled', 'skipped', 'neutral', None]:
            rows = self.runs()
            rows[0]['conclusion'] = conclusion
            self.assertEqual(self.invoke(rows), 1)

    def test_non_push_wrong_sha_and_non_main_cannot_satisfy_gate(self):
        for field, value in [('event', 'workflow_dispatch'),
                             ('event', 'pull_request'), ('head_sha', 'b' * 40),
                             ('head_branch', 'feature')]:
            rows = self.runs()
            rows[0][field] = value
            self.assertEqual(self.invoke(rows), 1)

    def test_latest_run_wins_independently_of_api_order(self):
        rows = self.runs()
        newer = {
            **rows[0], 'id': 100,
            'status': 'in_progress',
            'conclusion': None
        }
        for inventory in [rows + [newer], [newer] + rows]:
            self.assertEqual(self.invoke(inventory), 2)
        newer.update(status='completed', conclusion='success')
        rows[0]['conclusion'] = 'failure'
        self.assertEqual(self.invoke([newer] + rows), 0)

    def test_rerun_attempt_must_succeed(self):
        rows = self.runs()
        rerun = {
            **rows[0], 'run_attempt': 2,
            'status': 'queued',
            'conclusion': None
        }
        self.assertEqual(self.invoke(rows + [rerun]), 2)

    def test_strict_paginates_and_fails_closed_on_partial_query(self):
        filler = [dict(name='Other') for _ in range(100)]
        with patch.object(self.gate,
                          'gh_api',
                          side_effect=[{
                              'workflow_runs': filler
                          }, {
                              'workflow_runs': self.runs()
                          }]) as get:
            states = self.gate.successful_states('Asher-1/ACloudViewer',
                                                 self.SHA, True)
        self.assertEqual(set(states.values()), {'success'})
        self.assertIn('page=2', get.call_args.args[0])
        with patch.object(self.gate,
                          'gh_api',
                          side_effect=[{
                              'workflow_runs': filler
                          }, RuntimeError('offline')]):
            with self.assertRaises(RuntimeError):
                self.gate.successful_states('Asher-1/ACloudViewer', self.SHA,
                                            True)
        for invalid in [{'workflow_runs': None}, {'workflow_runs': [None]}]:
            with patch.object(self.gate, 'gh_api', return_value=invalid):
                with self.assertRaises(RuntimeError):
                    self.gate.successful_states('Asher-1/ACloudViewer',
                                                self.SHA, True)

    def test_strict_rejects_abbreviated_sha_before_api(self):
        with patch.object(self.gate, 'gh_api') as get:
            with self.assertRaises(RuntimeError):
                self.gate.successful_states('Asher-1/ACloudViewer', 'abcdef12',
                                            True)
            get.assert_not_called()

    def test_legacy_callers_keep_completed_or_absent_contract(self):
        rows = self.runs()[:1]
        rows[0]['conclusion'] = 'failure'
        self.assertEqual(self.invoke(rows, strict=False), 0)
        rows[0]['status'] = 'in_progress'
        self.assertEqual(self.invoke(rows, strict=False), 2)

    def gate_script(self):
        return next(
            step['run']
            for step in self.workflow['jobs']['downloads-ready']['steps']
            if step.get('id') == 'gate')

    def run_workflow_gate(self,
                          *,
                          pending=False,
                          failure=False,
                          stale=False,
                          event='workflow_run'):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'util').mkdir()
            source = HERE.parents[2] / 'util/check_uploaders_complete.py'
            (root / 'util/check_uploaders_complete.py').write_text(
                source.read_text())
            rows = self.runs()
            if pending:
                rows[0].update(status='in_progress', conclusion=None)
            if failure:
                rows[0].update(conclusion='failure')
            (root / 'runs.json').write_text(json.dumps({'workflow_runs': rows}))
            fake = root / 'gh'
            fake.write_text("""#!/usr/bin/env python3
import sys, pathlib
with pathlib.Path('calls').open('a') as out: out.write(' '.join(sys.argv[1:])+'\\n')
print('a'*40 if sys.argv[2].endswith('/commits/main') else pathlib.Path('runs.json').read_text())
""")
            fake.chmod(0o755)
            env = {
                **os.environ, 'PATH':
                    str(root) + os.pathsep + os.environ['PATH'],
                'GITHUB_OUTPUT':
                    str(root / 'outputs'),
                'GITHUB_REPOSITORY':
                    'Asher-1/ACloudViewer',
                'EVENT_NAME':
                    event,
                'SOURCE_BRANCH':
                    'main',
                'SOURCE_SHA': ('b' if stale else 'a') * 40
            }
            result = subprocess.run(
                ['bash', '-c', self.gate_script()],
                cwd=root,
                env=env,
                capture_output=True,
                text=True)
            output = (root /
                      'outputs').read_text() if (root /
                                                 'outputs').exists() else ''
            calls = (root / 'calls').read_text()
            return result, output, calls

    def test_workflow_gate_stops_early_or_blocks_without_scanning(self):
        result, output, _ = self.run_workflow_gate(pending=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('ready=false', output)
        result, output, _ = self.run_workflow_gate(failure=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertNotIn('ready=true', output)
        result, output, calls = self.run_workflow_gate(stale=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('ready=false', output)
        self.assertNotIn('/actions/runs', calls)
        result, output, _ = self.run_workflow_gate()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('ready=true', output)
        self.assertIn('source_sha=' + self.SHA, output)

    def test_workflow_wiring_waits_for_native_docs_and_reuses_only(self):
        events = self.workflow.get('on', self.workflow.get(True))
        self.assertEqual(set(events['workflow_run']['workflows']),
                         set(self.gate.UPLOADERS) | {'Documentation'})
        self.assertEqual(events['workflow_run']['branches'], ['main'])
        ready = self.workflow['jobs']['downloads-ready']
        self.assertIn('conclusion', ready['if'])
        self.assertEqual(ready['permissions']['actions'], 'read')
        update = self.workflow['jobs']['update-downloads-data']
        self.assertEqual(update['needs'], 'downloads-ready')
        dispatch = next(
            step['run']
            for step in self.workflow['jobs']['trigger-docs-deploy']['steps']
            if step.get('name') == 'Trigger documentation workflow')
        self.assertIn('-f reuse_docs=true', dispatch)
        self.assertIn('"$current_sha" != "$SOURCE_SHA"', dispatch)
        windows = yaml.safe_load(
            (HERE.parents[2] / '.github/workflows/windows.yml').read_text())
        self.assertNotIn('schedule', windows.get('on', windows.get(True)))
        self.assertNotIn("github.event_name == 'schedule'", json.dumps(windows))
        codeql = yaml.safe_load(
            (HERE.parents[2] / '.github/workflows/codeql.yml').read_text())
        self.assertIn('schedule', codeql.get('on', codeql.get(True)))

    def test_docs_archive_and_catalogue_uploads_do_not_change_scanned_content(
            self):
        app = {
            'name':
                'ACloudViewer-3.9.5+aaaaaaaa-win-cpu-amd64.exe',
            'browser_download_url':
                'https://github.com/Asher-1/ACloudViewer/releases/download/main-devel/app.exe',
            'size':
                12345
        }
        release = {
            'tag_name': 'main-devel',
            'published_at': '2026-11-23T08:00:00Z',
            'assets': [app]
        }
        with patch('sys.stdout', new=io.StringIO()):
            before = scanner.analyze_releases([release])
            release['assets'] += [{
                'name': 'acloudviewer-' + self.SHA + '-100-1-docs.tar.gz',
                'browser_download_url': 'https://example.invalid/docs',
                'size': 999
            }, {
                'name': 'downloads_data.json',
                'browser_download_url': 'https://example.invalid/catalogue',
                'size': 444
            }]
            after = scanner.analyze_releases([release])
            self.assertEqual(scanner.build_download_structure(before),
                             scanner.build_download_structure(after))
            self.assertEqual(scanner.generate_version_metadata(before),
                             scanner.generate_version_metadata(after))

    def test_semantic_compare_ignores_key_order_and_timestamp_not_real_changes(
            self):
        update = self.workflow['jobs']['update-downloads-data']
        script = next(step['run']
                      for step in update['steps']
                      if step.get('id') == 'check_changes')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'existing').mkdir()
            (root / 'existing/downloads_data.json'
            ).write_text('{"download_data":{"b":2,"a":1},"generated_at":"old"}')
            for candidate, expected in [
                ('{"generated_at":"new","download_data":{"a":1,"b":2}}', False),
                ('{"generated_at":"new","download_data":{"a":2,"b":2}}', True)
            ]:
                (root / 'downloads_data.json.new').write_text(candidate)
                output = root / 'output'
                output.write_text('')
                result = subprocess.run(['bash', '-e', '-c', script],
                                        cwd=root,
                                        env={
                                            **os.environ, 'GITHUB_OUTPUT':
                                                str(output)
                                        },
                                        capture_output=True,
                                        text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('has_changes=' + str(expected).lower(),
                              output.read_text())


if __name__ == '__main__':
    unittest.main()
