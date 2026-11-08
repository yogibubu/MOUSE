"""Synthetic qualifier checks: no wheel installation or scientific imports."""
import importlib.util
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

SPEC = importlib.util.spec_from_file_location('qualify_wheels', Path(__file__).parents[1] / 'qualify_wheels.py')
q = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q)


class QualifyWheelsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.out = self.root / 'new'

    def test_existing_output_untouched(self):
        self.out.mkdir()
        with patch.object(q, 'verify_host') as host:
            with self.assertRaises(FileExistsError):
                q.qualify(self.root, self.out)
        host.assert_not_called()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_linux_requires_exact_explicit_host_and_supported_target(self):
        with patch.object(q.platform, 'system', return_value='Linux'), \
             patch.object(q.platform, 'machine', return_value='x86_64'), \
             patch.object(q.socket, 'gethostname', return_value='verified-host'), \
             patch.object(q.sys, 'version_info', (3, 11, 15)):
            self.assertEqual(q.verify_host({}, 'verified-host')['hostname'], 'verified-host')
            with self.assertRaisesRegex(ValueError, 'Requires verified Linux'):
                q.verify_host({}, 'different-host')
            with self.assertRaisesRegex(ValueError, 'Requires macOS'):
                q.verify_host({})

    def test_wrong_host_stops_before_venv_and_records_failure(self):
        hardware = {'SPHardwareDataType': [{'machine_model': 'MacBookPro', 'chip_type': 'Apple M3 Ultra'}]}
        with patch.object(q.platform, 'system', return_value='Darwin'), \
             patch.object(q.platform, 'machine', return_value='arm64'), \
             patch.object(q.sys, 'version_info', (3, 12, 13)), \
             patch.object(q.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, json.dumps(hardware), '')) as run:
            self.assertEqual(q.qualify(self.root, self.out), 1)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][0], '/usr/sbin/system_profiler')
        self.assertEqual(json.loads((self.out / 'qualification.json').read_text())['status'], 'FAIL')

    def test_profiler_identity_required(self):
        hardware = {'SPHardwareDataType': [{'machine_model': 'MacBookPro', 'chip_type': 'Apple M3 Ultra'}]}
        with patch.object(q.platform, 'system', return_value='Darwin'), \
             patch.object(q.platform, 'machine', return_value='arm64'), \
             patch.object(q.sys, 'version_info', (3, 12, 13)), \
             patch.object(q.socket, 'gethostname', return_value='arbitrary-network-name'), \
             patch.object(q.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, json.dumps(hardware), '')):
            with self.assertRaisesRegex(ValueError, 'verified Mac Studio'):
                q.verify_host({})

    def test_environment_allowlist(self):
        with patch.dict(q.os.environ, {'PYTHONPATH': '/private/src', 'PYTHONHOME': '/bad',
                                     'USER': 'secret', 'PIP_INDEX_URL': 'https://a:b@private',
                                     'PIP_EXTRA_INDEX_URL': 'https://secret', 'TOKEN': 'secret'}):
            env = q.clean_env(self.out)
        for key in ('PYTHONPATH', 'PYTHONHOME', 'USER', 'PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL', 'TOKEN'):
            self.assertNotIn(key, env)
        self.assertEqual(env['PIP_CONFIG_FILE'], q.os.devnull)
        self.assertEqual(env['HOME'], str(self.out / 'home'))

    def make_wheels(self):
        names = ['matrix-test' + str(i) for i in range(18)] + ['mouse-platform']
        wheels = self.root / 'wheels'
        wheels.mkdir()
        sources = {}
        for name in names:
            base = self.root if name == 'mouse-platform' else self.root / 'packages' / name
            base.mkdir(parents=True, exist_ok=True)
            (base / 'pyproject.toml').write_text('[project]\nname="' + name + '"\nversion="0.1.0"\n')
            with zipfile.ZipFile(wheels / (name.replace('-', '_') + '-0.1.0-py3-none-any.whl'), 'w') as archive:
                archive.writestr(name + '.dist-info/METADATA', 'Name: ' + name + '\nVersion: 0.1.0\n')
                if name != 'mouse-platform':
                    for entry, payload in ((name.replace('-', '_') + '/__init__.py', 'value=1\n'),
                                           (name.replace('-', '_') + '/data.json', '{"value":1}\n')):
                        source = base / 'src' / entry
                        source.parent.mkdir(parents=True, exist_ok=True)
                        source.write_text(payload)
                        sources[source.relative_to(self.root).as_posix()] = q.sha(source)
                        archive.writestr(entry, payload)
        (self.root / 'SELECTIVE_SOURCE_RECORD.json').write_text(json.dumps({'local': {'files': sources}}))
        (self.root / 'tools').mkdir()
        (self.root / 'tools/build_wheels.py').write_text('# synthetic builder\n')
        return wheels

    def make_build_record(self, wheels, source=None):
        rows, _ = q.wheel_inventory(self.root, wheels)
        record = {'schema': 'mouse.wheel-build.v1', 'completed': True,
                  'source': source or {'local_package_tree_sha256': 'current'},
                  'root_pyproject_sha256': q.sha(self.root / 'pyproject.toml'),
                  'builder_sha256': q.sha(self.root / 'tools/build_wheels.py'),
                  'wheels': q.portable_wheels(rows), 'toolchain': {'python': 'synthetic'},
                  'host': {'model': 'synthetic'}}
        (wheels / 'build-record.json').write_text(json.dumps(record))
        return rows, record

    def rewrite_payload(self, wheel, entry, payload):
        with zipfile.ZipFile(wheel) as archive:
            files = {n: archive.read(n) for n in archive.namelist()}
        if payload is None:
            del files[entry]
        else:
            files[entry] = payload
        with zipfile.ZipFile(wheel, 'w') as archive:
            for name, data in files.items():
                archive.writestr(name, data)

    def test_build_record_required_and_stale_source_rejected(self):
        wheels = self.make_wheels()
        rows, _ = q.wheel_inventory(self.root, wheels)
        with self.assertRaisesRegex(ValueError, 'Required build-record'):
            q.verify_build_record(self.root, wheels, rows, {})
        rows, record = self.make_build_record(wheels)
        with self.assertRaisesRegex(ValueError, 'source baseline/evidence mismatch'):
            q.verify_build_record(self.root, wheels, rows, {'local_package_tree_sha256': 'different'})
        result = q.verify_build_record(self.root, wheels, rows, record['source'])
        self.assertEqual(len(result['wheel_sources']), 19)

    def test_changed_wheel_even_same_version_rejected(self):
        wheels = self.make_wheels()
        rows, record = self.make_build_record(wheels)
        wheel = Path(rows[0]['path'])
        self.rewrite_payload(wheel, 'matrix_test0/__init__.py', b'value=2\n')
        actual, _ = q.wheel_inventory(self.root, wheels)
        with self.assertRaisesRegex(ValueError, 'wheel hashes/names/sizes mismatch'):
            q.verify_build_record(self.root, wheels, actual, record['source'])

    def test_wrong_python_or_resource_rejected_even_with_updated_wheel_hash(self):
        wheels = self.make_wheels()
        rows, _ = q.wheel_inventory(self.root, wheels)
        wheel = Path(rows[0]['path'])
        for entry in ('matrix_test0/__init__.py', 'matrix_test0/data.json'):
            with self.subTest(entry=entry):
                self.rewrite_payload(wheel, entry, b'wrong historical bytes')
                rows, record = self.make_build_record(wheels)
                with self.assertRaisesRegex(ValueError, 'Wheel source hash mismatch'):
                    q.verify_build_record(self.root, wheels, rows, record['source'])
                self.rewrite_payload(wheel, entry, (self.root / 'packages/matrix-test0/src' / entry).read_bytes())

    def test_missing_source_python_rejected(self):
        wheels = self.make_wheels()
        rows, _ = q.wheel_inventory(self.root, wheels)
        self.rewrite_payload(Path(rows[0]['path']), 'matrix_test0/__init__.py', None)
        rows, record = self.make_build_record(wheels)
        with self.assertRaisesRegex(ValueError, 'missing source Python'):
            q.verify_build_record(self.root, wheels, rows, record['source'])

    def test_missing_record_fails_before_venv(self):
        wheels = self.make_wheels()
        with patch.object(q, 'verify_host', return_value={}), \
             patch.object(q, 'source_evidence', return_value={}), patch.object(q.subprocess, 'run') as run:
            self.assertEqual(q.qualify(wheels, self.out, self.root), 1)
        run.assert_not_called()
        self.assertIn('Required build-record', (self.out / 'qualification.json').read_text())

    def run_mocked_builder(self, fail_build=False, change_source=False):
        wheels = self.make_wheels()
        builder = self.root / 'tools/build_wheels.py'
        builder.write_bytes((Path(__file__).parents[1] / 'build_wheels.py').read_bytes())
        calls = []
        source = {'local_package_tree_sha256': 'synthetic'}
        helpers = {'verify_host': lambda env: {'model': 'synthetic'},
                   'source_evidence': unittest.mock.Mock(side_effect=[source, {} if change_source else source]),
                   'wheel_inventory': q.wheel_inventory, 'verify_wheel_sources': q.verify_wheel_sources,
                   'sha': q.sha, 'portable_wheels': q.portable_wheels}
        real_run_path = runpy.run_path

        def fake_run(command, **kwargs):
            calls.append(command)
            if 'wheel' in command:
                if fail_build:
                    raise subprocess.CalledProcessError(1, command)
                project = Path(command[-1])
                name = q.tomllib.loads((project / 'pyproject.toml').read_text())['project']['name']
                filename = name.replace('-', '_') + '-0.1.0-py3-none-any.whl'
                stage = Path(command[command.index('--wheel-dir') + 1])
                self.assertNotEqual(stage, self.root / 'dist/wheels')
                shutil.copyfile(wheels / filename, stage / filename)
            return subprocess.CompletedProcess(command, 0)

        with patch.object(q.sys, 'argv', [str(builder)]), \
             patch('runpy.run_path', return_value=helpers), \
             patch('subprocess.run', side_effect=fake_run), \
             patch('subprocess.check_output', return_value='synthetic toolchain\n'), \
             patch('importlib.metadata.version', return_value='synthetic'):
            real_run_path(str(builder), run_name='__main__')
        return calls

    def test_builder_records_only_after_actual_builds_and_postcheck(self):
        calls = self.run_mocked_builder()
        self.assertEqual(calls[0][-2:], [str(self.root / 'tools/source_provenance.py'), 'check'])
        self.assertEqual(calls[-1], calls[0])
        self.assertEqual(sum('wheel' in command for command in calls), 19)
        out = self.root / 'dist/wheels'
        record = json.loads((out / 'build-record.json').read_text())
        self.assertTrue(record['completed'])
        self.assertEqual(len(record['wheels']), 19)
        self.assertEqual(record['wheels'], q.portable_wheels(q.wheel_inventory(self.root, out)[0]))
        self.assertEqual(record['builder_sha256'], q.sha(self.root / 'tools/build_wheels.py'))

    def test_failed_build_cannot_attest_old_wheels(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_mocked_builder(fail_build=True)
        self.assertFalse((self.root / 'dist/wheels/build-record.json').exists())
        self.assertEqual(list((self.root / 'dist/wheels').glob('*.whl')), [])

    def test_postbuild_source_change_prevents_record(self):
        with self.assertRaisesRegex(ValueError, 'changed during wheel build'):
            self.run_mocked_builder(change_source=True)
        self.assertFalse((self.root / 'dist/wheels/build-record.json').exists())

    def test_exact_inventory_and_missing_wheel(self):
        wheels = self.make_wheels()
        rows, versions = q.wheel_inventory(self.root, wheels)
        self.assertEqual(len(rows), 19)
        self.assertEqual(len(versions), 19)
        self.assertTrue(all(len(r['sha256']) == 64 and r['bytes'] > 0 for r in rows))
        (wheels / rows[0]['filename']).unlink()
        with self.assertRaisesRegex(ValueError, 'Missing required wheels'):
            q.wheel_inventory(self.root, wheels)

    def test_missing_wheel_fails_before_subprocess(self):
        wheels = self.make_wheels()
        next(wheels.glob('*.whl')).unlink()
        with patch.object(q, 'verify_host', return_value={}), \
             patch.object(q, 'source_evidence', return_value={}), patch.object(q.subprocess, 'run') as run:
            self.assertEqual(q.qualify(wheels, self.out, self.root), 1)
        run.assert_not_called()
        self.assertIn('Missing required wheels', (self.out / 'qualification.json').read_text())

    def test_failure_and_timeout_preserve_logs(self):
        (self.root / 'logs').mkdir()
        tests = []
        with patch.object(q.subprocess, 'run', return_value=subprocess.CompletedProcess([], 2, 'out', 'err')):
            with self.assertRaises(RuntimeError):
                q.execute('bad', ['mock'], self.root, {}, self.root, tests, 1)
        self.assertEqual(tests[0]['status'], 'FAIL')
        self.assertIn('err', (self.root / 'logs/bad.log').read_text())
        with patch.object(q.subprocess, 'run', side_effect=subprocess.TimeoutExpired('mock', 1, output=b'partial')):
            with self.assertRaisesRegex(RuntimeError, 'timed out'):
                q.execute('slow', ['mock'], self.root, {}, self.root, tests, 1)
        self.assertIn('partial', (self.root / 'logs/slow.log').read_text())

    def test_mocked_complete_run_uses_exact_paths_and_isolated_probes(self):
        wheels = self.make_wheels()
        calls = []

        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            stdout = ''
            if '-c' in command:
                config = json.loads(command[-1])
                self.assertEqual(len(config['modules']), 18)
                self.assertEqual(config['native'], q.NATIVE)
                Path(config['result']).write_text('{"synthetic": true}')
            elif 'list' in command:
                stdout = '[{"name":"synthetic", "version":"1"}]'
            elif 'freeze' in command:
                stdout = 'synthetic==1\n'
            return subprocess.CompletedProcess(command, 0, stdout, '')

        with patch.object(q, 'verify_host', return_value={'synthetic': True}), \
             patch.object(q, 'source_evidence', return_value={'synthetic': True}), \
             patch.object(q, 'verify_build_record', return_value={'synthetic': True}), \
             patch.object(q.subprocess, 'run', side_effect=fake_run):
            self.assertEqual(q.qualify(wheels, self.out, self.root), 0)
        record = json.loads((self.out / 'qualification.json').read_text())
        self.assertEqual(record['status'], 'PASS')
        venv = calls[0][0]
        self.assertEqual(venv[:4], [q.sys.executable, '-I', '-m', 'venv'])
        self.assertNotIn('--system-site-packages', venv)
        install = next(command for command, _ in calls if 'install' in command)
        self.assertEqual(install[-19:], [r['path'] for r in record['wheels']])
        self.assertEqual(install[install.index('--index-url') + 1], 'https://pypi.org/simple')
        self.assertIn('--isolated', install)
        probes = [(command, kw) for command, kw in calls if '-c' in command]
        self.assertEqual(len(probes), 4)
        self.assertEqual(len({str(kw['cwd']) for _, kw in probes}), 4)
        for command, kw in probes:
            self.assertEqual(command[1], '-I')
            self.assertTrue(kw['cwd'].is_relative_to(self.out))
            self.assertNotIn('PYTHONPATH', kw['env'])

    def test_probe_compiles_and_contains_required_assertions(self):
        compile(q.PROBE, '<probe>', 'exec')
        for expression in ("(9, 9)", "(3, 3)", "(4, 3)", "(12,)",
                           "['converged'] is True", "path.endswith('.so')", 'is_relative_to(site)'):
            self.assertIn(expression, q.PROBE)


if __name__ == '__main__':
    unittest.main()
