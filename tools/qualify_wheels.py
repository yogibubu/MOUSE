#!/usr/bin/env python3
"""Qualify 19 current local wheels on Mac Studio or an explicitly verified Linux host.

Only the explicitly new output directory is written. No release record is updated.
"""
from __future__ import annotations

import argparse
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import runpy
import socket
import subprocess
import sys
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ["matrix_chem._chem_native", "matrix_gfn2._gfn2_native",
          "matrix_link._optimizer_native", "matrix_rovib._lock_native",
          "matrix_zaff._zaff_native"]

# This code runs only in the fresh venv, under -I, never in the source checkout.
PROBE = r'''
import importlib, importlib.metadata as md, json, pathlib, runpy, sys, sysconfig
cfg = json.loads(sys.argv[1])
site = pathlib.Path(sysconfig.get_path('platlib')).resolve()
assert sys.prefix != sys.base_prefix, 'not a venv'
assert not any('system-site-packages = true' in line.lower()
               for line in (pathlib.Path(sys.prefix)/'pyvenv.cfg').read_text().splitlines())
def origin(module):
    path = pathlib.Path(module.__file__).resolve()
    assert path.is_relative_to(site), (module.__name__, str(path), str(site))
    return str(path)
def audit():
    paths = {}
    for name, module in list(sys.modules.items()):
        if name.split('.')[0] in cfg['modules'] and module is not None:
            if getattr(module, '__file__', None):
                paths[name] = origin(module)
            else:
                assert getattr(module, '__path__', None), name
            for entry in getattr(module, '__path__', []):
                assert pathlib.Path(entry).resolve().is_relative_to(site), (name, entry)
    return paths
report = {}
for name in cfg['modules']:
    module = importlib.import_module(name)
    report[name] = {'origin': origin(module), 'version': md.version(name.replace('_','-'))}
native = {}
for name in cfg['native']:
    path = origin(importlib.import_module(name))
    assert path.endswith('.so'), (name, path)
    native[name] = path
assert md.version('mouse-platform') == cfg['versions']['mouse-platform']
for name, expected in cfg['versions'].items():
    assert md.version(name) == expected, (name, md.version(name), expected)
result = {'imports': report, 'native': native, 'python': sys.version,
          'platform': sys.platform, 'site_packages': str(site)}
if cfg.get('example'):
    import numpy as np
    values = runpy.run_path(cfg['example'], run_name='__main__')
    def finite(value, shape=None):
        value = np.asarray(value)
        assert value.size and np.isfinite(value).all(), 'nonfinite/empty value'
        if shape is not None:
            assert value.shape == shape, (value.shape, shape)
    kind = pathlib.Path(cfg['example']).stem
    if kind == 'ground_state':
        finite(values['g'].energy_hartree)
        finite(values['g'].gradient_hartree_per_bohr, (3, 3))
        finite(values['hessian'], (9, 9))
        result['assertions'] = ['finite energy', 'finite 3x3 gradient', 'finite 9x9 Hessian']
    elif kind == 'excited_state':
        finite(values['r'].excitation_energies_hartree)
        finite(values['op'].excitation_gradient_hartree_per_bohr, (4, 3))
        finite(values['op'].matvec(values['v']), (12,))
        result['assertions'] = ['finite excitation energies', 'finite 4x3 gradient', 'finite 12-vector matvec']
    elif kind == 'geometry':
        assert values['result']['converged'] is True, 'geometry did not converge'
        finite(values['result']['energy'])
        result['assertions'] = ['converged is true', 'finite energy']
    else:
        raise AssertionError(kind)
result['loaded_bundled_origins'] = audit()
pathlib.Path(cfg['result']).write_text(json.dumps(result, indent=2)+'\n')
'''


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def clean_env(output):
    # Deliberate allowlist: no inherited PYTHON*, PIP_*, USER*, proxies, tokens,
    # loader injection, private indexes, netrc, or user pip configuration.
    return {'PATH': '/usr/bin:/bin:/usr/sbin:/sbin',
            'HOME': str(output / 'home'), 'TMPDIR': str(output / 'tmp'),
            'LANG': 'en_US.UTF-8', 'PIP_CONFIG_FILE': os.devnull,
            'PIP_DISABLE_PIP_VERSION_CHECK': '1', 'PIP_NO_INPUT': '1',
            'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
            'VECLIB_MAXIMUM_THREADS': '1'}


def redact(text):
    return re.sub(r'(https?://)[^\s/@]+:[^\s/@]+@', r'\1[redacted]@', text)


def verify_host(env, expected_linux_host=None):
    identity = {'system': platform.system(), 'machine': platform.machine(),
                'hostname': socket.gethostname(), 'python': platform.python_version(),
                'executable': sys.executable}
    if expected_linux_host is not None:
        if (identity['system'] != 'Linux' or identity['machine'] != 'x86_64'
                or identity['hostname'] != expected_linux_host
                or sys.version_info[:2] != (3, 11)):
            raise ValueError('Requires verified Linux x86_64 Python 3.11 host: ' + expected_linux_host)
        return identity
    if identity['system'] != 'Darwin' or identity['machine'] != 'arm64' or sys.version_info[:2] != (3, 12):
        raise ValueError('Requires macOS ARM64 Python 3.12 on verified Mac Studio')
    proc = subprocess.run(['/usr/sbin/system_profiler', 'SPHardwareDataType', '-json'],
                          env=env, capture_output=True, text=True, check=True, timeout=30)
    hardware = json.loads(proc.stdout)['SPHardwareDataType'][0]
    identity.update(model=hardware.get('machine_name'), model_identifier=hardware.get('machine_model'),
                    chip=hardware.get('chip_type'))
    # system_profiler does not reliably supply the friendly machine_name on all OS versions.
    if identity['model_identifier'] != 'Mac15,14' or identity['chip'] != 'Apple M3 Ultra':
        raise ValueError('Host is not the verified Mac Studio (Mac15,14 / Apple M3 Ultra)')
    return identity


def source_evidence(root):
    helper = runpy.run_path(str(root / 'tools/source_provenance.py'))
    names = helper['components'](root)
    baseline = helper['load_record'](root / 'SELECTIVE_SOURCE_RECORD.json')
    files = helper['inventory'](root, names)
    tree = helper['tree_digest'](files)
    if names != baseline['components'] or tree != baseline['local']['tree_sha256']:
        raise ValueError('Current package sources differ from local selective baseline')
    if sha(root / 'SOURCE_RECORD.json') != baseline['historical_source_record_sha256']:
        raise ValueError('Historical source record differs from baseline')
    # Include root metadata, installer, qualifier, builder, provenance helper and
    # exact example inputs in addition to the package-only baseline.
    root_inputs = ('pyproject.toml', 'setup.py', 'setup.cfg', 'MANIFEST.in',
                   'install.py', 'README.md', 'LICENSE', 'CITATION.cff', 'VERSION',
                   'SOURCE_RECORD.json', 'SELECTIVE_SOURCE_RECORD.json',
                   'RELEASE_RECORD.json', 'DISTRIBUTION_STATUS.json')
    paths = [root / name for name in root_inputs if (root / name).is_file()]
    if any(p.is_symlink() for p in paths):
        raise ValueError('Linked root source input is not permitted')
    paths += list((root / 'tools').glob('*.py')) + list((root / 'tools/tests').glob('*.py'))
    paths += [root / 'examples' / (name + '.py')
              for name in ('ground_state', 'excited_state', 'geometry')]
    extra = {p.relative_to(root).as_posix(): sha(p) for p in sorted(set(paths))}
    return {'local_package_tree_sha256': tree,
            'baseline_sha256': sha(root / 'SELECTIVE_SOURCE_RECORD.json'),
            'root_tools_installer_examples': extra,
            'root_tools_installer_examples_tree_sha256': helper['tree_digest'](extra)}


def wheel_inventory(root, wheelhouse):
    projects = sorted((root / 'packages').glob('*/pyproject.toml')) + [root / 'pyproject.toml']
    expected = {}
    for path in projects:
        project = tomllib.loads(path.read_text())['project']
        expected[project['name']] = project['version']
    if len(expected) != 19 or 'mouse-platform' not in expected:
        raise ValueError('Expected exactly 18 bundled packages plus mouse-platform')
    wheels = sorted(wheelhouse.glob('*.whl'))
    found, rows = {}, []
    for path in wheels:
        if path.is_symlink() or not path.is_file():
            raise ValueError('Wheel must be a regular local file')
        with zipfile.ZipFile(path) as archive:
            metadata = [n for n in archive.namelist() if n.endswith('.dist-info/METADATA')]
            if len(metadata) != 1:
                raise ValueError('Wheel must have exactly one METADATA')
            parsed = BytesParser().parsebytes(archive.read(metadata[0]))
        name = re.sub(r'[-_.]+', '-', parsed['Name']).lower()
        version = parsed['Version']
        if name not in expected or name in found or version != expected[name]:
            raise ValueError('Unexpected, duplicate, or wrong-version wheel: ' + path.name)
        found[name] = version
        rows.append({'filename': path.name, 'name': name, 'version': version,
                     'bytes': path.stat().st_size, 'sha256': sha(path), 'path': str(path)})
    if found != expected:
        raise ValueError('Missing required wheels: ' + ', '.join(sorted(expected.keys() - found.keys())))
    return rows, expected


def portable_wheels(rows):
    return [{k: v for k, v in row.items() if k != 'path'} for row in rows]


def verify_wheel_sources(root, rows):
    """Check all src Python files and every shipped non-native runtime resource."""
    baseline = json.loads((root / 'SELECTIVE_SOURCE_RECORD.json').read_text())['local']['files']
    checked = {}
    for row in rows:
        prefix = 'packages/' + row['name'] + '/src/'
        sources = {p[len(prefix):]: h for p, h in baseline.items() if p.startswith(prefix)}
        required = {p for p in sources if p.endswith('.py')}
        with zipfile.ZipFile(row['path']) as archive:
            entries = archive.namelist()
            if len(entries) != len(set(entries)):
                raise ValueError('Duplicate wheel entries: ' + row['filename'])
            shipped = set()
            for entry in entries:
                if entry.endswith('/'):
                    continue
                if entry.startswith('/') or '..' in Path(entry).parts:
                    raise ValueError('Unsafe wheel entry: ' + entry)
                if Path(entry).parts[0].endswith('.dist-info'):
                    continue
                # Compiled native artifacts are paired by the actual build record;
                # Python and data payloads must also match the captured source bytes.
                if entry.endswith(('.so', '.dylib')):
                    continue
                if entry not in sources:
                    raise ValueError('Wheel runtime entry absent from source baseline: ' + entry)
                if hashlib.sha256(archive.read(entry)).hexdigest() != sources[entry]:
                    raise ValueError('Wheel source hash mismatch: ' + entry)
                shipped.add(entry)
            if required - shipped:
                raise ValueError('Wheel missing source Python entries: ' + ', '.join(sorted(required - shipped)))
        checked[row['name']] = {'python_files': len(required), 'source_runtime_entries': len(shipped)}
    return checked


def verify_build_record(root, wheelhouse, rows, source):
    path = wheelhouse / 'build-record.json'
    if not path.is_file() or path.is_symlink():
        raise ValueError('Required build-record.json missing; rebuild with tools/build_wheels.py')
    record = json.loads(path.read_text())
    if record.get('schema') != 'mouse.wheel-build.v1' or record.get('completed') is not True:
        raise ValueError('Invalid or incomplete build record')
    if record.get('source') != source:
        raise ValueError('Build record source baseline/evidence mismatch')
    if record.get('root_pyproject_sha256') != sha(root / 'pyproject.toml'):
        raise ValueError('Build record root pyproject mismatch')
    if record.get('builder_sha256') != sha(root / 'tools/build_wheels.py'):
        raise ValueError('Build record builder mismatch')
    if record.get('wheels') != portable_wheels(rows):
        raise ValueError('Build record wheel hashes/names/sizes mismatch')
    if not record.get('toolchain') or not record.get('host'):
        raise ValueError('Build record missing toolchain/host evidence')
    checked = verify_wheel_sources(root, rows)
    return {'sha256': sha(path), 'record': record, 'wheel_sources': checked}


def execute(label, command, cwd, env, output, tests, timeout):
    row = {'name': label, 'status': 'FAIL', 'log': 'logs/' + label + '.log', 'timeout_seconds': timeout}
    tests.append(row)
    log = output / row['log']
    try:
        proc = subprocess.run(command, cwd=cwd, env=env, capture_output=True,
                              text=True, timeout=timeout, check=False)
        log.write_text(redact(proc.stdout + '\n' + proc.stderr))
        row['returncode'] = proc.returncode
        if proc.returncode:
            raise RuntimeError(label + ' failed; see ' + row['log'])
        row['status'] = 'PASS'
        return proc.stdout
    except subprocess.TimeoutExpired as exc:
        def decoded(value):
            return value.decode(errors='replace') if isinstance(value, bytes) else value or ''
        log.write_text(redact(decoded(exc.stdout) + '\n' + decoded(exc.stderr)) + '\nTIMEOUT\n')
        raise RuntimeError(label + ' timed out; see ' + row['log']) from None


def qualify(wheelhouse, output, root=ROOT, *, expected_linux_host=None):
    # mkdir(exist_ok=False) also rejects existing empty dirs and symlinks.
    output.mkdir(parents=False, exist_ok=False)
    record = {'schema': 'mouse.wheel-qualification.v1', 'status': 'FAIL',
              'scope': 'These 19 local wheels only; verified target host/Python; three bundled examples. No general release qualification.',
              'tests': []}
    try:
        for name in ('logs', 'home', 'tmp', 'work'):
            (output / name).mkdir()
        env = clean_env(output)
        record['host'] = (verify_host(env, expected_linux_host) if expected_linux_host
                          else verify_host(env))
        record['source'] = source_evidence(root)
        rows, versions = wheel_inventory(root, wheelhouse)
        record['wheels'] = rows
        record['build'] = verify_build_record(root, wheelhouse, rows, record['source'])
        work = output / 'work'
        execute('venv', [sys.executable, '-I', '-m', 'venv', str(output / 'venv')],
                work, env, output, record['tests'], 120)
        python = str(output / 'venv/bin/python')
        execute('install', [python, '-I', '-m', 'pip', 'install', '--isolated',
                            '--index-url', 'https://pypi.org/simple', '--no-cache-dir',
                            '--only-binary=:all:', *[r['path'] for r in rows]],
                work, env, output, record['tests'], 900)
        execute('pip-check', [python, '-I', '-m', 'pip', '--isolated', 'check'],
                work, env, output, record['tests'], 60)
        record['freeze'] = execute('freeze', [python, '-I', '-m', 'pip', '--isolated', 'freeze', '--all'],
                                   work, env, output, record['tests'], 60).splitlines()
        record['dependencies'] = json.loads(execute('metadata', [python, '-I', '-m', 'pip', '--isolated', 'list', '--format=json'],
                                                   work, env, output, record['tests'], 60))
        for name in ('imports', 'ground_state', 'excited_state', 'geometry'):
            cwd = work / name
            cwd.mkdir()
            result = output / (name + '.json')
            config = {'modules': [n.replace('-', '_') for n in sorted(versions) if n != 'mouse-platform'],
                      'native': NATIVE, 'versions': versions, 'result': str(result)}
            if name != 'imports':
                config['example'] = str(root / 'examples' / (name + '.py'))
            execute(name, [python, '-I', '-c', PROBE, json.dumps(config)],
                    cwd, env, output, record['tests'], 120 if name == 'imports' else 600)
            record['tests'][-1]['result'] = json.loads(result.read_text())
        if source_evidence(root) != record['source']:
            raise ValueError('Source evidence changed during qualification')
        if wheel_inventory(root, wheelhouse)[0] != rows:
            raise ValueError('Wheels changed during qualification')
        if verify_build_record(root, wheelhouse, rows, record['source']) != record['build']:
            raise ValueError('Build record changed during qualification')
        record['status'] = 'PASS'
    except Exception as exc:
        # Never include the inherited environment or arbitrary subprocess output.
        record['error'] = redact(type(exc).__name__ + ': ' + str(exc))
        (output / 'logs' / 'failure.log').write_text(record['error'] + '\n')
    finally:
        (output / 'qualification.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    return 0 if record['status'] == 'PASS' else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheelhouse', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='New directory with an existing parent')
    parser.add_argument('--expected-linux-host', help='Verified Linux x86_64/Python 3.11 hostname; otherwise require Mac Studio')
    args = parser.parse_args(argv)
    try:
        return qualify(args.wheelhouse.resolve(), args.output.absolute(),
                       expected_linux_host=args.expected_linux_host)
    except OSError as exc:
        print('Qualification refused: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
