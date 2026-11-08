#!/usr/bin/env python3
"""Build all internal wheels locally, without GitHub Actions."""
from pathlib import Path
import argparse,subprocess,sys,shutil
import datetime
import importlib.metadata
import json
import os
import platform
import runpy
import shlex
import socket
import sysconfig
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--download-dependencies',action='store_true',help='Also collect external Python dependency wheels for this Python/platform')
a=p.parse_args();root=Path(__file__).resolve().parents[1]
# Refuse an unreviewed source change before building any wheel. This checks
# local source identity only, not scientific compatibility or release parity.
subprocess.run([sys.executable,str(root/'tools'/'source_provenance.py'),'check'],check=True)
# Keep the provenance subprocess above as the first action, including on failure.
q=runpy.run_path(str(root/'tools'/'qualify_wheels.py'))
host={'system':platform.system(),'machine':platform.machine(),
      'hostname':socket.gethostname(),'release':platform.release()}
source=q['source_evidence'](root)
toolchain={'python':sys.version,'executable':sys.executable}
for name in ('pip','setuptools','wheel','numpy'):
 try:
  toolchain[name]=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:
  toolchain[name]=None
compiler=shlex.split(sysconfig.get_config_var('CC') or '')
toolchain['configured_compiler']=compiler
if compiler and shutil.which(compiler[0]):
 try:
  toolchain['compiler_version']=subprocess.check_output([compiler[0],'--version'],text=True,stderr=subprocess.STDOUT,timeout=30).splitlines()[0]
 except (OSError,subprocess.SubprocessError,IndexError):
  toolchain['compiler_version']=None
if platform.system()=='Darwin' and shutil.which('xcrun'):
 try:
  toolchain['macos_sdk']=subprocess.check_output(['xcrun','--show-sdk-version'],text=True,timeout=30).strip()
 except (OSError,subprocess.SubprocessError):
  toolchain['macos_sdk']=None
out=root/'dist'/'wheels';out.mkdir(parents=True,exist_ok=True)
projects=sorted(c.parent for c in (root/'packages').glob('*/pyproject.toml'))+[root]
# Fresh wheel staging prevents old same-version wheels from being attested. Native
# build caches may still be reused by setuptools in this isolated checkout.
with tempfile.TemporaryDirectory(prefix='wheel-build-',dir=root/'dist') as staging:
 stage=Path(staging)
 for project in projects:
  subprocess.run([sys.executable,'-m','pip','wheel','--no-deps','--no-build-isolation','--no-cache-dir','--wheel-dir',str(stage),str(project)],check=True,timeout=900)
 subprocess.run([sys.executable,str(root/'tools'/'source_provenance.py'),'check'],check=True)
 if q['source_evidence'](root)!=source:
  raise ValueError('Sources or build tools changed during wheel build')
 rows,_=q['wheel_inventory'](root,stage)
 q['verify_wheel_sources'](root,rows)
 record={'schema':'mouse.wheel-build.v1','completed':True,
         'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'source':source,'root_pyproject_sha256':q['sha'](root/'pyproject.toml'),
         'builder_sha256':q['sha'](Path(__file__)),
         'toolchain':toolchain,'host':host,'wheels':q['portable_wheels'](rows)}
 for row in rows:
  os.replace(row['path'],out/row['filename'])
 # Publish the record last and atomically, only after actual successful builds.
 pending=stage/'build-record.json'
 pending.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
 os.replace(pending,out/'build-record.json')
if a.download_dependencies:
 subprocess.run([sys.executable,'-m','pip','download','--only-binary=:all:','--find-links',str(out),'--dest',str(out),'mouse-platform==0.1.0'],check=True)
print(out)
