"""Ricostruisce le modifiche sui due baseline documentati, senza calcoli numerici."""
from pathlib import Path
import hashlib,json,subprocess,sys,tempfile
STAGE=Path(__file__).resolve().parent
ROOT=STAGE.parents[2]
def sha(data):return hashlib.sha256(data).hexdigest()
previous=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','6e342e5'],text=True).strip()
rows=[]
for name,patch in [('_gfn2_native.cpp','apply_workspace_probe.py'),('calculator.py','apply_commutator_probe.py')]:
 relative='packages/matrix-gfn2/src/matrix_gfn2/'+name
 local_before=subprocess.check_output(['git','-C',str(ROOT),'show',previous+':'+relative])
 local_after=(ROOT/relative).read_bytes()
 baseline_name='native_baseline.cpp' if name.endswith('.cpp') else 'calculator_baseline.py'
 remote_before=(STAGE/'executed_source'/baseline_name).read_bytes()
 remote_after=(STAGE/'executed_source'/name).read_bytes()
 for origin,before,after in [('production',local_before,local_after),('executed_overlay',remote_before,remote_after)]:
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/name;path.write_bytes(before)
   subprocess.run([sys.executable,str(STAGE/patch),str(path)],check=True)
   assert path.read_bytes()==after,(name,origin)
  rows.append({'file':name,'baseline':origin,'before_sha256':sha(before),'after_sha256':sha(after),'patch':patch,'patch_sha256':sha((STAGE/patch).read_bytes())})
local=(ROOT/'packages/matrix-gfn2/src/matrix_gfn2/_gfn2_native.cpp').read_text()
remote=(STAGE/'executed_source/_gfn2_native.cpp').read_text()
functions={}
for marker in ['class DenseMomentWorkspace {','PyObject* context_update_dense_model_native(PyObject*, PyObject* args) {','PyObject* context_dense_observables_native(PyObject*, PyObject* args) {','PyObject* context_dense_fock_native(PyObject*, PyObject* args) {']:
 def block(source):
  start=source.index(marker)
  end=source.index('\nstruct IntegralContextNative {',start) if marker.startswith('class') else source.index('\n}',start)+2
  return source[start:end]
 assert block(local)==block(remote),marker
 functions[marker]=sha(block(local).encode())
report={'passed':True,'production_previous_commit':previous,'executed_baseline_commit':'e57b1ac304494f92fccbb6b9f9d83ec48917e82a','same_targeted_changes_on_documented_baselines':rows,'identical_modified_native_class_and_functions':functions,'workspace_definition_sha256':sha((STAGE/'dense_moment_workspace.hpp').read_bytes()),'commutator_sha256':sha((ROOT/'packages/matrix-gfn2/src/matrix_gfn2/_dense_commutator.py').read_bytes()),'note':'The production and executed overlays have distinct documented baselines; whole-file identity is not claimed. The rebuilt binary and its complete executed source fingerprints are recorded in workspace_validation.json.'}
(STAGE/'source_provenance.json').write_text(json.dumps(report,indent=2)+'\n');print('SOURCE_PROVENANCE_VERIFIED')
