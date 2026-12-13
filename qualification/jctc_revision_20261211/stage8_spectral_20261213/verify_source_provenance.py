"""Ricostruisce il predittore sui due baseline documentati e verifica il binario riusato."""
from pathlib import Path
import hashlib,json,subprocess,sys,tempfile
STAGE=Path(__file__).resolve().parent;ROOT=STAGE.parents[2]
def sha(data):return hashlib.sha256(data).hexdigest()
parent=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','841532b'],text=True).strip()
old=STAGE.parent/'stage7_glycine_20261213';old5=STAGE.parent/'stage5_initialization_20261212'
rows=[]
for origin in ['production','executed_overlay']:
 with tempfile.TemporaryDirectory() as tmp:
  package=Path(tmp)
  for name in ['calculator.py','density_solver.py']:
   relative='packages/matrix-gfn2/src/matrix_gfn2/'+name
   before=(subprocess.check_output(['git','-C',str(ROOT),'show',parent+':'+relative]) if origin=='production' else
           (old/'executed_source/calculator.py' if name=='calculator.py' else old5/'executed_source/matrix_gfn2/density_solver.py').read_bytes())
   (package/name).write_bytes(before)
   rows.append({'baseline':origin,'file':name,'before_sha256':sha(before)})
  subprocess.run([sys.executable,str(STAGE/'apply_cpu_predictor.py'),str(package)],check=True)
  for row in rows[-2:]:
   name=row['file'];after=(ROOT/'packages/matrix-gfn2/src/matrix_gfn2'/name if origin=='production' else STAGE/'executed_source/matrix_gfn2'/name).read_bytes()
   assert (package/name).read_bytes()==after,(origin,name)
   row['after_sha256']=sha(after)
helper=(ROOT/'packages/matrix-gfn2/src/matrix_gfn2/_cpu_scc_predictor.py').read_bytes()
assert helper==(STAGE/'executed_source/matrix_gfn2/_cpu_scc_predictor.py').read_bytes()
relative='packages/matrix-gfn2/src/matrix_gfn2/_gfn2_native.cpp'
assert (ROOT/relative).read_bytes()==subprocess.check_output(['git','-C',str(ROOT),'show',parent+':'+relative])
assert (STAGE/'executed_source/matrix_gfn2/_gfn2_native.cpp').read_bytes()==(old/'executed_source/_gfn2_native.cpp').read_bytes()
validation=json.loads((STAGE/'cpu_predictor_validation.json').read_text());fingerprints=validation['executed_runtime']['source_sha256']
binary={p:d for p,d in fingerprints.items()if '/runtime_overlay/' in p and p.endswith('.so')}
assert list(binary.values())==['43d34818dfcf7acc4e5ae7fdaf793c3d9043cd96d7d2b941016ac1423c5edf80']
report={'passed':True,'production_previous_commit':parent,'same_targeted_changes_on_documented_baselines':rows,'predictor_helper_sha256':sha(helper),'patch_sha256':sha((STAGE/'apply_cpu_predictor.py').read_bytes()),'native_source_unchanged_from_parent':True,'executed_native_binary_sha256':binary,'unused_overlay_inventory':{'matrix_gfn2/_scc_anderson.py':'Private, unimported historical experiment; absent from production package and excluded from the publication source payload.'}}
(STAGE/'source_provenance.json').write_text(json.dumps(report,indent=2)+'\n');print('SOURCE_PROVENANCE_VERIFIED')
