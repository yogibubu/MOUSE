"""Ricostruisce le modifiche sui baseline documentati e controlla la matematica NN."""
from pathlib import Path
import ast,hashlib,json,subprocess,sys,tempfile
STAGE=Path(__file__).resolve().parent;ROOT=STAGE.parents[2]
def sha(data):return hashlib.sha256(data).hexdigest()
parent=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','c8b8bb6'],text=True).strip()
relative='packages/matrix-gfn2/src/matrix_gfn2/calculator.py'
local_before=subprocess.check_output(['git','-C',str(ROOT),'show',parent+':'+relative])
remote_before=(STAGE.parent/'stage8_spectral_20261213/executed_source/matrix_gfn2/calculator.py').read_bytes()
rows=[]
for origin,before,after in [('production',local_before,(ROOT/relative).read_bytes()),('executed_overlay',remote_before,(STAGE/'executed_source/matrix_gfn2/calculator.py').read_bytes())]:
 with tempfile.TemporaryDirectory()as tmp:
  p=Path(tmp)/'calculator.py';p.write_bytes(before)
  subprocess.run([sys.executable,str(STAGE/'defer_optional_response.py'),str(p)],check=True)
  s=p.read_text();marker='overlap, min(8, self.maximum_scf_iterations - 2),';assert marker in s
  s=s.replace(marker,marker+'\n                occupied_orbitals=electrons//2, temperature_kelvin=self.temperature_kelvin,',1)
  p.write_text(s)
  subprocess.run([sys.executable,str(STAGE/'fix_temperature.py'),str(p)],check=True)
  s=p.read_text()
  assert s.encode()==after,origin
 rows.append({'baseline':origin,'before_sha256':sha(before),'after_sha256':sha(after)})
class StripImports(ast.NodeTransformer):
 def visit_ImportFrom(self,node):return None if node.module=='nn_xtb_parameters'else node
before=ast.parse(local_before);after=ast.parse((ROOT/relative).read_text());names=set(n.name for a in before.body if isinstance(a,ast.ImportFrom)and a.module=='nn_xtb_parameters'for n in a.names)
a={n.name:n for n in ast.walk(before)if isinstance(n,ast.FunctionDef)and any(isinstance(v,ast.Name)and v.id in names for v in ast.walk(n))};b={n.name:n for n in ast.walk(after)if isinstance(n,ast.FunctionDef)}
for name,node in a.items():assert ast.dump(StripImports().visit(node),include_attributes=False)==ast.dump(StripImports().visit(b[name]),include_attributes=False),name
helper=(ROOT/'packages/matrix-gfn2/src/matrix_gfn2/_cpu_scc_predictor.py').read_bytes();assert helper==(STAGE/'executed_source/matrix_gfn2/_cpu_scc_predictor.py').read_bytes()
assert (ROOT/'packages/matrix-gfn2/src/matrix_gfn2/_gfn2_native.cpp').read_bytes()==subprocess.check_output(['git','-C',str(ROOT),'show',parent+':packages/matrix-gfn2/src/matrix_gfn2/_gfn2_native.cpp'])
report={'passed':True,'production_previous_commit':parent,'same_targeted_changes_on_documented_baselines':rows,'nn_method_mathematical_ast_unchanged':sorted(a),'predictor_helper_sha256':sha(helper),'native_source_unchanged':True,'native_binary_sha256':'43d34818dfcf7acc4e5ae7fdaf793c3d9043cd96d7d2b941016ac1423c5edf80'}
(STAGE/'source_provenance.json').write_text(json.dumps(report,indent=2)+'\n');print('SOURCE_PROVENANCE_VERIFIED',len(a))
