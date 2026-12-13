"""Controlla API, parametri e partizioni prima di accettare gli avvii veloci."""
from common import configure,STAGE,verify_host,runtime_fingerprints
configure()
import ast,dataclasses,hashlib,importlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
import matrix_gfn2
import matrix_numerics
baseline=STAGE.parent/'stage4_benchmarks/runtime_overlay/matrix_gfn2'
def legacy(name):
 spec=importlib.util.spec_from_file_location('matrix_gfn2._legacy_'+name,baseline/(name+'.py'))
 module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);return module
old_parameters=legacy('parameters');new_parameters=importlib.import_module('matrix_gfn2.parameters')
a=dataclasses.asdict(old_parameters.load_gfn2_parameters());b=dataclasses.asdict(new_parameters.load_gfn2_parameters());assert a==b
old_d4=legacy('d4_reference');new_d4=importlib.import_module('matrix_gfn2.d4_reference')
assert old_d4.load_d4_reference_models()==new_d4.load_d4_reference_models()
# Entrambi i moduli pubblici devono conservare gli oggetti originali e gli alias.
exports={}
for module in [matrix_gfn2,matrix_numerics]:
 for name in module.__all__:
  value=getattr(module,name);owner,symbol=module._EXPORTS[name]
  assert value is getattr(importlib.import_module('.'+owner,module.__name__),symbol),name
  assert name in dir(module)
 exports[module.__name__]=len(module.__all__)
from matrix_gfn2.fragment_guess import covalent_components
old_fragments=legacy('fragment_guess')
from common import read_xyz
radii=json.loads((STAGE/'runtime_overlay/matrix_gfn2/data/covalent-radii.json').read_text()) if (STAGE/'runtime_overlay/matrix_gfn2/data/covalent-radii.json').exists() else None
from matrix_gfn2.calculator import _covalent_radii
partition_checks=0
lookup={symbol:i+1 for i,symbol in enumerate(new_parameters.ELEMENT_SYMBOLS)}
for path in (STAGE/'inputs').glob('*.xyz'):
 atoms,x=read_xyz(path);numbers=np.array([lookup[s] for s in atoms]);x=x*1.8897261254578281
 old=old_fragments.covalent_components(numbers,x,_covalent_radii());new=covalent_components(numbers,x,_covalent_radii())
 assert [v.tolist() for v in old]==[v.tolist() for v in new],path.name
 partition_checks+=1
from matrix_numerics.diagonalizer import diagonalize_hermitian
x=np.random.default_rng(20261212).normal(size=(40,40));x=x+x.T;before=x.copy()
r=diagonalize_hermitian(x,backend='scipy');res=float(np.max(abs(x@r.eigenvectors-r.eigenvectors*r.eigenvalues)))
assert res<1e-11 and np.array_equal(x,before)
report={'passed':True,'host':verify_host(),'gfn2_parameter_objects_identical':True,'d4_reference_models_identical':True,'public_exports_verified':exports,'identical_covalent_partitions':partition_checks,'spectral_residual':res,'executed_runtime':runtime_fingerprints()}
(STAGE/'initialization_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print('INITIALIZATION_VALIDATED',exports,partition_checks,res,flush=True)
