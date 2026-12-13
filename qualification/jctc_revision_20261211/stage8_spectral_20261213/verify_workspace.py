"""Confronta cache e contrazioni originali su densità e potenziali indipendenti."""
from common import configure,STAGE,read_xyz,runtime_fingerprints
configure()
import json,numpy as np
from matrix_gfn2.interface import Calculator
from matrix_gfn2.basis import NativeIntegralContext
from matrix_gfn2 import _gfn2_native as native
rng=np.random.default_rng(20261213);rows=[];original=NativeIntegralContext.update_dense_model
class Verified(Exception):pass
def check(self,core,overlap,op,shell,reference,valence):
 original(self,core,overlap,op,shell,reference,valence)
 shell=np.asarray(shell,dtype=np.int64);reference=np.asarray(reference);valence=np.asarray(valence)
 errors=[];n=len(core)
 for trial in range(3):
  density=rng.normal(size=core.shape);density=.5*(density+density.T)
  old=native.dense_scc_observables(density,op.pair_overlap,op.pair_dipole,op.pair_second,op.centers,op.atom_index,shell,reference,valence)
  new=self.dense_observables(density)
  moment=max(float(np.max(abs(a-b))) for a,b in zip(old,new))
  args=[rng.normal(size=shape)for shape in [(len(reference),),(len(valence),),(len(valence),3),(len(valence),3,3),(len(valence),)]]
  old=native.dense_scc_fock(core,overlap,op.pair_overlap,op.pair_dipole,op.pair_second,op.centers,op.atom_index,shell,*args)
  new=self.dense_fock(*args);fock=float(np.max(abs(old-new)))
  assert moment<1e-10 and fock<1e-10,(moment,fock)
  errors.append({'moment_error':moment,'fock_error':fock})
 rows.append({'case':case,'orbitals':n,'trials':errors});print(case,errors,flush=True)
 raise Verified
NativeIntegralContext.update_dense_model=check
for path in sorted((STAGE/'inputs').glob('*.xyz')):
 case=path.stem;atoms,x=read_xyz(path);lookup={'H':1,'C':6,'N':7,'O':8,'Mg':12}
 c=Calculator('GFN2-xTB',[lookup[a]for a in atoms],x*1.8897261254578281);c.set('bond-orders',False)
 try:c.singlepoint()
 except Verified:pass
report={'passed':True,'checks':rows,'executed_runtime':runtime_fingerprints()}
(STAGE/'workspace_validation.json').write_text(json.dumps(report,indent=2)+'\n')
