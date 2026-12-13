"""Controlla algebra del residuo e riuso dei buffer con matrici non commutanti."""
from common import configure,STAGE,runtime_fingerprints
configure()
import json,numpy as np
from matrix_gfn2._dense_commutator import DenseCommutatorWorkspace
rng=np.random.default_rng(20261213);rows=[]
for n in [7,37,128]:
 a=rng.normal(size=(n,n));s=a@a.T+np.eye(n)*.01
 workspace=DenseCommutatorWorkspace(s)
 for trial in range(3):
  a=rng.normal(size=(n,n));f=a+a.T;a=rng.normal(size=(n,n));p=a+a.T
  expected=f@p@s-s@p@f;actual=workspace.evaluate(f,p)
  relative=float(np.max(abs(actual-expected))/max(1.,np.max(abs(expected))))
  assert relative<3e-14 and np.array_equal(actual,-actual.T)
  rows.append({'size':n,'trial':trial,'relative_error':relative})
(STAGE/'commutator_validation.json').write_text(json.dumps({'passed':True,'checks':rows,'executed_runtime':runtime_fingerprints()},indent=2)+'\n')
print('COMMUTATOR_VALIDATED',max(r['relative_error'] for r in rows),flush=True)
