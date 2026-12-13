"""Verifica transizione FP64 e ripiego completo, senza cambiare le soglie SCC."""
from common import configure,STAGE,read_xyz,runtime_fingerprints
configure()
import json,os,numpy as np
from matrix_gfn2._cpu_scc_predictor import DenseSCCPredictor
from matrix_gfn2.interface import Calculator
rng=np.random.default_rng(20261213)
a=rng.normal(size=(16,16));overlap=a@a.T+np.eye(16);a=rng.normal(size=(16,16));fock=a+a.T
p=DenseSCCPredictor(overlap);e,c=p.predict(fock)
assert e.dtype==np.float64 and c.dtype==np.float64 and p.used_cycles==1
assert p.begin_cycle(1e-4) and not p.active and p.predict(fock) is None
assert not p.begin_cycle(1e-4)
p=DenseSCCPredictor(np.diag([1.,1e-50]));assert p.predict(np.eye(2)) is None and p.failure_reason
atoms,x=read_xyz(STAGE/'inputs/glycine_64.xyz');look={'H':1,'C':6,'N':7,'O':8}
def calculator():
 c=Calculator('GFN2-xTB',[look[a]for a in atoms],x*1.8897261254578281);c.set('bond-orders',False);return c
old=DenseSCCPredictor.begin_cycle
try:
 # Un predittore artificialmente sempre attivo non può certificare lo stato.
 # Dopo 24 cicli il controllo deve ripartire dall'avvio originale in FP64.
 DenseSCCPredictor.begin_cycle=lambda self,residual:False
 c=calculator();r=c.singlepoint();report=c._calculator.last_accelerator_report
 assert report['predictor_cycles']==24 and not report['accepted_predictor'] and report['final_fp64_certified'],report
 previous_setting=os.environ.get('MATRIX_GFN2_CPU_SCC_PREDICTOR')
 os.environ['MATRIX_GFN2_CPU_SCC_PREDICTOR']='off'
 try:
  independent=calculator().singlepoint()
  baseline={'energy':independent.get('energy'),'gradient':independent.get('gradient')}
 finally:
  if previous_setting is None:os.environ.pop('MATRIX_GFN2_CPU_SCC_PREDICTOR',None)
  else:os.environ['MATRIX_GFN2_CPU_SCC_PREDICTOR']=previous_setting
 errors={'energy':abs(r.get('energy')-baseline['energy']),'gradient':float(np.max(abs(np.asarray(r.get('gradient'))-baseline['gradient'])))}
 assert errors['energy']<1e-10 and errors['gradient']<1e-8,errors
finally:DenseSCCPredictor.begin_cycle=old
c=calculator();r=c.singlepoint();normal=c._calculator.last_accelerator_report
assert normal['accepted_predictor'] and normal['final_fp64_certified'] and 0<normal['predictor_cycles']<=8,normal
(STAGE/'cpu_predictor_validation.json').write_text(json.dumps({'passed':True,'forced_full_fp64_fallback':report,'fallback_errors_against_fp64':errors,'normal_execution':normal,'executed_runtime':runtime_fingerprints()},indent=2)+'\n')
print('CPU_PREDICTOR_VALIDATED',errors,normal,flush=True)
