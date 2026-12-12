"""Verifica che il riferimento minimo non esegua proprieta' non richieste."""
from common import configure,STAGE,read_xyz,verify_host,digest
configure()
import json,os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
import numpy as np
from tblite.interface import Calculator
from threadpoolctl import threadpool_limits
atoms,x=read_xyz(STAGE/'inputs/formaldehyde.xyz');z=np.array([{'H':1,'C':6,'O':8}[a]for a in atoms],dtype=np.int32)
values={};disabled={}
with threadpool_limits(1):
 for mode in ['default','energy_gradient_only']:
  calc=Calculator('GFN2-xTB',z,x*1.8897261254578281);calc.set('verbosity',0);calc.set('temperature',300.*3.166808578545117e-6)
  if mode=='energy_gradient_only':calc.add(str(STAGE/'energy_gradient_only.toml'))
  r=calc.singlepoint();values[mode]={'energy':float(r.get('energy')),'gradient':np.asarray(r.get('gradient')).tolist()}
  if mode=='energy_gradient_only':
   for key in ['bond-orders','dipole','quadrupole']:
    try:r.get(key)
    except Exception:disabled[key]=True
    else:disabled[key]=False
energy=abs(values['default']['energy']-values['energy_gradient_only']['energy'])
gradient=float(np.max(abs(np.asarray(values['default']['gradient'])-values['energy_gradient_only']['gradient'])))
assert all(disabled.values()) and energy<1e-12 and gradient<1e-12
(STAGE/'reference_postprocessing_validation.json').write_text(json.dumps({'host':verify_host(),'config_sha256':digest(STAGE/'energy_gradient_only.toml'),'disabled_outputs':disabled,'energy_difference':energy,'gradient_difference':gradient,'passed':True},indent=2)+'\n')
print('REFERENCE_POSTPROCESSING_VALIDATED',energy,gradient,disabled,flush=True)
