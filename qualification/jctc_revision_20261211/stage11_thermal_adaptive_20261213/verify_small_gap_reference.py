"""Confronto indipendente tblite e gradiente numerico nel caso a piccolo gap."""
from common import configure,STAGE,read_xyz,digest,runtime_fingerprints
configure()
import json,numpy as np
from matrix_gfn2.interface import Calculator as Mouse
from tblite.interface import Calculator as Reference
out=STAGE/'small_gap_reference';out.mkdir(exist_ok=True)
def calculator(backend,z,x):
 c=(Mouse if backend=='MOUSE' else Reference)('GFN2-xTB',z,x*1.8897261254578281)
 c.set('accuracy',1e-4);c.set('max-iter',1000);c.set('verbosity',0)
 if backend=='MOUSE':c.set('bond-orders',False)
 else:c.set('temperature',300*3.166808578545117e-6);c.add(str(STAGE/'energy_gradient_only.toml'))
 return c
for case in ['polyene_120_bla_0.00','glycine_64_jitter']:
 dest=out/(case+'.json')
 if dest.exists():continue
 atoms,x=read_xyz(STAGE/'stress_inputs'/(case+'.xyz'));z=np.array([{'H':1,'C':6,'N':7,'O':8}[a]for a in atoms],dtype=np.int32)
 values={}
 for backend in ['MOUSE','TBLITE']:
  r=calculator(backend,z,x).singlepoint();values[backend]={'energy':float(r.get('energy')),'gradient':np.asarray(r.get('gradient')).tolist()}
 e=abs(values['MOUSE']['energy']-values['TBLITE']['energy']);g=float(np.max(abs(np.array(values['MOUSE']['gradient'])-values['TBLITE']['gradient'])))
 assert e<1e-7 and g<2e-7,(case,e,g)
 dest.write_text(json.dumps({'passed':True,'energy_error_hartree':e,'gradient_error_hartree_per_bohr':g,'values':values,'input_sha256':digest(STAGE/'stress_inputs'/(case+'.xyz'))},indent=2)+'\n');print('INDEPENDENT_REFERENCE',case,e,g,flush=True)
 if case=='polyene_120_bla_0.00':
  v=np.random.default_rng(20261214).normal(size=x.shape);v/=np.linalg.norm(v)
  analytic=float(np.sum(np.asarray(values['MOUSE']['gradient'])*v))
  distances=np.linalg.norm((x[:,None]-x[None,:])*1.8897261254578281,axis=2);distances=distances[np.tril_indices(len(x),-1)]
  margin=min(float(np.min(abs(distances-r)))for r in [25.,40.,50.]);rows=[]
  for h in [min(.002,margin/20),min(.001,margin/40)]:
   assert h>1e-7
   energies=[float(calculator('MOUSE',z,x+sign*h*v/1.8897261254578281).singlepoint().get('energy'))for sign in [1,-1]]
   derivative=(energies[0]-energies[1])/(2*h);rows.append({'step_bohr':h,'analytic':analytic,'finite_difference':derivative,'error':abs(derivative-analytic)})
  assert rows[-1]['error']<2e-6,rows
  (out/(case+'_finite_difference.json')).write_text(json.dumps({'passed':True,'rows':rows},indent=2)+'\n');print('SMALL_GAP_FINITE_DIFFERENCE',rows,flush=True)
(out/'validation.json').write_text(json.dumps({'passed':True,'independent_reference_cases':2,'small_gap_finite_difference_cases':1,'executed_runtime':runtime_fingerprints()},indent=2)+'\n')
