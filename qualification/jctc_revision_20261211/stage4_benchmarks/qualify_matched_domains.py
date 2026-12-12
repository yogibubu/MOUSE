"""Qualifica gli stessi profili numerici prima di usarli nei tempi confrontati."""
from common import configure,STAGE,read_xyz,verify_host,runtime_fingerprints
configure()
import os,json,time
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MATRIX_GFN2_NATIVE_THREADS']:os.environ[key]='2'
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_gfn2.interface import Calculator as Mouse
from tblite.interface import Calculator as TBLite
out=STAGE/'matched_domain_qualification';out.mkdir(exist_ok=True)
def numbers(atoms):return np.array([{'H':1,'C':6,'N':7,'O':8,'Mg':12}[a]for a in atoms],dtype=np.int32)
def calculator(backend,atoms,x):
 c=(Mouse if backend=='MOUSE' else TBLite)('GFN2-xTB',numbers(atoms),x*1.8897261254578281)
 c.set('accuracy',1e-4);c.set('verbosity',0);c.set('max-iter',1000)
 if backend=='MOUSE':c.set('bond-orders',False)
 else:c.set('temperature',300.*3.166808578545117e-6)
 return c
with threadpool_limits(2):
 for path in sorted((STAGE/'inputs').glob('*.xyz'),key=lambda p:int(p.read_text().splitlines()[0])):
  dest=out/(path.stem+'.json')
  if dest.exists():continue
  atoms,x=read_xyz(path);values={}
  for backend in ['MOUSE','TBLITE']:
   c=calculator(backend,atoms,x);r=c.singlepoint()
   if backend=='MOUSE' and not r._result.converged:raise RuntimeError('SCC MOUSE non convergente')
   values[backend]={'energy_hartree':float(r.get('energy')),'gradient':np.asarray(r.get('gradient')).tolist()}
  energy=abs(values['MOUSE']['energy_hartree']-values['TBLITE']['energy_hartree'])
  gradient=float(np.max(abs(np.asarray(values['MOUSE']['gradient'])-values['TBLITE']['gradient'])))
  report={'host':verify_host(),'case':path.stem,'accuracy':1e-4,'temperature_kelvin':300.,'energy_error_hartree':energy,'gradient_error_hartree_per_bohr':gradient,'passed':energy<1e-7 and gradient<2e-7,'values':values}
  dest.write_text(json.dumps(report,indent=2)+'\n');print('PARITY',path.stem,energy,gradient,report['passed'],flush=True)
  if not report['passed']:raise RuntimeError('Confronto stretto non qualificato: '+path.stem)
 for name in ['glycine_04','glycine_16']:
  dest=out/(name+'_finite_difference.json')
  if dest.exists():continue
  atoms,x=read_xyz(STAGE/'inputs'/(name+'.xyz'));c=calculator('MOUSE',atoms,x);base=c.singlepoint();v=np.random.default_rng(20261212).normal(size=x.shape);v/=np.linalg.norm(v)
  derivative=float(np.sum(np.asarray(base.get('gradient'))*v));rows=[]
  distances=np.linalg.norm((x[:,None]-x[None,:])*1.8897261254578281,axis=2);distances=distances[np.tril_indices(len(x),-1)]
  margin=min(float(np.min(abs(distances-cutoff)))for cutoff in [25.,40.,50.])
  for h in [min(.001,margin/10),min(.0005,margin/20)]:
   if h<1e-7:raise RuntimeError('Geometria troppo vicina a una frontiera di troncamento')
   energies=[]
   for sign in [1,-1]:
    point=x+sign*h*v/1.8897261254578281;r=calculator('MOUSE',atoms,point).singlepoint();energies.append(float(r.get('energy')))
   fd=(energies[0]-energies[1])/(2*h);rows.append({'step_bohr':h,'analytic_directional_gradient':derivative,'finite_difference':fd,'error':abs(fd-derivative)})
  passed=rows[-1]['error']<1e-7
  dest.write_text(json.dumps({'case':name,'finite_difference':rows,'passed':passed},indent=2)+'\n');print('FINITE_DIFFERENCE',name,rows[-1]['error'],passed,flush=True)
  if not passed:raise RuntimeError('Gradiente del profilo confrontato non qualificato')
record={'complete':True,'host':verify_host(),'cases':12,'finite_difference_cases':2,'executed_runtime':runtime_fingerprints()}
(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n');print('MATCHED_DOMAINS_QUALIFIED',flush=True)
