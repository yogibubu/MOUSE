"""Regressione delle derivate TDA e spin-flip dopo l'ottimizzazione SCC."""
from common import configure,STAGE,runtime_fingerprints,verify_host
configure()
import json,os,subprocess,sys,numpy as np
out=STAGE/'derivative_regression';out.mkdir(exist_ok=True)
baseline=STAGE.parent/'stage5_initialization_20261212/derivative_regression'
rows=[]
for kind,name,solvent in [('tda','formaldehyde','vacuum'),('tda','formaldehyde','water'),('tda','pyrazine','vacuum'),('sf','formaldehyde','vacuum'),('sf','formaldehyde','water')]:
 case=f'{kind}:{name}:{solvent}';filename=f'{kind}_{name}_{solvent}.json';dest=out/filename
 if not dest.exists():
  with dest.with_suffix('.log').open('w') as stream:
   subprocess.run([sys.executable,str(STAGE/'derivative_timing_worker.py'),case,'--threads','2','--output',str(dest)],stdout=stream,stderr=subprocess.STDOUT,check=True)
 a=json.loads(dest.read_text());b=json.loads((baseline/filename).read_text())
 errors={key:float(np.max(abs(np.asarray(a[key])-b[key])))for key in ['energy_hartree','gradient','hessian_action']}
 assert errors['energy_hartree']<1e-10 and errors['gradient']<1e-9 and errors['hessian_action']<1e-9,errors
 rows.append({'case':case,'errors':errors});print('DERIVATIVE_PASS',case,errors,flush=True)
(out/'validation.json').write_text(json.dumps({'passed':True,'cases':rows,'host':verify_host(),'executed_runtime':runtime_fingerprints(),'purpose':'Scientific regression only; timings under competing load are excluded from publication.'},indent=2)+'\n')
