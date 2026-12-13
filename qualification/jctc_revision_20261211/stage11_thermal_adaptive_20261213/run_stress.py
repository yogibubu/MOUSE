"""Esecuzione riprendibile; ogni esito resta conservato e viene riesaminato."""
from common import configure,STAGE,verify_host
configure()
import json,os,subprocess,sys
cases=json.loads((STAGE/'stress_manifest.json').read_text())['cases'];out=STAGE/'stress_records';out.mkdir(exist_ok=True)
env=dict(os.environ)
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MATRIX_GFN2_NATIVE_THREADS']:env[key]='2'
failures=[]
for case in cases:
 for accuracy in [1.,1e-4]:
  for policy in ['off','auto']:
   name=f"{case['case']}_{policy}_{accuracy:g}";dest=out/(name+'.json')
   if dest.exists():continue
   with (out/(name+'.log')).open('w')as log:
    try:r=subprocess.run([sys.executable,str(STAGE/'stress_worker.py'),case['case'],policy,str(accuracy)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240)
    except subprocess.TimeoutExpired:failures.append(name+': timeout');continue
   if r.returncode:failures.append(name+': computation failed')
   print('FINISHED',name,r.returncode,flush=True)
(STAGE/'stress_execution.json').write_text(json.dumps({'complete':not failures,'failures':failures,'expected_records':len(cases)*4,'records':len(list(out.glob('*.json'))),'host':verify_host()},indent=2)+'\n')
