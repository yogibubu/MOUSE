"""Qualifica e misura il nuovo motore senza interrompere altri calcoli.

Il supervisore resta sul nodo di calcolo e riprende soltanto i record mancanti.
Ogni misura contaminata viene conservata separatamente e non entra nelle mediane.
"""
from common import configure,STAGE,verify_host,runtime_fingerprints,digest
configure()
import datetime,json,os,subprocess,sys,time,threading,statistics,hashlib
out=STAGE/'timings';out.mkdir(exist_ok=True)
state=STAGE/'campaign_state.json'
def save(status,**extra):
 state.write_text(json.dumps({'status':status,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'host':verify_host(),**extra},indent=2)+'\n')
for script,validation in [('validate_initialization.py',STAGE/'initialization_validation.json'),('verify_small_gap_reference.py',STAGE/'small_gap_reference/validation.json'),('verify_optional_response.py',STAGE/'optional_response_validation.json'),('verify_conditioning.py',STAGE/'conditioning_validation.json'),('summarize_stress.py',STAGE/'stress_validation.json'),('qualify_matched_domains.py',STAGE/'matched_domain_qualification/summary.json'),('verify_workspace.py',STAGE/'workspace_validation.json'),('verify_commutator.py',STAGE/'commutator_validation.json'),('verify_cpu_predictor.py',STAGE/'cpu_predictor_validation.json'),('qualify_derivatives.py',STAGE/'derivative_regression/validation.json')]:
 save('scientific_validation',script=script)
 with (STAGE/(script+'.log')).open('a') as log:
  result=subprocess.run([sys.executable,str(STAGE/script)],stdout=log,stderr=subprocess.STDOUT)
 if result.returncode:save('requires_review',script=script,returncode=result.returncode);raise SystemExit(1)
for path in [STAGE/'workspace_validation.json',STAGE/'matched_domain_qualification/summary.json',STAGE/'commutator_validation.json',STAGE/'derivative_regression/validation.json']:
 data=json.loads(path.read_text());assert data.get('passed',data.get('complete',False)),path
fingerprints=runtime_fingerprints()
def unchanged():
 for name,expected in fingerprints['source_sha256'].items():
  if digest(name)!=expected:raise RuntimeError('Sorgente cambiato durante la campagna: '+name)
manifest={'host':verify_host(),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'executed_runtime':fingerprints,'drivers':{name:digest(STAGE/name)for name in ['finish_campaign.py','qualified_worker.py','common.py','energy_gradient_only.toml']},'protocol':'3 fresh-process replicates, 1/2/4/8 configured threads, first call plus 5 prescribed updates; energy-gradient-only; 300 K; accuracy 1; competing electronic jobs excluded; fresh paired glycine-64 reference, historical valid reference retained for other systems'}
manifest_path=out/'manifest.json'
if manifest_path.exists():
 previous=json.loads(manifest_path.read_text());assert previous['executed_runtime']==fingerprints and previous['drivers']==manifest['drivers'],'Conservare la campagna precedente prima di cambiare sorgenti o driver'
else:manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
manifest_sha=digest(manifest_path)
def foreign(excluded=()):
 rows=subprocess.check_output(['ps','-axo','pid,stat,pcpu,comm'],text=True).splitlines()[1:];busy=[]
 for row in rows:
  fields=row.split(None,3)
  if len(fields)!=4:continue
  pid,stat,cpu,command=fields
  if "T" in stat or "Z" in stat:continue
  if int(pid) in (os.getpid(),*excluded):continue
  name=command.rsplit('/',1)[-1].lower()
  electronic=name.endswith('.exe') or name in ('g16','gdv','xtb','orca')
  if electronic or (float(cpu)>20 and 'python' in name):busy.append(row.strip())
 return busy
quiet_since=None
def idle():
 global quiet_since
 while True:
  unchanged();busy=foreign()
  if busy:quiet_since=None
  elif quiet_since is None:quiet_since=time.monotonic()
  save('waiting_for_idle_cpu' if busy else 'checking_idle_cpu',foreign_jobs=busy,accepted=len(list(out.glob('*_MOUSE.json'))))
  if quiet_since is not None and time.monotonic()-quiet_since>=30:return
  time.sleep(10)
def run(case,threads,rep,backend):
 dest=out/f'{case.stem}_{threads}t_{rep}_{backend}.json'
 if dest.exists():
  data=json.loads(dest.read_text());assert data['usable_timing'] and data['execution_manifest_sha256']==manifest_sha
  return
 while True:
  idle();unchanged();env=dict(os.environ)
  for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MATRIX_GFN2_NATIVE_THREADS']:env[key]=str(threads)
  save('measuring',case=case.stem,threads=threads,replicate=rep,backend=backend)
  interference=[];stop=threading.Event()
  with dest.with_suffix('.log').open('w') as stream:
   started=time.perf_counter();child=subprocess.Popen([sys.executable,str(STAGE/'qualified_worker.py'),backend,str(case),'--threads',str(threads),'--output',str(dest)],env=env,stdout=stream,stderr=subprocess.STDOUT)
   def monitor():
    while not stop.wait(.2):interference.extend(foreign((child.pid,)))
   watcher=threading.Thread(target=monitor);watcher.start();child.wait();wall=time.perf_counter()-started;stop.set();watcher.join()
  unchanged()
  if child.returncode:raise RuntimeError('Calcolo non riuscito: '+dest.name)
  data=json.loads(dest.read_text());data.update(fresh_process_wall_seconds=wall,interference=sorted(set(interference)),usable_timing=not interference,execution_manifest_sha256=manifest_sha)
  dest.write_text(json.dumps(data,indent=2)+'\n')
  if not interference:return
  archive=out/'contended';archive.mkdir(exist_ok=True)
  dest.rename(archive/(dest.stem+'_'+str(time.time_ns())+'.json'))
def glycine_summary():
 rows=[]
 for threads in [1,2,4,8]:
  backends={}
  for backend in ['MOUSE','TBLITE']:
   values=[json.loads((out/f'glycine_64_{threads}t_{rep}_{backend}.json').read_text())for rep in range(3)]
   backends[backend]={key:statistics.median(v[key]for v in values)for key in ['cold_inprocess_total_seconds','first_scc_seconds']}
   backends[backend]['warm_seconds']=statistics.median(statistics.median(v['warm_update_seconds'])for v in values)
  rows.append({'threads':threads,**backends,'mouse_faster_initialization_plus_first':backends['MOUSE']['cold_inprocess_total_seconds']<backends['TBLITE']['cold_inprocess_total_seconds']})
 result={'complete':True,'rows':rows,'execution_manifest_sha256':manifest_sha,'optimization_still_needed':not all(row['mouse_faster_initialization_plus_first']for row in rows)}
 (STAGE/'glycine_timing_summary.json').write_text(json.dumps(result,indent=2)+'\n')
 return result
try:
 glycine=STAGE/'inputs/glycine_64.xyz'
 for threads in [8,4,2,1]:
  for rep in range(3):
   for backend in (['MOUSE','TBLITE']if rep%2==0 else ['TBLITE','MOUSE']):run(glycine,threads,rep,backend)
 gly=glycine_summary();save('glycine_measurements_complete',optimization_still_needed=gly['optimization_still_needed'])
 for case in sorted((STAGE/'inputs').glob('*.xyz'),key=lambda p:int(p.read_text().splitlines()[0])):
  for threads in [1,2,4,8]:
   for rep in range(3):run(case,threads,rep,'MOUSE')
 save('measurements_complete',accepted_mouse_records=len(list(out.glob('*_MOUSE.json'))),optimization_still_needed=gly['optimization_still_needed'])
except Exception as error:
 save('requires_review',error=repr(error));raise
