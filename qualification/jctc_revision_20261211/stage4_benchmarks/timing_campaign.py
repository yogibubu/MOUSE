"""Campagna riprendibile, con ordine alternato e attesa del carico estraneo."""
from common import configure,verify_host,STAGE,digest,RUNTIME,runtime_fingerprints
configure()
import json,os,subprocess,sys,time,threading
out=STAGE/'timings';out.mkdir(exist_ok=True)
def active_foreign():
 rows=subprocess.check_output(['ps','-axo','pid,pcpu,comm'],text=True).splitlines()[1:];busy=[]
 for row in rows:
  fields=row.split(None,2)
  if len(fields)!=3:continue
  pid,cpu,command=fields
  # Esclude i servizi di sistema e l'ispezione; evita sovrapposizioni con altri calcoli.
  if float(cpu)>20 and ('.exe' in command or ('python' in command.lower() and int(pid)!=os.getpid())):busy.append(row.strip())
 return busy
def excessive(rows):
 return bool(rows)
def wait_idle():
 while True:
  busy=active_foreign()
  (out/'resource_state.json').write_text(json.dumps({'host':verify_host(),'time':time.time(),'foreign_jobs':busy},indent=2))
  if not excessive(busy):return
  print('WAIT_RESOURCE',len(busy),flush=True);time.sleep(30)
manifest={'host':verify_host(),'runtime':str(RUNTIME),'protocol':'3 fresh-process replicates per backend/thread/case; first call retained; 5 restart calls with identical displacements; completed unmodified reference records retained with their archived execution manifest; competing electronic jobs excluded; all competing numerical work excluded; background CPU recorded','source_sha256':{p.name:digest(p) for p in STAGE.glob('*.py')},'executed_runtime':runtime_fingerprints()}
manifest['retained_records_by_backend']={name:len(list(out.glob('*_'+name+'.json')))for name in ['MOUSE','TBLITE']}
manifest['original_reference_execution_manifest']='before_domain_match/original_mixed_timing_manifest.json'
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
cases=sorted((STAGE/'inputs').glob('*.xyz'),key=lambda p:int(p.read_text().splitlines()[0]))
for case in cases:
 for threads in (1,2,4,8):
  for repeat in range(3):
   for backend in (('MOUSE','TBLITE') if repeat%2==0 else ('TBLITE','MOUSE')):
    dest=out/f'{case.stem}_{threads}t_{repeat}_{backend}.json'
    if dest.exists():continue
    wait_idle();env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MATRIX_GFN2_NATIVE_THREADS'):env[key]=str(threads)
    t=time.perf_counter();log=dest.with_suffix('.log')
    with log.open('w') as stream:
     child=subprocess.Popen([sys.executable,str(STAGE/'timing_worker.py'),backend,str(case),'--threads',str(threads),'--output',str(dest)],stdout=stream,stderr=subprocess.STDOUT,env=env)
     interference=[];background=[];stop=threading.Event()
     def monitor():
      while not stop.wait(.2):
       foreign=[row for row in active_foreign() if int(row.split()[0])!=child.pid]
       background.extend(foreign)
       if excessive(foreign):interference.extend(foreign)
     watcher=threading.Thread(target=monitor);watcher.start()
     child.wait();wall=time.perf_counter()-t;stop.set();watcher.join()
    if child.returncode:
     (out/'failures.jsonl').open('a').write(json.dumps({'case':case.name,'backend':backend,'threads':threads,'returncode':child.returncode,'log':str(log)})+'\n')
     print('FAILED',dest.name,flush=True);continue
    data=json.loads(dest.read_text());data['fresh_process_wall_seconds']=wall;data['background_load_samples']=sorted(set(background));data['interference']=sorted(set(interference));data['usable_timing']=not bool(interference)
    dest.write_text(json.dumps(data,indent=2)+'\n')
    if interference:dest.rename(dest.with_suffix('.contended.json'));print('CONTENDED',dest.name,flush=True)
    else:print('DONE',dest.name,round(wall,3),flush=True)
print('TIMING_CAMPAIGN_COMPLETE',flush=True)
