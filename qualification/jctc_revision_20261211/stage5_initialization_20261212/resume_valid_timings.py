"""Riprende soltanto le repliche mancanti o invalidate dal carico concorrente."""
from common import STAGE,verify_host,digest
from pathlib import Path
import datetime,json,os,shutil,subprocess,sys,time
parent=42130
verify_host()
while True:
 row=subprocess.run(['ps','-p',str(parent),'-o','command='],capture_output=True,text=True).stdout
 if 'complete_optimized_campaign.py' not in row:break
 time.sleep(10)
out=STAGE/'timings';archive=out/'contended_history';archive.mkdir(exist_ok=True)
while True:
 records=list(out.glob('*_MOUSE.json'))
 valid=[p for p in records if json.loads(p.read_text()).get('usable_timing')]
 if len(valid)==144:
  (STAGE/'optimized_campaign_state.json').write_text(json.dumps({'status':'complete','accepted_mouse_records':144,'expected':144,'host':verify_host(),'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'note':'Only missing/contended replicas were resumed; completed valid records retained.'},indent=2)+'\n')
  print('OPTIMIZED_TIMINGS_COMPLETE',flush=True);break
 for p in out.glob('*.contended.json'):
  destination=archive/(p.stem+'.'+digest(p)[:12]+'.json')
  if not destination.exists():shutil.copyfile(p,destination)
 manifest=out/'manifest.json'
 if manifest.exists():shutil.copyfile(manifest,archive/('execution_manifest_'+digest(manifest)[:12]+'.json'))
 failures=out/'failures.jsonl';before=failures.read_text() if failures.exists() else ''
 print('RESUMING_MISSING_REPLICAS',144-len(valid),flush=True)
 result=subprocess.run([sys.executable,str(STAGE/'timing_campaign.py')])
 after=failures.read_text() if failures.exists() else ''
 if result.returncode or before!=after:
  raise SystemExit('Ripresa interrotta: controllare eventuali errori di calcolo')
