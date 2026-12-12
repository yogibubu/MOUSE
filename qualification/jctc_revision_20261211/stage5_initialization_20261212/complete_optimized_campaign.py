"""Qualifica e misura il codice ottimizzato, conservando tutti i risultati validi."""
from common import STAGE,verify_host,digest
import json,subprocess,sys,datetime
state=STAGE/'optimized_campaign_state.json'
def save(status,**extra):
 state.write_text(json.dumps({'status':status,'host':verify_host(),'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra},indent=2)+'\n')
for script,phase in [('validate_initialization.py','validating_api_and_parameters'),('qualify_matched_domains.py','validating_energies_and_gradients'),('timing_campaign.py','measuring_optimized_runtime')]:
 save(phase)
 with (STAGE/(script+'.log')).open('a') as log:
  result=subprocess.run([sys.executable,str(STAGE/script)],stdout=log,stderr=subprocess.STDOUT)
 if result.returncode:
  save('requires_review',phase=phase,script=script,returncode=result.returncode);raise SystemExit(result.returncode)
records=list((STAGE/'timings').glob('*_MOUSE.json'))
complete=len(records)==144 and all(json.loads(p.read_text()).get('usable_timing') for p in records)
save('measurements_complete' if complete else 'requires_review',accepted_mouse_records=len(records),expected=144)
