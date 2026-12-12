"""Completa il riferimento E+G dopo le misure MOUSE, senza sovrapposizioni."""
from common import configure,STAGE,verify_host
configure()
import datetime,json,os,subprocess,sys,time
state=STAGE/'energy_gradient_timing_state.json'
def save(**data):
 data.update(host=verify_host(),pid=os.getpid(),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 temp=state.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(state)
while True:
 old=json.loads((STAGE/'timing_run_state.json').read_text())
 if old['status'] in ['complete','measurements_complete_pending_validation']:break
 if old['status']=='requires_review':
  # Il supervisore riprende soltanto gli eventuali campioni ancora mancanti.
  subprocess.run([sys.executable,str(STAGE/'run_timing_campaigns.py')],check=True)
 save(status='waiting_for_mouse');time.sleep(10)
save(status='validating_reference_configuration')
validation=STAGE/'validate_reference_postprocessing.py'
subprocess.run([sys.executable,str(validation)],check=True)
save(status='running_tblite_energy_gradient_only',expected_records=144)
with (STAGE/'tblite_eg_campaign.log').open('a')as stream:
 result=subprocess.run([sys.executable,'-u',str(STAGE/'tblite_eg_campaign.py')],stdout=stream,stderr=subprocess.STDOUT)
records=[json.loads(p.read_text())for p in (STAGE/'tblite_eg_timings').glob('*_TBLITE.json')]
valid=[r for r in records if r.get('usable_timing')]
if result.returncode or len(valid)!=144:
 save(status='requires_review',completed_records=len(valid),returncode=result.returncode);raise SystemExit(1)
save(status='complete',completed_mouse_records=144,completed_tblite_energy_gradient_records=144)
