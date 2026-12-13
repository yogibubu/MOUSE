"""Attende i checkpoint scientifici e avvia la campagna senza dipendere dal portatile."""
from common import STAGE,verify_host
verify_host()
import json,os,sys,time
for _ in range(400):
 a=STAGE/'stress_execution.json';b=STAGE/'small_gap_reference/validation.json'
 if a.exists() and b.exists():
  assert json.loads(a.read_text())['complete'] and json.loads(b.read_text())['passed']
  os.execv(sys.executable,[sys.executable,str(STAGE/'finish_campaign.py')])
 time.sleep(3)
raise RuntimeError('Checkpoint scientifici non completi: esaminare i log, senza usare tempi incompleti')
