"""Esegue le campagne una alla volta, conservando i punti già completati."""
from common import configure, verify_host, STAGE
configure()
import datetime
import json
import os
import subprocess
import sys

state = STAGE/'timing_run_state.json'
def save(**values):
    values.update(host=verify_host(), pid=os.getpid(),
                  updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    temporary = state.with_suffix('.tmp')
    temporary.write_text(json.dumps(values, indent=2)+'\n')
    temporary.replace(state)

for script, folder, count in [('derivative_timing_campaign.py', 'derivative_timings', 60),
                              ('timing_campaign.py', 'timings', 288)]:
    existing = [json.loads(p.read_text()) for p in (STAGE/folder).glob('*.json')]
    if sum(d.get('usable_timing') is True for d in existing) == count:
        continue
    save(status='running', phase=folder, expected_records=count,
         author_instruction='Timing campaigns reauthorized on 12 December 2026; MAC-STUDIO only')
    with (STAGE/(script.removesuffix('.py')+'.log')).open('a') as log:
        result = subprocess.run([sys.executable, str(STAGE/script)], stdout=log, stderr=subprocess.STDOUT)
    records = []
    for path in (STAGE/folder).glob('*.json'):
        data = json.loads(path.read_text())
        if data.get('usable_timing') is True:
            records.append(path.name)
    if result.returncode or len(records) != count:
        save(status='requires_review', phase=folder, completed_records=len(records),
             expected_records=count, returncode=result.returncode)
        raise SystemExit(1)
save(status='measurements_complete_pending_validation', completed_derivative_records=60, completed_ground_records=288, scientific_validation='Temperature corrected for tblite; cross-backend numerical comparison must be checked before interpreting timings')
