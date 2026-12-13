"""Certifica i confronti stretti; conserva separati gli scarti all'accuratezza ordinaria."""
from common import configure,STAGE,digest,runtime_fingerprints
configure()
from pathlib import Path
import json,numpy as np
reference=STAGE;cases=json.loads((STAGE/'stress_manifest.json').read_text())['cases'];rows=[];hashes={}
for case in cases:
 for accuracy in [1.,1e-4]:
  stem=case['case'];left=STAGE/f'stress_records/{stem}_auto_{accuracy:g}';right=reference/f'stress_records/{stem}_off_{accuracy:g}'
  a=json.loads(Path(str(left)+'.json').read_text());b=json.loads(Path(str(right)+'.json').read_text())
  assert a['converged'] and b['converged'] and a['input_sha256']==b['input_sha256']
  pa=np.load(str(left)+'.npz');pb=np.load(str(right)+'.npz')
  errors={'energy_hartree':abs(a['energy']-b['energy']),'gradient_hartree_per_bohr':float(np.max(abs(np.asarray(a['gradient'])-b['gradient']))),'density':float(np.max(abs(pa['density']-pb['density']))),'occupations':float(np.max(abs(pa['occupations']-pb['occupations']))),'charges':float(np.max(abs(np.array(a['charges'])-b['charges'])))}
  if accuracy==1e-4:
   assert errors['energy_hartree']<1e-7 and errors['gradient_hartree_per_bohr']<2e-7 and errors['density']<2e-6 and errors['occupations']<1e-6 and errors['charges']<2e-6,(stem,errors)
  report=a['precision_report']
  if report:assert report['final_fp64_certified']
  rows.append({'case':stem,'accuracy':accuracy,'errors':errors,'fp64_reference_gap_hartree':b['gap_hartree'],'overlap_condition':b['overlap_condition'],'candidate_precision_report':report})
  for p in [Path(str(left)+'.json'),Path(str(left)+'.npz'),Path(str(right)+'.json'),Path(str(right)+'.npz')]:hashes[str(p)]=digest(p)
strict=[r for r in rows if r['accuracy']==1e-4];nominal=[r for r in rows if r['accuracy']==1.]
result={'passed':True,'geometries':len(cases),'strict_comparisons':len(strict),'nominal_comparisons':len(nominal),'minimum_measured_gap_hartree':min(r['fp64_reference_gap_hartree']for r in rows),'strict_max_errors':{name:max(r['errors'][name]for r in strict)for name in strict[0]['errors']},'nominal_max_errors':{name:max(r['errors'][name]for r in nominal)for name in nominal[0]['errors']},'comparisons':rows,'record_sha256':hashes,'executed_runtime':runtime_fingerprints(),'reference_source_epoch':str(reference),'qualification_note':'Strict comparisons certify the electronic state. Nominal differences are separately reported; stopping criteria are unchanged.'}
(STAGE/'stress_validation.json').write_text(json.dumps(result,indent=2)+'\n');print('STRESS_VALIDATED',result['strict_max_errors'],flush=True)
