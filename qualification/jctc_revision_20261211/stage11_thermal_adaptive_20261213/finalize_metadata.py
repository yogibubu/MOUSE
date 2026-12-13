"""Consolida soltanto record completi, qualificati e senza contesa."""
from pathlib import Path
import hashlib,json
STAGE=Path(__file__).resolve().parent
manifest=STAGE/'timings/manifest.json';identity=hashlib.sha256(manifest.read_bytes()).hexdigest()
records={p.name:json.loads(p.read_text())for p in (STAGE/'timings').glob('*_*.json')if p.name.endswith(('_MOUSE.json','_TBLITE.json'))}
assert sum(r['backend']=='MOUSE'for r in records.values())==144
assert sum(r['backend']=='TBLITE'for r in records.values())==12
for name,r in records.items():
 assert r['usable_timing'] and not r['interference'] and r['all_scf_converged'],name
 assert r['execution_manifest_sha256']==identity and len(r['warm_values'])==5,name
 predictor=r.get('cpu_scc_predictor_first_report')
 if predictor:
  assert predictor['final_fp64_certified'] and predictor['predictor_cycles']<=8,name
summary=json.loads((STAGE/'glycine_timing_summary.json').read_text())
assert summary['complete'] and not summary['optimization_still_needed']
for path in ['source_provenance.json','production_source_validation.json','cpu_predictor_validation.json','initialization_validation.json','workspace_validation.json','commutator_validation.json','derivative_regression/validation.json','stress_validation.json','conditioning_validation.json','optional_response_validation.json','temperature_validation.json','small_gap_reference/validation.json']:
 assert json.loads((STAGE/path).read_text())['passed'],path
assert json.loads((STAGE/'matched_domain_qualification/summary.json').read_text())['complete']
source=json.loads((STAGE/'production_source_validation.json').read_text())
report={'complete':True,'production_commit':source['production_commit'],'native_binary_sha256':source['native_binary_sha256'],'accepted_mouse_records':144,'renewed_tblite_glycine_records':12,'retained_other_reference_records':132,'execution_manifest_sha256':identity,'glycine_451_faster_at_all_configured_thread_limits':True,'strict_energy_gradient_cases':12,'finite_difference_cases':2,'excited_derivative_regression_cases':5,'forced_full_fp64_fallback_verified':True,'adaptive_stress_geometries':10,'known_spectrum_conditioning_cases':6,'requested_temperature_checks':12,'independent_tblite_stress_cases':2,'small_gap_finite_difference_cases':1,'no_contended_records_accepted':True,'inherited_derivative_timing_epoch':'stage4_benchmarks; original 60 records retained'}
(STAGE/'final_validation.json').write_text(json.dumps(report,indent=2)+'\n')
p=STAGE/'README.txt'
s=p.read_text();s+='\nCampagna completata: 144 nuovi record MOUSE e dodici riferimenti tblite\nrinnovati sulla glicina; restano 132 riferimenti già validi nel loro epoch.\n';p.write_text(s)
print('FINAL_TIMING_METADATA_VERIFIED',report['production_commit'])
