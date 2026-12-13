"""Controlla la temperatura richiesta, indipendentemente dal gap elettronico."""
from common import configure,STAGE,runtime_fingerprints
configure()
import json
from matrix_gfn2.calculator import _annealed_scf_temperature
rows=[]
for temperature in [0.,300.,1000.]:
 for gap in [.011,.2]:
  for cycle in [1,13]:
   actual=_annealed_scf_temperature(temperature,cycle,gap)
   assert actual==temperature
   rows.append({'requested_kelvin':temperature,'gap_hartree':gap,'cycle':cycle,'actual_kelvin':actual})
assert _annealed_scf_temperature(300.,13,.001)==300.
(STAGE/'temperature_validation.json').write_text(json.dumps({'passed':True,'checks':rows,'small_gap_final_temperature_verified':True,'executed_runtime':runtime_fingerprints()},indent=2)+'\n')
print('REQUESTED_TEMPERATURE_VALIDATED',len(rows))
