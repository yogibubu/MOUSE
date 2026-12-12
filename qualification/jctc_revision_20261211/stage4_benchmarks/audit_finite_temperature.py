"""Separa errori di arresto SCC e costruzione della densità a temperatura finita."""
from common import configure, STAGE, verify_host, read_xyz
configure()
import json, os, time
from pathlib import Path
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MATRIX_GFN2_NATIVE_THREADS']:
    os.environ[key] = '2'
import numpy as np
from threadpoolctl import threadpool_limits
out = STAGE/'finite_temperature_audit'; out.mkdir(exist_ok=True)
atoms, xyz = read_xyz(STAGE/'inputs/glycine_64.xyz')
z = np.array([{'H':1, 'C':6, 'N':7, 'O':8}[a] for a in atoms], dtype=np.int32)
for mode in ['MOUSE_auto', 'MOUSE_diagonalization', 'TBLITE']:
    target = out/(mode+'.json')
    if target.exists():
        continue
    if mode.startswith('MOUSE'):
        from matrix_gfn2.interface import Calculator
        calc = Calculator('GFN2-xTB', z, xyz*1.8897261254578281,
                          temperature_kelvin=300., density_solver='auto' if mode.endswith('auto') else 'diagonalization')
        calc.set('bond-orders', False)
    else:
        from tblite.interface import Calculator
        calc = Calculator('GFN2-xTB', z, xyz*1.8897261254578281)
        calc.set('temperature', 300.*3.166808578545117e-6)
    calc.set('verbosity', 0); calc.set('accuracy', 1e-4); calc.set('max-iter', 1000)
    with threadpool_limits(2):
        start = time.perf_counter(); result = calc.singlepoint()
    record = {'host': verify_host(), 'mode': mode, 'temperature_kelvin': 300., 'accuracy': 1e-4,
              'energy_hartree': float(result.get('energy')), 'gradient': np.asarray(result.get('gradient')).tolist(),
              'wall_seconds': time.perf_counter()-start}
    target.write_text(json.dumps(record, indent=2)+'\n')
    print('COMPLETED', mode, record['energy_hartree'], record['wall_seconds'], flush=True)
