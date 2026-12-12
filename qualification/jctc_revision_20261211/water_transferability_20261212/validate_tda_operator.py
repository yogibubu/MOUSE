"""Confronta gli autovettori espliciti con l'azione TDA originale di PySCF.

Riutilizza i checkpoint SCF e le densità di transizione già salvati; non
ripete la ricerca degli autostati e non cambia l'operatore di riferimento.
"""
from pathlib import Path
import hashlib, json, os, subprocess
ROOT = Path(__file__).resolve().parent
assert subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip() == 'Mac Studio di Vincenzo'
assert subprocess.check_output(['/usr/sbin/sysctl','-n','hw.model'],text=True).strip() == 'Mac15,14'
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='2'
import numpy as np
from pyscf import dft, scf, tdscf
for cache in sorted(ROOT.glob('S66-*/*_high/fields.npz')):
    target = cache.parent/'operator_equivalence.json'
    if target.exists():
        continue
    mol, data = scf.chkfile.load_scf(str(cache.parent/'ground.chk'))
    mf = dft.RKS(mol); mf.xc='CAM-B3LYP'; mf.grids.level=4
    mf.__dict__.update(data)
    field = np.load(cache); overlap=mf.get_ovlp()
    occupied=mf.mo_coeff[:,mf.mo_occ>0]; virtual=mf.mo_coeff[:,mf.mo_occ==0]
    vectors=np.array([(np.sqrt(2.)*occupied.T@overlap@t@overlap@virtual).ravel() for t in field['transitions'][:3]])
    td=tdscf.TDA(mf); action,_=td.gen_vind(mf)
    residual=float(np.max(abs(action(vectors)-vectors*field['energies'][:3,None])))
    if residual>1e-8:
        raise RuntimeError(f'Operatore TDA esplicito/iterativo incoerente: {cache}: {residual}')
    record={'roots':3,'maximum_matrix_free_residual_hartree':residual,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'checkpoint_sha256':hashlib.sha256((cache.parent/'ground.chk').read_bytes()).hexdigest()}
    target.write_text(json.dumps(record,indent=2)+'\n')
    print('OPERATOR_EQUIVALENCE_PASSED',cache.parent,residual,flush=True)
