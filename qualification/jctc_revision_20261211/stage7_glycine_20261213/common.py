"""Configurazione condivisa dei benchmark; consentito soltanto MAC-STUDIO."""
from pathlib import Path
import hashlib,os,subprocess,sys
STAGE=Path(__file__).resolve().parent
RUNTIME=Path.home()/'MOUSE-xtb680-20261208'
def verify_host():
    host=subprocess.check_output(['hostname'],text=True).strip()
    model=subprocess.check_output(['/usr/sbin/sysctl','-n','hw.model'],text=True).strip()
    computer=subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()
    if model!='Mac15,14' or computer!='Mac Studio di Vincenzo':raise RuntimeError('Host non autorizzato per i calcoli')
    return {'hostname':host,'model':model,'computer':computer}
def configure():
    verify_host();sys.path[:0]=[str(STAGE/'runtime_overlay')]+[str(p) for p in (RUNTIME/'packages').glob('*/src')]
def read_xyz(path):
    import numpy as np
    lines=Path(path).read_text().splitlines();n=int(lines[0]);rows=[line.split() for line in lines[2:2+n]]
    return [r[0] for r in rows],np.array([[float(v) for v in r[1:4]] for r in rows])
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_fingerprints():
    """Registra il codice realmente caricato senza attribuirgli un nuovo rilascio."""
    import importlib.metadata
    paths = list((RUNTIME/'packages/matrix-gfn2/src/matrix_gfn2').glob('*.py'))
    paths += list((RUNTIME/'packages/matrix-gfn2/src/matrix_gfn2').glob('*.so'))
    paths += list((STAGE/'runtime_overlay/matrix_gfn2').glob('*.py'))
    paths += list((STAGE/'runtime_overlay/matrix_gfn2').glob('*.so'))
    paths += list((STAGE/'runtime_overlay/matrix_gfn2').glob('*.cpp'))
    paths += list((STAGE/'runtime_overlay/matrix_numerics').glob('*.py'))
    paths += list((STAGE/'runtime_overlay/matrix_gfn2/data').glob('*.json'))
    paths += list((Path.home()/'mouse-jctc-first-derivatives-20261211').glob('*.py'))
    return {'baseline_commit': subprocess.check_output(['git', '-C', str(RUNTIME), 'rev-parse', 'HEAD'], text=True).strip(),
            'source_sha256': {str(p): digest(p) for p in paths},
            'versions': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'tblite', 'threadpoolctl']}}
