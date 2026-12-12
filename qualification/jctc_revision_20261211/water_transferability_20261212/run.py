"""Validazione prospettica delle variazioni di eccitazione indotte dall'acqua.

Parametri congelati prima del test: alpha=3 e rapporto donatore/accettore 2:1.
Nessun parametro viene selezionato sugli esiti di questo confronto.
"""
from pathlib import Path
from dataclasses import dataclass
import datetime, hashlib, json, os, subprocess, sys, time
ROOT = Path(__file__).resolve().parent
RUNTIME = Path.home()/'MOUSE-xtb680-20261208'

def host():
    computer = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    model = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'hw.model'], text=True).strip()
    if computer != 'Mac Studio di Vincenzo' or model != 'Mac15,14':
        raise RuntimeError('Calcoli consentiti soltanto su MAC-STUDIO verificato')
    return {'computer': computer, 'model': model}

host()
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MATRIX_GFN2_NATIVE_THREADS']:
    os.environ[key] = '2'
sys.path[:0] = [str(p) for p in (RUNTIME/'packages').glob('*/src')]

def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(path)

# Le misure temporali devono restare prive di contesa.
if '--smoke' not in sys.argv:
    status = Path.home()/'mouse-review-response-20261211/stage4_benchmarks/timing_run_state.json'
    while True:
        state = json.loads(status.read_text())
        if state['status'] in ['complete', 'measurements_complete_pending_validation']:
            break
        if state['status'] == 'requires_review':
            raise RuntimeError('La campagna temporale richiede controllo prima di avviare altri calcoli')
        write(ROOT/'status.json', {'phase': 'waiting_for_timings', 'host': host()})
        time.sleep(20)

import numpy as np
import pyscf
from pyscf import gto, dft, tdscf, lib
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.stda import compact_xtb_tda
from matrix_gfn2.water_role_gaussian import water_hbond_gaussian_profile
from matrix_gfn2.tda_two_photon import _cartesian_basis_functions
from matrix_apoc.state import ExcitedState, transition_density_overlap
lib.num_threads(2)
EV = 27.211386245988

@dataclass
class ElectronicField:
    """Densità di transizione e metrica AO per assegnazioni indipendenti dall'energia."""
    molecule: object
    overlap: np.ndarray
    transitions: np.ndarray
    energies: np.ndarray
    ground: float

class NativeProvider:
    """Mantiene invariato il modello della calibrazione e la sua scala congelata."""
    def evaluate(self, atoms, xyz, solute_size, modified):
        profile = None
        if modified:
            acceptors = tuple(i for i, a in enumerate(atoms[:solute_size]) if a in ['N', 'O'])
            radii = {'N': .71, 'O': .66}
            donors = tuple((i, j) for i in acceptors for j in range(solute_size)
                           if atoms[j] == 'H' and np.linalg.norm(xyz[i]-xyz[j]) < 1.25*(radii[atoms[i]]+.31))
            profile = water_hbond_gaussian_profile(atoms, [tuple(range(solute_size, len(atoms)))],
                        solute_acceptors=acceptors, solute_donor_bonds=donors, width_scale=3.)
        calc = GFN2Calculator(atoms, temperature_kelvin=0., electrostatic_profile=profile,
                  scf_energy_tolerance_hartree=1e-12, scf_wavefunction_tolerance_electron=1e-11,
                  scf_mixer_tolerance=1e-11, maximum_scf_iterations=500)
        result = calc.evaluate(xyz, retain_orbitals=True, compute_cm5=False, compute_bond_orders=False)
        if not result.converged:
            raise RuntimeError('Riferimento nativo non convergente')
        state = result.orbital_state
        excited = compact_xtb_tda(state, virtual_count=8, roots=12, shift_model='constant')
        transitions = np.array([np.einsum('pi,i,qi->pq', state.coefficients[:, excited.occupied_orbitals],
                                     amp, state.coefficients[:, excited.virtual_orbitals]) for amp in excited.amplitudes])
        # La stessa base gaussiana viene esposta a libcint esclusivamente per
        # gli integrali incrociati necessari al confronto fra stati.
        basis = {a+str(i): [] for i, a in enumerate(atoms)}
        for orbital in _cartesian_basis_functions(state):
            if orbital.angular not in [(0, 0, 0), (1, 0, 0)]:
                continue
            angular = sum(orbital.angular)
            basis[atoms[orbital.atom_index]+str(orbital.atom_index)].append(
                [angular]+[[p.exponent, p.coefficient] for p in orbital.primitives])
        mol = gto.M(atom=[(a+str(i), xyz[i]) for i, a in enumerate(atoms)], basis=basis, unit='Angstrom', verbose=0)
        overlap = mol.intor_symmetric('int1e_ovlp')
        error = float(np.max(abs(overlap-state.overlap)))
        if error > 1e-9:
            raise RuntimeError('Metrica AO della base nativa non riprodotta: '+str(error))
        return ElectronicField(mol, state.overlap, transitions, excited.excitation_energies_hartree, result.energy_hartree)

class ReferenceProvider:
    """Riferimento completo CAM-B3LYP, con checkpoint e senza ottimizzare le geometrie."""
    def evaluate(self, atoms, xyz, folder):
        folder.mkdir(exist_ok=True)
        mol = gto.M(atom=list(zip(atoms, xyz)), basis='6-31+G(d)', unit='Angstrom', verbose=0)
        cache = folder/'fields.npz'
        if cache.exists():
            data = np.load(cache)
            return ElectronicField(mol, mol.intor_symmetric('int1e_ovlp'), data['transitions'], data['energies'], float(data['ground']))
        mf = dft.RKS(mol)
        mf.xc = 'CAM-B3LYP'; mf.grids.level = 4; mf.conv_tol = 1e-10; mf.max_cycle = 100
        checkpoint = folder/'ground.chk'
        if checkpoint.exists():
            mf.init_guess = 'chkfile'
        mf.chkfile = str(checkpoint); mf.kernel()
        if not mf.converged:
            raise RuntimeError('Riferimento CAM-B3LYP non convergente')
        # Per queste molecole piccole la matrice TDA esplicita evita di
        # ripetere la quadratura del kernel a ogni iterazione di Davidson.
        from scipy.linalg import eigh
        td = tdscf.TDA(mf)
        a, _ = td.get_ab()
        occupied = mf.mo_coeff[:, mf.mo_occ > 0]; virtual = mf.mo_coeff[:, mf.mo_occ == 0]
        matrix = a.reshape(occupied.shape[1]*virtual.shape[1], -1)
        asymmetry = float(np.max(abs(matrix-matrix.T)))
        if asymmetry > 1e-8:
            raise RuntimeError('Matrice TDA non simmetrica: '+str(asymmetry))
        energies, vectors = eigh(matrix, subset_by_index=[0, min(11, len(matrix)-1)])
        residual = float(np.max(abs(matrix@vectors-vectors*energies)))
        if residual > 1e-8:
            raise RuntimeError('Residuo della diagonalizzazione TDA: '+str(residual))
        transitions = np.array([occupied@(vector.reshape(occupied.shape[1], virtual.shape[1])/np.sqrt(2.))@virtual.T for vector in vectors.T])
        np.savez_compressed(cache, ground=mf.e_tot, transitions=transitions, energies=energies)
        write(folder/'reference_validation.json', {'tda_residual_hartree': residual,
              'tda_asymmetry_hartree': asymmetry, 'scf_converged': bool(mf.converged),
              'solver': 'explicit singlet TDA matrix; lowest twelve eigenpairs'})
        return ElectronicField(mol, mol.intor_symmetric('int1e_ovlp'), transitions, energies, mf.e_tot)

def match(reference, index, candidate):
    """Non seleziona mai uno stato sulla base della vicinanza delle energie."""
    cross = gto.intor_cross('int1e_ovlp', reference.molecule, candidate.molecule)
    scores = [float(transition_density_overlap(ExcitedState(1, reference.transitions[index]),
                    ExcitedState(j+1, transition), cross, overlap_reference=reference.overlap,
                    overlap_candidate=candidate.overlap)[0]) for j, transition in enumerate(candidate.transitions)]
    order = np.argsort(scores)[::-1]; best = int(order[0]); margin = scores[best]-scores[int(order[1])]
    return best, {'root': best+1, 'overlap': scores[best], 'margin': margin,
                  'resolved': scores[best] >= .7 and margin >= .05, 'scores': scores}

write(ROOT/'provenance.json', {'host': host(), 'runtime_commit': subprocess.check_output(['git', '-C', str(RUNTIME), 'rev-parse', 'HEAD'], text=True).strip(),
       'pyscf_version': pyscf.__version__, 'method': 'TDA-CAM-B3LYP/6-31+G(d)',
       'frozen_width_scale': 3., 'frozen_donor_acceptor_ratio': 2.,
       'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'inputs').glob('*.json')}})
provider = NativeProvider(); high_provider = ReferenceProvider()
for source in sorted((ROOT/'inputs').glob('*.json')):
    spec = json.loads(source.read_text()); name = spec['case']; target = ROOT/name; target.mkdir(exist_ok=True)
    if (target/'result.json').exists():
        continue
    a, water = spec['fragments']; atoms = a['atoms']+water['atoms']; xyz = np.asarray(a['coordinates_angstrom']+water['coordinates_angstrom']); n = len(a['atoms'])
    write(ROOT/'status.json', {'phase': 'running', 'case': name, 'host': host()})
    low_bare = provider.evaluate(a['atoms'], xyz[:n], n, False)
    if '--smoke' in sys.argv:
        print('NATIVE_OVERLAP_MAPPING_PASSED', name, flush=True)
        break
    low = provider.evaluate(atoms, xyz, n, False); modified = provider.evaluate(atoms, xyz, n, True)
    high_bare = high_provider.evaluate(a['atoms'], xyz[:n], target/'bare_high')
    high = high_provider.evaluate(atoms, xyz, target/'cluster_high')
    results = []
    # I primi tre stati del monomero di riferimento sono fissati a priori.
    for index in range(min(3, len(high_bare.energies))):
        hi, hi_match = match(high_bare, index, high)
        li, bare_match = match(high_bare, index, low_bare)
        si, standard_match = match(low_bare, li, low)
        mi, modified_match = match(low_bare, li, modified)
        reference_shift = float((high.energies[hi]-high_bare.energies[index])*EV)
        standard_shift = float((low.energies[si]-low_bare.energies[li])*EV)
        modified_shift = float((modified.energies[mi]-low_bare.energies[li])*EV)
        results.append({'reference_bare_root': index+1, 'high_match': hi_match, 'native_bare_match': bare_match,
                        'standard_match': standard_match, 'modified_match': modified_match,
                        'all_matches_resolved': all(d['resolved'] for d in [hi_match, bare_match, standard_match, modified_match]),
                        'reference_shift_ev': reference_shift, 'standard_shift_ev': standard_shift,
                        'modified_shift_ev': modified_shift, 'standard_error_ev': standard_shift-reference_shift,
                        'modified_error_ev': modified_shift-reference_shift})
    write(target/'result.json', {'case': name, 'label': spec['label'], 'rows': results})
    print('COMPLETED', name, 'resolved', sum(d['all_matches_resolved'] for d in results), flush=True)
if '--smoke' not in sys.argv:
    write(ROOT/'status.json', {'phase': 'complete', 'host': host()})
