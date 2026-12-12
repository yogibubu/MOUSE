"""Settore S=0 esatto nello spazio spin-flip selezionato.

La proiezione definisce un problema variazionale distinto dal diagonalizzare
l'Hamiltoniana non adattata e scegliere le radici per numero. Non completa
lo spazio SF con ulteriori determinanti e non è una implementazione SA-SF-DFT.
I singoletti risultanti sono certificati dagli operatori S+ e S- completi.
"""
from dataclasses import dataclass
import numpy as np
from .sf_tda import (
    SpinFlipExcitationSpace, AtomicTransitionChargeResponse,
    SelectedSpinFlipTDAOperator, select_grimme_spin_flip_configurations,
    SFTDASelectionPolicy,
)
from .sf_tda_gradient import _sf_tda_gradient_with_coefficient_response


def excite(bits,annihilate,create):
    if not bits>>annihilate&1 or bits>>create&1:return None
    sign=(-1)**((bits&((1<<annihilate)-1)).bit_count())
    bits^=1<<annihilate
    sign*=(-1)**((bits&((1<<create)-1)).bit_count())
    return bits|(1<<create),sign


def ladder(vector,nmo,up):
    out={}
    for bits,value in vector.items():
        for p in range(nmo):
            result=excite(bits,nmo+p if up else p,p if up else nmo+p)
            if result:
                det,sign=result;out[det]=out.get(det,0.)+sign*value
    return out


@dataclass(frozen=True)
class SingletSpinSpace:
    basis: np.ndarray
    spin_matrix: np.ndarray
    raising: np.ndarray
    lowering: np.ndarray
    determinants: tuple
    signs: np.ndarray

    @classmethod
    def from_selected(cls,state,selected):
        alpha=np.flatnonzero(state.alpha_occupations>.5)
        beta=np.flatnonzero(state.beta_occupations>.5)
        if len(alpha)-len(beta)!=2:
            raise ValueError('an integer-occupation triplet reference is required')
        if max(np.max(abs(state.alpha_occupations-np.round(state.alpha_occupations))), np.max(abs(state.beta_occupations-np.round(state.beta_occupations))))>1e-10:
            raise ValueError('spin projection requires integer occupations')
        bits=sum(1<<int(p) for p in alpha)+sum(1<<(state.nmo+int(p)) for p in beta)
        ii,aa=selected.configuration_orbitals()
        entries=[excite(bits,int(i),state.nmo+int(a)) for i,a in zip(ii,aa)]
        if not all(e is not None for e in entries):
            raise ValueError('invalid spin-flip configurations for the reference determinant')
        vectors=[{det:sign} for det,sign in entries]
        def matrix(up):
            lifted=[ladder(v,state.nmo,up) for v in vectors]
            targets=sorted({b for v in lifted for b in v})
            return np.array([[v.get(b,0.) for v in lifted] for b in targets]).reshape(len(targets),len(vectors))
        raising,lowering=matrix(True),matrix(False)
        spin=.5*(raising.T@raising+lowering.T@lowering)
        values,basis=np.linalg.eigh(spin)
        pure=basis[:,abs(values)<1e-10]
        if pure.shape[1]<2:raise ValueError('the selected SF space contains fewer than two exact singlets')
        if max(np.linalg.norm(raising@pure),np.linalg.norm(lowering@pure))>=1e-10:
            raise RuntimeError('the computed subspace fails the exact singlet ladder test')
        return cls(pure,spin,raising,lowering,tuple(d for d,_ in entries),np.array([s for _,s in entries]))

    def diagnostics(self,amplitudes):
        s2=np.einsum('ri,ij,rj->r',amplitudes,self.spin_matrix,amplitudes)
        plus=np.linalg.norm(self.raising@amplitudes.T,axis=0)
        minus=np.linalg.norm(self.lowering@amplitudes.T,axis=0)
        if np.max(abs(s2))>=1e-9 or max(np.max(plus),np.max(minus))>=1e-9:
            raise RuntimeError('a requested singlet fails the spin-purity test')
        return s2,plus,minus


@dataclass(frozen=True)
class SingletProjectedResult:
    excitation_energies_hartree: np.ndarray
    amplitudes: np.ndarray
    projected_amplitudes: np.ndarray
    projected_matrix: np.ndarray
    projected_residuals: np.ndarray
    unprojected_residuals: np.ndarray
    spin_space: SingletSpinSpace
    spin_square: np.ndarray
    spin_raising_norm: np.ndarray
    spin_lowering_norm: np.ndarray
    selection_reference: object
    model_id: str='SF-TDA-exact-singlet-subspace.v1'


def solve_singlets(state,policy):
    parent=SpinFlipExcitationSpace.from_grimme_window(state,policy)
    response=AtomicTransitionChargeResponse.grimme_xtb_spin_flip(state,parent)
    selected=select_grimme_spin_flip_configurations(parent,response,policy)
    operator=SelectedSpinFlipTDAOperator(selected,response.apply,response.diagonal_hartree,response.apply_block)
    matrix=operator.apply_block(np.eye(selected.size))
    space=SingletSpinSpace.from_selected(state,selected)
    projected=space.basis.T@matrix@space.basis
    energies,vectors=np.linalg.eigh(projected)
    amplitudes=(space.basis@vectors).T
    s2,plus,minus=space.diagnostics(amplitudes)
    residual=np.linalg.norm(projected@vectors-vectors*energies,axis=0)
    fullresidual=np.linalg.norm(matrix@amplitudes.T-amplitudes.T*energies,axis=0)
    return SingletProjectedResult(energies,amplitudes,vectors.T,projected,residual,fullresidual,
        space,s2,plus,minus,selected.selection_reference)


def derivative_matrices(calculator,state,result,policy):
    ds,_=calculator.ground_state_derivative_matrices(state).validated(state)
    response=calculator.ground_state_coupled_response(state)
    # La base del settore di spin dipende solo dalle occupazioni e dagli
    # indici congelati, non dalla geometria. dA_s = B^T dA B è quindi completo.
    data=_sf_tda_gradient_with_coefficient_response(state,result,ds,response.fock_derivative,
        response.coefficient_derivative,selection_policy=policy)
    return data.matrix_derivative_hartree_per_bohr


class SpinAdaptedSFTDA:
    """Interfaccia per le energie e le derivate nel settore singoletto esatto.

    La selezione viene congelata esplicitamente con freeze(), restituendo un
    nuovo oggetto. Non si modificano i parametri dello stato iniziale in uso.
    """

    def __init__(self, selection_policy=None):
        self.selection_policy = selection_policy or SFTDASelectionPolicy(
            spectral_range_ev=30.0, perturbative_threshold_hartree=0.0,
        )

    def evaluate(self, state):
        return solve_singlets(state, self.selection_policy)

    def freeze(self, result):
        from dataclasses import replace
        return type(self)(replace(self.selection_policy, frozen_selection=result.selection_reference))

    def matrix_derivative(self, calculator, state, result):
        return derivative_matrices(calculator, state, result, self.selection_policy)
