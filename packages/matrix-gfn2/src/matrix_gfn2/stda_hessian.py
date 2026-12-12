"""Molecular analytic Hessians of closed-shell resident sTDA-xTB roots.

The selected parent/primary/secondary configuration sets are held fixed,
including the analytic second derivative of rejected-space downfolding.
"""

from __future__ import annotations
import numpy as np
from .molecular_second_response import MolecularSecondResponse
from .sf_tda import SFTDAResult
from .sf_tda_hessian import SFTDAHessianOperator
from .stda import grimme_xtb_stda, closed_shell_stda_matrix_derivative
from ._sf_tda_mixed_matrix import MixedSpinFlipHamiltonian


# L'assemblaggio scientifico è separato dall'operatore Hessiano. La firma
# privata resta disponibile per gli script di qualificazione già esistenti.
from ._stda_mixed_matrix import MixedSTDAHamiltonian, lowdin_square_root

_square_root = lowdin_square_root


def _matrix(state, result, response, spectral_range_ev,
            maximum_configuration_energy_ev, *, root_amplitude=None):
    return MixedSTDAHamiltonian(
        state, result, response, spectral_range_ev,
        maximum_configuration_energy_ev,
    ).build(root_amplitude=root_amplitude)


class _DenseOperator:
    def __init__(self, matrix):
        self.matrix = matrix
        self.size = len(matrix)
        self.diagonal_hartree = np.diag(matrix).copy()

    def apply(self, value):
        return self.matrix @ value


def _check_roots(matrix, result):
    residual = (
        matrix @ result.amplitudes.T - result.amplitudes.T * result.excitation_energies_hartree
    )
    if not np.all(np.isfinite(residual)) or np.max(np.linalg.norm(residual, axis=0)) > 2e-7:
        raise ValueError(
            "TDA roots do not match the differentiated Hamiltonian; posterior energy shifts are not derivative inputs"
        )


class _ContractedSTDAKernel:
    """Contract only the explicit second derivative; retain exact root response."""

    def __init__(self, owner):
        self.owner = owner
        self.first = owner._first_derivative
        self.dimension, self.size = self.first.shape[:2]

    def matrix_direction(self, direction):
        return np.einsum("q,qij->ij", direction, self.first, optimize=True)

    def gradient_vjp(self, left, right):
        return np.einsum("i,qij,j->q", left, self.first, right, optimize=True)

    def explicit_hessian_action(self, root, direction):
        return self.owner._mixed_matrix(direction, root_amplitude=root).ab.reshape(-1)


class _MolecularHessianActions:
    """Interfaccia comune alle Hessiane molecolari, indipendente dal tipo di spin.

    Le sottoclassi costruiscono il proprio operatore e le derivate prime nello
    spazio di configurazioni corretto. La delega mantiene le API preesistenti.
    """

    derivative_route = "analytic molecular mixed CPSCF and TDA eigenvector response"

    @property
    def shape(self):
        return self.operator.shape

    @property
    def excitation_energy_hartree(self):
        return float(self.excited.excitation_energies_hartree[self.root])

    @property
    def excitation_gradient_hartree_per_bohr(self):
        root = self.operator.root_amplitude
        return np.einsum(
            "i,qij,j->q", root, self._first_derivative, root, optimize=True
        ).reshape(self.state.coordinates_bohr.shape)

    def matvec(self, direction):
        return self.operator.matvec(np.asarray(direction).reshape(-1))

    def excitation_matvec(self, direction):
        return self.operator.excitation_matvec(np.asarray(direction).reshape(-1))

    def materialize(self, *, symmetrize=True):
        return self.operator.materialize(symmetrize=symmetrize)

    def project(self, basis):
        return self.operator.project(basis)


class MolecularSTDAHessian(_MolecularHessianActions):
    """Hessiana totale a guscio chiuso con risposta analitica ispezionabile."""

    derivative_route = "analytic molecular mixed CPSCF and TDA eigenvector response"

    def __init__(
        self,
        calculator,
        state,
        *,
        excited=None,
        root=0,
        roots=6,
        spectral_range_ev=7.0,
        maximum_configuration_energy_ev=None,
        response_tolerance=1e-10,
    ):
        occupation = state.alpha_occupations + state.beta_occupations
        if np.any((occupation > 1e-8) & (abs(occupation - 2) > 1e-8)):
            raise ValueError("closed-shell sTDA Hessian requires a closed-shell reference")
        self.state = state
        self.root = int(root)
        self.spectral_range_ev = float(spectral_range_ev)
        self.maximum_configuration_energy_ev = maximum_configuration_energy_ev
        self.excited = (
            excited
            if excited is not None
            else grimme_xtb_stda(
                state,
                roots=max(roots, root + 1),
                spectral_range_ev=spectral_range_ev,
                maximum_configuration_energy_ev=maximum_configuration_energy_ev,
            )
        )
        from dataclasses import replace

        frozen = {}
        for name in (
            "excitation_energies_hartree",
            "amplitudes",
            "occupied_orbitals",
            "virtual_orbitals",
            "residual_norms_hartree",
        ):
            value = np.array(getattr(self.excited, name), copy=True)
            value.setflags(write=False)
            frozen[name] = value
        self.excited = replace(self.excited, **frozen)
        if not self.excited.converged:
            raise ValueError("analytic Hessian requires converged TDA roots")
        self.molecular_response = MolecularSecondResponse(calculator, state)
        first = self.molecular_response.first
        ds, _ = calculator.ground_state_derivative_matrices(state).validated(state)
        self.first_matrix = closed_shell_stda_matrix_derivative(
            state,
            self.excited,
            ds,
            first.coefficient_derivative,
            first.orbital_energy_derivative,
            spectral_range_ev=spectral_range_ev,
            maximum_configuration_energy_ev=maximum_configuration_energy_ev,
        )
        size = len(self.excited.occupied_orbitals)
        self._first_derivative = self.first_matrix.derivative_hartree_per_bohr.reshape(-1, size, size)
        self._first_derivative.setflags(write=False)
        _check_roots(self.first_matrix.matrix_hartree, self.excited)
        proxy = SFTDAResult(
            self.excited.excitation_energies_hartree,
            self.excited.amplitudes,
            self.excited.residual_norms_hartree,
            iterations=0,
            converged=self.excited.converged,
        )
        self.diagnostics = []
        selection = self.excited.selection
        self._contracted_rectangle = (
            selection is not None
            and selection.shift_model in {"constant", "none"}
            and not selection.rejected_pairs
            and len(self.excited.occupied_orbitals) == len(selection.occupied) * len(selection.virtual)
            and len(set(zip(self.excited.occupied_orbitals, self.excited.virtual_orbitals)))
                == len(self.excited.occupied_orbitals)
        )
        self.operator = SFTDAHessianOperator(
            _DenseOperator(self.first_matrix.matrix_hartree),
            proxy,
            self._first_derivative,
            self.matrix_second_derivative_action,
            root=root,
            ground_state_hessian_operator=calculator.ground_state_hessian_operator(state),
            response_tolerance=response_tolerance,
            derivative_kernel=_ContractedSTDAKernel(self) if self._contracted_rectangle else None,
        )

    def matrix_second_derivative_action(self, direction):
        return self._mixed_matrix(direction).ab

    def _mixed_matrix(self, direction, *, root_amplitude=None):
        v = np.asarray(direction, dtype=float).reshape(self.state.coordinates_bohr.shape)
        orbital = self.molecular_response.direction(v)
        # Il tangente cartesiano è esplicito: la derivata dell'overlap non
        # permette di ricostruire la sua componente di traslazione.
        from types import SimpleNamespace

        response = SimpleNamespace(
            overlap=orbital.overlap,
            coefficients=orbital.coefficients,
            energies=orbital.energies,
            coordinate_direction=v,
        )
        matrix = _matrix(
            self.state,
            self.excited,
            response,
            self.spectral_range_ev,
            self.maximum_configuration_energy_ev,
            root_amplitude=root_amplitude,
        )
        reference_matrix = self.first_matrix.matrix_hartree
        reference_first = self._first_derivative
        if root_amplitude is not None:
            reference_matrix = np.einsum("i,ij,j->", root_amplitude, reference_matrix, root_amplitude)
            reference_first = np.einsum("i,qij,j->q", root_amplitude, reference_first, root_amplitude)
        primal = float(np.max(abs(matrix.v - reference_matrix)))
        first = float(
            np.max(
                abs(
                    matrix.a - reference_first.reshape(matrix.a.shape)
                )
            )
        )
        if primal > 2e-9 or first > 2e-8:
            raise RuntimeError(
                f"mixed TDA matrix differs from its first-derivative reference: {primal:g}, {first:g}"
            )
        self.diagnostics.append(
            dict(
                fock_primal_error=orbital.fock_primal_error,
                fock_first_error=orbital.fock_first_error,
                mixed_eigen_residual=orbital.eigen_residual,
                mixed_normalization_residual=orbital.normalization_residual,
                tda_primal_error=primal,
                tda_first_error=first,
            )
        )
        return matrix



def _spin_flip_matrix(state, selected, policy, orbital, direction):
    # Firma mantenuta per gli script che verificano separatamente l'assemblaggio.
    return MixedSpinFlipHamiltonian(state, selected, policy, orbital, direction).build()


class MolecularSFTDAHessian(_MolecularHessianActions):
    """Collega la risposta molecolare rilassata alla Hessiana spin-flip."""

    def __init__(
        self,
        calculator,
        state,
        *,
        excited=None,
        root=0,
        roots=6,
        selection_policy=None,
        response_tolerance=1e-10,
    ):
        from .sf_tda import (
            SFTDASelectionPolicy,
            SpinFlipExcitationSpace,
            AtomicTransitionChargeResponse,
            select_grimme_spin_flip_configurations,
            grimme_xtb_sf_tda,
        )
        from .sf_tda_gradient import _sf_tda_gradient_with_coefficient_response

        self.state = state
        self.root = int(root)
        self.policy = selection_policy or SFTDASelectionPolicy()
        parent = SpinFlipExcitationSpace.from_grimme_window(state, self.policy)
        kernel = AtomicTransitionChargeResponse.grimme_xtb_spin_flip(state, parent)
        self.selected = select_grimme_spin_flip_configurations(parent, kernel, self.policy)
        self.excited = (
            excited
            if excited is not None
            else grimme_xtb_sf_tda(
                state,
                roots=min(max(roots, root + 1), self.selected.size),
                selection_policy=self.policy,
            )
        )
        if not self.excited.converged:
            raise ValueError("analytic Hessian requires converged SF-TDA roots")
        self.molecular_response = MolecularSecondResponse(calculator, state)
        first = self.molecular_response.first
        ds, _ = calculator.ground_state_derivative_matrices(state).validated(state)
        gradient = _sf_tda_gradient_with_coefficient_response(
            state,
            self.excited,
            ds,
            first.fock_derivative,
            first.coefficient_derivative,
            selection_policy=self.policy,
        )
        self.first_derivative = gradient.matrix_derivative_hartree_per_bohr
        zero = self.molecular_response.direction(np.zeros_like(state.coordinates_bohr))
        matrix = _spin_flip_matrix(
            state, self.selected, self.policy, zero, np.zeros_like(state.coordinates_bohr)
        )
        error = float(np.max(abs(matrix.a - self.first_derivative.reshape(matrix.a.shape))))
        if error > 2e-8:
            raise RuntimeError(f"mixed SF first-derivative reconstruction error: {error:g}")
        self.matrix = matrix.v
        _check_roots(self.matrix, self.excited)
        self.diagnostics = []
        # Il risultato spin-flip ha selection_reference, non la selezione
        # closed-shell. Nessuna contrazione del rettangolo singoletto si applica.
        size = self.selected.size
        self._first_derivative = self.first_derivative.reshape(-1, size, size)
        self._first_derivative.setflags(write=False)
        self.operator = SFTDAHessianOperator(
            _DenseOperator(self.matrix),
            self.excited,
            self.first_derivative,
            self.matrix_second_derivative_action,
            root=root,
            ground_state_hessian_operator=calculator.ground_state_hessian_operator(state),
            response_tolerance=response_tolerance,
        )

    def matrix_second_derivative_action(self, direction):
        v = np.asarray(direction, dtype=float).reshape(self.state.coordinates_bohr.shape)
        orbital = self.molecular_response.direction(v)
        matrix = _spin_flip_matrix(self.state, self.selected, self.policy, orbital, v)
        first = float(np.max(abs(matrix.a - self.first_derivative.reshape(matrix.a.shape))))
        primal = float(np.max(abs(matrix.v - self.matrix)))
        if first > 2e-8 or primal > 2e-9:
            raise RuntimeError("mixed SF matrix reconstruction mismatch")
        self.diagnostics.append(
            dict(
                fock_primal_error=orbital.fock_primal_error,
                fock_first_error=orbital.fock_first_error,
                mixed_eigen_residual=orbital.eigen_residual,
                mixed_normalization_residual=orbital.normalization_residual,
                tda_primal_error=primal,
                tda_first_error=first,
            )
        )
        return matrix.ab
