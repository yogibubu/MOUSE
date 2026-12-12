"""Derivate prime spin-flip con risposta orbitale esplicita e selezione fissa."""
from __future__ import annotations
import numpy as np
from .sf_tda import (
    SFTDASelectionPolicy, SpinFlipExcitationSpace, AtomicTransitionChargeResponse,
    select_grimme_spin_flip_configurations,
)
from ._tda_first_response import OrbitalFirstResponse, SpinFlipFirstPopulations
from ._tda_response_parameters import PERTURBATIVE_DENOMINATOR_REGULARIZER_HARTREE


class SpinFlipTDAFirstDerivative:
    """Assembla dA/dR nel sottospazio alpha occupato--beta virtuale."""

    def __init__(self, state, result, overlap_derivative, fock_derivative,
                 coefficient_derivative, *, selection_policy=None):
        policy = selection_policy or SFTDASelectionPolicy()
        parent = SpinFlipExcitationSpace.from_grimme_window(state, policy)
        response = AtomicTransitionChargeResponse.grimme_xtb_spin_flip(state, parent)
        selected = select_grimme_spin_flip_configurations(parent, response, policy)
        if result.amplitudes.shape[1] != selected.size:
            raise ValueError("SF-TDA result and frozen selected space are inconsistent")

        self.state, self.result = state, result
        self.policy, self.parent, self.selected = policy, parent, selected
        self.orbital_response = OrbitalFirstResponse.spin_flip(
            state, overlap_derivative, fock_derivative, coefficient_derivative,
        )

    def build(self):
        populations = SpinFlipFirstPopulations.from_response(self.state, self.orbital_response, self.parent)
        response_matrix, response_derivative = self._interaction(populations)
        full_diagonal, full_diagonal_derivative = self._diagonal(response_matrix, response_derivative)
        matrix_derivative = self._selected_derivative(response_matrix, response_derivative, full_diagonal, full_diagonal_derivative)
        return self._root_gradients(matrix_derivative)

    def _interaction(self, populations):
        from .sf_tda_gradient import _gamma_and_derivative, _response_matrix, _response_matrix_derivative
        state = self.state
        occupied_pairs, occupied_pair_derivative = populations.occupied, populations.occupied_derivative
        virtual_pairs, virtual_pair_derivative = populations.virtual, populations.virtual_derivative
        gamma, gamma_derivative = _gamma_and_derivative(state, state.coordinates_bohr)
        response_matrix = _response_matrix(occupied_pairs, virtual_pairs, gamma)
        response_derivative = _response_matrix_derivative(
            occupied_pairs,
            occupied_pair_derivative,
            virtual_pairs,
            virtual_pair_derivative,
            gamma,
            gamma_derivative,
        )

        return response_matrix, response_derivative

    def _diagonal(self, response_matrix, response_derivative):
        parent = self.parent
        energy_derivative = self.orbital_response.energies
        gap_derivative = (
            energy_derivative[:, :, parent.virtual_beta][:, :, None, :]
            - energy_derivative[:, :, parent.occupied_alpha][:, :, :, None]
        ).reshape((*energy_derivative.shape[:2], parent.size))
        full_diagonal = parent.diagonal_hartree + np.diag(response_matrix)
        full_diagonal_derivative = gap_derivative + np.diagonal(
            response_derivative, axis1=-2, axis2=-1
        )

        return full_diagonal, full_diagonal_derivative

    def _selected_derivative(self, response_matrix, response_derivative, full_diagonal, full_diagonal_derivative):
        policy, selected = self.policy, self.selected
        # Le configurazioni escluse sono quelle della selezione centrale;
        # anche la loro correzione perturbativa contribuisce alla derivata.
        primary = selected.parent_indices[: selected.primary_count]
        included = selected.parent_indices[selected.primary_count :]
        candidates = np.flatnonzero(
            (full_diagonal > policy.spectral_range_hartree)
            & (full_diagonal < policy.maximum_configuration_energy_hartree)
        )
        if policy.frozen_selection is not None:
            candidates = np.asarray(policy.frozen_selection.candidates, dtype=int)
        rejected = candidates[~np.isin(candidates, included)]
        primary_derivative = full_diagonal_derivative[:, :, primary].copy()
        if len(rejected):
            coupling = response_matrix[np.ix_(rejected, primary)]
            coupling_derivative = response_derivative[:, :, rejected][:, :, :, primary]
            denominator = full_diagonal[rejected, None] - full_diagonal[primary][None, :] + PERTURBATIVE_DENOMINATOR_REGULARIZER_HARTREE
            denominator_derivative = (
                full_diagonal_derivative[:, :, rejected, None]
                - full_diagonal_derivative[:, :, None, primary]
            )
            contribution_derivative = (
                2.0 * coupling[None, None, :, :] * coupling_derivative / denominator
                - coupling[None, None, :, :] ** 2
                * denominator_derivative
                / denominator**2
            )
            primary_derivative -= np.sum(contribution_derivative, axis=2)

        indices = selected.parent_indices
        matrix_derivative = response_derivative[:, :, indices][:, :, :, indices].copy()
        selected_diagonal_derivative = np.concatenate(
            (primary_derivative, full_diagonal_derivative[:, :, included]), axis=2
        )
        diagonal_indices = np.arange(selected.size)
        matrix_derivative[:, :, diagonal_indices, diagonal_indices] = selected_diagonal_derivative
        return matrix_derivative

    def _root_gradients(self, matrix_derivative):
        from .sf_tda_gradient import FrozenOrbitalSFTDAGradient
        result = self.result
        # La stazionarietà delle ampiezze elimina la loro derivata esplicita,
        # ma non la risposta orbitale e metrica già inclusa in dA/dR.
        root_gradients = np.einsum(
            "ri,...ij,rj->r...",
            result.amplitudes,
            matrix_derivative,
            result.amplitudes,
            optimize=True,
        )
        energies = result.excitation_energies_hartree
        gaps = np.abs(energies[:, None] - energies[None, :])
        np.fill_diagonal(gaps, np.inf)
        minimum_gap = np.min(gaps, axis=1) if len(energies) > 1 else np.asarray((np.inf,))
        return FrozenOrbitalSFTDAGradient(root_gradients, matrix_derivative, minimum_gap)
