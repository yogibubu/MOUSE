"""Mixed derivatives of the spin-flip Hamiltonian.

The selection fixes the configurations; the interaction parameters define
the electronic model. Both are separate from the Hessian solver.
Energies are in hartree and coordinates are in bohr."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._mixed_jet import MixedJet as Jet, contract, stack
from ._stda_mixed_matrix import lowdin_square_root
from .sf_tda import GRIMME_XTB_SF_STDA, grimme_stda_atomic_hardnesses


@dataclass(frozen=True)
class SpinFlipTransitionPopulations:
    """Populations for pairs of occupied alpha and virtual beta orbitals."""

    occupied_occupied: Jet
    virtual_virtual: Jet

    @classmethod
    def from_response(cls, state, orbital, parent):
        lowdin = lowdin_square_root(orbital.overlap) @ orbital.coefficients
        occupied, virtual = parent.occupied_alpha, parent.virtual_beta
        qij = stack([
            contract(
                "mi,mj->ij", lowdin[state.ao_atom == atom][:, occupied],
                lowdin[state.ao_atom == atom][:, occupied],
            ) for atom in range(len(state.atomic_numbers))
        ], axis=2)
        qab = stack([
            contract(
                "mi,mj->ij", lowdin[state.ao_atom == atom][:, virtual],
                lowdin[state.ao_atom == atom][:, virtual],
            ) for atom in range(len(state.atomic_numbers))
        ], axis=2)
        return cls(qij, qab)


class MixedSpinFlipHamiltonian:
    """Build values, first derivatives and mixed derivatives in one spin-flip space."""

    # This denominator term belongs to the perturbative model;
    # it is not a convergence threshold and does not change the configurations.
    downfolding_regularizer_hartree = 1e-10

    def __init__(self, state, selected, policy, orbital, direction):
        self.state = state
        self.selected = selected
        self.policy = policy
        self.orbital = orbital
        self.direction = direction

    def build(self):
        populations = SpinFlipTransitionPopulations.from_response(
            self.state, self.orbital, self.selected.parent,
        )
        gamma = self._screened_interaction()
        interaction = -contract(
            "ijA,AB,abB->iajb", populations.occupied_occupied, gamma,
            populations.virtual_virtual,
        ).reshape(self.selected.parent.size, self.selected.parent.size)
        ii, aa = self.selected.parent.configuration_orbitals()
        energies = self.orbital.energies
        diagonal = (
            energies[aa] - energies[ii]
            + interaction[np.arange(len(ii)), np.arange(len(ii))]
        )
        return self._select_and_downfold(interaction, diagonal)

    def _screened_interaction(self):
        hardness = grimme_stda_atomic_hardnesses()[self.state.atomic_numbers - 1]
        screened = GRIMME_XTB_SF_STDA.hardness_scale * 0.5 * (
            hardness[:, None] + hardness[None, :]
        )
        dimension = self.orbital.overlap.n
        coordinates = self.state.coordinates_bohr
        r = Jet(
            coordinates, np.eye(dimension).reshape(dimension, *coordinates.shape),
            self.direction,
        )
        distance2 = ((r[:, None, :] - r[None, :, :]) ** 2).sum(axis=2)
        diagonal_atom = np.arange(len(self.state.atomic_numbers))
        # Set the zero-distance term after taking the fractional power
        # to avoid singular derivatives of R^3 and retain atomic self-interaction.
        distance2[diagonal_atom, diagonal_atom] = 1.0
        exponent = GRIMME_XTB_SF_STDA.distance_exponent
        gamma = (distance2 ** (exponent / 2) + screened ** (-exponent)) ** (-1 / exponent)
        gamma[diagonal_atom, diagonal_atom] = np.diag(screened)
        return gamma

    def _select_and_downfold(self, interaction, diagonal):
        indices = self.selected.parent_indices
        count = self.selected.primary_count
        primary, included = indices[:count], indices[count:]
        candidates = np.flatnonzero(
            (diagonal.v > self.policy.spectral_range_hartree)
            & (diagonal.v < self.policy.maximum_configuration_energy_hartree)
        )
        # Use the saved configuration list. Selecting a new list at a displaced
        # geometry would change the Hamiltonian being differentiated.
        if self.policy.frozen_selection is not None:
            candidates = np.asarray(self.policy.frozen_selection.candidates, dtype=int)
        rejected = candidates[~np.isin(candidates, included)]
        primary_diagonal = diagonal[primary]
        if len(rejected):
            coupling = interaction[rejected[:, None], primary[None, :]]
            denominator = (
                diagonal[rejected, None] - diagonal[primary][None, :]
                + self.downfolding_regularizer_hartree
            )
            primary_diagonal = primary_diagonal - (coupling**2 / denominator).sum(axis=0)
        matrix = interaction[indices[:, None], indices[None, :]]
        for k in range(self.selected.size):
            matrix[k, k] = primary_diagonal[k] if k < len(primary) else diagonal[indices[k]]
        return matrix
