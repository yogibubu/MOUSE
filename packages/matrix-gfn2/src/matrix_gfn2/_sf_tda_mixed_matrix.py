"""Derivate miste dell'Hamiltoniana spin-flip: popolazioni e spazio selezionato.

La politica di selezione fissa le configurazioni; i parametri del kernel
fissano il modello elettronico. Entrambi restano distinti dal risolutore
Hessiano. Le energie sono in hartree e le coordinate in bohr.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._mixed_jet import MixedJet as Jet, contract, stack
from ._stda_mixed_matrix import lowdin_square_root
from .sf_tda import GRIMME_XTB_SF_STDA, grimme_stda_atomic_hardnesses


@dataclass(frozen=True)
class SpinFlipTransitionPopulations:
    """Popolazioni per coppie di orbitali alpha occupati e beta virtuali."""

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
    """Assembla valore, derivate prime e miste nello stesso spazio spin-flip."""

    # Regolarizzazione del denominatore perturbativo già presente nel modello;
    # non è una tolleranza di convergenza né modifica la lista delle configurazioni.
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
        # Il termine a distanza nulla è assegnato dopo la potenza frazionaria:
        # evita derivate singolari di R^3 e conserva l'auto-interazione atomica.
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
        # La lista salvata prevale sulla selezione istantanea. Differenziare una
        # lista nuova lungo lo spostamento significherebbe cambiare Hamiltoniana.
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
