"""Assemblaggio delle derivate miste dell'Hamiltoniana sTDA a guscio chiuso.

La selezione delle configurazioni resta quella della geometria di riferimento.
Le classi separano indici orbitali, parametri del modello e contrazioni delle
popolazioni di transizione. Le quantità energetiche interne sono in hartree;
le coordinate e le loro derivate sono espresse in bohr.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._mixed_jet import MixedJet as Jet, contract, stack
from .sf_tda import HARTREE_TO_EV, grimme_stda_atomic_hardnesses


from ._tda_response_parameters import STDAResponseParameters


@dataclass(frozen=True)
class ClosedShellConfigurationSpace:
    """Indici dello spazio orbitale e delle configurazioni effettivamente usate."""

    occupied: np.ndarray
    virtual: np.ndarray
    occupied_pairs: np.ndarray
    virtual_pairs: np.ndarray
    selected: np.ndarray
    pair_indices: dict[tuple[int, int], int]

    @classmethod
    def from_reference(cls, state, result, spectral_range_ev, parameters):
        occupation = state.alpha_occupations + state.beta_occupations
        occupied_all = np.flatnonzero(occupation > parameters.occupied_threshold)
        virtual_all = np.flatnonzero(occupation < parameters.virtual_threshold)
        width = parameters.orbital_window_hartree(spectral_range_ev)
        occupied = occupied_all[
            state.orbital_energies_hartree[occupied_all]
            > min(state.orbital_energies_hartree[virtual_all]) - width
        ]
        virtual = virtual_all[
            state.orbital_energies_hartree[virtual_all]
            < max(state.orbital_energies_hartree[occupied_all]) + width
        ]
        # Una selezione salvata prevale sulla finestra: cambiarla durante la
        # differenziazione introdurrebbe discontinuità non presenti nel modello.
        if result.selection is not None:
            occupied = np.asarray(result.selection.occupied, dtype=int)
            virtual = np.asarray(result.selection.virtual, dtype=int)
        ii = np.repeat(occupied, len(virtual))
        aa = np.tile(virtual, len(occupied))
        lookup = {(int(i), int(a)): k for k, (i, a) in enumerate(zip(ii, aa))}
        selected = np.array([
            lookup[(int(i), int(a))]
            for i, a in zip(result.occupied_orbitals, result.virtual_orbitals)
        ])
        return cls(occupied, virtual, ii, aa, selected, lookup)


def lowdin_square_root(overlap):
    """Radice dell'overlap e derivate ottenute dall'equazione di Sylvester."""
    values, vectors = np.linalg.eigh(overlap.v)
    if min(values) <= 0:
        raise ValueError("positive overlap required for analytic Lowdin response")
    roots = np.sqrt(values)
    denominator = roots[:, None] + roots[None, :]

    def solve(rhs):
        return vectors @ ((vectors.T @ rhs @ vectors) / denominator) @ vectors.T

    root = (vectors * roots) @ vectors.T
    first = np.stack([solve(x) for x in overlap.a])
    tangent = solve(overlap.b)
    # La derivata mista include entrambi gli ordini del prodotto matriciale.
    mixed = np.stack([
        solve(x - first[k] @ tangent - tangent @ first[k])
        for k, x in enumerate(overlap.ab)
    ])
    return Jet(root, first, tangent, mixed)


@dataclass(frozen=True)
class LowdinTransitionPopulations:
    """Popolazioni atomiche per coppie occupato-virtuale e coppie omogenee."""

    occupied_virtual: Jet
    occupied_occupied: Jet
    virtual_virtual: Jet

    @classmethod
    def from_response(cls, state, response, space):
        lowdin = lowdin_square_root(response.overlap) @ response.coefficients
        ii, aa = space.occupied_pairs, space.virtual_pairs
        qia = stack([
            contract(
                "mi,mi->i", lowdin[state.ao_atom == atom][:, ii],
                lowdin[state.ao_atom == atom][:, aa],
            )
            for atom in range(len(state.atomic_numbers))
        ], axis=1)
        qij = stack([
            contract(
                "mi,mj->ij", lowdin[state.ao_atom == atom][:, space.occupied],
                lowdin[state.ao_atom == atom][:, space.occupied],
            )
            for atom in range(len(state.atomic_numbers))
        ], axis=2)
        qab = stack([
            contract(
                "mi,mj->ij", lowdin[state.ao_atom == atom][:, space.virtual],
                lowdin[state.ao_atom == atom][:, space.virtual],
            )
            for atom in range(len(state.atomic_numbers))
        ], axis=2)
        return cls(qia, qij, qab)


class MixedSTDAHamiltonian:
    """Costruisce la matrice differenziata o la sua contrazione con una radice.

    Le due vie usano identiche popolazioni, interazioni e correzioni del
    modello. La contrazione anticipata evita il tensore quadrato nello spazio
    delle configurazioni quando il chiamante certifica un rettangolo completo
    con shift costante o nullo e senza configurazioni escluse accoppiate.
    """

    def __init__(self, state, result, response, spectral_range_ev,
                 maximum_configuration_energy_ev, *, parameters=None):
        self.state = state
        self.result = result
        self.response = response
        self.spectral_range_ev = spectral_range_ev
        self.maximum_configuration_energy_ev = maximum_configuration_energy_ev
        self.parameters = parameters if parameters is not None else STDAResponseParameters()
        self.space = ClosedShellConfigurationSpace.from_reference(
            state, result, spectral_range_ev, self.parameters,
        )

    def build(self, *, root_amplitude=None):
        populations = LowdinTransitionPopulations.from_response(
            self.state, self.response, self.space,
        )
        gamma_j, gamma_k = self._screened_interactions()
        if root_amplitude is not None:
            return self._contract_root(populations, gamma_j, gamma_k, root_amplitude)
        return self._selected_matrix(populations, gamma_j, gamma_k)

    def _screened_interactions(self):
        hardness = grimme_stda_atomic_hardnesses()[self.state.atomic_numbers - 1]
        average = 0.5 * (hardness[:, None] + hardness[None, :])
        # Il tangente cartesiano è esplicito: ricavarlo dall'overlap perderebbe
        # la componente di traslazione, che appartiene al suo spazio nullo.
        coordinates = self.state.coordinates_bohr
        dimension = self.response.overlap.n
        r = Jet(
            coordinates, np.eye(dimension).reshape(dimension, *coordinates.shape),
            self.response.coordinate_direction,
        )
        distance2 = ((r[:, None, :] - r[None, :, :]) ** 2).sum(axis=2)
        gamma_j = (distance2**2 + (0.5 * average) ** -4) ** -0.25
        gamma_k = (distance2 + average**-2) ** -0.5
        return gamma_j, gamma_k

    def _contract_root(self, populations, gamma_j, gamma_k, root_amplitude):
        space = self.space
        amplitude = np.zeros(len(space.occupied_pairs))
        amplitude[space.selected] = root_amplitude
        grid = amplitude.reshape(len(space.occupied), len(space.virtual))
        transition = contract("x,xA->A", amplitude, populations.occupied_virtual)
        exchange = 2 * contract("A,AB,B->", transition, gamma_k, transition)
        left = contract("ia,ijA->ajA", grid, populations.occupied_occupied)
        pair = contract("ajA,jb->abA", left, grid)
        coulomb = contract("abA,AB,abB->", pair, gamma_j, populations.virtual_virtual)
        shift = (
            self.parameters.constant_shift_ev / HARTREE_TO_EV
            if self.result.selection.shift_model == "constant" else 0.0
        )
        energies = self.response.energies
        diagonal = contract(
            "x,x->", amplitude**2,
            energies[space.virtual_pairs] - energies[space.occupied_pairs] + shift,
        )
        return diagonal + exchange - coulomb

    def _diagonal_shift(self, populations, gamma_k):
        qia = populations.occupied_virtual
        ratio = contract("xA,AB,xB->x", qia, gamma_k, qia) / (
            self.parameters.diagonal_shift_scale_ev / HARTREE_TO_EV
        )
        selection = self.result.selection
        model = selection.shift_model if selection is not None else "grimme_diagonal"
        if model == "subspace_average":
            ratio = ratio.sum() / len(self.space.occupied_pairs)
        elif model not in {"grimme_diagonal", "constant", "none"}:
            raise ValueError("unknown closed-shell TDA shift model")
        shift = (self.parameters.constant_shift_ev / HARTREE_TO_EV) / (1 + ratio**4)
        if model == "none":
            return 0.0
        if model == "constant":
            return self.parameters.constant_shift_ev / HARTREE_TO_EV
        return shift

    def _selected_matrix(self, populations, gamma_j, gamma_k):
        space = self.space
        count = len(space.occupied_pairs)
        exchange = 2 * contract(
            "xA,AB,yB->xy", populations.occupied_virtual, gamma_k,
            populations.occupied_virtual,
        )
        coulomb = contract(
            "ijA,AB,abB->iajb", populations.occupied_occupied, gamma_j,
            populations.virtual_virtual,
        ).reshape(count, count)
        interaction = exchange - coulomb
        energies = self.response.energies
        diagonal = (
            energies[space.virtual_pairs] - energies[space.occupied_pairs]
            + interaction[np.arange(count), np.arange(count)]
            + self._diagonal_shift(populations, gamma_k)
        )
        primary_count = self.result.primary_count
        primary = space.selected[:primary_count]
        included = space.selected[primary_count:]
        upper = (
            np.inf if self.maximum_configuration_energy_ev is None
            else self.maximum_configuration_energy_ev / HARTREE_TO_EV
        )
        candidates = np.flatnonzero(
            (diagonal.v > self.spectral_range_ev / HARTREE_TO_EV) & (diagonal.v < upper)
        )
        rejected = candidates[~np.isin(candidates, included)]
        # Anche lo spazio escluso deve essere quello della selezione salvata.
        # La sua correzione va differenziata insieme al resto dell'Hamiltoniana.
        if self.result.selection is not None:
            rejected = np.asarray([
                space.pair_indices[pair] for pair in self.result.selection.rejected_pairs
            ], dtype=int)
        diagonal_primary = diagonal[primary]
        if len(rejected):
            coupling = interaction[rejected[:, None], primary[None, :]]
            denominator = (
                diagonal[rejected, None] - diagonal[primary][None, :]
                + self.parameters.downfolding_regularizer_hartree
            )
            diagonal_primary = diagonal_primary - (coupling**2 / denominator).sum(axis=0)
        matrix = interaction[space.selected[:, None], space.selected[None, :]]
        for k in range(len(space.selected)):
            matrix[k, k] = diagonal_primary[k] if k < len(primary) else diagonal[space.selected[k]]
        return matrix
