"""Assemblaggio a oggetti della derivata prima TDA a guscio chiuso.

Spazio orbitale, popolazioni, contributi all'interazione e selezione delle
configurazioni hanno responsabilità distinte. Le firme pubbliche restano in
stda.py; le equazioni e l'ordine delle contrazioni sono quelli preesistenti.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .sf_tda import HARTREE_TO_EV, grimme_stda_atomic_hardnesses
from ._tda_first_response import OrbitalFirstResponse, ClosedShellFirstPopulations
from ._tda_response_parameters import STDAResponseParameters


@dataclass(frozen=True)
class ClosedShellFirstDerivativeSpace:
    """Rettangolo parentale e mappa della selezione accettata."""
    occupied: np.ndarray
    virtual: np.ndarray
    configuration_occupied: np.ndarray
    configuration_virtual: np.ndarray
    lookup: dict
    selected: np.ndarray

    @classmethod
    def from_reference(cls, state, result, spectral_range_ev, parameters):
        occupation = state.alpha_occupations + state.beta_occupations
        occupied_all = np.flatnonzero(occupation > parameters.occupied_threshold)
        virtual_all = np.flatnonzero(occupation < parameters.virtual_threshold)
        energies = np.asarray(state.orbital_energies_hartree)
        half_width = parameters.orbital_window_hartree(float(spectral_range_ev))
        occupied = occupied_all[
            energies[occupied_all] > np.min(energies[virtual_all]) - half_width
        ]
        virtual = virtual_all[
            energies[virtual_all] < np.max(energies[occupied_all]) + half_width
        ]
        if result.selection is not None:
            occupied = np.asarray(result.selection.occupied, dtype=int)
            virtual = np.asarray(result.selection.virtual, dtype=int)
            if not np.all(np.isin(occupied, occupied_all)) or not np.all(np.isin(virtual, virtual_all)):
                raise ValueError("frozen sTDA orbitals changed occupation")
        configuration_occupied = np.repeat(occupied, len(virtual))
        configuration_virtual = np.tile(virtual, len(occupied))
        lookup = {
            (int(i), int(a)): index
            for index, (i, a) in enumerate(
                zip(configuration_occupied, configuration_virtual, strict=True)
            )
        }
        try:
            selected = np.asarray(
                [
                    lookup[(int(i), int(a))]
                    for i, a in zip(
                        result.occupied_orbitals, result.virtual_orbitals, strict=True
                    )
                ],
                dtype=np.int64,
            )
        except KeyError as error:
            raise ValueError("closed-shell sTDA result does not match its orbital window") from error

        return cls(occupied, virtual, configuration_occupied, configuration_virtual, lookup, selected)


class ClosedShellTDAFirstDerivative:
    """Costruisce A e dA/dR, mantenendo selezione e correzione diagonale coerenti."""

    def __init__(self, state, result, overlap_derivative, coefficient_derivative,
                 orbital_energy_derivative, *, spectral_range_ev=7.0,
                 maximum_configuration_energy_ev=None):
        self.state, self.result = state, result
        self.spectral_range_ev = spectral_range_ev
        self.maximum_configuration_energy_ev = maximum_configuration_energy_ev
        self.parameters = STDAResponseParameters()
        self.orbital_response = OrbitalFirstResponse.closed_shell(
            state, overlap_derivative, coefficient_derivative, orbital_energy_derivative,
        )
        self.space = ClosedShellFirstDerivativeSpace.from_reference(
            state, result, spectral_range_ev, self.parameters,
        )

    def build(self):
        populations = ClosedShellFirstPopulations.from_response(self.state, self.orbital_response, self.space)
        response, response_derivative, gamma_k, dgamma_k = self._interaction(populations)
        diagonal, diagonal_derivative, shift_model = self._diagonal(populations, response, response_derivative, gamma_k, dgamma_k)
        return self._selected_matrix(response, response_derivative, diagonal, diagonal_derivative, shift_model)

    def _interaction(self, populations):
        # Ogni interazione contiene le due risposte delle popolazioni e quella
        # esplicita della distanza; nessuno dei tre termini è congelato.
        from .stda import _screened_kernel_with_derivative
        state = self.state
        expected = (len(state.atomic_numbers), 3, state.nao, state.nao)
        qia, dqia = populations.occupied_virtual, populations.occupied_virtual_derivative
        qij, dqij = populations.occupied_occupied, populations.occupied_occupied_derivative
        qab, dqab = populations.virtual_virtual, populations.virtual_virtual_derivative
        hardness = grimme_stda_atomic_hardnesses()[state.atomic_numbers - 1]
        average = 0.5 * (hardness[:, None] + hardness[None, :])
        gamma_j, dgamma_j = _screened_kernel_with_derivative(
            state.coordinates_bohr, 0.5 * average, 4.0
        )
        gamma_k, dgamma_k = _screened_kernel_with_derivative(
            state.coordinates_bohr, average, 2.0
        )
        exchange = 2.0 * np.einsum("xA,AB,yB->xy", qia, gamma_k, qia, optimize=True)
        dexchange = 2.0 * (
            np.einsum("...xA,AB,yB->...xy", dqia, gamma_k, qia, optimize=True)
            + np.einsum("xA,...AB,yB->...xy", qia, dgamma_k, qia, optimize=True)
            + np.einsum("xA,AB,...yB->...xy", qia, gamma_k, dqia, optimize=True)
        )
        coulomb_tensor = np.einsum(
            "ijA,AB,abB->iajb", qij, gamma_j, qab, optimize=True
        )
        coulomb = coulomb_tensor.reshape(exchange.shape)
        dcoulomb = (
            np.einsum("...ijA,AB,abB->...iajb", dqij, gamma_j, qab, optimize=True)
            + np.einsum("ijA,...AB,abB->...iajb", qij, dgamma_j, qab, optimize=True)
            + np.einsum("ijA,AB,...abB->...iajb", qij, gamma_j, dqab, optimize=True)
        ).reshape((*expected[:2], *exchange.shape))
        response = exchange - coulomb
        response_derivative = dexchange - dcoulomb
        return response, response_derivative, gamma_k, dgamma_k

    def _diagonal(self, populations, response, response_derivative, gamma_k, dgamma_k):
        result = self.result
        selected = self.space.selected
        configuration_occupied = self.space.configuration_occupied
        configuration_virtual = self.space.configuration_virtual
        energies = np.asarray(self.state.orbital_energies_hartree)
        de = self.orbital_response.energies
        qia, dqia = populations.occupied_virtual, populations.occupied_virtual_derivative
        # Lo shift costante ha derivata nulla. Gli shift dipendenti dalle
        # popolazioni conservano invece tutti i termini della regola della catena.
        gaps = energies[configuration_virtual] - energies[configuration_occupied]
        gap_derivative = (
            de[:, :, configuration_virtual] - de[:, :, configuration_occupied]
        )
        exchange_diagonal = np.einsum(
            "xA,AB,xB->x", qia, gamma_k, qia, optimize=True
        )
        dexchange_diagonal = (
            np.einsum("...xA,AB,xB->...x", dqia, gamma_k, qia, optimize=True)
            + np.einsum("xA,...AB,xB->...x", qia, dgamma_k, qia, optimize=True)
            + np.einsum("xA,AB,...xB->...x", qia, gamma_k, dqia, optimize=True)
        )
        shift_max = self.parameters.constant_shift_ev / HARTREE_TO_EV
        shift_width = self.parameters.diagonal_shift_scale_ev / HARTREE_TO_EV
        shift_model = result.selection.shift_model if result.selection is not None else "grimme_diagonal"
        if shift_model not in {"grimme_diagonal", "subspace_average", "constant", "none"}:
            raise ValueError("unknown closed-shell TDA shift model")
        if shift_model == "subspace_average":
            if len(selected) != len(configuration_occupied) or result.primary_count != len(selected) or result.selection.rejected_pairs:
                raise ValueError("the average shift requires a complete rectangle without diagonal downfolding")
            exchange_diagonal = np.full_like(exchange_diagonal, np.mean(exchange_diagonal))
            dexchange_diagonal = np.broadcast_to(
                np.mean(dexchange_diagonal, axis=-1, keepdims=True), dexchange_diagonal.shape
            )
        ratio = exchange_diagonal / shift_width
        shift = shift_max / (1.0 + ratio**4)
        shift_derivative = (
            -4.0
            * shift_max
            * ratio**3
            / (shift_width * (1.0 + ratio**4) ** 2)
            * dexchange_diagonal
        )
        if shift_model == "none":
            shift = np.zeros_like(shift)
            shift_derivative = np.zeros_like(shift_derivative)
        elif shift_model == "constant":
            shift = np.full_like(shift, shift_max)
            shift_derivative = np.zeros_like(shift_derivative)
        diagonal = gaps + np.diag(response) + shift
        diagonal_derivative = gap_derivative + np.diagonal(
            response_derivative, axis1=-2, axis2=-1
        ) + shift_derivative

        return diagonal, diagonal_derivative, shift_model

    def _selected_matrix(self, response, response_derivative, diagonal, diagonal_derivative, shift_model):
        from .stda import ClosedShellSTDASelection, ClosedShellSTDAMatrixDerivative
        result = self.result
        occupied, virtual = self.space.occupied, self.space.virtual
        selected, lookup = self.space.selected, self.space.lookup
        configuration_occupied = self.space.configuration_occupied
        configuration_virtual = self.space.configuration_virtual
        spectral_range_ev = self.spectral_range_ev
        maximum_configuration_energy_ev = self.maximum_configuration_energy_ev
        # Il downfolding è parte dell'energia: si differenziano sia gli
        # accoppiamenti sia i denominatori nello spazio escluso fissato.
        primary = selected[: result.primary_count]
        included = selected[result.primary_count :]
        threshold = float(spectral_range_ev) / HARTREE_TO_EV
        maximum = (
            float("inf")
            if maximum_configuration_energy_ev is None
            else float(maximum_configuration_energy_ev) / HARTREE_TO_EV
        )
        candidates = np.flatnonzero((diagonal > threshold) & (diagonal < maximum))
        rejected = candidates[~np.isin(candidates, included)]
        if result.selection is not None:
            rejected = np.asarray([lookup[pair] for pair in result.selection.rejected_pairs], dtype=int)
        selection = ClosedShellSTDASelection(tuple(map(int, occupied)), tuple(map(int, virtual)),
            tuple((int(configuration_occupied[k]), int(configuration_virtual[k])) for k in rejected),
            shift_model=shift_model)
        if result.selection is not None:
            selection = result.selection
        primary_diagonal = diagonal[primary].copy()
        primary_derivative = diagonal_derivative[:, :, primary].copy()
        if len(rejected):
            coupling = response[np.ix_(rejected, primary)]
            coupling_derivative = response_derivative[:, :, rejected][
                :, :, :, primary
            ]
            denominator = diagonal[rejected, None] - diagonal[primary][None, :] + self.parameters.downfolding_regularizer_hartree
            denominator_derivative = (
                diagonal_derivative[:, :, rejected, None]
                - diagonal_derivative[:, :, None, primary]
            )
            lowering = coupling**2 / denominator
            lowering_derivative = (
                2.0 * coupling[None, None] * coupling_derivative / denominator
                - coupling[None, None] ** 2
                * denominator_derivative
                / denominator**2
            )
            primary_diagonal -= np.sum(lowering, axis=0)
            primary_derivative -= np.sum(lowering_derivative, axis=2)

        matrix = response[np.ix_(selected, selected)].copy()
        derivative = response_derivative[:, :, selected][:, :, :, selected].copy()
        selected_diagonal = np.concatenate((primary_diagonal, diagonal[included]))
        selected_derivative = np.concatenate(
            (primary_derivative, diagonal_derivative[:, :, included]), axis=2
        )
        indices = np.arange(len(selected))
        matrix[indices, indices] = selected_diagonal
        derivative[:, :, indices, indices] = selected_derivative
        return ClosedShellSTDAMatrixDerivative(matrix, derivative, selection=selection)
