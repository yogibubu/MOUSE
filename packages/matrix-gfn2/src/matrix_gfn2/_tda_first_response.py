"""Dati di risposta e popolazioni comuni alle derivate prime TDA.

Gli assi iniziali delle derivate sono (atomo, componente cartesiana).
Le coordinate sono in bohr; le energie e le derivate energetiche sono
rispettivamente in hartree e hartree/bohr. La risposta orbitale è fornita dal
chiamante: questa classe non sostituisce una risposta rilassata con una congelata.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OrbitalFirstResponse:
    """Derivate dell'overlap, dei coefficienti e delle energie orbitali."""

    overlap: np.ndarray
    coefficients: np.ndarray
    energies: np.ndarray

    @classmethod
    def closed_shell(cls, state, overlap, coefficients, energies):
        ds = np.asarray(overlap, dtype=float)
        dc = np.asarray(coefficients, dtype=float)
        de = np.asarray(energies, dtype=float)
        expected = (len(state.atomic_numbers), 3, state.nao, state.nao)
        if ds.shape != expected or dc.shape != (*expected[:2], state.nao, state.nmo):
            raise ValueError("closed-shell sTDA orbital derivatives have incompatible shapes")
        if de.shape != (*expected[:2], state.nmo):
            raise ValueError("closed-shell sTDA energy derivatives have incompatible shapes")
        return cls(ds, dc, de)

    @classmethod
    def spin_flip(cls, state, overlap, fock, coefficients):
        # Il termine di Pulay deriva dal problema agli autovalori generalizzato.
        # Fock deve già contenere la risposta elettronica richiesta dal chiamante.
        c = state.coefficients
        de = np.einsum("pi,...pq,qi->...i", c, fock, c, optimize=True)
        de -= np.einsum(
            "pi,...pq,qi,i->...i", c, overlap, c,
            state.orbital_energies_hartree, optimize=True,
        )
        return cls(overlap, coefficients, de)


@dataclass(frozen=True)
class LowdinFirstResponse:
    """Coefficienti ortogonalizzati e loro risposta, con entrambi i termini."""

    coefficients: np.ndarray
    derivative: np.ndarray

    @classmethod
    def from_orbitals(cls, state, response):
        # Si riusa il kernel di Frechet già verificato, senza differenziare
        # separatamente gli autovettori dell'overlap in presenza di degenerazioni.
        from .sf_tda_gradient import _square_root_frechet_derivatives

        root, derivative_root = _square_root_frechet_derivatives(state.overlap, response.overlap)
        lowdin = root @ state.coefficients
        derivative = np.einsum(
            "...pq,qr->...pr", derivative_root, state.coefficients, optimize=True,
        )
        derivative += np.einsum("pq,...qr->...pr", root, response.coefficients, optimize=True)
        return cls(lowdin, derivative)

    def same_orbital_populations(self, state, orbitals):
        """Restituisce popolazioni (atomo, p, q) e derivate (R, atomo, p, q)."""
        from .sf_tda_gradient import _pair_populations

        return _pair_populations(self.coefficients, state.ao_atom, orbitals, self.derivative)

    def transition_populations(self, state, occupied, virtual):
        """Popolazioni per la lista esplicita di coppie occupato--virtuale."""
        atoms = len(state.atomic_numbers)
        values = np.empty((len(occupied), atoms), dtype=float)
        derivatives = np.empty((*self.derivative.shape[:2], len(occupied), atoms), dtype=float)
        for atom in range(atoms):
            mask = state.ao_atom == atom
            left = self.coefficients[mask][:, occupied]
            right = self.coefficients[mask][:, virtual]
            dleft = self.derivative[:, :, mask][:, :, :, occupied]
            dright = self.derivative[:, :, mask][:, :, :, virtual]
            values[:, atom] = np.sum(left * right, axis=0)
            derivatives[:, :, :, atom] = (
                np.einsum("...mi,mi->...i", dleft, right, optimize=True)
                + np.einsum("mi,...mi->...i", left, dright, optimize=True)
            )
        return values, derivatives


@dataclass(frozen=True)
class ClosedShellFirstPopulations:
    """Tre blocchi di popolazioni e derivate con l'atomo sull'ultimo asse."""

    occupied_virtual: np.ndarray
    occupied_virtual_derivative: np.ndarray
    occupied_occupied: np.ndarray
    occupied_occupied_derivative: np.ndarray
    virtual_virtual: np.ndarray
    virtual_virtual_derivative: np.ndarray

    @classmethod
    def from_response(cls, state, response, space):
        lowdin = LowdinFirstResponse.from_orbitals(state, response)
        qia, dqia = lowdin.transition_populations(state, space.configuration_occupied, space.configuration_virtual)
        qij, dqij = lowdin.same_orbital_populations(state, space.occupied)
        qab, dqab = lowdin.same_orbital_populations(state, space.virtual)
        return cls(qia, dqia, np.moveaxis(qij, 0, -1), np.moveaxis(dqij, 2, -1),
                   np.moveaxis(qab, 0, -1), np.moveaxis(dqab, 2, -1))


@dataclass(frozen=True)
class SpinFlipFirstPopulations:
    """Blocchi alpha occupati e beta virtuali, con l'atomo prima degli orbitali."""

    occupied: np.ndarray
    occupied_derivative: np.ndarray
    virtual: np.ndarray
    virtual_derivative: np.ndarray

    @classmethod
    def from_response(cls, state, response, parent):
        lowdin = LowdinFirstResponse.from_orbitals(state, response)
        qij, dqij = lowdin.same_orbital_populations(state, parent.occupied_alpha)
        qab, dqab = lowdin.same_orbital_populations(state, parent.virtual_beta)
        return cls(qij, dqij, qab, dqab)
