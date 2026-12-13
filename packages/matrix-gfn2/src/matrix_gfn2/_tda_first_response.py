"""Response data and populations shared by TDA first derivatives.

The leading derivative axes are (atom, Cartesian component). Coordinates
are in bohr, energies in hartree, and energy derivatives in hartree/bohr.
Orbital response is supplied by the calling routine; this class does not
replace relaxed response with frozen orbitals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OrbitalFirstResponse:
    """Derivatives of overlap, orbital coefficients and orbital energies."""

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
        # The Pulay term comes from the generalized eigenvalue equation.
        # The supplied Fock derivative must already include the electronic response.
        c = state.coefficients
        de = np.einsum("pi,...pq,qi->...i", c, fock, c, optimize=True)
        de -= np.einsum(
            "pi,...pq,qi,i->...i", c, overlap, c,
            state.orbital_energies_hartree, optimize=True,
        )
        return cls(overlap, coefficients, de)


@dataclass(frozen=True)
class LowdinFirstResponse:
    """Orthogonalized coefficients and their response, including both terms."""

    coefficients: np.ndarray
    derivative: np.ndarray

    @classmethod
    def from_orbitals(cls, state, response):
        # Reuse the checked Frechet derivative instead of differentiating
        # individual overlap eigenvectors when eigenvalues are degenerate.
        from .sf_tda_gradient import _square_root_frechet_derivatives

        root, derivative_root = _square_root_frechet_derivatives(state.overlap, response.overlap)
        lowdin = root @ state.coefficients
        derivative = np.einsum(
            "...pq,qr->...pr", derivative_root, state.coefficients, optimize=True,
        )
        derivative += np.einsum("pq,...qr->...pr", root, response.coefficients, optimize=True)
        return cls(lowdin, derivative)

    def same_orbital_populations(self, state, orbitals):
        """Return populations (atom, p, q) and derivatives (R, atom, p, q)."""
        from .sf_tda_gradient import _pair_populations

        return _pair_populations(self.coefficients, state.ao_atom, orbitals, self.derivative)

    def transition_populations(self, state, occupied, virtual):
        """Populations for the supplied list of occupied-virtual orbital pairs."""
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
    """Three population blocks with the atom index on the last axis."""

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
    """Occupied-alpha and virtual-beta blocks, with atoms before orbital indices."""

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
