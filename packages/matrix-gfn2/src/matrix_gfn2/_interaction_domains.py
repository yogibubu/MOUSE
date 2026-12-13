"""Molecular interaction regions with long-range electrostatics retained."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class MolecularPairDomain:
    """A search sphere containing every pair in a finite molecule.

    The bounding-box diagonal is an upper bound on the molecular diameter.
    A small margin keeps boundary pairs despite rounding. This search radius
    does not introduce an electrostatic cutoff."""
    cutoff_bohr: float

    @classmethod
    def from_coordinates(cls, coordinates, *, minimum_bohr=64.0):
        xyz = np.asarray(coordinates, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError('Coordinate molecolari non valide')
        if not np.isfinite(minimum_bohr) or minimum_bohr <= 0.:
            raise ValueError('Raggio minimo non valido')
        bound = float(np.linalg.norm(np.ptp(xyz, axis=0)))
        return cls(max(float(minimum_bohr), bound+max(1e-8, bound*1e-12)))
