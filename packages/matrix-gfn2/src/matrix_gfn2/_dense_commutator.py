"""SCC stationarity residual for real symmetric matrices."""
from __future__ import annotations
import numpy as np

class DenseCommutatorWorkspace:
    """Reuse two arrays and (FPS)^T = SPF to halve the matrix products."""
    def __init__(self, overlap: np.ndarray):
        self.overlap = overlap
        self._product = np.empty_like(overlap)
        self._work = np.empty_like(overlap)

    def evaluate(self, fock: np.ndarray, density: np.ndarray) -> np.ndarray:
        # F, P and S are symmetric in real-valued SCC calculations. Transposing
        # saves two matrix products and preserves the original residual
        # within double-precision rounding.
        np.matmul(fock, density, out=self._product)
        np.matmul(self._product, self.overlap, out=self._work)
        np.subtract(self._work, self._work.T, out=self._product)
        return self._product
