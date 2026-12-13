"""Residuo di stazionarietà SCC per matrici reali simmetriche."""
from __future__ import annotations
import numpy as np

class DenseCommutatorWorkspace:
    """Riusa due matrici e sfrutta (FPS)^T = SPF per dimezzare i prodotti."""
    def __init__(self, overlap: np.ndarray):
        self.overlap = overlap
        self._product = np.empty_like(overlap)
        self._work = np.empty_like(overlap)

    def evaluate(self, fock: np.ndarray, density: np.ndarray) -> np.ndarray:
        # F, P e S sono simmetriche nel problema SCC reale. Il trasposto
        # evita due prodotti densi; il residuo originale resta invariato
        # al livello dell'arrotondamento in doppia precisione.
        np.matmul(fock, density, out=self._product)
        np.matmul(self._product, self.overlap, out=self._work)
        np.subtract(self._work, self._work.T, out=self._product)
        return self._product
