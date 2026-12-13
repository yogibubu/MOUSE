"""Avvio SCC in FP32, seguito esclusivamente da certificazione in FP64."""
from __future__ import annotations

import os
import sys
import numpy as np


class DenseSCCPredictor:
    """Gestisce precisione iniziale, transizione e tracciabilità del solutore."""

    @staticmethod
    def available() -> bool:
        requested = os.environ.get("MATRIX_GFN2_CPU_SCC_PREDICTOR", "auto")
        if requested not in {"auto", "off"}:
            raise ValueError("MATRIX_GFN2_CPU_SCC_PREDICTOR must be auto or off")
        # Il percorso automatico è qualificato per LAPACK su Apple Silicon.
        return (requested == "auto" and sys.platform == "darwin"
                and os.uname().machine == "arm64")

    def __init__(self, overlap: np.ndarray, maximum_cycles: int = 8):
        self._overlap = np.asarray(overlap, dtype=np.float32)
        self.maximum_cycles = maximum_cycles
        self.used_cycles = 0
        self.active = True
        self._closed = False
        self._history_reset = False
        self.failure_reason: str | None = None

    def begin_cycle(self, previous_residual: float | None) -> bool:
        if (self.used_cycles >= self.maximum_cycles
                or (previous_residual is not None and previous_residual < 1e-3)):
            self._closed = True
        self.active = not self._closed
        reset = self._closed and self.used_cycles > 0 and not self._history_reset
        if reset:
            # I residui FP32 non devono limitare la successiva rifinitura.
            self._history_reset = True
        return reset

    def predict(self, fock: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.active:
            return None
        from scipy.linalg import eigh
        try:
            values, vectors = eigh(
                np.asarray(fock, dtype=np.float32), self._overlap,
                driver="gvd", check_finite=False,
            )
            if not np.isfinite(values).all() or not np.isfinite(vectors).all():
                raise np.linalg.LinAlgError("non-finite FP32 predictor")
        except (ValueError, np.linalg.LinAlgError) as error:
            # La fattorizzazione FP32 può fallire per un overlap mal
            # condizionato: in tal caso resta disponibile il solutore FP64.
            self.failure_reason = str(error)
            self.active = False
            self._closed = True
            return None
        self.used_cycles += 1
        return values.astype(np.float64), vectors.astype(np.float64)

    def report(self, *, certified: bool = False) -> dict:
        return {
            "requested": "cpu", "actual": "cpu-lapack",
            "precision": "fp32-predictor-then-fp64",
            "accepted_predictor": self.used_cycles > 0,
            "predictor_cycles": self.used_cycles,
            "predictor_maximum_cycles": self.maximum_cycles,
            "predictor_history_reset": self._history_reset,
            "final_fp64_certified": certified,
            "predictor_failure_reason": self.failure_reason,
        }
