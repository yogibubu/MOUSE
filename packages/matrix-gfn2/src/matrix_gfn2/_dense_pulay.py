"""Spazio di lavoro riutilizzabile per l'estrapolazione Pulay densa."""
from __future__ import annotations

import numpy as np


class DensePulayWorkspace:
    """Conserva i prodotti scalari della storia e limita gli array temporanei."""

    def __init__(self) -> None:
        self._errors: tuple[np.ndarray, ...] = ()
        self._gram: dict[tuple[int, int], float] = {}
        self._work: np.ndarray | None = None

    def extrapolate(self, focks, errors) -> np.ndarray:
        if len(focks) < 2:
            return focks[-1]
        count = len(focks)
        gram = np.empty((count, count))
        current = {}
        # I residui inseriti nella storia sono copie immutabili. Tenere un
        # riferimento agli array impedisce il riuso prematuro dei loro id.
        for i, left in enumerate(errors):
            for j, right in enumerate(errors):
                key = (id(left), id(right))
                value = self._gram.get(key)
                if value is None:
                    value = float(left @ right)
                gram[i, j] = value
                current[key] = value
        self._errors = tuple(errors)
        self._gram = current
        system = np.empty((count + 1, count + 1))
        system[:count, :count] = gram
        scale = max(float(np.max(np.abs(gram))), 1.0)
        system[:count, :count] += np.eye(count) * scale * 1.0e-12
        system[count, :count] = -1.0
        system[:count, count] = -1.0
        system[count, count] = 0.0
        rhs = np.zeros(count + 1)
        rhs[count] = -1.0
        try:
            coefficients = np.linalg.solve(system, rhs)[:count]
        except np.linalg.LinAlgError:
            return focks[-1]
        if (not np.all(np.isfinite(coefficients))
                or abs(float(np.sum(coefficients)) - 1.0) > 1.0e-8
                or np.max(np.abs(coefficients)) > 8.0
                or np.sum(np.abs(coefficients)) > 16.0):
            return focks[-1]
        # La somma in sequenza evita la pila temporanea di tutte le Fock pesate.
        result = np.zeros_like(focks[0])
        if self._work is None or self._work.shape != result.shape:
            self._work = np.empty_like(result)
        for coefficient, fock in zip(coefficients, focks, strict=True):
            np.multiply(fock, coefficient, out=self._work)
            np.add(result, self._work, out=result)
        return result
