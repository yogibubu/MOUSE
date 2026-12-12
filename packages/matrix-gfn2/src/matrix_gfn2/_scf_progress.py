"""Controllo del passo SCC tramite il residuo usato per la convergenza."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SCFResidualProgress:
    current: float
    previous: float | None
    moment_criterion: bool

    @property
    def oscillating(self) -> bool:
        return self.previous is not None and self.current > 1.05 * self.previous

    def damping(self, previous_damping: float, cycle: int, *,
                certified: bool, restart: bool) -> float:
        if certified or (restart and not self.oscillating):
            return 1.0
        if cycle < 3:
            return 0.5
        if self.previous is not None and self.current < self.previous:
            # Un passo completo è ammesso solo nella regione già contrattiva.
            # Restano attivi il controllo energetico e le soglie SCC originali.
            if (self.moment_criterion and self.current < 1.0e-2
                    and self.current < 0.7 * self.previous):
                return 1.0
            return min(0.9, 1.35 * previous_damping)
        if self.previous is not None:
            return max(0.1, 0.6 * previous_damping)
        return previous_damping
