"""Parametri numerici comuni all'assemblaggio TDA e alle sue derivate."""
from dataclasses import dataclass
from .sf_tda import HARTREE_TO_EV

PERTURBATIVE_DENOMINATOR_REGULARIZER_HARTREE = 1e-10

@dataclass(frozen=True)
class STDAResponseParameters:
    """Costanti del modello preesistente, rese esplicite senza modificarle.

    Le soglie sulle occupazioni distinguono orbitali pieni e vuoti. Non sono
    tolleranze del risolutore. Il piccolo termine nel denominatore conserva la
    regolarizzazione già impiegata nel downfolding di energia e gradiente.
    """

    occupied_threshold: float = 1.99
    virtual_threshold: float = 0.01
    window_exchange_fraction: float = 0.5
    window_exchange_weight: float = 0.8
    constant_shift_ev: float = 0.5
    diagonal_shift_scale_ev: float = 0.1
    downfolding_regularizer_hartree: float = PERTURBATIVE_DENOMINATOR_REGULARIZER_HARTREE

    def orbital_window_hartree(self, spectral_range_ev: float) -> float:
        return (
            2 * (1 + self.window_exchange_weight * self.window_exchange_fraction)
            * spectral_range_ev / HARTREE_TO_EV
        )


