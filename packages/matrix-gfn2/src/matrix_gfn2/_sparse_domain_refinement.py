"""Certificazione adattiva del dominio di algebra sparsa."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .locality import LocalityPolicy

def sparse_projector_tolerance(requested_tolerance: float, mixer_tolerance: float) -> float:
    """La precisione del proiettore deve sostenere il criterio SCF richiesto.

    La sola stazionarietà delle cariche non elimina un difetto fisso di
    idempotenza: con SCF stretto esso limita la precisione delle forze.
    """
    return max(1.0e-13, min(requested_tolerance, 0.1 * mixer_tolerance))

def sparse_overlap_tolerance(purification_tolerance: float, mixer_tolerance: float) -> float:
    """Mantiene l'errore di ortogonalizzazione sotto quello elettronico richiesto.

    Un residuo fisso dell'overlap può dominare le derivate quando si stringe
    il criterio SCF. Il margine di due ordini rende coerenti i due controlli;
    il limite inferiore evita richieste inferiori alla precisione utilizzabile.
    """
    return max(1.0e-13, min(1.0e-8, 0.01 * purification_tolerance, 0.01 * mixer_tolerance))

@dataclass(frozen=True)
class SparseDomainAttempt:
    cutoff_bohr: float
    pairs: int
    fill_fraction: float
    certified: bool
    diagnostic: str = ""

class CertifiedSparseDomain:
    """Allarga il dominio quando la proiezione locale impedisce SP2.

    La soglia richiesta non viene rilassata. Si conserva l'algebra sparsa,
    fino al dominio completo se necessario e compatibile con la memoria.
    """
    def __init__(self, calculator, *, memory_budget_bytes: int):
        self.calculator = calculator
        self.memory_budget_bytes = int(memory_budget_bytes)
        self.attempts: list[SparseDomainAttempt] = []

    @staticmethod
    def _domain_failure(error: Exception) -> bool:
        text = str(error).lower()
        return "sparse" in text and any(token in text for token in (
            "did not certify", "became non-finite", "inverse square root",
        ))

    def evaluate(self, coordinates, *, domains=None, **options):
        calculator = self.calculator
        calculator._last_sparse_routing["effective_purification_tolerance"] = sparse_projector_tolerance(
            calculator.solver_policy.purification_tolerance, calculator.scf_mixer_tolerance,
        )
        # La diagonale del parallelepipedo è un limite superiore al diametro:
        # raggiungerla include ogni coppia senza costruire distanze N x N.
        complete_radius = float(np.linalg.norm(np.ptp(coordinates, axis=0))) + 1.0
        radius = max(20.0, float(getattr(calculator, "_sparse_certified_cutoff_bohr", 20.0)))
        limit = max(radius, complete_radius)
        while True:
            policy = LocalityPolicy(
                interaction_cutoff_bohr=radius, buffer_hops=1,
                truncation_threshold=calculator.solver_policy.sparse_truncation_threshold,
            )
            current = domains if domains is not None and radius == 20.0 else calculator._localized_domains(
                coordinates, calculator._basis_template.spherical_atom, policy,
            )
            pair_count = len(current.allowed_pairs)
            # Stima conservativa coerente con il controllo di memoria del router.
            estimated_bytes = 1024 * pair_count + 768 * 1024**2
            if estimated_bytes > self.memory_budget_bytes:
                raise MemoryError("certified sparse-domain refinement exceeds the memory budget")
            try:
                result = calculator._single_point_sparse(
                    coordinates, domains=current, locality_policy=policy, **options,
                )
            except (RuntimeError, FloatingPointError) as error:
                if not self._domain_failure(error):
                    raise
                self.attempts.append(SparseDomainAttempt(radius, pair_count, current.fill_fraction, False, str(error)))
                if radius >= limit:
                    raise
                # Una proiezione a raggio fisso non conserva necessariamente
                # lo spettro in [0,1] durante il polinomio SP2. Si aggiungono
                # le coppie mancanti, anziché accettare o smorzare quel risultato.
                radius = min(limit, 2.0 * radius)
                domains = None
                continue
            self.attempts.append(SparseDomainAttempt(radius, pair_count, current.fill_fraction, bool(result.converged)))
            calculator._sparse_certified_cutoff_bohr = radius
            calculator._last_sparse_routing["domain_refinement"] = [vars(attempt) for attempt in self.attempts]
            calculator._last_sparse_routing["certified_cutoff_bohr"] = radius
            return result
