"""Shared numerical kernels and compute-backend selection for MATRIX.

Gli oggetti pubblici vengono importati solo quando richiesti. Una chiamata
al diagonalizzatore non deve caricare anche tutti i solutori opzionali.
"""
from importlib import import_module as _import_module

# La tabella conserva anche gli alias storici e la posizione dei simboli.
_EXPORTS = {
    'ALLOWED_FINITE_DIFFERENCE_STENCILS': ('finite_difference', 'ALLOWED_FINITE_DIFFERENCE_STENCILS'),
    'AdaptiveRankCertificate': ('linear_algebra', 'AdaptiveRankCertificate'),
    'COMPUTE_BACKEND_SCHEMA': ('compute', 'COMPUTE_BACKEND_SCHEMA'),
    'ComputeBackend': ('compute', 'ComputeBackend'),
    'DEFAULT_FINITE_DIFFERENCE_STENCIL': ('finite_difference', 'DEFAULT_FINITE_DIFFERENCE_STENCIL'),
    'DEFAULT_GPU_MIN_BATCH': ('compute', 'DEFAULT_GPU_MIN_BATCH'),
    'DEFAULT_NATIVE_MIN_WORK': ('native', 'DEFAULT_NATIVE_MIN_WORK'),
    'DiagonalizerBackend': ('diagonalizer', 'DiagonalizerBackend'),
    'EighResult': ('diagonalizer', 'EighResult'),
    'IterativeEigenResult': ('iterative_eigensolver', 'IterativeEigenResult'),
    'NATIVE_BACKEND_SCHEMA': ('native', 'NATIVE_BACKEND_SCHEMA'),
    'NativeBackend': ('native', 'NativeBackend'),
    'RankRevealingRowSelection': ('rank_revealing', 'RankRevealingRowSelection'),
    'ScalarFiniteDifferenceResult': ('finite_difference', 'ScalarFiniteDifferenceResult'),
    'SingularSpectrum': ('linear_algebra', 'SingularSpectrum'),
    'TaylorDerivativeFit': ('finite_difference', 'TaylorDerivativeFit'),
    'TrustRegionLMStep': ('trust_region', 'TrustRegionLMStep'),
    'adaptive_singular_spectrum': ('linear_algebra', 'adaptive_singular_spectrum'),
    'available_compute_backends': ('compute', 'available_compute_backends'),
    'available_diagonalizer_backends': ('diagonalizer', 'available_diagonalizer_backends'),
    'best_diagonalizer_backend': ('diagonalizer', 'best_diagonalizer_backend'),
    'compute_backend_report': ('compute', 'compute_backend_report'),
    'coreml_compute_unit': ('compute', 'coreml_compute_unit'),
    'diaglib_available': ('iterative_eigensolver', 'diaglib_available'),
    'diagonalize_hermitian': ('diagonalizer', 'diagonalize_hermitian'),
    'eigh_arrays': ('diagonalizer', 'eigh_arrays'),
    'eigvalsh_array': ('diagonalizer', 'eigvalsh_array'),
    'fit_taylor_derivatives': ('finite_difference', 'fit_taylor_derivatives'),
    'gpu_validation_enabled': ('compute', 'gpu_validation_enabled'),
    'iterative_eigensolver_backends': ('iterative_eigensolver', 'iterative_eigensolver_backends'),
    'neural_engine_validation_enabled': ('compute', 'neural_engine_validation_enabled'),
    'normalize_finite_difference_stencil': ('finite_difference', 'normalize_finite_difference_stencil'),
    'normalized_matrix_condition': ('linear_algebra', 'normalized_matrix_condition'),
    'numerical_matrix_rank': ('linear_algebra', 'numerical_matrix_rank'),
    'resolve_compute_backend': ('compute', 'resolve_compute_backend'),
    'resolve_native_backend': ('native', 'resolve_native_backend'),
    'resolve_neural_inference_backend': ('compute', 'resolve_neural_inference_backend'),
    'scalar_finite_difference': ('finite_difference', 'scalar_finite_difference'),
    'select_rank_revealing_rows': ('rank_revealing', 'select_rank_revealing_rows'),
    'singular_spectrum': ('linear_algebra', 'singular_spectrum'),
    'solve_symmetric_matrix_free': ('iterative_eigensolver', 'solve_symmetric_matrix_free'),
    'spectrum_rank': ('linear_algebra', 'spectrum_rank'),
    'svd_trust_region_lm_step': ('trust_region', 'svd_trust_region_lm_step'),
}

__all__ = [
    'TrustRegionLMStep',
    'svd_trust_region_lm_step',
    'COMPUTE_BACKEND_SCHEMA',
    'DEFAULT_GPU_MIN_BATCH',
    'DEFAULT_NATIVE_MIN_WORK',
    'ComputeBackend',
    'DiagonalizerBackend',
    'EighResult',
    'IterativeEigenResult',
    'NATIVE_BACKEND_SCHEMA',
    'NativeBackend',
    'RankRevealingRowSelection',
    'AdaptiveRankCertificate',
    'SingularSpectrum',
    'TaylorDerivativeFit',
    'ScalarFiniteDifferenceResult',
    'ALLOWED_FINITE_DIFFERENCE_STENCILS',
    'DEFAULT_FINITE_DIFFERENCE_STENCIL',
    'available_compute_backends',
    'adaptive_singular_spectrum',
    'available_diagonalizer_backends',
    'best_diagonalizer_backend',
    'compute_backend_report',
    'coreml_compute_unit',
    'diagonalize_hermitian',
    'diaglib_available',
    'eigh_arrays',
    'eigvalsh_array',
    'iterative_eigensolver_backends',
    'gpu_validation_enabled',
    'fit_taylor_derivatives',
    'normalize_finite_difference_stencil',
    'scalar_finite_difference',
    'neural_engine_validation_enabled',
    'resolve_compute_backend',
    'resolve_neural_inference_backend',
    'resolve_native_backend',
    'normalized_matrix_condition',
    'numerical_matrix_rank',
    'select_rank_revealing_rows',
    'singular_spectrum',
    'solve_symmetric_matrix_free',
    'spectrum_rank',
]


def __getattr__(name):
    """Carica il modulo proprietario al primo accesso e conserva l'oggetto."""
    try:
        module, symbol = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(_import_module('.' + module, __name__), symbol)
    globals()[name] = value
    return value


def __dir__():
    # Gli strumenti di introspezione vedono l'API anche prima del caricamento.
    return sorted(set(globals()) | set(_EXPORTS))
