"""SCC prediction with an adaptive switch to double precision."""
from __future__ import annotations
import os
import sys
import numpy as np

class DenseSCCPredictor:
    """Keep prediction, convergence monitoring and final checks separate."""
    @staticmethod
    def available() -> bool:
        requested=os.environ.get('MATRIX_GFN2_CPU_SCC_PREDICTOR','auto')
        if requested not in {'auto','off'}:
            raise ValueError('MATRIX_GFN2_CPU_SCC_PREDICTOR must be auto or off')
        return requested=='auto' and sys.platform=='darwin' and os.uname().machine=='arm64'

    def __init__(self, overlap: np.ndarray, maximum_cycles: int=8, *,
                 occupied_orbitals: int | None=None, temperature_kelvin: float=300.):
        self._metric=np.asarray(overlap,dtype=np.float64)
        self._overlap=np.asarray(overlap,dtype=np.float32)
        self.maximum_cycles=maximum_cycles
        self.used_cycles=0;self.active=True;self._closed=False;self._history_reset=False
        self.failure_reason: str | None=None
        self._residuals=[];self._occupied=occupied_orbitals
        self._thermal=4*3.166808578545117e-6*temperature_kelvin
        self._density_noise=0.;self._spectral_noise=0.;self._gap=None
        self._handoff_reason=None

    def _close(self, reason):
        self._closed=True
        if self._handoff_reason is None:self._handoff_reason=reason

    def begin_cycle(self, previous_residual: float | None) -> bool:
        if previous_residual is not None:
            self._residuals.append(float(previous_residual))
            if previous_residual<=max(1e-3,self._density_noise):
                self._close('residual_reaches_fp32_handoff_region')
            elif (len(self._residuals)>=3 and self._residuals[-1]>=self._residuals[-2]
                    and self._residuals[-2]>=self._residuals[-3]):
                # Switch to double precision after two steps without a smaller residual,
                # rather than using all the allowed single-precision steps.
                self._close('residual_stagnation')
        if self.used_cycles>=self.maximum_cycles:self._close('maximum_predictor_cycles')
        self.active=not self._closed
        reset=self._closed and self.used_cycles>0 and not self._history_reset
        if reset:self._history_reset=True
        return reset

    def _observe_frontier(self,fock,values,vectors):
        occupied=self._occupied
        if occupied is None or not 0<occupied<len(values):return
        self._gap=float(values[occupied]-values[occupied-1])
        # Check the eigenvector residual in double precision.
        # Use it to choose precision; the final SCC checks are still required.
        columns=slice(max(0,occupied-2),min(len(values),occupied+2))
        c=vectors[:,columns];sc=self._metric@c
        residual=fock@c-sc*values[columns]
        noise=float(np.max(np.linalg.norm(residual,axis=0)/np.maximum(np.linalg.norm(sc,axis=0),np.finfo(float).tiny)))
        self._spectral_noise=max(self._spectral_noise,noise)
        self._density_noise=max(self._density_noise,2*noise/max(self._gap,self._thermal,np.finfo(float).tiny))

    def predict(self,fock: np.ndarray) -> tuple[np.ndarray,np.ndarray] | None:
        if not self.active:return None
        from scipy.linalg import eigh
        try:
            values,vectors=eigh(np.asarray(fock,dtype=np.float32),self._overlap,driver='gvd',check_finite=False)
            if not np.isfinite(values).all() or not np.isfinite(vectors).all():
                raise np.linalg.LinAlgError('non-finite FP32 predictor')
        except (ValueError,np.linalg.LinAlgError) as error:
            self.failure_reason=str(error);self._close('fp32_factorization_failure');self.active=False
            return None
        values=values.astype(np.float64);vectors=vectors.astype(np.float64)
        if self.used_cycles==0 or (self._residuals and self._residuals[-1]<1e-2):
            self._observe_frontier(fock,values,vectors)
        if self._density_noise >= 1e-3:
            # Do not pass a single-precision density to SCC if it is already less
            # accurate than the threshold for switching to double precision.
            self._close('fp32_spectral_uncertainty')
            self.active = False
            return None
        self.used_cycles+=1
        return values,vectors

    def report(self,*,certified: bool=False) -> dict:
        return {'requested':'cpu','actual':'cpu-lapack','precision':'fp32-predictor-then-fp64',
                'accepted_predictor':self.used_cycles>0,'predictor_cycles':self.used_cycles,
                'predictor_maximum_cycles':self.maximum_cycles,'predictor_history_reset':self._history_reset,
                'final_fp64_certified':certified,'predictor_failure_reason':self.failure_reason,
                'predictor_handoff_reason':self._handoff_reason,'predictor_spectral_noise_hartree':self._spectral_noise,
                'predictor_density_noise_indicator':self._density_noise,'predictor_frontier_gap_hartree':self._gap}
