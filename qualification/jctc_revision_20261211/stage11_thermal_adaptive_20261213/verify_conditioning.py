"""Problemi generalizzati con spettro noto e condizionamento prescritto."""
from common import configure,STAGE,runtime_fingerprints
configure()
import json,numpy as np
from scipy.linalg import eigh
from matrix_gfn2._cpu_scc_predictor import DenseSCCPredictor
rng=np.random.default_rng(20261213);q,_=np.linalg.qr(rng.normal(size=(32,32)));rows=[]
energies=np.linspace(-1,1,32);energies[15:17]=[-1e-7,1e-7]
for condition in [1.,1e2,1e4,1e6,1e8,1e10]:
 eigenvalues=np.geomspace(1.,1/condition,32);root=(q*np.sqrt(eigenvalues))@q.T;s=(q*eigenvalues)@q.T;f=root@np.diag(energies)@root
 p=DenseSCCPredictor(s,occupied_orbitals=16);p.begin_cycle(None);prediction=p.predict(f)
 reset=p.begin_cycle(.002)
 e,c=eigh(f,s,driver='gvd',check_finite=False)
 residual=f@c-(s@c)*e
 normalized=float(np.linalg.norm(residual)/(np.linalg.norm(f)*np.linalg.norm(c)+np.linalg.norm(s@c)*np.max(abs(e))))
 spectral_error=float(np.max(abs(e-energies)))
 assert normalized<1e-12 and spectral_error<max(1e-10,64*np.finfo(float).eps*condition)
 if prediction is None:assert not p.active and (p.failure_reason or p.report()['predictor_handoff_reason']=='fp32_spectral_uncertainty')
 if p._density_noise>=.002:assert not p.active and (reset or p.used_cycles==0)
 rows.append({'condition':condition,'fp32_accepted_for_prediction':prediction is not None,'handoff':p.report(),'fp64_relative_residual':normalized,'fp64_spectrum_error':spectral_error})
p=DenseSCCPredictor(np.eye(4));p.used_cycles=3
resets=[p.begin_cycle(r)for r in [1.,1.1,1.2]]
assert resets==[False,False,True] and p.report()['predictor_handoff_reason']=='residual_stagnation'
assert any(r['handoff']['predictor_density_noise_indicator']>=.002 and r['handoff']['predictor_handoff_reason']=='fp32_spectral_uncertainty' for r in rows)
(STAGE/'conditioning_validation.json').write_text(json.dumps({'passed':True,'known_spectrum_cases':rows,'stagnation_handoff_verified':True,'executed_runtime':runtime_fingerprints()},indent=2)+'\n')
print('CONDITIONING_VALIDATED',[(r['condition'],r['handoff']['predictor_handoff_reason'])for r in rows],flush=True)
