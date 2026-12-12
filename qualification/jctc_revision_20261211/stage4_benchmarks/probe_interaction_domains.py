"""Confronta contributi ATM e dominio elettrostatico prima di modificare il codice."""
from common import configure,STAGE,read_xyz,verify_host
configure()
import json,os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MATRIX_GFN2_NATIVE_THREADS']:os.environ[key]='2'
import numpy as np
import matrix_gfn2.calculator as module
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.dispersion import d4_two_body,atm_three_body_energy_gradient_dense,atm_three_body_energy_gradient_sparse,SparseD4Result
from matrix_gfn2.gradients import d4_coordination_number_jacobian
from threadpoolctl import threadpool_limits
out=STAGE/'interaction_domain_probe';out.mkdir(exist_ok=True)
with threadpool_limits(2):
 atoms,x=read_xyz(STAGE/'inputs/glycine_04.xyz');c=GFN2Calculator(atoms,temperature_kelvin=0.,scf_energy_tolerance_hartree=1e-12,scf_wavefunction_tolerance_electron=1e-12,scf_mixer_tolerance=1e-12,maximum_scf_iterations=1000)
 result=c.evaluate(x,compute_cm5=False,compute_bond_orders=False);coords=x*module.ANGSTROM_TO_BOHR;nat=len(atoms)
 cn=module._d4_coordination(c.atomic_numbers,coords,module._covalent_radii(),c._electronegativities)
 d4=d4_two_body(coords,np.zeros(nat),cn,c._d4_models,c._d4_parameters)
 jac=d4_coordination_number_jacobian(c.atomic_numbers,coords,module._covalent_radii(),c._electronegativities)
 full=atm_three_body_energy_gradient_dense(coords,d4,jac)
 rows,cols=np.tril_indices(nat,k=-1);der=d4.c6_coordination_derivative
 packed=SparseD4Result(0.,d4.charge_derivative_hartree,d4.coordination_derivative_hartree,rows,cols,d4.c6[rows,cols],d4.c8[rows,cols],der[rows,cols,rows],der[rows,cols,cols],0.)
 truncated=atm_three_body_energy_gradient_sparse(coords,packed,cutoff_bohr=25.)
 truncated_gradient=truncated.explicit_gradient_hartree_per_bohr+np.einsum('a,axk->xk',truncated.coordination_derivative_hartree,jac)
 report={'host':verify_host(),'case':'glycine_04','full_minus_cutoff25_atm_energy':full.energy_hartree-truncated.energy_hartree,'gradient_difference_inf':float(np.max(abs(full.explicit_gradient_hartree_per_bohr-truncated_gradient)))}
 (out/'atm_tail.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
 original=module.prepare_anisotropic_geometry_sparse
 def complete_geometry(coords,parameters,*,cutoff_bohr):
  cutoff=max(cutoff_bohr,float(np.linalg.norm(np.ptp(coords,axis=0)))+1.)
  return original(coords,parameters,cutoff_bohr=cutoff)
 module.prepare_anisotropic_geometry_sparse=complete_geometry
 for name in ['glycine_16','glycine_64']:
  atoms,x=read_xyz(STAGE/'inputs'/(name+'.xyz'));c=GFN2Calculator(atoms,temperature_kelvin=0.,scf_energy_tolerance_hartree=1e-12,scf_wavefunction_tolerance_electron=1e-12,scf_mixer_tolerance=1e-12,maximum_scf_iterations=1000)
  r=c.evaluate(x,compute_cm5=False,compute_bond_orders=False)
  if not r.converged:raise RuntimeError('SCF non convergente')
  report={'host':verify_host(),'case':name,'full_aes_energy':r.energy_hartree,'gradient':r.gradient_hartree_per_bohr.tolist()}
  (out/(name+'.json')).write_text(json.dumps(report,indent=2)+'\n');print('FULL_AES',name,r.energy_hartree,flush=True)
