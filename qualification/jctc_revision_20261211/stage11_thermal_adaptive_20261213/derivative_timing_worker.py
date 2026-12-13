"""Tempi di gradiente e azione hessiana: include la costruzione della risposta."""
import time
START=time.perf_counter()
from common import configure,verify_host,STAGE,read_xyz,digest
configure()
import argparse,importlib.util,json,sys
from pathlib import Path
from dataclasses import replace
p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--threads',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args()
import numpy as np
import matrix_gfn2
from threadpoolctl import threadpool_limits,threadpool_info
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.sf_tda import SFTDASelectionPolicy,grimme_xtb_sf_tda
stage=Path.home()/'mouse-jctc-first-derivatives-20261211';matrix_gfn2.__path__.insert(0,str(stage))
def load(name):
 spec=importlib.util.spec_from_file_location('matrix_gfn2.'+name,stage/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
stda=load('stda');sf=load('sf_tda_gradient');hess=load('stda_hessian')
kind,name,solvent=a.case.split(':');solvent=None if solvent=='vacuum' else solvent
atoms,x=read_xyz(STAGE/'inputs'/f'{name}.xyz')
with threadpool_limits(a.threads):
 c=GFN2Calculator(atoms,multiplicity=3 if kind=='sf' else 1,temperature_kelvin=0.,scf_energy_tolerance_hartree=1e-13,scf_wavefunction_tolerance_electron=1e-12,scf_mixer_tolerance=1e-12,maximum_scf_iterations=500,alpb_solvent=solvent)
 t=time.perf_counter();g=c.evaluate(x,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False);s=g.orbital_state
 if kind=='sf':policy=SFTDASelectionPolicy();ex=grimme_xtb_sf_tda(s,roots=3,selection_policy=policy);policy=replace(policy,frozen_selection=ex.selection_reference)
 else:ex=stda.grimme_xtb_stda(s,roots=3);ex=stda.freeze_closed_shell_stda_selection(s,ex,spectral_range_ev=7.)
 ds,_=c.ground_state_derivative_matrices(s).validated(s);response=c.ground_state_coupled_response(s)
 if kind=='sf':d=sf._sf_tda_gradient_with_coefficient_response(s,ex,ds,response.fock_derivative,response.coefficient_derivative,selection_policy=policy);gradient=g.gradient_hartree_per_bohr+d.root_gradients_hartree_per_bohr[0]
 else:d=stda.closed_shell_stda_matrix_derivative(s,ex,ds,response.coefficient_derivative,response.orbital_energy_derivative);gradient=g.gradient_hartree_per_bohr+np.einsum('i,abij,j->ab',ex.amplitudes[0],d.derivative_hartree_per_bohr,ex.amplitudes[0])
 gradient_seconds=time.perf_counter()-t
 v=np.random.default_rng(2811).normal(size=x.shape);v/=np.linalg.norm(v)
 t=time.perf_counter()
 if kind=='sf':op=hess.MolecularSFTDAHessian(c,s,excited=ex,selection_policy=policy)
 else:op=hess.MolecularSTDAHessian(c,s,excited=ex)
 hv=op.matvec(v);hvp_seconds=time.perf_counter()-t
 pools=threadpool_info()
 if any(q['num_threads']!=a.threads for q in pools):raise RuntimeError('Limite dei thread non rispettato')
 result={'host':verify_host(),'case':a.case,'threads':a.threads,'input_sha256':digest(STAGE/'inputs'/f'{name}.xyz'),'threadpools':pools,'ground_plus_excited_gradient_seconds':gradient_seconds,'hvp_setup_and_first_action_seconds':hvp_seconds,'total_inprocess_seconds':time.perf_counter()-START,'energy_hartree':float(g.energy_hartree+ex.excitation_energies_hartree[0]),'gradient':gradient.tolist(),'hessian_action':hv.tolist()}
 Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(a.case,a.threads,gradient_seconds,hvp_seconds,flush=True)
