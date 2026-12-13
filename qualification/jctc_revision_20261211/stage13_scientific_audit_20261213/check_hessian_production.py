"""Check analytic Hessians at four displacement sizes on the authorized host."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
STAGE=Path(__file__).resolve().parent
RUNTIME_STAGE=Path.home()/'mouse-review-response-20261211/stage11_thermal_adaptive_20261213'
sys.path.insert(0,str(RUNTIME_STAGE))
from common import configure,verify_host,runtime_fingerprints
configure()
ROOT=Path.home()/'MOUSE-xtb680-20261208'
import importlib.util, matrix_gfn2
matrix_gfn2.__path__.insert(0,str(Path.home()/"mouse-review-response-20261211/stage13_scientific_audit_20261213/production_scf_candidate"))
from threadpoolctl import threadpool_limits
thread_limit=threadpool_limits(2)
source_stage=Path.home()/'mouse-jctc-first-derivatives-20261211'
matrix_gfn2.__path__.insert(0,str(source_stage))
for name in ['stda','sf_tda_gradient','stda_hessian']:
    spec=importlib.util.spec_from_file_location('matrix_gfn2.'+name,source_stage/(name+'.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
(STAGE/'runtime.json').write_text(json.dumps(dict(host=verify_host(),runtime=runtime_fingerprints()),indent=2))
from matrix_gfn2 import GFN2Calculator
(STAGE/'scf_candidate_sha256.txt').write_text(hashlib.sha256(Path(sys.modules['matrix_gfn2.calculator'].__file__).read_bytes()).hexdigest())
from matrix_gfn2.stda import grimme_xtb_stda,closed_shell_stda_matrix_derivative
from matrix_gfn2.sf_tda import SFTDASelectionPolicy,grimme_xtb_sf_tda
from matrix_gfn2.sf_tda_gradient import _sf_tda_gradient_with_coefficient_response
OUT=Path(__file__).parent
X=np.array([[0.,0.,0.],[1.21,.02,.01],[-.59,.94,.03],[-.59,-.94,-.01]])
CASES=[('closed_full',1,30.,{}),('closed_selected',1,7.,{}),('closed_downfold',1,7.,{}),
       ('closed_embedding',1,7.,dict(point_charges_electron=[.1,-.1],point_charge_coordinates_angstrom=np.array([[2.,1.5,.5],[-1.8,-1.5,1.]]))),
       ('spin_flip',3,7.,{}),('closed_alpb_water',1,7.,dict(alpb_solvent='water')),
       ('closed_alpb_hexane',1,7.,dict(alpb_solvent='hexane')),
       ('spin_flip_alpb_water',3,7.,dict(alpb_solvent='water'))]
all_results=[]
for label,multiplicity,window,extra in CASES:
    checkpoint=OUT/(label+'_audit.json')
    if checkpoint.exists():
        all_results.append(json.loads(checkpoint.read_text()));continue
    calc=GFN2Calculator(['C','O','H','H'],multiplicity=multiplicity,temperature_kelvin=0.,
        scf_energy_tolerance_hartree=1e-13,scf_wavefunction_tolerance_electron=1e-12,
        scf_mixer_tolerance=1e-12,maximum_scf_iterations=500,**extra)
    policy=SFTDASelectionPolicy(spectral_range_ev=window)
    selection_reference=None
    def evaluate(coords):
        ground=calc.evaluate(coords,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False)
        state=ground.orbital_state
        excited=(grimme_xtb_stda(state,roots=20,spectral_range_ev=window,
            perturbative_threshold_hartree=(1e6 if label=='closed_downfold' else 1e-4),selection_reference=selection_reference) if multiplicity==1
            else grimme_xtb_sf_tda(state,roots=6,selection_policy=policy))
        return ground,state,excited
    ground,state,excited=evaluate(X)
    if multiplicity==1:
        from matrix_gfn2.stda import freeze_closed_shell_stda_selection
        selection_reference=freeze_closed_shell_stda_selection(state,excited,spectral_range_ev=window)
        excited=selection_reference
    else:
        from dataclasses import replace
        policy=replace(policy,frozen_selection=excited.selection_reference)
    if 'point_charges_electron' in extra:
        try:
            calc.closed_shell_stda_hessian(state,excited=excited,spectral_range_ev=window)
        except NotImplementedError as error:
            all_results.append(dict(case=label,status='unsupported_rejected',reason=str(error),passed=True))
            print(label,'unsupported embedding rejected',flush=True)
            continue
        raise AssertionError('unqualified embedding route was not rejected')
    start=time.perf_counter()
    operator=(calc.closed_shell_stda_hessian(state,excited=excited,root=0,spectral_range_ev=window)
        if multiplicity==1 else calc.sf_tda_hessian(state,excited=excited,root=0,selection_policy=policy))
    raw=operator.materialize(symmetrize=False)
    downfold_audit=None
    if label=='closed_downfold':
        expanded=grimme_xtb_stda(state,roots=20,spectral_range_ev=window,perturbative_threshold_hartree=0.)
        response=operator.molecular_response.first
        ds,_=calc.ground_state_derivative_matrices(state).validated(state)
        expanded_matrix=closed_shell_stda_matrix_derivative(state,expanded,ds,response.coefficient_derivative,
            response.orbital_energy_derivative,spectral_range_ev=window)
        count=excited.primary_count
        lowering=np.diag(expanded_matrix.matrix_hartree)[:count]-np.diag(operator.first_matrix.matrix_hartree)[:count]
        downfold_audit=dict(primary_count=count,excluded_nonzero_coupling_configurations=expanded.amplitudes.shape[1]-excited.amplitudes.shape[1],
            maximum_diagonal_lowering_hartree=float(max(abs(lowering))))
        assert downfold_audit['excluded_nonzero_coupling_configurations']>0 and downfold_audit['maximum_diagonal_lowering_hartree']>1e-8
    seconds=time.perf_counter()-start
    print(label,'Hessian',seconds,'reciprocity',np.max(abs(raw-raw.T)),flush=True)
    def gradient(coords):
        gr,st,ex=evaluate(coords)
        ds,_=calc.ground_state_derivative_matrices(st).validated(st)
        response=calc.ground_state_coupled_response(st)
        if multiplicity==1:
            matrix=closed_shell_stda_matrix_derivative(st,ex,ds,response.coefficient_derivative,
                response.orbital_energy_derivative,spectral_range_ev=window)
            energies,vectors=np.linalg.eigh(matrix.matrix_hartree)
            gap_gradient=np.einsum('i,abij,j->ab',vectors[:,0],matrix.derivative_hartree_per_bohr,vectors[:,0])
            signature=list(zip(ex.occupied_orbitals.tolist(),ex.virtual_orbitals.tolist()))
        else:
            result=_sf_tda_gradient_with_coefficient_response(st,ex,ds,response.fock_derivative,
                response.coefficient_derivative,selection_policy=policy)
            gap_gradient=result.root_gradients_hartree_per_bohr[0];signature=ex.amplitudes.shape[1]
        return gr.gradient_hartree_per_bohr+gap_gradient,signature
    finite=[]
    for k in range(2):
        direction=np.random.default_rng(2811+k).normal(size=X.shape);direction/=np.linalg.norm(direction)
        analytic=raw@direction.ravel()
        previous_difference=None
        for step in (.003,.0015,.00075,.000375):
            gp,sp=gradient(X+step/1.8897261254578281*direction)
            gm,sm=gradient(X-step/1.8897261254578281*direction)
            assert sp==sm,'finite difference crossed a selected-space boundary'
            item=dict(direction=k,step_bohr=step,maximum_error=float(max(abs((gp-gm).ravel()/(2*step)-analytic))))
            difference=(gp-gm).ravel()/(2*step)
            if previous_difference is not None:
                item['richardson_maximum_error']=float(max(abs((4*difference-previous_difference)/3-analytic)))
            previous_difference=difference
            finite.append(item);print(label,item,flush=True)
    translation=None
    if 'point_charges_electron' not in extra:
        translation=float(max(np.linalg.norm(raw@np.tile(axis,4)) for axis in np.eye(3)))
    reuse_error=float(max(abs(operator.matvec(direction)-raw@direction.ravel())))
    result=dict(selection_policy='Parent, primary, secondary and rejected spaces frozen at the central geometry.',case=label,window_ev=window,multiplicity=multiplicity,scf_energy_tolerance_hartree=1e-13,scf_wavefunction_tolerance_electron=1e-12,
        root_energy_hartree=float(excited.excitation_energies_hartree[0]),
        selected_configurations=excited.amplitudes.shape[1],
        primary_count=getattr(excited,'primary_count',getattr(getattr(operator,'selected',None),'primary_count',None)),
        reciprocity_max=float(np.max(abs(raw-raw.T))),translation_action_norm=translation,
        full_analytic_hessian_seconds=seconds,finite_difference=finite,analytic_diagnostics=operator.diagnostics,
        frozen_reference_reuse_error=reuse_error,downfold_audit=downfold_audit,
        passed=bool(np.max(abs(raw-raw.T))<2e-7 and max(v['maximum_error'] for v in finite)<2e-5 and reuse_error<2e-8))
    checkpoint.write_text(json.dumps(result,indent=2)+"\n")
    all_results.append(result)
    np.savez_compressed(OUT/(label+'.npz'),coordinates_angstrom=X,hessian_raw=raw)
    (OUT/'molecular.json').write_text(json.dumps(dict(cases=all_results,passed=all(v['passed'] for v in all_results)),indent=2)+'\n')
