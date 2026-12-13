"""Un riferimento indipendente per geometria, accuratezza e politica di precisione."""
from common import configure,STAGE,read_xyz,runtime_fingerprints,digest
configure()
import argparse,json,os,time,numpy as np
from matrix_gfn2.interface import Calculator
from scipy.linalg import eigvalsh
p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('policy');p.add_argument('accuracy',type=float);args=p.parse_args()
os.environ['MATRIX_GFN2_CPU_SCC_PREDICTOR']=args.policy
atoms,x=read_xyz(STAGE/'stress_inputs'/(args.case+'.xyz'));z=[{'H':1,'C':6,'N':7,'O':8}[a]for a in atoms]
c=Calculator('GFN2-xTB',z,x*1.8897261254578281);c.set('bond-orders',False);c.set('retain-orbitals',True);c.set('accuracy',args.accuracy);c.set('max-iter',500)
t=time.perf_counter();r=c.singlepoint();state=r.get('orbital-state');occ=state.alpha_occupations+state.beta_occupations
occupied=int(round(state.electron_count/2));spectrum=eigvalsh(state.overlap,check_finite=False)
density=(state.coefficients*occ)@state.coefficients.T
out=STAGE/'stress_records';out.mkdir(exist_ok=True);name=f'{args.case}_{args.policy}_{args.accuracy:g}'
np.savez_compressed(out/(name+'.npz'),density=density,occupations=occ)
report={'case':args.case,'policy':args.policy,'accuracy':args.accuracy,'converged':r._result.converged,'energy':r.get('energy'),'gradient':r.get('gradient').tolist(),'charges':r.get('charges').tolist(),'iterations':r.get('iterations'),'gap_hartree':float(state.orbital_energies_hartree[occupied]-state.orbital_energies_hartree[occupied-1]),'minimum_overlap_eigenvalue':float(spectrum[0]),'overlap_condition':float(spectrum[-1]/spectrum[0]),'precision_report':c._calculator.last_accelerator_report,'seconds_diagnostic_only':time.perf_counter()-t,'input_sha256':digest(STAGE/'stress_inputs'/(args.case+'.xyz')),'executed_runtime':runtime_fingerprints()}
(out/(name+'.json')).write_text(json.dumps(report,indent=2)+'\n');print(name,'PASS',r.get('iterations'),'GAP',report['gap_hartree'],flush=True)
