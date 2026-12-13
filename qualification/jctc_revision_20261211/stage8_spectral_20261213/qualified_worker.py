"""Una replica in processo nuovo: avvio, primo SCC e riuso sono tutti conservati."""
import time
PROCESS_START=time.perf_counter()
import argparse,json,os,resource
from common import configure,verify_host,read_xyz,digest,STAGE
configure()
p=argparse.ArgumentParser();p.add_argument('backend');p.add_argument('geometry');p.add_argument('--threads',type=int,required=True);p.add_argument('--repeats',type=int,default=5);p.add_argument('--output',required=True);a=p.parse_args()
import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits,threadpool_info
if a.backend=='MOUSE':
 from matrix_gfn2.interface import Calculator
else:
 from tblite.interface import Calculator
symbols,x=read_xyz(a.geometry);lookup={'H':1,'C':6,'N':7,'O':8,'F':9,'P':15,'S':16,'Mg':12,'Cl':17};z=np.array([lookup[s] for s in symbols],dtype=np.int32)
# Entrambi i programmi ricevono le stesse geometrie, temperatura e accuratezza.
with threadpool_limits(a.threads):
 pools=threadpool_info()
 if any(q['num_threads']!=a.threads for q in pools):raise RuntimeError('Limite dei thread non rispettato')
 imported=time.perf_counter();calc=Calculator('GFN2-xTB',z,x*1.8897261254578281)
 calc.set('verbosity',0);calc.set('accuracy',1.);
 # L'interfaccia tblite usa k_B T in hartree, non la temperatura in kelvin.
 if a.backend!='MOUSE':
  calc.set('temperature',300.*3.166808578545117e-6)
  calc.add(str(STAGE/'energy_gradient_only.toml'))
 if a.backend=='MOUSE':calc.set('bond-orders',False)
 constructed=time.perf_counter();result=calc.singlepoint();first_done=time.perf_counter()
 if a.backend=='MOUSE' and not result._result.converged:raise RuntimeError('SCC MOUSE non convergente')
 first_report=(calc._calculator.last_accelerator_report if a.backend=='MOUSE' else None)
 if first_report and first_report.get('precision')=='fp32-predictor-then-fp64' and not first_report.get('final_fp64_certified'):raise RuntimeError('Stato finale non certificato in FP64')
 first={'energy':float(result.get('energy')),'gradient':np.asarray(result.get('gradient')).tolist()}
 samples=[];values=[]
 for i in range(a.repeats):
  point=x.copy();point[:,2]+=1e-5*(i+1)*np.sin(np.arange(len(x)))
  t=time.perf_counter();calc.update(positions=point*1.8897261254578281);result=calc.singlepoint(result)
  if a.backend=='MOUSE' and not result._result.converged:raise RuntimeError('SCC MOUSE non convergente nel riuso')
  samples.append(time.perf_counter()-t)
  values.append({'energy':float(result.get('energy')),'gradient':np.asarray(result.get('gradient')).tolist()})
 record={'host':verify_host(),'backend':a.backend,'geometry':a.geometry,'input_sha256':digest(a.geometry),'atoms':len(z),'threads':a.threads,'threadpools':pools,'postprocessing_profile':'energy-gradient-only; bond orders and molecular multipoles disabled','postprocessing_config_sha256':digest(STAGE/'energy_gradient_only.toml'),'cpu_scc_predictor_setting':os.environ.get('MATRIX_GFN2_CPU_SCC_PREDICTOR','auto'),'cpu_scc_predictor_first_report':first_report,'accuracy':1.,'all_scf_converged':True,'real_space_profile':'complete finite-molecule AES; ATM 25 bohr; D4 pairs 50 bohr','temperature_kelvin':300.,'temperature_argument':{'value':300. if a.backend=='MOUSE' else 300.*3.166808578545117e-6,'unit':'kelvin (constructor default)' if a.backend=='MOUSE' else 'hartree'},'import_setup_seconds':imported-PROCESS_START,'construction_seconds':constructed-imported,'first_scc_seconds':first_done-constructed,'cold_inprocess_total_seconds':first_done-PROCESS_START,'warm_update_seconds':samples,'first':first,'warm_values':values,'rss_native':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 from pathlib import Path
 Path(a.output).write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({k:v for k,v in record.items() if k not in ('first','warm_values','threadpools')}),flush=True)
