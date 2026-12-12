"""Localizza le differenze di energia confrontando prima densità e operatore."""
from common import configure, verify_host, STAGE, read_xyz
configure()
import os,json,time
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MATRIX_GFN2_NATIVE_THREADS']:
    os.environ[key]='2'
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_gfn2.interface import Calculator as Mouse
from tblite.interface import Calculator as TBLite
out=STAGE/'tblite_field_audit';out.mkdir(exist_ok=True)
for name in ['glycine_04','glycine_16']:
    dest=out/(name+'.json')
    if dest.exists():continue
    atoms,x=read_xyz(STAGE/'inputs'/(name+'.xyz'));z=np.array([{'H':1,'C':6,'N':7,'O':8}[a]for a in atoms],dtype=np.int32)
    with threadpool_limits(2):
        c=Mouse('GFN2-xTB',z,x*1.8897261254578281,temperature_kelvin=0.);c.set('retain-orbitals',True);c.set('bond-orders',False);c.set('accuracy',1e-6)
        a=c.singlepoint();st=a._result.orbital_state
        t=TBLite('GFN2-xTB',z,x*1.8897261254578281);t.set('verbosity',0);t.set('save-integrals',1);t.set('temperature',0.);t.set('accuracy',1e-6);b=t.singlepoint()
        arrays={key:np.asarray(b.get(key))for key in ['overlap-matrix','hamiltonian-matrix','density-matrix','orbital-coefficients','orbital-energies','charges','energies']}
        S=arrays['overlap-matrix'];C=arrays['orbital-coefficients'];eps=arrays['orbital-energies']
        if C.ndim==3:C=C[:,:,0]
        if eps.ndim==2:eps=eps[:,0]
        f=S@C@np.diag(eps)@C.T@S
        P=arrays['density-matrix'];P=P[:,:,0]if P.ndim==3 else P
        report={'host':verify_host(),'case':name,'mouse_energy':float(a.get('energy')),'tblite_energy':float(b.get('energy')),
                'energy_difference':float(a.get('energy')-b.get('energy')),
                'gradient_difference':float(np.max(abs(a.get('gradient')-b.get('gradient')))),
                'overlap_difference':float(np.max(abs(st.overlap-S))),
                'density_difference':float(np.max(abs(a._result.density-P))),
                'fock_difference':float(np.max(abs(st.fock-f))),
                'orbital_energy_difference':float(np.max(abs(st.orbital_energies_hartree-eps))),
                'charge_difference':float(np.max(abs(a.get('charges').reshape(-1)-arrays['charges'].reshape(-1))))}
        np.savez_compressed(out/(name+'.npz'),**arrays,mouse_density=a._result.density,mouse_fock=st.fock,mouse_overlap=st.overlap)
    dest.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
