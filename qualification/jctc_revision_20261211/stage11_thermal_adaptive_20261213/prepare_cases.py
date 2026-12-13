"""Geometrie di stress deterministiche, definite prima dei confronti elettronici."""
from common import configure,STAGE,read_xyz,digest
configure()
import json,numpy as np
out=STAGE/'stress_inputs';out.mkdir(exist_ok=True);cases=[]
def save(name,atoms,x,kind):
 p=out/(name+'.xyz');p.write_text(str(len(atoms))+'\n'+kind+'\n'+''.join(f'{a} {v[0]:.12f} {v[1]:.12f} {v[2]:.12f}\n'for a,v in zip(atoms,x)))
 cases.append({'case':name,'category':kind,'atoms':len(atoms),'input_sha256':digest(p)})
for size in [32,64]:
 atoms,x=read_xyz(STAGE/'inputs'/f'glycine_{size}.xyz');x-=x.mean(axis=0)
 save(f'glycine_{size}_reference',atoms,x,'reference geometry')
 rng=np.random.default_rng(20261213+size)
 save(f'glycine_{size}_jitter',atoms,x+rng.normal(scale=.03,size=x.shape),'independent Cartesian distortion; sigma 0.03 angstrom')
 _,_,axes=np.linalg.svd(x,full_matrices=False);q=x@axes.T;length=np.ptp(q[:,0]);radius=length/.6
 angle=q[:,0]/radius
 bent=np.column_stack(((radius+q[:,1])*np.sin(angle),(radius+q[:,1])*np.cos(angle)-radius,q[:,2]))@axes
 save(f'glycine_{size}_bend',atoms,bent,'smooth bend through 0.6 radians')
 if size==32:save('glycine_32_compressed',atoms,x*.88,'uniform 12 percent bond compression')
# Catene polieniche neutre a guscio chiuso: il gap viene misurato, non imposto.
for alternation in [0.,.03,.06]:
 n=120;c=np.zeros((n,3))
 for i in range(1,n):
  length=1.40+(-1)**i*alternation;c[i]=c[i-1]+length*np.array([np.sqrt(3)/2,(-1)**i*.5,0.])
 h=[]
 for i in range(n):
  if i not in (0,n-1):direction=-(c[i-1]-c[i])/np.linalg.norm(c[i-1]-c[i])-(c[i+1]-c[i])/np.linalg.norm(c[i+1]-c[i]);direction/=np.linalg.norm(direction);h.append(c[i]+1.09*direction)
  else:
   direction=(c[1]-c[0])if i==0 else(c[-2]-c[-1]);direction/=np.linalg.norm(direction)
   for sign in [-1,1]:
    theta=sign*2*np.pi/3;rotation=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
    h.append(c[i]+1.09*(rotation@direction))
 x=np.vstack((c,h));save(f'polyene_120_bla_{alternation:.2f}',['C']*n+['H']*len(h),x,'finite neutral conjugated chain; prescribed bond-length alternation')
(STAGE/'stress_manifest.json').write_text(json.dumps({'seed':20261213,'cases':cases},indent=2)+'\n')
print('PREPARED',len(cases),flush=True)
