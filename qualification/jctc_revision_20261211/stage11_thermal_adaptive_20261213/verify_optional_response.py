"""Controlla il caricamento differito e l'identità delle routine NN esplicite."""
from common import configure,STAGE,runtime_fingerprints
configure()
import importlib,json,sys,numpy as np
from matrix_gfn2.interface import Calculator
assert 'matrix_gfn2.nn_xtb_parameters' not in sys.modules
c=Calculator('GFN2-xTB',[8,1,1],np.array([[0.,0.,0.],[1.43,0.,1.10],[-1.43,0.,1.10]]));c.set('bond-orders',False);c.singlepoint()
assert 'matrix_gfn2.nn_xtb_parameters' not in sys.modules
module=importlib.import_module('matrix_gfn2.calculator');names=module._OPTIONAL_NN_RESPONSE_NAMES
assert set(names)<=set(dir(module))
for name in names:
 value=getattr(module,name)
 assert value is getattr(importlib.import_module('matrix_gfn2.nn_xtb_parameters'),name)
(STAGE/'optional_response_validation.json').write_text(json.dumps({'passed':True,'nn_response_not_loaded_by_plain_gfn2':True,'explicit_bindings_identical':len(names),'executed_runtime':runtime_fingerprints()},indent=2)+'\n')
print('OPTIONAL_RESPONSE_VALIDATED',len(names),flush=True)
