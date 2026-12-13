from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text();s=s.replace('from ._dense_pulay import DensePulayWorkspace','from ._dense_pulay import DensePulayWorkspace\nfrom ._dense_commutator import DenseCommutatorWorkspace',1)
s=s.replace('        dense_pulay = DensePulayWorkspace()','        dense_pulay = DensePulayWorkspace()\n        commutator = DenseCommutatorWorkspace(overlap)',1)
s=s.replace('''            initial_error = (
                native_initial_fock @ native_input_density @ overlap
                - overlap @ native_input_density @ native_initial_fock
            )''','''            initial_error = commutator.evaluate(native_initial_fock, native_input_density)''',1)
s=s.replace('            error = fock @ density @ overlap - overlap @ density @ fock','            error = commutator.evaluate(fock, density)',1)
p.write_text(s)
