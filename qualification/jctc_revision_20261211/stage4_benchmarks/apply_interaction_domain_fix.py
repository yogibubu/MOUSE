"""Applica cambiamenti identici al checkout e al runtime qualificato."""
from pathlib import Path
import sys
root = Path(sys.argv[1])
p = root/'calculator.py'; s = p.read_text()
anchor='from .dispersion import ('
assert anchor in s and 'from ._interaction_domains import' not in s
s=s.replace(anchor,'from ._interaction_domains import MolecularPairDomain\n'+anchor,1)
assert s.count('coordinates, anisotropic_parameters, cutoff_bohr=64.0')==3
s=s.replace('coordinates, anisotropic_parameters, cutoff_bohr=64.0', 'coordinates, anisotropic_parameters,\n                    cutoff_bohr=MolecularPairDomain.from_coordinates(coordinates).cutoff_bohr')
old='''                if native_context is not None and len(coordinates) <= 128:
                    atm_energy, atm_gradient_override = ('''
new='''                # La superficie di libreria compatibile con tblite usa il
                # suo raggio ATM di 25 bohr; il calcolatore molecolare conserva
                # il proprio profilo storico. Il termine neutro non entra nello SCC.
                reference_atm_cutoff = getattr(self, "_reference_atm_cutoff_bohr", None)
                needs_reference_cutoff = (
                    reference_atm_cutoff is not None
                    and float(np.linalg.norm(np.ptp(coordinates, axis=0))) > reference_atm_cutoff
                )
                if native_context is not None and len(coordinates) <= 128 and not needs_reference_cutoff:
                    atm_energy, atm_gradient_override = ('''
assert s.count(old)==1;s=s.replace(old,new)
a=s.index('                    atm = atm_three_body_energy_gradient_dense(',s.index('reference_atm_cutoff ='))
b=s.index('                    energy += atm.energy_hartree',a)
block=s[a:b];old='''                        a2=d4_parameters.a2,
                    )''';assert block.count(old)==1
block=block.replace(old,'''                        a2=d4_parameters.a2,
                        cutoff_bohr=reference_atm_cutoff,
                    )''');s=s[:a]+block+s[b:];p.write_text(s)
p=root/'interface.py';s=p.read_text();anchor='''        self._positions = np.empty((len(self._atoms), 3), dtype=float)''';assert s.count(anchor)==1
s=s.replace(anchor,'''        # Questa API riproduce il profilo numerico di tblite, compreso
        # il raggio del termine ATM. L'API molecolare resta separata.
        self._calculator._reference_atm_cutoff_bohr = 25.0
'''+anchor);p.write_text(s)
p=root/'dispersion.py';s=p.read_text();a=s.index('def atm_three_body_energy_gradient_dense(');b=s.index('\n\n__all__',a);block=s[a:b]
assert block.count('    alpha: float = 16.0,')==1
block=block.replace('    alpha: float = 16.0,','    alpha: float = 16.0,\n    cutoff_bohr: float | None = None,')
anchor='''        return SparseATMResult(
            atm_three_body_energy''';assert anchor in block
block=block.replace(anchor,'''        if cutoff_bohr is not None:
            raise RuntimeError("Il raggio ATM richiede il kernel nativo qualificato")
'''+anchor)
block=block.replace('coordinates, packed, s9=s9, a1=a1, a2=a2, alpha=alpha', 'coordinates, packed, s9=s9, a1=a1, a2=a2, alpha=alpha, cutoff_bohr=cutoff_bohr')
s=s[:a]+block+s[b:];p.write_text(s)
