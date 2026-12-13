"""Conserva la temperatura richiesta nel ramo SCF a gap aperto."""
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text();old='''    # A gap above 0.01 Eh (~0.27 eV) makes 300 K fractionality negligible.
    # Use the idempotent zero-temperature density in that regime.  Only
    # genuinely small-gap systems pay for electronic-temperature homotopy.
    if gap >= 1.0e-2:
        return 0.0'''
new='''    # Un gap aperto permette di evitare la fase a temperatura elevata,
    # ma non autorizza a cambiare la temperatura richiesta. Anche piccole
    # frazioni di occupazione devono essere coerenti fra SCC e gradiente.
    if gap >= 1.0e-2:
        return target'''
assert old in s;s=s.replace(old,new,1);p.write_text(s)
