"""Caricamento differito delle routine NN, preservando gli oggetti pubblici."""
from pathlib import Path
import ast,sys
p=Path(sys.argv[1]);s=p.read_text();tree=ast.parse(s)
node=next(n for n in tree.body if isinstance(n,ast.ImportFrom) and n.module=='nn_xtb_parameters');names={n.asname or n.name for n in node.names}
lines=s.splitlines(keepends=True);changes=[(node.lineno-1,node.end_lineno,'')]
for function in ast.walk(tree):
 if not isinstance(function,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
 used={n.id for n in ast.walk(function)if isinstance(n,ast.Name)and isinstance(n.ctx,ast.Load)}&names
 if not used:continue
 first=next(statement for statement in function.body if any(isinstance(n,ast.Name)and isinstance(n.ctx,ast.Load)and n.id in used for n in ast.walk(statement)))
 indent=' '*(function.col_offset+4)
 text=indent+'# Le risposte NN sono caricate solo nel ramo che le utilizza.\n'+indent+'from .nn_xtb_parameters import '+', '.join(sorted(used))+'\n'
 changes.append((first.lineno-1,first.lineno-1,text))
for start,end,text in sorted(changes,reverse=True):lines[start:end]=[text]if text else[]
s=''.join(lines)
s+='''\n\n# Compatibilità dei vecchi accessi espliciti al modulo del calcolatore.
_OPTIONAL_NN_RESPONSE_NAMES = frozenset('''+repr(sorted(names))+''')

def __getattr__(name):
    if name in _OPTIONAL_NN_RESPONSE_NAMES:
        from . import nn_xtb_parameters
        value = getattr(nn_xtb_parameters, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def __dir__():
    return sorted(set(globals()) | _OPTIONAL_NN_RESPONSE_NAMES)
'''
ast.parse(s);p.write_text(s)
