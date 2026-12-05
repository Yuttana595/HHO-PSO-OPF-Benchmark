"""Write the test-system data used by the experiments to data/<case>.json (for inspection; the code reads src/cases.py)."""
import json, os, numpy as np
from cases import CASES
from pf import OPFProblem
import paths
def tolist(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, (np.floating, np.integer)): return v.item()
    return v
def main():
    os.makedirs(paths.DATA, exist_ok=True)
    for name in ('ieee30', 'ieee57'):
        c = CASES[name](); P = OPFProblem(c)
        out = {k: tolist(v) for k, v in c.items()}
        out['_controls'] = dict(dimension=int(P.dim), n_generator_outputs=int(P.nP), n_generator_voltages=int(P.nV),
                                n_tap_ratios=int(P.nT), n_shunts=int(len(P.sb)), lower_bounds=P.lb.tolist(), upper_bounds=P.ub.tolist())
        out['_note'] = 'Bus indices are zero-based. Powers in MW/MVAr, impedances in p.u. on 100 MVA.'
        with open(os.path.join(paths.DATA, f'{name}.json'), 'w') as f: json.dump(out, f, indent=1)
        print(name, 'dim', P.dim)
if __name__ == '__main__':
    main()
