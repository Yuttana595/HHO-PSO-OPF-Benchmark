"""Human-readable names of the control variables, in the order of the control vector."""
import numpy as np
from cases import CASES
from pf import OPFProblem
from pypower.api import case57, case118

def names(case):
    c0 = CASES[case]()
    P = OPFProblem(c0)
    if case == 'ieee30':
        busno = np.arange(1, 31)
    else:
        busno = (case57() if case == 'ieee57' else case118())['bus'][:, 0].astype(int)
    old = lambda newidx: int(busno[P.order[newidx]])
    gb_old = [int(busno[b]) for b in c0['gbus']]
    out = []
    out += [f"P_{{G{gb_old[g]}}}" for g in P.pg_gen]
    out += [f"V_{{G{old(b)}}}" for b in P.vg_bus]
    out += [f"T_{{{int(busno[c0['f'][k]])}-{int(busno[c0['t'][k]])}}}" for k in P.ti]
    out += [f"Q_{{C{int(busno[b])}}}" for b in c0['sh_bus']]
    kinds = ['P'] * P.nP + ['V'] * P.nV + ['T'] * P.nT + ['Q'] * len(P.sb)
    return out, kinds

if __name__ == '__main__':
    for cs in ('ieee30', 'ieee57', 'ieee118'):
        n, k = names(cs); print(cs, len(n), n[:8], n[-6:])
