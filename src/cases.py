"""Test-case definitions for OPF benchmarking.

IEEE 30-bus: standard OPF data set (bus/branch data of the IEEE CDF 30-bus system,
generator limits and quadratic cost curves of Alsac & Stott / Lee et al.), as used
throughout the metaheuristic OPF literature (283.4 MW load, generators at buses
1, 2, 5, 8, 11, 13; 24 control variables).
IEEE 57- and 118-bus: MATPOWER/PYPOWER data (case57, case118).
"""
import numpy as np
from pypower.api import case57, case118

# ---------------------------------------------------------------- IEEE 30 (OPF)
_BUS30 = [  # bus, type, Pd, Qd
    (1, 3, 0.0, 0.0), (2, 2, 21.7, 12.7), (3, 1, 2.4, 1.2), (4, 1, 7.6, 1.6),
    (5, 2, 94.2, 19.0), (6, 1, 0.0, 0.0), (7, 1, 22.8, 10.9), (8, 2, 30.0, 30.0),
    (9, 1, 0.0, 0.0), (10, 1, 5.8, 2.0), (11, 2, 0.0, 0.0), (12, 1, 11.2, 7.5),
    (13, 2, 0.0, 0.0), (14, 1, 6.2, 1.6), (15, 1, 8.2, 2.5), (16, 1, 3.5, 1.8),
    (17, 1, 9.0, 5.8), (18, 1, 3.2, 0.9), (19, 1, 9.5, 3.4), (20, 1, 2.2, 0.7),
    (21, 1, 17.5, 11.2), (22, 1, 0.0, 0.0), (23, 1, 3.2, 1.6), (24, 1, 8.7, 6.7),
    (25, 1, 0.0, 0.0), (26, 1, 3.5, 2.3), (27, 1, 0.0, 0.0), (28, 1, 0.0, 0.0),
    (29, 1, 2.4, 0.9), (30, 1, 10.6, 1.9)]
_BR30 = [  # from, to, r, x, b, rateA, tap(0=line)
    (1, 2, .0192, .0575, .0528, 130, 0), (1, 3, .0452, .1652, .0408, 130, 0),
    (2, 4, .0570, .1737, .0368, 65, 0), (3, 4, .0132, .0379, .0084, 130, 0),
    (2, 5, .0472, .1983, .0418, 130, 0), (2, 6, .0581, .1763, .0374, 65, 0),
    (4, 6, .0119, .0414, .0090, 90, 0), (5, 7, .0460, .1160, .0204, 70, 0),
    (6, 7, .0267, .0820, .0170, 130, 0), (6, 8, .0120, .0420, .0090, 32, 0),
    (6, 9, 0, .2080, 0, 65, .978), (6, 10, 0, .5560, 0, 32, .969),
    (9, 11, 0, .2080, 0, 65, 0), (9, 10, 0, .1100, 0, 65, 0),
    (4, 12, 0, .2560, 0, 65, .932), (12, 13, 0, .1400, 0, 65, 0),
    (12, 14, .1231, .2559, 0, 32, 0), (12, 15, .0662, .1304, 0, 32, 0),
    (12, 16, .0945, .1987, 0, 32, 0), (14, 15, .2210, .1997, 0, 16, 0),
    (16, 17, .0524, .1923, 0, 16, 0), (15, 18, .1073, .2185, 0, 16, 0),
    (18, 19, .0639, .1292, 0, 16, 0), (19, 20, .0340, .0680, 0, 32, 0),
    (10, 20, .0936, .2090, 0, 32, 0), (10, 17, .0324, .0845, 0, 32, 0),
    (10, 21, .0348, .0749, 0, 32, 0), (10, 22, .0727, .1499, 0, 32, 0),
    (21, 22, .0116, .0236, 0, 32, 0), (15, 23, .1000, .2020, 0, 16, 0),
    (22, 24, .1150, .1790, 0, 16, 0), (23, 24, .1320, .2700, 0, 16, 0),
    (24, 25, .1885, .3292, 0, 16, 0), (25, 26, .2544, .3800, 0, 16, 0),
    (25, 27, .1093, .2087, 0, 16, 0), (28, 27, 0, .3960, 0, 65, .968),
    (27, 29, .2198, .4153, 0, 16, 0), (27, 30, .3202, .6027, 0, 16, 0),
    (29, 30, .2399, .4533, 0, 16, 0), (8, 28, .0636, .2000, .0428, 32, 0),
    (6, 28, .0169, .0599, .0130, 32, 0)]
_GEN30 = [  # bus, Pmin, Pmax, Qmin, Qmax, a, b, c  (cost = a + b P + c P^2, $/h)
    (1, 50, 200, -20, 150, 0, 2.00, 0.00375), (2, 20, 80, -20, 60, 0, 1.75, 0.0175),
    (5, 15, 50, -15, 62.5, 0, 1.00, 0.0625), (8, 10, 35, -15, 48.7, 0, 3.25, 0.00834),
    (11, 10, 30, -10, 40, 0, 3.00, 0.025), (13, 12, 40, -15, 44.7, 0, 3.00, 0.025)]


def ieee30():
    bus = np.array(_BUS30, float)
    br = np.array(_BR30, float)
    gen = np.array(_GEN30, float)
    n = len(bus)
    vmin = np.full(n, 0.95); vmax = np.full(n, 1.05)
    gb = gen[:, 0].astype(int) - 1
    vmin[gb] = 0.95; vmax[gb] = 1.10
    return dict(
        name="IEEE 30-bus", base=100.0,
        nb=n, btype=bus[:, 1].astype(int), Pd=bus[:, 2], Qd=bus[:, 3],
        Gs=np.zeros(n), Bs=np.zeros(n), vmin=vmin, vmax=vmax,
        f=br[:, 0].astype(int) - 1, t=br[:, 1].astype(int) - 1,
        r=br[:, 2], x=br[:, 3], b=br[:, 4], rate=br[:, 5], tap=br[:, 6],
        gbus=gb, Pmin=gen[:, 1], Pmax=gen[:, 2], Qmin=gen[:, 3], Qmax=gen[:, 4],
        ca=gen[:, 5], cb=gen[:, 6], cc=gen[:, 7],
        tap_idx=np.where(br[:, 6] != 0)[0], tap_lim=(0.90, 1.10),
        sh_bus=np.array([10, 12, 15, 17, 20, 21, 23, 24, 29]) - 1,
        sh_lim=(0.0, 5.0), vg_lim=(0.95, 1.10))


def _from_pypower(ppc, name, sh_hi):
    bus, br, gen, gc = ppc['bus'], ppc['branch'], ppc['gen'], ppc['gencost']
    n = bus.shape[0]
    idx = {int(b): i for i, b in enumerate(bus[:, 0])}
    gb = np.array([idx[int(b)] for b in gen[:, 0]])
    Bs = bus[:, 5].copy()
    # capacitor banks become control variables; reactors (Bs<0) stay fixed
    sh_bus = np.where(Bs > 0)[0]
    Bs[sh_bus] = 0.0
    return dict(
        name=name, base=float(ppc['baseMVA']), nb=n, btype=bus[:, 1].astype(int),
        Pd=bus[:, 2], Qd=bus[:, 3], Gs=bus[:, 4], Bs=Bs,
        vmin=bus[:, 12].copy(), vmax=bus[:, 11].copy(),
        f=np.array([idx[int(v)] for v in br[:, 0]]), t=np.array([idx[int(v)] for v in br[:, 1]]),
        r=br[:, 2], x=br[:, 3], b=br[:, 4], rate=br[:, 5], tap=br[:, 8],
        gbus=gb, Pmin=gen[:, 9], Pmax=gen[:, 8], Qmin=gen[:, 4], Qmax=gen[:, 3],
        ca=gc[:, 6], cb=gc[:, 5], cc=gc[:, 4],
        tap_idx=np.where(br[:, 8] != 0)[0], tap_lim=(0.90, 1.10),
        sh_bus=sh_bus, sh_lim=(0.0, sh_hi), vg_lim=(0.94, 1.06))


def ieee57():
    return _from_pypower(case57(), "IEEE 57-bus", 20.0)


def ieee118():
    return _from_pypower(case118(), "IEEE 118-bus", 25.0)


CASES = {"ieee30": ieee30, "ieee57": ieee57, "ieee118": ieee118}
