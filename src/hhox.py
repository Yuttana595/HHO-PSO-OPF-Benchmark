"""Ablation versions of HHO (same RNG call order as algos.hho / algos.ihho)."""
import numpy as np
from algos import Tracker, _pad, levy

def hhox(fit, lb, ub, nfe_max, pop=40, seed=0, rule11=True, greedy=False, single=False,
         local=False, stats=None):
    rng = np.random.default_rng(seed); D = len(lb)
    T = Tracker(fit, nfe_max)
    X = rng.uniform(lb, ub, (pop, D))
    F = _pad(T(X), pop)
    def explore(idx, q, rab, Xm):
        rnd = X[rng.integers(0, pop, len(idx))]
        r1, r2, r3, r4 = (rng.random((len(idx), 1)) for _ in range(4))
        use10 = (q[idx] >= 0.5) if rule11 else np.ones(len(idx), bool)
        X11 = (rab - Xm) - r3 * (lb + r4 * (ub - lb))
        if stats is not None and (~use10).any():
            s = X11[~use10]; stats['n11'] = stats.get('n11', 0) + s.size
            stats['lb11'] = stats.get('lb11', 0) + int((s <= lb).sum())
        return np.where(use10[:, None], rnd - r1 * np.abs(rnd - 2 * r2 * X[idx]), X11)
    while not T.done:
        if not single:                                   # ---- HHO structure
            b = int(np.argmin(F)); rab, frab = X[b].copy(), F[b]
            if T.best_f < frab: rab, frab = T.best_x.copy(), T.best_f
            E0 = 2 * rng.random(pop) - 1; E = 2 * E0 * (1 - T.prog); aE = np.abs(E)
            q = rng.random(pop); r = rng.random(pop); J = 2 * (1 - rng.random((pop, 1)))
            Xm = X.mean(0); Xn = X.copy(); Ec = E[:, None]
            ex = aE >= 1
            if ex.any():
                idx = np.where(ex)[0]; Xn[idx] = explore(idx, q, rab, Xm)
            soft = (~ex) & (r >= 0.5) & (aE >= 0.5); hard = (~ex) & (r >= 0.5) & (aE < 0.5)
            Xn[soft] = (rab - X[soft]) - Ec[soft] * np.abs(J[soft] * rab - X[soft])
            Xn[hard] = rab - Ec[hard] * np.abs(rab - X[hard])
            direct = ex | soft | hard
            Xn = np.clip(Xn, lb, ub)
            if direct.any():
                ii = np.where(direct)[0]; Fd = _pad(T(Xn[ii]), len(ii))
                acc = (Fd < F[ii]) if greedy else np.ones(len(ii), bool)
                X[ii[acc]], F[ii[acc]] = Xn[ii[acc]], Fd[acc]
            dive = ~direct
            if dive.any() and not T.done:
                ii = np.where(dive)[0]; sdv = aE[ii] >= 0.5
                base = np.where(sdv[:, None], X[ii], Xm[None, :])
                Y = np.clip(rab - Ec[ii] * np.abs(J[ii] * rab - base), lb, ub)
                FY = _pad(T(Y), len(ii)); accY = FY < F[ii]
                X[ii[accY]], F[ii[accY]] = Y[accY], FY[accY]
                rest = ~accY
                if rest.any() and not T.done:
                    jj = ii[rest]
                    Z = np.clip(Y[rest] + rng.random((rest.sum(), D)) * levy(rng, (rest.sum(), D)) * (ub - lb), lb, ub)
                    FZ = _pad(T(Z), len(jj)); accZ = FZ < F[jj]
                    X[jj[accZ]], F[jj[accZ]] = Z[accZ], FZ[accZ]
        else:                                            # ---- IHHO structure
            b = int(np.argmin(F)); rab = X[b].copy()
            E0 = 2 * rng.random(pop) - 1; E = 2 * E0 * (1 - T.prog); aE = np.abs(E); Ec = E[:, None]
            q = rng.random(pop); r = rng.random(pop)
            J = 2 * (1 - rng.random((pop, 1))); Xm = X.mean(0); Xn = X.copy()
            ex = aE >= 1
            if ex.any():
                idx = np.where(ex)[0]; Xn[idx] = explore(idx, q, rab, Xm)
            soft = (~ex) & (r >= 0.5) & (aE >= 0.5); hard = (~ex) & (r >= 0.5) & (aE < 0.5)
            Xn[soft] = (rab - X[soft]) - Ec[soft] * np.abs(J[soft] * rab - X[soft])
            Xn[hard] = rab - Ec[hard] * np.abs(rab - X[hard])
            dive = ~(ex | soft | hard)
            if dive.any():
                ii = np.where(dive)[0]
                base = np.where((aE[ii] >= 0.5)[:, None], X[ii], Xm[None, :])
                Y = rab - Ec[ii] * np.abs(J[ii] * rab - base)
                Z = Y + rng.random((len(ii), D)) * levy(rng, (len(ii), D)) * (ub - lb)
                Xn[ii] = np.where((rng.random(len(ii)) < 0.5)[:, None], Y, Z)
            Xn = np.clip(Xn, lb, ub)
            Fn = _pad(T(Xn), pop)
            acc = (Fn < F) if greedy else np.ones(pop, bool)
            X[acc], F[acc] = Xn[acc], Fn[acc]
            if T.done: break
        if local and not T.done:
            b = int(np.argmin(F)); k = max(2, pop // 10)
            sig = (0.1 * (1 - T.prog) + 1e-3) * (ub - lb)
            L = np.clip(X[b] + rng.normal(0, 1, (k, D)) * sig, lb, ub)
            FL = _pad(T(L), k); j = int(np.argmin(FL))
            if FL[j] < F[b]: X[b], F[b] = L[j], FL[j]
    return T

VARIANTS = {
    'A0': dict(),                                                   # HHO
    'A1': dict(rule11=False),                                       # HHO without rule (11)
    'A2': dict(greedy=True),                                        # HHO + greedy acceptance
    'A3': dict(greedy=True, single=True),                           # + single-candidate dive
    'A4': dict(greedy=True, single=True, local=True),               # IHHO
    'A5': dict(greedy=True, single=True, local=True, rule11=False), # IHHO without rule (11)
}
