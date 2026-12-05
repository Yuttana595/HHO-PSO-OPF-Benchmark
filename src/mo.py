"""Archive-based multi-objective HHO (MOHHO) and MOPSO for OPF with three
objectives (fuel cost, active loss, voltage deviation) and constraint domination."""
import numpy as np
from algos import levy

FEAS = 1e-6


def dominates(a, b, va, vb):
    """constraint-domination of a over b (vectorised over leading axis of b)."""
    fa, fb = va <= FEAS, vb <= FEAS
    better = np.all(a <= b, -1) & np.any(a < b, -1)
    return np.where(fa & fb, better, np.where(fa & ~fb, True, np.where(~fa & fb, False, va < vb)))


def crowding(Fo):
    n, m = Fo.shape
    if n <= 2:
        return np.full(n, np.inf)
    d = np.zeros(n)
    for j in range(m):
        o = np.argsort(Fo[:, j]); rng = Fo[o[-1], j] - Fo[o[0], j] + 1e-12
        d[o[0]] = d[o[-1]] = np.inf
        d[o[1:-1]] += (Fo[o[2:], j] - Fo[o[:-2], j]) / rng
    return d


class Archive:
    def __init__(self, cap=100):
        self.cap = cap; self.X = None; self.F = None; self.V = None

    def add(self, X, F, V):
        if self.X is None:
            AX, AF, AV = X, F, V
        else:
            AX, AF, AV = np.r_[self.X, X], np.r_[self.F, F], np.r_[self.V, V]
        ok = np.isfinite(AF).all(1)
        AX, AF, AV = AX[ok], AF[ok], AV[ok]
        feas = AV <= FEAS
        if feas.any():
            AX, AF, AV = AX[feas], AF[feas], AV[feas]
            n = len(AF)
            dom = np.zeros(n, bool)
            for i in range(n):
                if dom[i]:
                    continue
                d = np.all(AF <= AF[i], 1) & np.any(AF < AF[i], 1)
                if d.any():
                    dom[i] = True
            AX, AF, AV = AX[~dom], AF[~dom], AV[~dom]
            # remove duplicates
            _, u = np.unique(np.round(AF, 9), axis=0, return_index=True)
            AX, AF, AV = AX[u], AF[u], AV[u]
            while len(AF) > self.cap:
                cd = crowding(AF); k = int(np.argmin(cd))
                AX, AF, AV = np.delete(AX, k, 0), np.delete(AF, k, 0), np.delete(AV, k, 0)
        else:
            k = int(np.argmin(AV)); AX, AF, AV = AX[k:k + 1], AF[k:k + 1], AV[k:k + 1]
        self.X, self.F, self.V = AX, AF, AV

    def leaders(self, rng, n):
        if len(self.F) == 1:
            return np.repeat(self.X, n, 0)
        cd = crowding(self.F); cd = np.where(np.isinf(cd), cd[np.isfinite(cd)].max(initial=1) * 2 + 1, cd)
        a, b = rng.integers(0, len(cd), n), rng.integers(0, len(cd), n)
        pick = np.where(cd[a] >= cd[b], a, b)
        return self.X[pick]


def _objs(prob, X):
    r = prob.evaluate(X)
    F = np.c_[r['cost'], r['loss'], r['vd']]
    V = r['viol']
    return F, V


def mohho(prob, nfe_max, pop=40, seed=0):
    rng = np.random.default_rng(seed); lb, ub = prob.lb, prob.ub; D = len(lb)
    A = Archive(); nfe = 0
    X = rng.uniform(lb, ub, (pop, D)); F, V = _objs(prob, X); nfe += pop; A.add(X, F, V)
    while nfe < nfe_max:
        p = nfe / nfe_max
        R = A.leaders(rng, pop)
        E = 2 * (2 * rng.random(pop) - 1) * (1 - p); aE = np.abs(E); Ec = E[:, None]
        q, r = rng.random(pop), rng.random(pop); J = 2 * (1 - rng.random((pop, 1)))
        Xm = X.mean(0); Xn = X.copy()
        ex = aE >= 1
        if ex.any():
            i = np.where(ex)[0]; rnd = X[rng.integers(0, pop, len(i))]
            r1, r2, r3, r4 = (rng.random((len(i), 1)) for _ in range(4))
            Xn[i] = np.where((q[i] >= .5)[:, None], rnd - r1 * np.abs(rnd - 2 * r2 * X[i]),
                             (R[i] - Xm) - r3 * (lb + r4 * (ub - lb)))
        soft = ~ex & (r >= .5) & (aE >= .5); hard = ~ex & (r >= .5) & (aE < .5)
        Xn[soft] = (R[soft] - X[soft]) - Ec[soft] * np.abs(J[soft] * R[soft] - X[soft])
        Xn[hard] = R[hard] - Ec[hard] * np.abs(R[hard] - X[hard])
        dive = ~(ex | soft | hard)
        if dive.any():
            i = np.where(dive)[0]
            base = np.where((aE[i] >= .5)[:, None], X[i], Xm[None, :])
            Y = R[i] - Ec[i] * np.abs(J[i] * R[i] - base)
            Z = Y + rng.random((len(i), D)) * levy(rng, (len(i), D)) * (ub - lb)
            Xn[i] = np.where((rng.random(len(i)) < .5)[:, None], Y, Z)
        Xn = np.clip(Xn, lb, ub)
        m = min(pop, nfe_max - nfe); Xn = Xn[:m]
        Fn, Vn = _objs(prob, Xn); nfe += m
        acc = dominates(Fn, F[:m], Vn, V[:m]) | ~dominates(F[:m], Fn, V[:m], Vn) & (rng.random(m) < .5)
        acc[~dive[:m]] = True    # standard HHO: direct moves always replace
        X[:m][acc], F[:m][acc], V[:m][acc] = Xn[acc], Fn[acc], Vn[acc]
        A.add(Xn, Fn, Vn)
    return A, nfe


def mopso(prob, nfe_max, pop=40, seed=0):
    rng = np.random.default_rng(seed); lb, ub = prob.lb, prob.ub; D = len(lb)
    vmax = 0.2 * (ub - lb); A = Archive(); nfe = 0
    X = rng.uniform(lb, ub, (pop, D)); Vel = np.zeros((pop, D))
    F, V = _objs(prob, X); nfe += pop; A.add(X, F, V)
    P, PF, PV = X.copy(), F.copy(), V.copy()
    while nfe < nfe_max:
        p = nfe / nfe_max; w = 0.9 - 0.5 * p
        G = A.leaders(rng, pop)
        Vel = w * Vel + 1.5 * rng.random((pop, D)) * (P - X) + 1.5 * rng.random((pop, D)) * (G - X)
        Vel = np.clip(Vel, -vmax, vmax); X = X + Vel
        out = (X < lb) | (X > ub); X = np.clip(X, lb, ub); Vel[out] *= -0.5
        m = min(pop, nfe_max - nfe)
        F, V = _objs(prob, X[:m]); nfe += m
        nd = dominates(F, PF[:m], V, PV[:m])
        tie = ~nd & ~dominates(PF[:m], F, PV[:m], V) & (rng.random(m) < .5)
        u = nd | tie
        P[:m][u], PF[:m][u], PV[:m][u] = X[:m][u], F[u], V[u]
        A.add(X[:m], F, V)
    return A, nfe


def hv3(P, ref):
    """exact hypervolume (minimisation) of points P (n x 3) w.r.t. ref."""
    P = P[np.all(P < ref, 1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 2])]
    vol = 0.0
    for k in range(len(P)):
        z0 = P[k, 2]; z1 = P[k + 1, 2] if k + 1 < len(P) else ref[2]
        if z1 <= z0:
            continue
        Q = P[:k + 1, :2]
        Q = Q[np.argsort(Q[:, 0])]
        a, ymin = 0.0, ref[1]
        for x, y in Q:
            if y < ymin:
                a += (ref[0] - x) * (ymin - y); ymin = y
        vol += a * (z1 - z0)
    return vol
