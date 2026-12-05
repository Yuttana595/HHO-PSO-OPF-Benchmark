"""HHO and PSO-variant optimisers with a common function-evaluation (NFE) budget.

All time-varying parameters are scheduled on progress = NFE_used / NFE_max so that
every algorithm receives exactly the same computational budget.
"""
import math
import numpy as np


class Tracker:
    def __init__(self, fit, nfe_max, npts=200):
        self.fit, self.nfe_max = fit, nfe_max
        self.nfe = 0; self.best_f = np.inf; self.best_x = None; self.best_r = None
        self.marks = np.linspace(0, nfe_max, npts + 1)[1:]
        self.curve = []
        self._mi = 0

    def __call__(self, X):
        X = np.atleast_2d(X)
        room = self.nfe_max - self.nfe
        if room <= 0:
            return np.full(len(X), np.inf)
        if len(X) > room:
            X = X[:room]
        F, r = self.fit(X)
        k = int(np.argmin(F))
        if F[k] < self.best_f:
            self.best_f = float(F[k]); self.best_x = X[k].copy()
            self.best_r = {kk: (v[k] if isinstance(v, np.ndarray) and v.shape[:1] == F.shape else v)
                           for kk, v in r.items()}
        self.nfe += len(X)
        while self._mi < len(self.marks) and self.nfe >= self.marks[self._mi]:
            self.curve.append(self.best_f); self._mi += 1
        if len(F) < len(np.atleast_2d(X)):
            pass
        return F

    @property
    def done(self):
        return self.nfe >= self.nfe_max

    @property
    def prog(self):
        return min(1.0, self.nfe / self.nfe_max)


def _pad(F, n):
    if len(F) < n:
        F = np.r_[F, np.full(n - len(F), np.inf)]
    return F


# ------------------------------------------------------------------ HHO
def levy(rng, shape, beta=1.5):
    sig = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
           (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sig, shape); v = rng.normal(0, 1, shape)
    return 0.01 * u / np.abs(v) ** (1 / beta)


def hho(fit, lb, ub, nfe_max, pop=30, seed=0):
    """Harris hawks optimisation (Heidari et al., FGCS 2019)."""
    rng = np.random.default_rng(seed); D = len(lb)
    T = Tracker(fit, nfe_max)
    X = rng.uniform(lb, ub, (pop, D))
    F = _pad(T(X), pop)
    while not T.done:
        b = int(np.argmin(F))
        rab, frab = X[b].copy(), F[b]
        if T.best_f < frab:
            rab, frab = T.best_x.copy(), T.best_f
        E0 = 2 * rng.random(pop) - 1
        E = 2 * E0 * (1 - T.prog)
        aE = np.abs(E)
        q = rng.random(pop); r = rng.random(pop)
        J = 2 * (1 - rng.random((pop, 1)))
        Xm = X.mean(0)
        Xn = X.copy()
        Ec = E[:, None]
        # exploration
        ex = aE >= 1
        if ex.any():
            idx = np.where(ex)[0]
            rnd = X[rng.integers(0, pop, len(idx))]
            r1, r2, r3, r4 = (rng.random((len(idx), 1)) for _ in range(4))
            a = q[idx] >= 0.5
            Xn[idx] = np.where(a[:, None], rnd - r1 * np.abs(rnd - 2 * r2 * X[idx]),
                               (rab - Xm) - r3 * (lb + r4 * (ub - lb)))
        soft = (~ex) & (r >= 0.5) & (aE >= 0.5)
        hard = (~ex) & (r >= 0.5) & (aE < 0.5)
        Xn[soft] = (rab - X[soft]) - Ec[soft] * np.abs(J[soft] * rab - X[soft])
        Xn[hard] = rab - Ec[hard] * np.abs(rab - X[hard])
        direct = ex | soft | hard
        Xn = np.clip(Xn, lb, ub)
        if direct.any():
            ii = np.where(direct)[0]
            Fd = _pad(T(Xn[ii]), len(ii))
            X[ii], F[ii] = Xn[ii], Fd
        # progressive rapid dives (greedy)
        dive = ~direct
        if dive.any() and not T.done:
            ii = np.where(dive)[0]
            sdv = aE[ii] >= 0.5
            base = np.where(sdv[:, None], X[ii], Xm[None, :])
            Y = np.clip(rab - Ec[ii] * np.abs(J[ii] * rab - base), lb, ub)
            FY = _pad(T(Y), len(ii))
            accY = FY < F[ii]
            X[ii[accY]], F[ii[accY]] = Y[accY], FY[accY]
            rest = ~accY
            if rest.any() and not T.done:
                jj = ii[rest]
                Z = np.clip(Y[rest] + rng.random((rest.sum(), D)) * levy(rng, (rest.sum(), D)) * (ub - lb),
                            lb, ub)
                FZ = _pad(T(Z), len(jj))
                accZ = FZ < F[jj]
                X[jj[accZ]], F[jj[accZ]] = Z[accZ], FZ[accZ]
    return T


# ------------------------------------------------------------------ PSO family
def pso(fit, lb, ub, nfe_max, pop=30, seed=0, variant='PSO'):
    """variant: 'PSO' (constant w, constriction-equivalent), 'PSO-TVIW',
    'PSO-TVAC', 'HPSO-TVAC' (self-organising hierarchical, Ratnaweera et al. 2004)."""
    rng = np.random.default_rng(seed); D = len(lb)
    T = Tracker(fit, nfe_max)
    rngw = ub - lb; vmax = 0.2 * rngw
    X = rng.uniform(lb, ub, (pop, D)); V = rng.uniform(-vmax, vmax, (pop, D)) * 0.1
    F = _pad(T(X), pop)
    P, PF = X.copy(), F.copy()
    while not T.done:
        g = P[int(np.argmin(PF))]
        p = T.prog
        if variant == 'PSO':
            w, c1, c2 = 0.7298, 1.49618, 1.49618
        elif variant == 'PSO-TVIW':
            w, c1, c2 = 0.9 - 0.5 * p, 2.0, 2.0
        elif variant in ('PSO-TVAC', 'HPSO-TVAC'):
            w = 0.9 - 0.5 * p
            c1 = 2.5 - 2.0 * p; c2 = 0.5 + 2.0 * p
        r1, r2 = rng.random((pop, D)), rng.random((pop, D))
        if variant == 'HPSO-TVAC':
            V = c1 * r1 * (P - X) + c2 * r2 * (g - X)
            z = np.abs(V) < 1e-6 * rngw
            if z.any():
                V[z] = (rng.uniform(-1, 1, z.sum()) * np.broadcast_to(vmax, V.shape)[z]
                        * (1.0 - 0.9 * p))
        else:
            V = w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X)
        V = np.clip(V, -vmax, vmax)
        X = X + V
        out = (X < lb) | (X > ub)
        X = np.clip(X, lb, ub); V[out] = 0.0
        F = _pad(T(X), pop)
        imp = F < PF
        P[imp], PF[imp] = X[imp], F[imp]
    return T


ALGOS = {
    'HHO': lambda f, lb, ub, n, pop, s: hho(f, lb, ub, n, pop, s),
    'PSO': lambda f, lb, ub, n, pop, s: pso(f, lb, ub, n, pop, s, 'PSO'),
    'PSO-TVIW': lambda f, lb, ub, n, pop, s: pso(f, lb, ub, n, pop, s, 'PSO-TVIW'),
    'PSO-TVAC': lambda f, lb, ub, n, pop, s: pso(f, lb, ub, n, pop, s, 'PSO-TVAC'),
    'HPSO-TVAC': lambda f, lb, ub, n, pop, s: pso(f, lb, ub, n, pop, s, 'HPSO-TVAC'),
}


def ihho(fit, lb, ub, nfe_max, pop=30, seed=0):
    """Improved HHO (IHHO): standard HHO moves + (i) greedy (survivor) selection on
    every move, and (ii) a rabbit-centred Gaussian local search whose radius shrinks
    with progress, applied to the elite each iteration."""
    rng = np.random.default_rng(seed); D = len(lb)
    T = Tracker(fit, nfe_max)
    X = rng.uniform(lb, ub, (pop, D))
    F = _pad(T(X), pop)
    while not T.done:
        b = int(np.argmin(F)); rab = X[b].copy()
        E0 = 2 * rng.random(pop) - 1
        E = 2 * E0 * (1 - T.prog); aE = np.abs(E); Ec = E[:, None]
        q = rng.random(pop); r = rng.random(pop)
        J = 2 * (1 - rng.random((pop, 1))); Xm = X.mean(0)
        Xn = X.copy()
        ex = aE >= 1
        if ex.any():
            idx = np.where(ex)[0]
            rnd = X[rng.integers(0, pop, len(idx))]
            r1, r2, r3, r4 = (rng.random((len(idx), 1)) for _ in range(4))
            Xn[idx] = np.where((q[idx] >= 0.5)[:, None], rnd - r1 * np.abs(rnd - 2 * r2 * X[idx]),
                               (rab - Xm) - r3 * (lb + r4 * (ub - lb)))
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
        acc = Fn < F
        X[acc], F[acc] = Xn[acc], Fn[acc]
        if T.done: break
        # elite Gaussian local search
        b = int(np.argmin(F)); k = max(2, pop // 10)
        sig = (0.1 * (1 - T.prog) + 1e-3) * (ub - lb)
        L = np.clip(X[b] + rng.normal(0, 1, (k, D)) * sig, lb, ub)
        FL = _pad(T(L), k); j = int(np.argmin(FL))
        if FL[j] < F[b]:
            X[b], F[b] = L[j], FL[j]
    return T


ALGOS_EXTRA = {'IHHO': lambda f, lb, ub, n, pop, s: ihho(f, lb, ub, n, pop, s)}
