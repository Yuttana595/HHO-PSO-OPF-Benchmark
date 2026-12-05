"""Batched (vectorised over candidate solutions) Newton-Raphson power flow and
OPF objective / constraint evaluation."""
import numpy as np


class OPFProblem:
    def __init__(self, c):
        c = dict(c)
        n0 = c['nb']; bt0 = c['btype']; gb0 = c['gbus']
        ref0 = np.where(bt0 == 3)[0]
        pv0 = np.array(sorted(set(gb0) - set(ref0)))
        isg = np.zeros(n0, bool); isg[gb0] = True
        pq0 = np.where(~isg)[0]
        order = np.r_[pv0, pq0, ref0]            # new index -> old index
        new = np.empty(n0, int); new[order] = np.arange(n0)
        self.order = order
        for k in ('btype', 'Pd', 'Qd', 'Gs', 'Bs', 'vmin', 'vmax'):
            c[k] = np.asarray(c[k])[order]
        for k in ('f', 't', 'gbus', 'sh_bus'):
            c[k] = new[np.asarray(c[k])]
        self.c = c
        n = c['nb']; self.n = n
        self.base = c['base']
        bt = c['btype']
        self.ref = np.where(bt == 3)[0]
        gb = c['gbus']
        self.slack_gen = np.where(gb == self.ref[0])[0][0]
        self.pv = np.array(sorted(set(gb) - set(self.ref)))
        isgen = np.zeros(n, bool); isgen[gb] = True
        self.pq = np.where(~isgen)[0]
        self.pvpq = np.r_[self.pv, self.pq]
        self.load_bus = self.pq
        # ---- control vector layout: [Pg (non-slack) | Vg (gen buses) | taps | Qc]
        self.pg_gen = np.array([g for g in range(len(gb)) if g != self.slack_gen])
        self.vg_bus = np.array(sorted(set(gb)))
        self.ti = c['tap_idx']; self.sb = c['sh_bus']
        lo = np.r_[c['Pmin'][self.pg_gen], np.full(len(self.vg_bus), c['vg_lim'][0]),
                   np.full(len(self.ti), c['tap_lim'][0]), np.full(len(self.sb), c['sh_lim'][0])]
        hi = np.r_[c['Pmax'][self.pg_gen], np.full(len(self.vg_bus), c['vg_lim'][1]),
                   np.full(len(self.ti), c['tap_lim'][1]), np.full(len(self.sb), c['sh_lim'][1])]
        self.lb, self.ub, self.dim = lo, hi, len(lo)
        self.nP, self.nV, self.nT = len(self.pg_gen), len(self.vg_bus), len(self.ti)
        # ---- branch primitives
        f, t = c['f'], c['t']; self.f, self.t = f, t
        self.ys = 1.0 / (c['r'] + 1j * c['x'])
        self.bc = c['b']
        tap0 = np.where(c['tap'] == 0, 1.0, c['tap']).astype(complex)
        self.tap0 = tap0
        # base Ybus excluding controllable transformers (added per candidate)
        fixed = np.ones(len(f), bool); fixed[self.ti] = False
        Y = np.zeros((n, n), complex)
        ytt = self.ys + 0.5j * self.bc
        yff = ytt / (tap0 * tap0.conj()); yft = -self.ys / tap0.conj(); ytf = -self.ys / tap0
        for k in np.where(fixed)[0]:
            Y[f[k], f[k]] += yff[k]; Y[t[k], t[k]] += ytt[k]
            Y[f[k], t[k]] += yft[k]; Y[t[k], f[k]] += ytf[k]
        Y[np.arange(n), np.arange(n)] += (c['Gs'] + 1j * c['Bs']) / self.base
        self.Y0 = Y
        self.rate = c['rate']
        self.Sd = (c['Pd'] + 1j * c['Qd']) / self.base
        self.nfe = 0
        # indices of each gen-bus in vg list (for setpoints)
        self._Vm0 = np.ones(n)

    # ------------------------------------------------------------------
    def decode(self, X):
        c = self.c; B = X.shape[0]
        Pg = np.tile(c['Pmin'].astype(float), (B, 1))
        Pg[:, self.pg_gen] = X[:, :self.nP]
        Vg = X[:, self.nP:self.nP + self.nV]
        taps = X[:, self.nP + self.nV:self.nP + self.nV + self.nT]
        qc = X[:, self.nP + self.nV + self.nT:]
        return Pg, Vg, taps, qc

    def evaluate(self, X, max_it=12, tol=1e-8):
        """Return dict of arrays (length B): cost, loss, vd, viol (penalty units), conv."""
        X = np.atleast_2d(X); B = X.shape[0]; n = self.n; c = self.c
        self.nfe += B
        Pg, Vg, taps, qc = self.decode(X)
        # --- Ybus per candidate
        Y = np.broadcast_to(self.Y0, (B, n, n)).copy()
        ti = self.ti
        if len(ti):
            tp = taps.astype(complex)
            ys = self.ys[ti]; ytt = ys + 0.5j * self.bc[ti]
            yff = ytt / (tp * tp.conj()); yft = -ys / tp.conj(); ytf = -ys / tp
            fi, tj = self.f[ti], self.t[ti]
            bidx = np.arange(B)[:, None]
            np.add.at(Y, (bidx, fi[None, :], fi[None, :]), yff)
            np.add.at(Y, (bidx, tj[None, :], tj[None, :]), np.broadcast_to(ytt, (B, len(ti))))
            np.add.at(Y, (bidx, fi[None, :], tj[None, :]), yft)
            np.add.at(Y, (bidx, tj[None, :], fi[None, :]), ytf)
        if len(self.sb):
            Y[:, self.sb, self.sb] += 1j * qc / self.base
        # --- specified injections
        Sg = np.zeros((B, n), complex)
        np.add.at(Sg, (slice(None), c['gbus']), Pg / self.base)
        Sspec = Sg - self.Sd[None, :]
        Vm = np.ones((B, n)); Va = np.zeros((B, n))
        Vm[:, self.vg_bus] = Vg
        pv, pq, pvpq = self.pv, self.pq, self.pvpq
        npv, npq = len(pv), len(pq)
        conv = np.zeros(B, bool)
        ar = np.arange(n)
        for it in range(max_it):
            V = Vm * np.exp(1j * Va)
            I = np.einsum('bij,bj->bi', Y, V)
            S = V * I.conj()
            mis = S - Sspec
            F = np.concatenate([mis.real[:, pvpq], mis.imag[:, pq]], axis=1)
            nrm = np.abs(F).max(axis=1)
            conv = nrm < tol
            if conv.all():
                break
            act = ~conv & np.isfinite(nrm)
            if not act.any():
                break
            m = npv + npq
            Va_ = V[act]; Sa = S[act]; Vabs = Vm[act]
            M = Va_[:, :m, None] * np.conj(Y[act][:, :m, :m] * Va_[:, None, :m])
            Sd_ = Sa[:, :m]
            dSa_re = M.imag.copy(); dSa_re[:, ar[:m], ar[:m]] -= Sd_.imag
            dSa_im = -M.real;       dSa_im[:, ar[:m], ar[:m]] += Sd_.real
            Mm = M.copy(); Mm[:, ar[:m], ar[:m]] += Sd_
            Mm /= Vabs[:, None, :m]
            J = np.empty((act.sum(), m + npq, m + npq))
            J[:, :m, :m] = dSa_re
            J[:, :m, m:] = Mm.real[:, :, npv:]
            J[:, m:, :m] = dSa_im[:, npv:, :]
            J[:, m:, m:] = Mm.imag[:, npv:, npv:]
            try:
                dx = np.linalg.solve(J, -F[act][:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                dx = np.zeros((act.sum(), J.shape[1]))
                for k in range(act.sum()):
                    try: dx[k] = np.linalg.solve(J[k], -F[act][k])
                    except np.linalg.LinAlgError: dx[k] = np.nan
            Va_new = Va[act]; Vm_new = Vm[act]
            Va_new[:, pvpq] += dx[:, :npv + npq]
            Vm_new[:, pq] += dx[:, npv + npq:]
            Va[act] = Va_new; Vm[act] = Vm_new
        V = Vm * np.exp(1j * Va)
        I = np.einsum('bij,bj->bi', Y, V)
        S = V * I.conj()
        bad = ~conv | ~np.isfinite(S).all(axis=1)
        # --- generator outputs
        Sgen_bus = (S + self.Sd[None, :]) * self.base          # MW / MVAr at buses
        gb = c['gbus']
        Pg_all = Pg.copy()
        Pg_all[:, self.slack_gen] = Sgen_bus[:, self.ref[0]].real
        # reactive output per bus split equally among gens on that bus (none share in our cases)
        Qbus = Sgen_bus.imag
        Qg = Qbus[:, gb]
        cost = (c['ca'] + c['cb'] * Pg_all + c['cc'] * Pg_all ** 2).sum(1)
        # --- branch flows
        tapc = np.broadcast_to(self.tap0, (B, len(self.f))).copy()
        if len(ti): tapc[:, ti] = taps
        ys = self.ys[None, :]; ytt = ys + 0.5j * self.bc[None, :]
        Vf, Vt = V[:, self.f], V[:, self.t]
        If = (ytt / (tapc * tapc.conj())) * Vf - ys / tapc.conj() * Vt
        It = ytt * Vt - ys / tapc * Vf
        Sf = Vf * If.conj() * self.base; St = Vt * It.conj() * self.base
        loss = (Sf + St).real.sum(1)
        vd = np.abs(Vm[:, self.load_bus] - 1.0).sum(1)
        # --- constraint violations
        Ps = Pg_all[:, self.slack_gen]
        vP = np.maximum(0, Ps - c['Pmax'][self.slack_gen]) + np.maximum(0, c['Pmin'][self.slack_gen] - Ps)
        vQ = (np.maximum(0, Qg - c['Qmax']) + np.maximum(0, c['Qmin'] - Qg)).sum(1)
        VL = Vm[:, self.load_bus]
        vV = (np.maximum(0, VL - c['vmax'][self.load_bus]) + np.maximum(0, c['vmin'][self.load_bus] - VL)).sum(1)
        rate = self.rate
        lim = rate > 0
        Smax = np.maximum(np.abs(Sf), np.abs(St))[:, lim]
        vS = np.maximum(0, Smax - rate[lim]).sum(1)
        viol = vP + vQ + vS + 100.0 * vV     # MW/MVAr-equivalent (1 p.u. V = 100 units)
        out = dict(cost=cost, loss=loss, vd=vd, viol=viol, vP=vP, vQ=vQ, vV=vV, vS=vS,
                   conv=~bad, Pg=Pg_all, Qg=Qg, Vm=Vm)
        for k in ('cost', 'loss', 'vd', 'viol'):
            out[k] = np.where(bad, np.inf if k != 'viol' else 1e6, out[k])
        return out


# ---------------------------------------------------------------- fitness functions
PEN = 1e4   # static exact-penalty factor per unit violation


def make_fitness(prob, case):
    """case: 'cost', 'loss', 'cost_vd' (cost + 100*VD)."""
    def fit(X):
        r = prob.evaluate(X)
        if case == 'cost':
            f = r['cost']
        elif case == 'loss':
            f = r['loss']
        elif case == 'cost_vd':
            f = r['cost'] + 100.0 * r['vd']
        else:
            raise ValueError(case)
        F = f + PEN * r['viol']
        F = np.where(np.isfinite(F), F, 1e12)
        return F, r
    return fit
