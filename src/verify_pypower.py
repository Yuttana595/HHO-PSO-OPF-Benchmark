"""Verification of Section V.6 (E1): re-evaluate the best solution of every case with PYPOWER runpf, and run the
PYPOWER interior-point OPF (runopf) with tap ratios and shunt outputs fixed at the best solution."""
import json, glob, warnings, numpy as np; warnings.filterwarnings('ignore')
from pypower.api import runpf, runopf, ppoption
from cases import CASES; from pf import OPFProblem
import paths
def build(P, x):
    c = P.c; n = P.n; X = x[None, :]
    Pg, Vg, taps, qc = P.decode(X); Pg, Vg, taps, qc = Pg[0], Vg[0], taps[0], qc[0]
    typ = np.ones(n); typ[P.pv] = 2; typ[P.ref] = 3
    Bs = np.array(c['Bs'], float).copy(); Bs[P.sb] += qc
    vmin = np.array(c['vmin'], float).copy(); vmax = np.array(c['vmax'], float).copy()
    vmin[P.vg_bus] = c['vg_lim'][0]; vmax[P.vg_bus] = c['vg_lim'][1]
    bus = np.c_[np.arange(1, n + 1), typ, c['Pd'], c['Qd'], c['Gs'], Bs, np.ones(n), np.ones(n), np.zeros(n),
                np.ones(n), np.ones(n), vmax, vmin]
    gb = c['gbus']; ng = len(gb)
    vgmap = {b: v for b, v in zip(P.vg_bus, Vg)}
    gen = np.zeros((ng, 21))
    gen[:, 0] = gb + 1; gen[:, 1] = Pg; gen[:, 3] = c['Qmax']; gen[:, 4] = c['Qmin']
    gen[:, 5] = [vgmap[b] for b in gb]; gen[:, 6] = 100; gen[:, 7] = 1; gen[:, 8] = c['Pmax']; gen[:, 9] = c['Pmin']
    ratio = np.array(c['tap'], float).copy(); ratio[P.ti] = taps
    nl = len(c['f'])
    br = np.c_[c['f'] + 1, c['t'] + 1, c['r'], c['x'], c['b'], c['rate'], c['rate'], c['rate'], ratio,
               np.zeros(nl), np.ones(nl), -360 * np.ones(nl), 360 * np.ones(nl)]
    gc = np.c_[2 * np.ones(ng), np.zeros(ng), np.zeros(ng), 3 * np.ones(ng), c['cc'], c['cb'], c['ca']]
    return dict(version='2', baseMVA=P.base, bus=bus, gen=gen, branch=br, gencost=gc)
def check(P, r):
    g, b, br = r['gen'], r['bus'], r['branch']; c = P.c
    cost = float((c['ca'] + c['cb'] * g[:, 1] + c['cc'] * g[:, 1] ** 2).sum())
    loss = float(g[:, 1].sum() - b[:, 2].sum())
    vq = np.maximum(0, g[:, 2] - c['Qmax']) + np.maximum(0, c['Qmin'] - g[:, 2])
    s = P.slack_gen; vp = max(0, g[s, 1] - c['Pmax'][s]) + max(0, c['Pmin'][s] - g[s, 1])
    VL = b[P.pq, 7]; vv = np.maximum(0, VL - c['vmax'][P.pq]) + np.maximum(0, c['vmin'][P.pq] - VL)
    Sf = np.hypot(br[:, 13], br[:, 14]); St = np.hypot(br[:, 15], br[:, 16]); lim = c['rate'] > 0
    vs = np.maximum(0, np.maximum(Sf, St)[lim] - c['rate'][lim])
    return cost, loss, float(vp + vq.sum() + vs.sum() + 100 * vv.sum())
opt = ppoption(VERBOSE=0, OUT_ALL=0, ENFORCE_Q_LIMS=0)


def main():
    out = {}
    for case, obj in (('ieee30', 'cost'), ('ieee30', 'loss'), ('ieee30', 'cost_vd'), ('ieee57', 'cost'), ('ieee57', 'loss')):
        P = OPFProblem(CASES[case]())
        R = [json.load(open(p)) for p in glob.glob(f'{paths.RES_MAIN}/{case}__{obj}__*__*.json')]
        best = min(R, key=lambda d: d['best_f'])
        x = np.array(best['x']); o = P.evaluate(x[None, :])
        r = runpf(build(P, x), opt)[0]
        cost, loss, viol = check(P, r)
        e = dict(alg=best['alg'], seed=best['seed'], conv=bool(r['success']),
                 d_cost=abs(cost - o['cost'][0]), d_loss=abs(loss - o['loss'][0]), viol_pp=viol, viol_ours=float(o['viol'][0]),
                 cost=cost, loss=loss)
        if obj == 'cost':
            ro = runopf(build(P, x), opt)
            e.update(opf_success=bool(ro['success']), opf_cost=float(ro['f']), bkv=best['best_f'])
            c2, l2, v2 = check(P, ro); e.update(opf_check_cost=c2, opf_viol=v2)
        out[f'{case}/{obj}'] = e; print(case, obj, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in e.items()})
    json.dump(out, open(paths.summary_file('verification_pypower.json'), 'w'), indent=1)
    return out


if __name__ == '__main__':
    main()
