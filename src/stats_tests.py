import json, glob, numpy as np
from scipy import stats
from mo import hv3
import paths
RM = paths.RES_MAIN
rng = np.random.default_rng(12345)
A = ['HHO', 'IHHO', 'PSO', 'PSO-TVIW', 'PSO-TVAC', 'HPSO-TVAC']
CASES = ['ieee30/cost', 'ieee30/loss', 'ieee30/cost_vd', 'ieee57/cost', 'ieee57/loss']
def raw(c, a):
    cs, o = c.split('/'); return np.array([json.load(open(p))['best_f'] for p in sorted(glob.glob(f'{RM}/{cs}__{o}__{a}__*.json'))])
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj
def boot_ci(a, b, B=10000):
    ia = rng.integers(0, len(a), (B, len(a))); ib = rng.integers(0, len(b), (B, len(b)))
    d = np.median(a[ia], 1) - np.median(b[ib], 1); return np.percentile(d, [2.5, 97.5])
out = {'vs_hho': [], 'median': {}, 'vs_best': {}}
rows = []
for c in CASES:
    h = raw(c, 'HHO'); out['median'][c] = {a: float(np.median(raw(c, a))) for a in A}
    for a in A[1:]:
        x = raw(c, a); p = stats.ranksums(x, h).pvalue
        A12 = (stats.mannwhitneyu(h, x).statistic) / (len(x) * len(h))   # P(HHO worse)
        lo, hi = boot_ci(x, h)
        rows.append(dict(case=c, alg=a, dmed=float(np.median(x) - np.median(h)), ci=[float(lo), float(hi)], p=float(p), A12=float(A12)))
    # vs best-median, Holm within case
    ref = min(A, key=lambda a: np.median(raw(c, a)))
    ps = {a: stats.ranksums(raw(c, a), raw(c, ref)).pvalue for a in A if a != ref}
    adj = dict(zip(ps, holm(list(ps.values()))))
    out['vs_best'][c] = dict(ref=ref, p={a: float(ps[a]) for a in ps}, p_holm={a: float(adj[a]) for a in adj},
                             changed=[a for a in ps if (ps[a] < .05) != (adj[a] < .05)])
adj = holm([r['p'] for r in rows])
for r, q in zip(rows, adj): r['p_holm'] = float(q)
out['vs_hho'] = rows
# HV reference-point sensitivity (ranksums, same normalisation as the paper)
out['hv'] = {}
for case in ('ieee30', 'ieee57'):
    R = {a: [json.load(open(p)) for p in sorted(glob.glob(f'{RM}/{case}__MO__{a}__*.json'))] for a in ('MOHHO', 'MOPSO')}
    feas = lambda r: np.array(r['F'])[np.array(r['V']) <= 1e-6]
    allF = np.vstack([feas(r) for a in R for r in R[a] if len(feas(r))]); lo, hi = allF.min(0), allF.max(0)
    for ref in (1.0, 1.1, 1.5):
        hv = {a: [hv3((feas(r) - lo) / (hi - lo), np.full(3, ref)) if len(feas(r)) else 0.0 for r in R[a]] for a in R}
        out['hv'][f'{case}/{ref}'] = dict(mean={a: float(np.mean(v)) for a, v in hv.items()},
                                         sd={a: float(np.std(v, ddof=1)) for a, v in hv.items()},
                                         p=float(stats.ranksums(hv['MOHHO'], hv['MOPSO']).pvalue))
json.dump(out, open(paths.summary_file('stats_tests.json'), 'w'), indent=1)
for r in rows: print(f"{r['case']:15s}{r['alg']:10s} dmed {r['dmed']:10.4f} CI [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] A12 {r['A12']:.2f} p {r['p']:.1e} holm {r['p_holm']:.1e}")
for c, v in out['vs_best'].items(): print(c, v['ref'], 'changed', v['changed'])
for k, v in out['hv'].items(): print(k, {a: f"{v['mean'][a]:.3f}±{v['sd'][a]:.3f}" for a in v['mean']}, f"p={v['p']:.1e}")
