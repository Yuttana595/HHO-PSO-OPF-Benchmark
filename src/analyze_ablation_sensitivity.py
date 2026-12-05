import json, glob, numpy as np
from scipy import stats
import paths
def load(kind, case, alg, lam, nfe):
    P = sorted(glob.glob(f'{paths.RES_EXTRA}/{kind}__{case}__{alg}__L{lam:g}__N{nfe}__*.json'))
    return [json.load(open(p)) for p in P]
def base(case, alg):  # original campaign (lam 1e4, 30k)
    return [json.load(open(p)) for p in sorted(glob.glob(f'{paths.RES_MAIN}/{case}__cost__{alg}__*.json'))]
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj
BKV = {'ieee30': 800.4125142780164, 'ieee57': 41683.01500924314}
res = {'abl': {}, 'sens': {}}
for case in ('ieee30', 'ieee57'):
    V = {'A0': base(case, 'HHO'), 'A4': base(case, 'IHHO')}
    for v in ('A1', 'A2', 'A3', 'A5'): V[v] = load('abl', case, v, 1e4, 30000)
    if case == 'ieee30': V['A0i'] = load('abl', case, 'A0', 1e4, 30000)
    h = np.array([r['best_f'] for r in V['A0']]); rows = {}; ps = []
    for v in ('A0', 'A1', 'A2', 'A3', 'A4', 'A5'):
        R = V[v]
        if len(R) < 30: rows[v] = dict(n=len(R)); continue
        f = np.array([r['best_f'] for r in R]); feas = sum(r['viol'] < 1e-4 if 'viol' in r else r['best_r']['viol'] < 1e-4 for r in R) if v in ('A0','A4') and False else None
        succ = sum(min(r['curve']) <= BKV[case] * 1.001 for r in R)
        rows[v] = dict(n=len(R), median=float(np.median(f)), mean=float(f.mean()), sd=float(f.std(ddof=1)), best=float(f.min()), success=int(succ))
        if v != 'A0': rows[v]['p'] = float(stats.ranksums(f, h).pvalue); ps.append(v)
    if ps:
        for v, q in zip(ps, holm([rows[v]['p'] for v in ps])): rows[v]['p_holm'] = float(q)
    # paired comparisons of interest: A1 vs A0, A5 vs A4, A2 vs A0, A3 vs A2, A4 vs A3
    pairs = {}
    for a, b in (('A1', 'A0'), ('A2', 'A0'), ('A3', 'A2'), ('A4', 'A3'), ('A5', 'A4')):
        if len(V[a]) == 30 and len(V[b]) == 30:
            fa = np.array([r['best_f'] for r in V[a]]); fb = np.array([r['best_f'] for r in V[b]])
            pairs[f'{a}-{b}'] = dict(dmed=float(np.median(fa) - np.median(fb)), p=float(stats.ranksums(fa, fb).pvalue))
    if pairs:
        for k, q in zip(pairs, holm([v['p'] for v in pairs.values()])): pairs[k]['p_holm'] = float(q)
    st = [r['stats'] for r in V.get('A0i', []) if r.get('stats')]
    clip = (sum(s.get('lb11', 0) for s in st) / max(1, sum(s.get('n11', 0) for s in st))) if st else None
    res['abl'][case] = dict(rows=rows, pairs=pairs, clip_lb_rule11=clip, n_instr=len(st))
    # sensitivity
    S = {}
    for lam, nfe in ((1e4, 30000), (1e3, 30000), (1e5, 30000), (1e4, 15000), (1e4, 60000)):
        key = f'L{lam:g}/N{nfe}'; S[key] = {}
        for a in ('HHO', 'IHHO', 'PSO-TVAC'):
            R = base(case, a) if (lam, nfe) == (1e4, 30000) else load('sens', case, a, lam, nfe)
            if len(R) < 30: S[key][a] = dict(n=len(R)); continue
            cost = np.array([r['cost'] for r in R]); viol = np.array([r['viol'] for r in R])
            S[key][a] = dict(n=30, feasible=int((viol < 1e-4).sum()), median=float(np.median(cost[viol < 1e-4])) if (viol < 1e-4).any() else None,
                             best=float(cost[viol < 1e-4].min()) if (viol < 1e-4).any() else None)
        ok = all(S[key][a].get('n') == 30 for a in S[key])
        if ok:
            c = {a: np.array([r['best_f'] for r in (base(case, a) if (lam, nfe) == (1e4, 30000) else load('sens', case, a, lam, nfe))]) for a in ('HHO', 'IHHO', 'PSO-TVAC')}
            S[key]['p_TVAC_vs_HHO'] = float(stats.ranksums(c['PSO-TVAC'], c['HHO']).pvalue)
            S[key]['p_TVAC_vs_IHHO'] = float(stats.ranksums(c['PSO-TVAC'], c['IHHO']).pvalue)
            S[key]['p_IHHO_vs_HHO'] = float(stats.ranksums(c['IHHO'], c['HHO']).pvalue)
    res['sens'][case] = S
json.dump(res, open(paths.summary_file('ablation_sensitivity.json'), 'w'), indent=1)
print(json.dumps(res, indent=1)[:6000])
# ---------------------------------------------------------------- sensitivity table/text for the manuscript
def sci(v, d=1):
    m, e = f'{v:.{d}e}'.split('e'); e = int(e)
    return f'{m} × 10^{{{"−" if e < 0 else ""}{abs(e)}}}'
SET = [('L10000/N30000', 'λ = 10^{4}, 30,000 (Table III)'), ('L1000/N30000', 'λ = 10^{3}'), ('L100000/N30000', 'λ = 10^{5}'),
       ('L10000/N15000', 'NFE_[max] = 15,000'), ('L10000/N60000', 'NFE_[max] = 60,000')]
complete = all(res['sens'][c][k][a].get('n') == 30 for c in ('ieee30', 'ieee57') for k, _ in SET for a in ('HHO', 'IHHO', 'PSO-TVAC'))
rows = []; order_ok = True; pmax_h = 0; pmax_i = 0; infeas = []
for k, lab in SET:
    for j, a in enumerate(('HHO', 'IHHO', 'PSO-TVAC')):
        cells = []
        for c, d in (('ieee30', 2), ('ieee57', 1)):
            r = res['sens'][c][k][a]
            if r.get('n') != 30 or r.get('median') is None: cells.append('–'); continue
            cells.append(f"{r['median']:,.{d}f}" + (f" [{r['feasible']}]" if r['feasible'] < 30 else ''))
            if r['feasible'] < 30: infeas.append((c, k, a, r['feasible']))
        rows.append([lab if j == 0 else '', a] + cells)
    for c in ('ieee30', 'ieee57'):
        S = res['sens'][c][k]
        if all(S[a].get('n') == 30 for a in ('HHO', 'IHHO', 'PSO-TVAC')):
            m = [S[a]['median'] for a in ('PSO-TVAC', 'IHHO', 'HHO')]
            order_ok &= (m[0] < m[1] < m[2]); pmax_h = max(pmax_h, S['p_TVAC_vs_HHO']); pmax_i = max(pmax_i, S['p_TVAC_vs_IHHO'])
res['_sens_complete'] = complete
res['_sens_rank_unchanged'] = bool(order_ok and pmax_h < 0.05 and pmax_i < 0.05)
g = lambda c, k, a: res['sens'][c][k][a].get('median')
txt = ("{{Table XI repeats Cases 1 and 4 for HHO, IHHO and PSO-TVAC with penalty factors of 10^{3} and 10^{5} and with "
       "budgets of 15,000 and 60,000 evaluations (30 runs each). ")
if order_ok:
    txt += ("In every setting the medians kept the order of Table III, PSO-TVAC < IHHO < HHO, and PSO-TVAC was significantly "
            f"better than HHO (Wilcoxon p ≤ {sci(pmax_h)}) and than IHHO (p ≤ {sci(pmax_i)}). ")
else:
    txt += "The order of the medians changed in at least one setting (Table XI). "
if not infeas:
    txt += "All runs were feasible, so the penalty factor changed how the search proceeded but not the feasibility of the final solutions. "
else:
    nm = {'L1000/N30000': 'λ = 10^{3}', 'L100000/N30000': 'λ = 10^{5}', 'L10000/N15000': '15,000 evaluations', 'L10000/N60000': '60,000 evaluations'}
    cn = {'ieee30': 'Case 1', 'ieee57': 'Case 4'}
    txt += ("Apart from " + " and ".join(f"{30 - f} of the {a} runs of {cn[c]} with {nm[k]}" for c, k, a, f in infeas)
            + ", which ended infeasible, all runs were feasible; the tests use the penalized fitness, so infeasible runs rank last. ")
try:
    txt += (f"Doubling the budget to 60,000 evaluations lowered the median HHO cost in Case 1 from {g('ieee30','L10000/N30000','HHO'):.2f} "
            f"to {g('ieee30','L10000/N60000','HHO'):.2f} $/h, which is still above the median of PSO-TVAC at 15,000 evaluations "
            f"({g('ieee30','L10000/N15000','PSO-TVAC'):.2f} $/h)" if g('ieee30','L10000/N60000','HHO') > g('ieee30','L10000/N15000','PSO-TVAC')
            else f"Doubling the budget lowered the median HHO cost in Case 1 from {g('ieee30','L10000/N30000','HHO'):.2f} to {g('ieee30','L10000/N60000','HHO'):.2f} $/h")
    txt += ". Within the ranges tested, the conclusions of Sections V.1–V.5 therefore do not depend on the penalty factor or the budget.}}" if order_ok else ".}}"
except TypeError:
    txt += "}}"
res['_sens_text'] = txt
res['_sens_table'] = ['XI', 'Sensitivity to the Penalty Factor and the Budget (Median Fuel Cost, $/h)', [1500, 900, 1000, 1200],
                      ['Setting', 'Algorithm', 'Case 1', 'Case 4'], rows,
                      'Median over 30 runs of the cost of the feasible final solutions; the number of feasible runs is given in '
                      'brackets when it is below 30. Unless stated, λ = 10^{4} and NFE_[max] = 30,000.']
json.dump(res, open(paths.summary_file('ablation_sensitivity.json'), 'w'), indent=1)
print('complete', complete, 'order_ok', order_ok, pmax_h, pmax_i, infeas[:5]); print(txt)
for r in rows: print(r)
