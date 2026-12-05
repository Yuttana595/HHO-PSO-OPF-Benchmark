"""Ablation (E2) and sensitivity (E3) study of Section V.6 (990 runs); one JSON per run in results/ablation_sensitivity/.
Settings come from configs/ablation_sensitivity.json. Resumable: existing result files are skipped."""
import json, os, sys, time, numpy as np
from multiprocessing import Pool
from cases import CASES; from pf import OPFProblem
from algos import ALGOS, ALGOS_EXTRA
from hhox import hhox, VARIANTS
import paths
A = {**ALGOS, **ALGOS_EXTRA}
CFG = paths.config('ablation_sensitivity.json')
OUT = paths.RES_EXTRA; POP = CFG['population']; RUNS = CFG['runs']
def fitness(P, obj, lam):
    def fit(X):
        r = P.evaluate(X); f = r['cost'] if obj == 'cost' else r['loss']
        F = f + lam * r['viol']; F = np.where(np.isfinite(F), F, 1e12); return F, r
    return fit
def name(j): return f"{OUT}/{j['kind']}__{j['case']}__{j['alg']}__L{j['lam']:g}__N{j['nfe']}__{j['seed']:02d}.json"
def run(j):
    p = name(j)
    if os.path.exists(p): return
    P = OPFProblem(CASES[j['case']]()); fit = fitness(P, 'cost', j['lam']); t = time.time(); st = {}
    if j['alg'] in VARIANTS:
        T = hhox(fit, P.lb, P.ub, j['nfe'], POP, j['seed'], stats=st, **VARIANTS[j['alg']])
    else:
        T = A[j['alg']](fit, P.lb, P.ub, j['nfe'], POP, j['seed'])
    r = T.best_r
    out = dict(j, best_f=T.best_f, cost=float(r["cost"]), viol=float(r['viol']), nfe=T.nfe,
               curve=T.curve, wall=time.time() - t, stats=st)
    json.dump(out, open(p, 'w'))
AB, SE = CFG['ablation'], CFG['sensitivity']
jobs = []
for case, variants in AB['run'].items():
    for v in variants:
        jobs += [dict(kind='abl', case=case, alg=v, lam=float(AB['penalty_factor']), nfe=AB['nfe_max'], seed=s) for s in range(RUNS)]
for case in SE['cases']:
    for lam, nfe in SE['settings']:
        for a in SE['algorithms']:
            jobs += [dict(kind='sens', case=case, alg=a, lam=float(lam), nfe=nfe, seed=s) for s in range(RUNS)]
def main(workers=None):
    os.makedirs(OUT, exist_ok=True)
    print(len(jobs), 'jobs', flush=True); t = time.time()
    with Pool(workers or CFG['workers']) as p:
        for k, _ in enumerate(p.imap(run, jobs, chunksize=1)):
            if k % 30 == 29: print(k + 1, f'{time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()
