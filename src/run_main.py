"""Main campaign of the paper (Sections V.1-V.5, 1,020 runs); one JSON per (case, objective, algorithm, seed).
Settings come from configs/experiments.json. Resumable: existing result files are skipped."""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from cases import CASES
from pf import OPFProblem, make_fitness
from algos import ALGOS, ALGOS_EXTRA
from mo import mohho, mopso
import paths

A = {**ALGOS, **ALGOS_EXTRA}
CFG = paths.config('experiments.json')
NAMES = CFG['single_objective_algorithms']
OUT = paths.RES_MAIN
NFE = CFG['nfe_max']
POP = CFG['population']
PLAN = [(c, o, CFG['runs']) for c, o in CFG['plan']]


def fn(case, obj, alg, seed):
    return f"{OUT}/{case}__{obj}__{alg}__{seed:02d}.json"


def tolist(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, (np.floating, np.integer)): return v.item()
    return v


def job(t):
    case, obj, alg, seed = t
    path = fn(*t)
    if os.path.exists(path):
        return path, 0.0
    P = OPFProblem(CASES[case]())
    t0 = time.process_time(); w0 = time.time()
    if obj == 'MO':
        Ar, nfe = (mohho if alg == 'MOHHO' else mopso)(P, NFE, POP[case], seed)
        res = dict(F=Ar.F.tolist(), V=Ar.V.tolist(), X=Ar.X.tolist(), nfe=nfe)
    else:
        T = A[alg](make_fitness(P, obj), P.lb, P.ub, NFE, POP[case], seed)
        r = T.best_r
        # map voltages back to original bus order
        Vm = np.empty(P.n); Vm[P.order] = r['Vm']
        res = dict(best_f=T.best_f, x=T.best_x.tolist(), curve=T.curve, nfe=T.nfe,
                   cost=r['cost'], loss=r['loss'], vd=r['vd'], viol=r['viol'],
                   vP=r['vP'], vQ=r['vQ'], vV=r['vV'], vS=r['vS'],
                   Pg=r['Pg'], Qg=r['Qg'], Vm=Vm)
    res.update(case=case, obj=obj, alg=alg, seed=seed,
               cpu=time.process_time() - t0, wall=time.time() - w0)
    with open(path + '.tmp', 'w') as f:
        json.dump({k: tolist(v) for k, v in res.items()}, f)
    os.replace(path + '.tmp', path)
    return path, res['wall']


def main(workers=None):
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for case, obj, runs in PLAN:
        algs = ['MOHHO', 'MOPSO'] if obj == 'MO' else NAMES
        for s in range(runs):
            for a in algs:
                jobs.append((case, obj, a, s))
    todo = [j for j in jobs if not os.path.exists(fn(*j))]
    print(f"{len(todo)} / {len(jobs)} jobs to run", flush=True)
    t0 = time.time()
    with Pool(workers or CFG['workers']) as p:
        for i, (path, w) in enumerate(p.imap(job, todo, chunksize=1), 1):
            print(f"[{i}/{len(todo)}] {time.time()-t0:7.0f}s {os.path.basename(path)} {w:.1f}s", flush=True)


if __name__ == '__main__':
    main()
