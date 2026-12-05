"""Aggregate result files into summary tables (JSON) and figures (PNG, 300 dpi)."""
import glob, json, os, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mo import hv3
import paths

R = paths.RES_MAIN; FIG = paths.FIGURES; os.makedirs(FIG, exist_ok=True)
ALGS = ['HHO', 'IHHO', 'PSO', 'PSO-TVIW', 'PSO-TVAC', 'HPSO-TVAC']
COL = dict(zip(ALGS, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']))
LS = dict(zip(ALGS, ['-', '--', '-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1))]))
MK = dict(zip(ALGS, ['o', 's', '^', 'v', 'D', 'P']))
HATCH = dict(zip(ALGS, ['////', '\\\\\\\\', 'xxx', '...', '---', 'ooo']))
SO = [('ieee30', 'cost'), ('ieee30', 'loss'), ('ieee30', 'cost_vd'),
      ('ieee57', 'cost'), ('ieee57', 'loss')]
LBL = {('ieee30', 'cost'): 'Case 1: IEEE 30, fuel cost ($/h)',
       ('ieee30', 'loss'): 'Case 2: IEEE 30, active loss (MW)',
       ('ieee30', 'cost_vd'): 'Case 3: IEEE 30, cost + 100·VD',
       ('ieee57', 'cost'): 'Case 4: IEEE 57, fuel cost ($/h)',
       ('ieee57', 'loss'): 'Case 5: IEEE 57, active loss (MW)',
       ('ieee118', 'cost'): 'Case 6: IEEE 118, fuel cost ($/h)'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e3',
                     'grid.linewidth': 0.6, 'axes.edgecolor': '#8a8a85', 'axes.labelcolor': '#333',
                     'xtick.color': '#555', 'ytick.color': '#555', 'legend.frameon': False})
FEAS_TOL = 1e-4


def load(case, obj):
    out = {}
    for a in (ALGS if obj != 'MO' else ['MOHHO', 'MOPSO']):
        fs = sorted(glob.glob(f"{R}/{case}__{obj}__{a}__*.json"))
        out[a] = [json.load(open(f)) for f in fs]
    return out


def objval(d, obj):
    return d['cost'] if obj == 'cost' else d['loss'] if obj == 'loss' else d['cost'] + 100 * d['vd']


summary = {}
for case, obj in SO:
    D = load(case, obj)
    if not all(D[a] for a in ALGS):
        continue
    S = {}
    vals = {}
    for a in ALGS:
        runs = D[a]
        feas = np.array([r['viol'] <= FEAS_TOL for r in runs])
        v = np.array([objval(r, obj) if r['viol'] <= FEAS_TOL else np.nan for r in runs])
        F = np.array([r['best_f'] for r in runs])
        vals[a] = F
        fv = v[feas]
        b = int(np.argmin(F))
        S[a] = dict(n=len(runs), feasible=int(feas.sum()),
                    best=float(np.nanmin(v)) if feas.any() else None,
                    mean=float(np.nanmean(v)) if feas.any() else None,
                    median=float(np.nanmedian(v)) if feas.any() else None,
                    worst=float(np.nanmax(v)) if feas.any() else None,
                    std=float(np.nanstd(v, ddof=1)) if feas.sum() > 1 else None,
                    fit_mean=float(F.mean()), fit_median=float(np.median(F)),
                    wall=float(np.mean([r['wall'] for r in runs])),
                    cpu=float(np.mean([r['cpu'] for r in runs])),
                    best_run=dict(cost=runs[b]['cost'], loss=runs[b]['loss'], vd=runs[b]['vd'],
                                  viol=runs[b]['viol'], x=runs[b]['x'], Pg=runs[b]['Pg'],
                                  Qg=runs[b]['Qg'], Vm=runs[b]['Vm'],
                                  vP=runs[b]['vP'], vQ=runs[b]['vQ'], vV=runs[b]['vV'], vS=runs[b]['vS']))
    # reference = best fitness found by any algorithm in any run
    best_all = min(min(vals[a]) for a in ALGS)
    target = best_all * 1.001       # within 0.1 % of best-known
    for a in ALGS:
        hits = []
        for r in D[a]:
            c = np.array(r['curve']); k = np.where(c <= target)[0]
            hits.append((k[0] + 1) * r['nfe'] / len(c) if len(k) else np.nan)
        hits = np.array(hits)
        S[a]['success'] = int(np.isfinite(hits).sum())
        S[a]['nfe_to_target'] = float(np.nanmedian(hits)) if np.isfinite(hits).any() else None
    # Wilcoxon rank-sum: every algorithm vs the algorithm with the best median fitness
    ref = min(ALGS, key=lambda a: np.median(vals[a]))
    for a in ALGS:
        if a == ref:
            S[a]['wilcoxon'] = None; S[a]['sign'] = 'ref'
        else:
            p = stats.ranksums(vals[a], vals[ref]).pvalue
            S[a]['wilcoxon'] = float(p)
            S[a]['sign'] = '=' if p >= 0.05 else ('-' if np.median(vals[a]) > np.median(vals[ref]) else '+')
    summary[f"{case}/{obj}"] = dict(algs=S, ref=ref, best_known=best_all, target=target)

# Friedman test over median fitness per case
cases_done = [k for k in summary]
if len(cases_done) >= 2:
    M = np.array([[summary[k]['algs'][a]['fit_median'] for a in ALGS] for k in cases_done])
    ranks = np.array([stats.rankdata(r) for r in M])
    summary['friedman'] = dict(mean_rank=dict(zip(ALGS, ranks.mean(0).tolist())),
                               p=float(stats.friedmanchisquare(*M.T).pvalue) if len(cases_done) >= 3 else None,
                               cases=cases_done)

# ---------------------------------------------------------------- MO analysis
def mo_case(case):
    D = load(case, 'MO')
    if not (D['MOHHO'] and D['MOPSO']):
        return None
    feasF = [np.array(r['F'])[np.array(r['V']) <= 1e-6] for a in D for r in D[a]]
    feasF = [x for x in feasF if len(x)]
    if not feasF:
        return None
    allF = np.vstack(feasF)
    lo, hi = allF.min(0), allF.max(0)
    ref = np.full(3, 1.1)
    mo = {}
    for a in D:
        hvs, comp, sizes, nfeas = [], [], [], 0
        for r in D[a]:
            F = np.array(r['F']); V = np.array(r['V'])
            ok = V <= 1e-6
            if not ok.any():
                hvs.append(0.0); comp.append(None); sizes.append(0); continue
            nfeas += 1
            F = F[ok]; N = (F - lo) / (hi - lo)
            hvs.append(hv3(N, ref)); sizes.append(len(F))
            k = int(np.argmin(np.linalg.norm(N, axis=1))); comp.append(F[k].tolist())
        b = int(np.argmax(hvs))
        Fb = np.array(D[a][b]['F'])[np.array(D[a][b]['V']) <= 1e-6] if comp[b] else None
        mo[a] = dict(hv_mean=float(np.mean(hvs)), hv_std=float(np.std(hvs, ddof=1)),
                     hv_best=float(np.max(hvs)), hv_worst=float(np.min(hvs)), size=float(np.mean(sizes)),
                     feasible_runs=nfeas, runs=len(D[a]),
                     compromise_bestrun=comp[b], best_run=b,
                     extremes=None if Fb is None else dict(cost=float(Fb[:, 0].min()), loss=float(Fb[:, 1].min()), vd=float(Fb[:, 2].min())),
                     wall=float(np.mean([r['wall'] for r in D[a]])), hvs=hvs,
                     min_viol_best=float(min(min(r['V']) for r in D[a])))
    p = stats.ranksums(mo['MOHHO']['hvs'], mo['MOPSO']['hvs']).pvalue
    return dict(algs=mo, wilcoxon_p=float(p), norm_lo=lo.tolist(), norm_hi=hi.tolist(), D=D)

MOFIG = []
for case in ('ieee30', 'ieee57'):
    res = mo_case(case)
    if res is None:
        continue
    D = res.pop('D')
    summary['MO' if case == 'ieee30' else f'MO_{case}'] = res
    MOFIG.append((case, res, D))

def pareto_fig(items, fname):
    fig, axs = plt.subplots(len(items), 2, figsize=(7.0, 2.6 * len(items)), squeeze=False)
    tag = iter('abcdefgh')
    for row, (case, res, D) in enumerate(items):
        mo = res['algs']
        for a, c, m in (('MOHHO', COL['HHO'], 'o'), ('MOPSO', COL['PSO'], '^')):
            if mo[a]['compromise_bestrun'] is None:
                continue
            r = D[a][mo[a]['best_run']]
            F = np.array(r['F'])[np.array(r['V']) <= 1e-6]
            sty = (dict(facecolors='none', edgecolors=c, linewidths=0.8) if a == 'MOHHO'
                   else dict(c=c, edgecolors='#222', linewidths=0.4))
            axs[row, 0].scatter(F[:, 0], F[:, 1], s=20, marker=m, label=a, **sty)
            axs[row, 1].scatter(F[:, 0], F[:, 2], s=20, marker=m, label=a, **sty)
            cp = mo[a]['compromise_bestrun']
            fcs = 'white' if a == 'MOHHO' else '#111'
            axs[row, 0].scatter(cp[0], cp[1], s=130, marker='*', facecolors=fcs, edgecolors='#000', linewidths=0.9, zorder=5)
            axs[row, 1].scatter(cp[0], cp[2], s=130, marker='*', facecolors=fcs, edgecolors='#000', linewidths=0.9, zorder=5)
        if mo['MOHHO']['compromise_bestrun'] is None:
            for ax in axs[row]:
                ax.text(0.03, 0.04, 'MOHHO: no feasible solution in any run', transform=ax.transAxes, fontsize=6.5, color='#444')
        nm = {'ieee30': 'IEEE 30', 'ieee57': 'IEEE 57', 'ieee118': 'IEEE 118'}[case]
        axs[row, 0].set_xlabel('Fuel cost ($/h)'); axs[row, 0].set_ylabel('Active power loss (MW)')
        axs[row, 1].set_xlabel('Fuel cost ($/h)'); axs[row, 1].set_ylabel('Voltage deviation (p.u.)')
        axs[row, 0].set_title(f'({next(tag)}) {nm}: cost–loss', fontsize=8)
        axs[row, 1].set_title(f'({next(tag)}) {nm}: cost–VD', fontsize=8)
        axs[row, 0].legend(loc='upper right')
        for ax in axs[row]:
            ax.ticklabel_format(axis='x', style='plain', useOffset=False)
    fig.tight_layout(); fig.savefig(f"{FIG}/{fname}", dpi=300); plt.close(fig)

if MOFIG:
    pareto_fig(MOFIG, 'fig_pareto.png')

json.dump(summary, open(paths.summary_file('summary.json'), 'w'), indent=1, default=float)

# ---------------------------------------------------------------- figures (SO)
done = [(c, o) for c, o in SO if f"{c}/{o}" in summary]
if done:
    nr = int(np.ceil(len(done) / 3))
    fig, axs = plt.subplots(nr, 3, figsize=(7.2, 2.35 * nr), squeeze=False)
    for ax, (case, obj) in zip(axs.flat, done):
        Dd = load(case, obj); bk = summary[f"{case}/{obj}"]['best_known']
        finals = []
        for a in ALGS:
            C = np.array([r['curve'] for r in Dd[a]]); nfe = Dd[a][0]['nfe']
            x = np.linspace(nfe / C.shape[1], nfe, C.shape[1])
            gap = np.maximum(100.0 * (np.median(C, 0) - bk) / abs(bk), 1e-3)
            k = ALGS.index(a)
            ax.plot(x, gap, color=COL[a], ls=LS[a], lw=1.4, label=a, marker=MK[a], ms=3.2,
                    markevery=(3 * k, 24), mfc='white', mew=0.8)
            finals.append(gap[-1])
        ax.set_yscale('log')
        ax.set_ylim(max(1e-3, min(finals) * 0.4), None)
        ax.set_ylabel('Gap to best known (%)', fontsize=7)
        ax.set_title(LBL[(case, obj)], fontsize=7.5)
        ax.set_xlabel('Function evaluations'); ax.ticklabel_format(axis='x', style='sci', scilimits=(3, 3))
    for ax in axs.flat[len(done):]:
        ax.axis('off')
    h, l = axs.flat[0].get_legend_handles_labels()
    if len(done) % 3:
        axs.flat[len(done)].legend(h, l, loc='center', fontsize=8, title='Algorithm', title_fontsize=8)
        fig.tight_layout()
    else:
        fig.legend(h, l, loc='lower center', ncol=6, bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{FIG}/fig_convergence.png", dpi=300); plt.close(fig)

    fig, axs = plt.subplots(nr, 3, figsize=(7.2, 2.35 * nr), squeeze=False)
    for ax, (case, obj) in zip(axs.flat, done):
        Dd = load(case, obj)
        data = [[objval(r, obj) for r in Dd[a] if r['viol'] <= FEAS_TOL] for a in ALGS]
        bp = ax.boxplot([d if d else [np.nan] for d in data], widths=0.55, patch_artist=True,
                        medianprops=dict(color='#222', lw=1.0), flierprops=dict(marker='.', ms=3))
        for patch, a in zip(bp['boxes'], ALGS):
            patch.set_facecolor(COL[a]); patch.set_alpha(0.75); patch.set_edgecolor('#222')
            patch.set_hatch(HATCH[a])
        ax.set_xticks(range(1, 7)); ax.set_xticklabels(['HHO', 'IHHO', 'PSO', 'TVIW', 'TVAC', 'HPSO'],
                                                        rotation=35, fontsize=6.5)
        ax.set_title(LBL[(case, obj)], fontsize=7.5)
        nf = [len(d) for d in data]
        for i, k in enumerate(nf):
            if k < len(Dd[ALGS[i]]):
                ax.annotate(f"{k}/{len(Dd[ALGS[i]])}\nfeasible", (i + 1, 0.02), xycoords=('data', 'axes fraction'),
                            ha='center', fontsize=5.5, color='#555')
    for ax in axs.flat[len(done):]:
        ax.axis('off')
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_boxplots.png", dpi=300); plt.close(fig)
print('cases analysed:', done, '| MO:', 'MO' in summary)
