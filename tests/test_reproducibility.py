"""Re-running a stored run with its seed gives the same result (takes about 15 s)."""
import json, os
import pytest
import paths
from cases import CASES
from pf import OPFProblem, make_fitness
from algos import ALGOS, ALGOS_EXTRA
from hhox import hhox, VARIANTS
A = {**ALGOS, **ALGOS_EXTRA}
P = OPFProblem(CASES['ieee30']()); FIT = make_fitness(P, 'cost')
def stored(alg, seed=0):
    return json.load(open(os.path.join(paths.RES_MAIN, f'ieee30__cost__{alg}__{seed:02d}.json')))['best_f']

@pytest.mark.parametrize('alg', ['HHO', 'IHHO', 'PSO-TVAC'])
def test_stored_run_is_reproduced(alg):
    assert abs(A[alg](FIT, P.lb, P.ub, 30000, 40, 0).best_f - stored(alg)) < 1e-9

def test_ablation_code_reproduces_hho():
    assert abs(hhox(FIT, P.lb, P.ub, 30000, 40, 0, **VARIANTS['A0']).best_f - stored('HHO')) < 1e-9
