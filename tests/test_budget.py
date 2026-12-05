"""Every algorithm stops after exactly NFE_max evaluations (equal-budget protocol)."""
import pytest
from cases import CASES
from pf import OPFProblem, make_fitness
from algos import ALGOS, ALGOS_EXTRA
from hhox import hhox, VARIANTS
from mo import mohho, mopso
P = OPFProblem(CASES['ieee30']()); FIT = make_fitness(P, 'cost'); N = 1234
A = {**ALGOS, **ALGOS_EXTRA}

@pytest.mark.parametrize('alg', sorted(A))
def test_single_objective_budget(alg):
    assert A[alg](FIT, P.lb, P.ub, N, 40, 0).nfe == N

@pytest.mark.parametrize('v', sorted(VARIANTS))
def test_ablation_budget(v):
    assert hhox(FIT, P.lb, P.ub, N, 40, 0, **VARIANTS[v]).nfe == N

@pytest.mark.parametrize('f', [mohho, mopso])
def test_multi_objective_budget(f):
    assert f(P, N, 40, 0)[1] == N
