"""The power-flow engine agrees with PYPOWER, and the loss equals generation minus demand."""
import warnings
import numpy as np
import pytest
from pypower.api import runpf
from cases import CASES
from pf import OPFProblem
from verify_pypower import build, check, opt
warnings.filterwarnings('ignore')

@pytest.mark.parametrize('case', ['ieee30', 'ieee57'])
def test_matches_pypower(case):
    P = OPFProblem(CASES[case]()); rng = np.random.default_rng(1)
    X = np.clip((P.lb + P.ub) / 2 + rng.uniform(-0.05, 0.05, (5, P.dim)) * (P.ub - P.lb), P.lb, P.ub)
    o = P.evaluate(X)
    for k in range(len(X)):
        if not o['conv'][k]:
            continue
        r = runpf(build(P, X[k]), opt)[0]
        assert r['success']
        cost, loss, _ = check(P, r)
        assert abs(cost - o['cost'][k]) < 1e-5
        assert abs(loss - o['loss'][k]) < 1e-5

@pytest.mark.parametrize('case', ['ieee30', 'ieee57'])
def test_loss_is_generation_minus_demand(case):
    c = CASES[case](); P = OPFProblem(c); rng = np.random.default_rng(2)
    X = np.clip((P.lb + P.ub) / 2 + rng.uniform(-0.05, 0.05, (10, P.dim)) * (P.ub - P.lb), P.lb, P.ub)
    o = P.evaluate(X); ok = o['conv']
    assert ok.any()
    gap = o['Pg'][ok].sum(1) - np.sum(c['Pd']) - o['loss'][ok]
    assert np.abs(gap).max() < 1e-6
