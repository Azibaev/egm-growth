import numpy as np
from egm.optimize import Params, golden_rule_numeric, modified_golden_rule, optimize_path

P = Params()


def test_static_golden_rule():
    r = golden_rule_numeric(P)
    assert np.allclose(r.x, [P.alpha, P.phi], atol=1e-6)


def test_dynamic_tends_to_modified_golden_rule():
    r = optimize_path(P, 2.889, 0.619, N=10, T=100.0, h=0.5, rho=0.05)
    sK, sH = modified_golden_rule(P, 0.05)
    assert abs(r.x[9] - sK) < 5e-3 and abs(r.x[-1] - sH) < 5e-3
