import numpy as np
from egm.solver import fixed_step, dopri45, solow_exact

S, A, M, K0 = 0.30, 1 / 3, 0.085, 1.0
f = lambda t, k: S * k ** A - M * k


def _order(method, hs=(0.5, 0.25, 0.125)):
    te = np.arange(0, 61.0)
    ex = solow_exact(te, K0, S, A, M)
    e = [np.max(np.abs(fixed_step(f, te, [K0], h, method)["y"][:, 0] - ex) / ex) for h in hs]
    return np.mean(np.diff(np.log(e)) / np.diff(np.log(hs)))


def test_orders():
    assert abs(_order("euler") - 1) < 0.1
    assert abs(_order("heun") - 2) < 0.1
    assert abs(_order("rk4") - 4) < 0.1


def test_dopri45_tolerance():
    ex = solow_exact(60.0, K0, S, A, M)
    for rtol in (1e-4, 1e-7, 1e-10):
        r = dopri45(f, [0.0, 60.0], [K0], rtol=rtol, atol=rtol * 1e-3)
        assert abs(r["y"][-1, 0] - ex) / ex < 10 * rtol


def test_dopri45_hits_output_points():
    te = np.arange(0, 11.0)
    r = dopri45(f, te, [K0], rtol=1e-9, atol=1e-12)
    assert np.allclose(r["y"][:, 0], solow_exact(te, K0, S, A, M), rtol=1e-8)
