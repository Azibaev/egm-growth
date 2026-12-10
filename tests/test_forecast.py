import numpy as np
from egm.forecast import arma_fit, arma_forecast, dm_test


def test_ar1_recovered():
    rng = np.random.default_rng(1); e = np.zeros(400)
    for t in range(1, 400):
        e[t] = 0.7 * e[t - 1] + rng.normal(0, 0.01)
    m = arma_fit(e, 1, 0)
    ols = (e[1:] @ e[:-1]) / (e[:-1] @ e[:-1])  # CSS AR(1) = o'rtachasiz EKK
    assert abs(m["par"][0] - ols) < 1e-6
    f = arma_forecast(m, e, 3)
    assert np.allclose(f, e[-1] * m["par"][0] ** np.arange(1, 4))


def test_dm_symmetric():
    rng = np.random.default_rng(2); a, b = rng.normal(size=30), rng.normal(size=30)
    s1, p1 = dm_test(a, b); s2, p2 = dm_test(b, a)
    assert abs(s1 + s2) < 1e-12 and abs(p1 - p2) < 1e-12
