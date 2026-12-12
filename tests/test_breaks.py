import numpy as np, pandas as pd, pathlib
from egm import identify as I, breaks as B

ROOT = pathlib.Path(__file__).resolve().parents[1]
INP = I.Inputs.from_frame(pd.read_csv(ROOT / "data/uzb_dataset_2000_2025.csv").set_index("year"))


def test_classical_criteria_match_trend_fit():
    # klassik AIC to'liq tanlanmada 2016 ni tanlashi kerak (dissertatsiya, 2.5-jadval)
    assert B.select_break(INP, 2025, crit="aic")["tb"] == 2016


def test_ar1_recovers_rho_on_synthetic():
    rng = np.random.default_rng(1)
    lnY = I.simulate(INP, 1 / 3, 1 / 3, 9.5174, 0.0341, dt=0.25)[0]
    e = np.zeros(len(lnY)); e[0] = rng.normal(0, 0.0187)
    for t in range(1, len(e)):
        e[t] = 0.7 * e[t - 1] + rng.normal(0, 0.0187 * np.sqrt(1 - 0.49))
    inp = I.Inputs(INP.years, lnY + e, INP.sK, INP.delta, INP.L, INP.h, INP.K0)
    r = B.fit_ar1(inp, 1 / 3, 1 / 3)
    assert abs(r["x"][1] - 0.0341) < 0.01 and 0.2 < r["rho"] < 0.95
