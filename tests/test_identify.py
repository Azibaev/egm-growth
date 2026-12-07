from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import egm.identify as idf
from egm.data.construct import build_dataset, mincer_hc, perpetual_inventory

D = build_dataset(pd.read_csv(ROOT / "data/raw/uzb_inputs.csv", index_col="year"))


def test_dataset_complete():
    assert len(D) == 26 and not D[["Y", "K", "L", "h", "sK", "delta"]].isna().any().any()


def test_mincer_piecewise():
    assert np.isclose(mincer_hc(pd.Series([0.0])).iloc[0], 1.0)
    assert np.isclose(np.log(mincer_hc(pd.Series([10.0])).iloc[0]), 0.940 + 0.068 * 2)


def test_pim_identity():
    I = pd.Series([1.0] * 5, index=range(2000, 2005)); d = pd.Series([0.1] * 5, index=range(2000, 2005))
    K = perpetual_inventory(I, d, 10.0, 2000)
    assert np.isclose(K[2001], 0.9 * 10 + 1)


def test_rk4_constant_inputs_matches_solow_closed_form():
    # dK/dt = s K^a B L^(1-a) - delta K with constant inputs has a Bernoulli closed form
    yrs = np.arange(2000, 2011).astype(float); n = len(yrs)
    inp = idf.Inputs(yrs, np.zeros(n), np.full(n, 0.25), np.full(n, 0.05), np.ones(n), np.ones(n), 1.0)
    a = 1 / 3; lnYm, K = idf.simulate(inp, a, 0.0, 0.0, 0.0)
    Ks = (0.25 / 0.05) ** (1 / (1 - a))
    exact = (Ks ** (1 - a) + (1.0 - Ks ** (1 - a)) * np.exp(-(1 - a) * 0.05 * (yrs - 2000))) ** (1 / (1 - a))
    assert np.max(np.abs(K - exact) / exact) < 1e-8


def test_paper_main_result():
    f = idf.fit(idf.Inputs.from_frame(D), 1 / 3, 1 / 3, tb=2016)
    m = idf.metrics(f["resid"], np.log(D.Y.values))
    assert abs(f["x"][1] - 0.0385) < 5e-4 and abs(f["x"][2] - 0.0242) < 5e-4 and abs(m["MAPE"] - 1.32) < 0.01
