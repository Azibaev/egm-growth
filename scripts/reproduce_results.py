"""Reproduce Tables 2-4 and the break tests of the paper. Writes CSV files to results/."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import egm.identify as idf
from egm.data.construct import build_dataset

OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
raw = pd.read_csv(ROOT / "data/raw/uzb_inputs.csv", index_col="year")
D = build_dataset(raw)
inp = idf.Inputs.from_frame(D)
years = D.index.values
a = p = 1 / 3
aic = lambda f, extra=0: f["n"] * np.log(f["ssr"] / f["n"]) + 2 * (f["k"] + extra)  # extra=1 counts the estimated break year

# Table 2: Model 1 and Model 2
f1 = idf.fit(inp, a, p)
prof = pd.DataFrame([(tb, idf.fit(inp, a, p, tb=tb)["ssr"]) for tb in range(2005, 2022)], columns=["break_year", "SSR"])
prof.to_csv(OUT / "break_profile.csv", index=False)
tb = int(prof.loc[prof.SSR.idxmin(), "break_year"])
f2 = idf.fit(inp, a, p, tb=tb)
m1, m2 = idf.metrics(f1["resid"], inp.lnY), idf.metrics(f2["resid"], inp.lnY)
F = (f1["ssr"] - f2["ssr"]) / (f2["ssr"] / (f2["n"] - 3))
t2 = pd.DataFrame({
    "Model 1": {"gamma1": f1["x"][1], "se_gamma1": f1["se"][1], "gamma2": np.nan, "se_gamma2": np.nan, "break_year": np.nan, **m1, "AIC": aic(f1)},
    "Model 2": {"gamma1": f2["x"][1], "se_gamma1": f2["se"][1], "gamma2": f2["x"][2], "se_gamma2": f2["se"][2], "break_year": tb, **m2, "AIC": aic(f2, extra=1)}})
t2.to_csv(OUT / "table2_estimates.csv")
print(t2.round(4).to_string()); print(f"Break test F = {F:.1f}")

# Pseudo out-of-sample test of Model 1: fit 2000-2018, simulate to 2025
fo = idf.fit(inp, a, p, mask=years <= 2018)
lnYm, _ = idf.simulate(inp, a, p, *fo["x"])
err = 100 * np.expm1(lnYm - inp.lnY)[years > 2018]
print(f"Out-of-sample 2019-2025: gamma = {fo['x'][1]:.4f}, MAPE = {np.mean(np.abs(err)):.2f} %, errors % = {np.round(err, 2)}")

# Table 3: robustness of the break
def row(inp_, tb_, mask=None):
    b, o = idf.fit(inp_, a, p, tb=tb_, mask=mask), idf.fit(inp_, a, p, mask=mask)
    lny = inp_.lnY if mask is None else inp_.lnY[mask]
    return dict(gamma1=b["x"][1], se1=b["se"][1], gamma2=b["x"][2], se2=b["se"][2],
                slowdown_pp=100 * (b["x"][1] - b["x"][2]), F=(o["ssr"] - b["ssr"]) / (b["ssr"] / (b["n"] - 3)),
                MAPE=idf.metrics(b["resid"], lny)["MAPE"])
inp_g = idf.Inputs.from_frame(build_dataset(raw, investment="NE.GDI.TOTL.ZS"))
tb_g = min(range(2008, 2022), key=lambda t: idf.fit(inp_g, a, p, tb=t)["ssr"])
t3 = pd.DataFrame({"Baseline (2016)": row(inp, 2016), "Break 2017": row(inp, 2017), "2020 excluded": row(inp, 2016, years != 2020),
                   "GCF, 2016": row(inp_g, 2016), f"GCF, {tb_g}": row(inp_g, tb_g)}).T
t3.to_csv(OUT / "table3_robustness.csv"); print(t3.round(4).to_string())

# Table 4: sensitivity of Model 1 to alpha and phi
rows = []
for aa in [0.25, 1 / 3, 0.40, 0.50, 0.58]:
    for pp in [0.20, 1 / 3, 0.40]:
        if aa + pp >= 0.95:
            continue
        f = idf.fit(inp, aa, pp); m = idf.metrics(f["resid"], inp.lnY)
        rows.append(dict(alpha=aa, phi=pp, gamma=f["x"][1], se_gamma=f["se"][1], MAPE=m["MAPE"], R2=m["R2"], DW=m["DW"]))
t4 = pd.DataFrame(rows); t4.to_csv(OUT / "table4_sensitivity.csv", index=False); print(t4.round(4).to_string())

# Step-size check of the RK4 solver
x05 = idf.fit(inp, a, p, tb=2016)["x"]
from scipy.optimize import least_squares
tight = dict(xtol=1e-14, ftol=1e-14, gtol=1e-14)
x05 = least_squares(lambda q: idf.simulate(inp, a, p, q[0], q[1], q[2], 2016, dt=0.05)[0] - inp.lnY, x05 + 1e-3, **tight).x
r = least_squares(lambda q: idf.simulate(inp, a, p, q[0], q[1], q[2], 2016, dt=0.025)[0] - inp.lnY, x05 + 1e-3, **tight)
print(f"Max change of estimates when dt is halved: {np.abs(r.x - x05).max():.1e}")
