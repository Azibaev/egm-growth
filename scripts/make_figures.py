"""Reproduce Figures 1 and 2 of the paper (results/fig1_fit.png, results/fig2_break.png)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import egm.identify as idf
from egm.data.construct import build_dataset

OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
D = build_dataset(pd.read_csv(ROOT / "data/raw/uzb_inputs.csv", index_col="year"))
inp = idf.Inputs.from_frame(D); yrs = D.index.values; a = p = 1 / 3
f1, f2 = idf.fit(inp, a, p), idf.fit(inp, a, p, tb=2016)
lm1, _ = idf.simulate(inp, a, p, *f1["x"]); lm2, _ = idf.simulate(inp, a, p, *f2["x"], 2016)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.35))
ax1.plot(yrs, D.Y / 1e12, "o", color="0.15", ms=3.2, label="Observed")
ax1.plot(yrs, np.exp(lm1) / 1e12, "-", color="#9aa7b8", lw=1.5, label="Model 1 (single trend)")
ax1.plot(yrs, np.exp(lm2) / 1e12, "-", color="#c0392b", lw=1.7, label="Model 2 (break in 2016)")
ax1.set(xlabel="Year", ylabel="Real GDP, trillion soum"); ax1.set_title("a   The model reproduces real GDP", loc="left"); ax1.legend(loc="upper left")
ax2.axhline(0, color="0.6", lw=0.8); ax2.axvline(2016, color="0.6", lw=0.8, ls=":")
ax2.plot(yrs, 100 * np.expm1(f1["resid"]), "-o", color="#9aa7b8", ms=2.8, lw=1.1, label="Model 1")
ax2.plot(yrs, 100 * np.expm1(f2["resid"]), "-o", color="#c0392b", ms=2.8, lw=1.1, label="Model 2")
ax2.set_ylim(-7.5, 5.5); ax2.set(xlabel="Year", ylabel="Relative error, %"); ax2.set_title("b   The break halves the error", loc="left")
ax2.legend(loc="lower center", ncol=2); fig.savefig(OUT / "fig1_fit.png"); plt.close(fig)

prof = [(tb, idf.fit(inp, a, p, tb=tb)["ssr"]) for tb in range(2005, 2022)]
R = pd.read_csv(OUT / "table3_robustness.csv", index_col=0)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.55, width_ratios=[1, 1.25]))
tb_, ss_ = zip(*prof); i = int(np.argmin(ss_))
ax1.plot(tb_, ss_, "-o", color="0.3", ms=3, lw=1.1); ax1.plot(tb_[i], ss_[i], "o", color="#c0392b", ms=5)
ax1.set(xlabel="Candidate break year", ylabel="Residual sum of squares"); ax1.set_title("a   Best fit for a 2016-2017 break", loc="left")
yy = np.arange(len(R))[::-1]
ax2.errorbar(100 * R.gamma1, yy + 0.12, xerr=196 * R.se1, fmt="o", mfc="white", color="0.35", ms=4, lw=1, label="Before break")
ax2.errorbar(100 * R.gamma2, yy - 0.12, xerr=196 * R.se2, fmt="o", color="#c0392b", ms=4, lw=1, label="After break")
ax2.set_yticks(yy); ax2.set_yticklabels(R.index); ax2.set_xlabel("TFP growth, % per year"); ax2.set_xlim(0.5, 4.4)
ax2.set_title("b   TFP growth slows in every variant", loc="left"); ax2.legend(loc="lower left")
fig.savefig(OUT / "fig2_break.png"); plt.close(fig)
print("Figures written to results/")
