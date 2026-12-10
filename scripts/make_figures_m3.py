"""M3 (ingliz tilida) rasmlari: real ma'lumotlardagi prognoz xatolari, Monte Karlo natijalari, 2026–2030 stsenariylari.

python scripts/make_figures_m3.py OUTDIR
Kirish: results/ch3_forecast_errors.csv, results/ch3_forecast_2026_2030.csv, results/ch3_mc_errors.csv
"""
import sys, pathlib, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from egm import identify as I

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "."); out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
E = pd.read_csv(ROOT / "results/ch3_forecast_errors.csv")
STY = {"RW+drift": ("o", "-", "0.55", "Random walk with drift"), "ODT": ("s", "-", "k", "ODE"),
       "ODT+ARIMA(d=1)": ("^", "--", "k", "ODE+ARIMA, d=1"), "ODT+ARIMA+GBM": ("D", ":", "k", "ODE+ARIMA+GBM, d=0"),
       "ODT+IC": ("v", "-.", "k", "ODE+IC")}
P = E[E.h == 1].pivot_table(index="year", columns="method", values="err") * 100
tab = E.assign(se=E.err ** 2).groupby(["method", "h"]).se.mean().pipe(lambda s: 100 * np.sqrt(s)).unstack("h")

# 1-rasm: real ma'lumotlar
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.9), constrained_layout=True)
for m, (mk, ls, c, lab) in STY.items():
    if m != "ODT+IC":
        ax[0].plot(P.index, P[m], marker=mk, ls=ls, color=c, mfc="white", ms=3.5, lw=0.9)
    ax[1].plot([1, 2, 3], tab.loc[m].values, marker=mk, ls=ls, color=c, mfc="white", ms=4, lw=0.9, label=lab)
ax[0].axhline(0, color="0.7", lw=0.6); ax[0].axvspan(2015.5, 2019.5, color="0.92", lw=0)
ax[0].set_xlabel("Target year"); ax[0].set_ylabel("One-year-ahead error, %")
ax[1].set_xticks([1, 2, 3]); ax[1].set_xlabel("Horizon, years"); ax[1].set_ylabel("RMSE, %")
h_, l_ = ax[1].get_legend_handles_labels(); fig.legend(h_, l_, loc="outside lower center", ncol=3, frameon=False)
for x, l in zip(ax, "ab"):
    x.text(-0.14, 1.03, l, transform=x.transAxes, fontweight="bold", fontsize=9)
for ext in ("png", "eps", "pdf"):
    fig.savefig(out / f"m3_fig1.{ext}", dpi=600)
plt.close(fig)

# 2-rasm: Monte Karlo
M = pd.read_csv(ROOT / "results/ch3_mc_errors.csv")
mc = M.assign(se=M.err ** 2).groupby(["scen", "method", "h"]).se.mean().pipe(lambda s: 100 * np.sqrt(s)).unstack("h")
# kech aniqlanish: uzilishli stsenariyda prognoz yili bo'yicha h=1 RMSE
byyear = M[(M.h == 1)].assign(se=lambda d: d.err ** 2).groupby(["scen", "method", "year"]).se.mean().pipe(lambda s: 100 * np.sqrt(s))
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.9), constrained_layout=True)
for m in ["RW+drift", "ODT", "ODT+IC", "ODT+ARIMA(d=1)"]:
    mk, ls, c, lab = STY[m]
    s = byyear.loc[("break", m)]
    ax[0].plot(s.index, s.values, marker=mk, ls=ls, color=c, mfc="white", ms=3.5, lw=0.9, label=lab)
ax[0].axvspan(2015.5, 2019.5, color="0.92", lw=0)
ax[0].set_xlabel("Target year"); ax[0].set_ylabel("One-year-ahead RMSE, %")
meths = ["RW+drift", "ARIMA(1,1,0)", "ODT", "ODT+IC", "ODT+ARIMA(d=1)", "ODT+ARIMA+GBM(d=1)"]
labs = ["RW", "ARIMA", "ODE", "ODE+IC", "ODE+\nARIMA", "ODE+\nARIMA+GBM"]
x = np.arange(len(meths)); w = 0.38
ax[1].bar(x - w / 2, [mc.loc[("break", m), 1] for m in meths], w, color="0.35", label="break in 2016")
ax[1].bar(x + w / 2, [mc.loc[("nobreak", m), 1] for m in meths], w, color="white", edgecolor="k", lw=0.7, label="no break")
ax[1].set_xticks(x); ax[1].set_xticklabels(labs, fontsize=6.5); ax[1].set_ylabel("One-year-ahead RMSE, %")
ax[1].legend(loc="upper left", frameon=False)
h_, l_ = ax[0].get_legend_handles_labels(); ax[0].legend(h_, l_, loc="upper right", frameon=False, fontsize=6.5)
for xx, l in zip(ax, "ab"):
    xx.text(-0.14, 1.03, l, transform=xx.transAxes, fontweight="bold", fontsize=9)
for ext in ("png", "eps", "pdf"):
    fig.savefig(out / f"m3_fig2.{ext}", dpi=600)
plt.close(fig)

# 3-rasm: stsenariylar
D = pd.read_csv(ROOT / "data/uzb_dataset_2000_2025.csv").set_index("year"); inp = I.Inputs.from_frame(D)
F = pd.read_csv(ROOT / "results/ch3_forecast_2026_2030.csv"); T = 1e12; yy = np.arange(2025, 2031)
fig, ax = plt.subplots(figsize=(3.6, 2.7), constrained_layout=True)
ax.plot(inp.years[15:], np.exp(inp.lnY[15:]) / T, "ko-", ms=3, lw=1, label="Observed")
ax.fill_between(yy[1:], F.lo95 / T, F.hi95 / T, color="0.88", lw=0, label="95% interval")
for sk, ls in [(0.30, ":"), (0.34, "-"), (0.39, "--")]:
    ax.plot(yy, np.r_[np.exp(inp.lnY[-1]), F[f"Y_sK{sk}"]] / T, ls, color="k", lw=1, label=f"$s_K$ = {sk:.2f}")
ax.set_xlabel("Year"); ax.set_ylabel("Real GDP, trillion soum"); ax.legend(loc="upper left", frameon=False)
for ext in ("png", "eps", "pdf"):
    fig.savefig(out / f"m3_fig3.{ext}", dpi=600)
plt.close(fig)

summ = {"mc": {f"{s}|{m}": list(mc.loc[(s, m)].round(3)) for s, m in mc.index},
        "mc_year_break_h1": {m: {int(k): round(float(v), 3) for k, v in byyear.loc[("break", m)].items()} for m in ["RW+drift", "ODT", "ODT+IC", "ODT+ARIMA(d=1)"]},
        "tb_detect": M[(M.scen == "break") & (M.method == "ODT") & (M.h == 1)].groupby("origin").tb.apply(lambda s: float(np.mean((s >= 2015) & (s <= 2017)))).round(2).to_dict()}
json.dump(summ, open(out / "m3_numbers.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
