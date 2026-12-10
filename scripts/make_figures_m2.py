"""M2 maqolasi (ingliz tilida) uchun rasmlar va jadval raqamlari: Runge–Kutta tajribalari va jamg'arish me'yorlarini optimallashtirish.

python scripts/make_figures_m2.py OUTDIR  ->  m2_fig1.(png|eps), m2_fig2.(png|eps), m2_numbers.json
"""
import sys, json, math, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, LogLocator, FixedLocator, FixedFormatter
from scipy.optimize import minimize, minimize_scalar
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from egm import solver as S, identify as I, optimize as O

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "."); out.mkdir(parents=True, exist_ok=True)
NUM = {}

# ---------- 1-test: Bernulli ----------
s, a1, m, k0, T = 0.30, 1 / 3, 0.085, 1.0, 60.0
fb = lambda t, k: s * k ** a1 - m * k
te = np.arange(0, T + 1e-9, 1.0); ex = S.solow_exact(te, k0, s, a1, m)
H = [1, .5, .25, .125, .0625, .03125]
conv = {meth: [float(np.max(np.abs(S.fixed_step(fb, te, [k0], h, meth)["y"][:, 0] - ex) / ex)) for h in H] for meth in ["euler", "heun", "rk4"]}
NUM["conv"] = conv
exT = S.solow_exact(T, k0, s, a1, m)
dp = [S.dopri45(fb, [0, T], [k0], rtol=rt, atol=rt * 1e-3) for rt in 10.0 ** -np.arange(3, 13)]
dp_err = [abs(r["y"][-1, 0] - exT) / exT for r in dp]; dp_nf = [r["nfev"] for r in dp]
rk = [S.fixed_step(fb, [0, T], [k0], h, "rk4") for h in [2, 1, .5, .25, .125, .0625]]
rk_err = [abs(r["y"][-1, 0] - exT) / exT for r in rk]; rk_nf = [r["nfev"] for r in rk]
NUM["dp45"] = dict(rtol=list(10.0 ** -np.arange(3, 13)), err=dp_err, nfev=dp_nf, acc=[r["naccept"] for r in dp], rej=[r["nreject"] for r in dp])
NUM["rk4_end"] = dict(err=rk_err, nfev=rk_nf)

# ---------- 3-test: O'zbekiston, tugunlar ----------
D = pd.read_csv(ROOT / "data/uzb_dataset_2000_2025.csv").set_index("year"); inp = I.Inputs.from_frame(D)
r2 = I.fit(inp, 1 / 3, 1 / 3, tb=2016); lnB0, g1, g2 = r2["x"]
yrs = inp.years; t0 = yrs[0]; lin = lambda arr, t: np.interp(t, yrs, arr)
def f(t, K):
    lnB = lnB0 + g1 * (t - t0) + (g2 - g1) * max(t - 2016, 0.0)
    return lin(inp.sK, t) * K ** (1 / 3) * lin(inp.h, t) ** (1 / 3) * lin(inp.L, t) ** (2 / 3) * math.exp(lnB) - lin(inp.delta, t) * K
ref = S.dopri45(f, yrs, [inp.K0], rtol=1e-13, atol=1e-6)["y"][-1, 0]
def rk4_end(h):
    t, y = yrs[0], inp.K0
    while t < yrs[-1] - 1e-12:
        hh = min(h, yrs[-1] - t)
        k1 = f(t, y); k2 = f(t + hh / 2, y + hh / 2 * k1); k3 = f(t + hh / 2, y + hh / 2 * k2); k4 = f(t + hh, y + hh * k3)
        y += hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += hh
    return abs(math.log(y) - math.log(ref))
HN = [0.3, 0.15, 0.075, 0.0375, 0.01875]; HA = [0.25, 0.125, 0.0625, 0.03125]
NUM["nonaligned"] = dict(h=HN, err=[rk4_end(h) for h in HN]); NUM["aligned"] = dict(h=HA, err=[rk4_end(h) for h in HA])

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.5), constrained_layout=True)
for meth, mk, lab in [("euler", "o", "Euler"), ("heun", "s", "Heun"), ("rk4", "^", "RK4")]:
    ax[0].loglog(H, conv[meth], marker=mk, color="k", mfc="white", lw=1, ms=4, label=lab)
ax[0].set_xlabel("Step h, years"); ax[0].set_ylabel("Max relative error"); ax[0].legend(loc="lower right", frameon=False)
ax[0].xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1])); ax[0].xaxis.set_major_formatter(FixedFormatter(["0.03", "0.1", "0.3", "1"]))
ax[1].loglog(rk_nf, rk_err, "^-", color="k", mfc="white", lw=1, ms=4, label="RK4")
ax[1].loglog(dp_nf, dp_err, "D-", color="k", lw=1, ms=3.5, label="DP45")
ax[1].set_xlabel("Function evaluations"); ax[1].set_ylabel("Relative error at t = 60"); ax[1].legend(loc="upper right", frameon=False)
ax[2].loglog(HN, NUM["nonaligned"]["err"], "v-", color="k", mfc="white", lw=1, ms=4, label="steps cross nodes")
ax[2].loglog(HA, NUM["aligned"]["err"], "^-", color="k", lw=1, ms=4, label="node-aligned")
ax[2].set_xlabel("Step h, years"); ax[2].set_ylabel("Error in ln K(2025)"); ax[2].legend(loc="lower right", frameon=False)
ax[2].set_ylim(1e-14, 6e-7); ax[2].yaxis.set_major_locator(FixedLocator([1e-13, 1e-11, 1e-9, 1e-7]))
ax[2].xaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2])); ax[2].xaxis.set_major_formatter(FixedFormatter(["0.02", "0.05", "0.1", "0.2"]))
for x, l in zip(ax, "abc"):
    x.xaxis.set_minor_formatter(NullFormatter()); x.yaxis.set_minor_formatter(NullFormatter()); x.margins(0.05)
    x.text(-0.2, 1.04, l, transform=x.transAxes, fontweight="bold", fontsize=9)
ax[0].yaxis.set_major_locator(LogLocator(base=10, numticks=5)); ax[1].yaxis.set_major_locator(LogLocator(base=10, numticks=5))
for ext in ("png", "eps", "pdf"):
    fig.savefig(out / f"m2_fig1.{ext}", dpi=600)
plt.close(fig)

# ---------- Optimallashtirish ----------
p = O.Params(); N = 20; Tz = 100.0
A = np.array([[1 - p.alpha, -p.phi], [-p.alpha, 1 - p.phi]])
a_ = 2.38; b_ = (0.06 / p.mH) * a_ / (0.34 / p.mK)
lk, lh = np.linalg.solve(A, [math.log(a_), math.log(b_)]); kk0, hh0 = math.exp(lk), math.exp(lh)
NUM["k0h0"] = [kk0, hh0]
res = {}
for rho in (0.02, 0.03, 0.05):
    rf = O.optimize_path(p, kk0, hh0, N=N, T=Tz, rho=rho)
    obj = lambda x: -O.simulate(p, kk0, hh0, x, np.full(N, 0.06), Tz, 0.25, rho)
    rk_ = minimize(obj, np.full(N, 0.3), method="SLSQP", bounds=[(1e-3, 0.9)] * N, options={"ftol": 1e-12, "maxiter": 1000, "eps": 1e-7})
    rc = minimize_scalar(lambda s_: obj(np.full(N, s_)), bounds=(0.01, 0.9), method="bounded", options={"xatol": 1e-8})
    W0 = O.simulate(p, kk0, hh0, np.full(N, .34), np.full(N, .06), Tz, 0.25, rho)
    res[rho] = dict(full=rf.x.tolist(), K=rk_.x.tolist(), sc=rc.x, CE_full=O.consumption_equivalent(-rf.fun, W0, rho),
                    CE_K=O.consumption_equivalent(-rk_.fun, W0, rho), CE_c=O.consumption_equivalent(-rc.fun, W0, rho), MGR=O.modified_golden_rule(p, rho))
NUM["opt"] = {str(k): v for k, v in res.items()}

fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.5), constrained_layout=True)
SK, SH = np.meshgrid(np.linspace(0.02, 0.7, 240), np.linspace(0.01, 0.6, 240))
C = np.where(SK + SH < 0.97, np.vectorize(lambda u, v: O.steady_state(p, u, v)[3])(SK, SH), np.nan)
cs = ax[0].contour(SK, SH, C, levels=[1, 2, 3, 4, 5, 6], colors="k", linewidths=0.6)
ax[0].clabel(cs, fontsize=6.5, fmt="%d", manual=[(0.62, 0.05), (0.6, 0.12), (0.55, 0.2), (0.5, 0.27), (0.45, 0.31), (0.38, 0.36)])
sh = np.linspace(0.01, 0.6, 50); ax[0].plot(p.alpha * (1 - sh) / (1 - p.phi), sh, "k--", lw=0.9)
ax[0].plot(1 / 3, 1 / 3, "k*", ms=8); ax[0].plot(0.34, 0.06, "ko", mfc="white", ms=5); ax[0].plot(0.47, 0.06, "ks", ms=4)
ax[0].annotate("golden rule", (1 / 3, 1 / 3), xytext=(0.36, 0.52), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5))
ax[0].annotate("2025", (0.34, 0.06), xytext=(0.12, 0.14), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5))
ax[0].set_xlabel("$s_K$"); ax[0].set_ylabel("$s_H$")
tt = np.repeat(np.arange(0, 105, 5), 2)[1:-1]; step = lambda x: np.repeat(x, 2)
for rho, ls in [(0.02, "-"), (0.03, "--"), (0.05, ":")]:
    ax[1].plot(tt, step(res[rho]["K"]), ls, color="k", lw=1, label=f"ρ = {rho:.2f}")
ax[1].axhline(0.34, color="0.5", lw=0.8); ax[1].text(58, 0.322, "2025: 0.34", fontsize=7, color="0.35")
ax[1].set_xlabel("Years after 2025"); ax[1].set_ylabel("Optimal $s_K(t)$, $s_H$ = 0.06"); ax[1].legend(loc="upper right", frameon=False); ax[1].set_ylim(0.22, 0.47)
rf = np.array(res[0.03]["full"]); mg = res[0.03]["MGR"]
ax[2].plot(tt, step(rf[:N]), "k-", lw=1, label="$s_K(t)$"); ax[2].plot(tt, step(rf[N:]), "k--", lw=1, label="$s_H(t)$")
ax[2].axhline(mg[0], color="0.5", lw=0.7); ax[2].axhline(mg[1], color="0.5", lw=0.7, ls=":")
ax[2].set_xlabel("Years after 2025"); ax[2].set_ylabel("Optimal rates, ρ = 0.03"); ax[2].legend(loc="upper right", frameon=False); ax[2].set_ylim(0, 0.6)
for x, l in zip(ax, "abc"):
    x.text(-0.2, 1.04, l, transform=x.transAxes, fontweight="bold", fontsize=9)
for ext in ("png", "eps", "pdf"):
    fig.savefig(out / f"m2_fig2.{ext}", dpi=600)
plt.close(fig)
json.dump(NUM, open(out / "m2_numbers.json", "w"), indent=1, default=float)
print(json.dumps({k: NUM[k] for k in ("nonaligned", "aligned", "k0h0")}, default=float))
for rho, r in res.items():
    print(rho, "full first", round(r["full"][0], 3), round(r["full"][N], 3), "last", round(r["full"][N - 1], 3), round(r["full"][-1], 3), "MGR", np.round(r["MGR"], 3),
          "K first/mid/last", round(r["K"][0], 3), round(r["K"][9], 3), round(r["K"][-1], 3), "sc", round(r["sc"], 4), "CE", round(r["CE_full"], 2), round(r["CE_K"], 2), round(r["CE_c"], 2))
