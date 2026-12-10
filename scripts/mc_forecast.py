"""Monte Karlo tajribasi: gibrid ODT prognozi qachon sodda modellardan ustun keladi?

Sintetik ln Y = ODT yechimi (haqiqiy O'zbekiston tashqi ta'sirlari bilan) + AR(1) shovqin.
Stsenariylar: 'break' – 2-model parametrlari (γ1=0.0385, γ2=0.0242, t_b=2016);
              'nobreak' – yagona trend γ=0.0341.
Har bir takrorda § 3.3 dagi siljuvchi boshlanish nuqtali sinov (2012–2024, h=1..3) bajariladi.

python scripts/mc_forecast.py NREP OUT.csv
"""
import sys, pathlib, time
import numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from egm import identify as I, forecast as Fc

D = pd.read_csv(ROOT / "data/uzb_dataset_2000_2025.csv").set_index("year")
BASE = I.Inputs.from_frame(D)
A = P = 1 / 3
ORIGINS = list(range(2012, 2025)); H = 3
PHI, SD_E = 0.7, 0.0187            # qoldiq inersiyasi va standart chetlanishi (2-model qoldiqlari darajasida)
SIG_U = SD_E * np.sqrt(1 - PHI ** 2)
TRUE = {"break": (9.5174, 0.0385, 0.0242, 2016), "nobreak": (9.5174, 0.0341, None, None)}


def synth(scen, rng):
    b0, g1, g2, tb = TRUE[scen]
    lnY = I.simulate(BASE, A, P, b0, g1, g2, tb, dt=0.25)[0]
    e = np.zeros(len(lnY)); e[0] = rng.normal(0, SD_E)
    for t in range(1, len(e)):
        e[t] = PHI * e[t - 1] + rng.normal(0, SIG_U)
    inp = I.Inputs(BASE.years, lnY + e, BASE.sK, BASE.delta, BASE.L, BASE.h, BASE.K0)
    return inp


CRIT = "aic"


def one_rep(args):
    scen, seed, CRIT = args
    rng = np.random.default_rng(seed); inp = synth(scen, rng)
    yrs, lnY, X = inp.years, inp.lnY, Fc.exog(inp); rows = []
    for T0 in ORIGINS:
        i0 = int(np.where(yrs == T0)[0][0]); Hh = min(H, len(yrs) - 1 - i0)
        tr = Fc.trend_fit(inp, T0, crit=CRIT); trend = tr["lnY_hat"]; e = (lnY - trend)[:i0 + 1]; de = np.diff(e)
        base = trend[i0 + 1:i0 + 1 + Hh]
        g = np.diff(lnY[:i0 + 1])
        fc = {"RW+drift": lnY[i0] + g.mean() * np.arange(1, Hh + 1)}
        ga = g - g.mean(); mg = Fc.arma_fit(ga, 1, 0); fc["ARIMA(1,1,0)"] = lnY[i0] + np.cumsum(g.mean() + Fc.arma_forecast(mg, ga, Hh))
        fc["ODT"] = base
        fc["ODT+IC"] = base + e[-1]
        m = Fc.arma_select(de); fc["ODT+ARIMA(d=1)"] = base + e[-1] + np.cumsum(Fc.arma_forecast(m, de, Hh))
        if CRIT == "aic":
            gu, _ = Fc.gbm_fit_forecast(np.r_[0.0, m["u"]], X, Hh); fc["ODT+ARIMA+GBM(d=1)"] = fc["ODT+ARIMA(d=1)"] + np.cumsum(gu)
        for k, v in fc.items():
            for h in range(Hh):
                rows.append((scen, seed, T0, h + 1, int(yrs[i0 + 1 + h]), k, float(lnY[i0 + 1 + h] - v[h]), tr["tb"] if tr["tb"] else 0))
    return rows


if __name__ == "__main__":
    nrep = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/ch3_mc_errors.csv"
    crit = sys.argv[3] if len(sys.argv) > 3 else "aic"
    jobs = [(s, 1000 * (i + 1) + (0 if s == "break" else 500), crit) for s in ("break", "nobreak") for i in range(nrep)]
    t0 = time.time()
    with Pool(2) as pool:
        res = pool.map(one_rep, jobs, chunksize=1)
    rows = [r for rr in res for r in rr]
    E = pd.DataFrame(rows, columns=["scen", "seed", "origin", "h", "year", "method", "err", "tb"])
    E.to_csv(out, index=False)
    S = E.assign(se=E.err ** 2).groupby(["scen", "method", "h"]).se.mean().pipe(lambda s: 100 * np.sqrt(s)).unstack("h")
    print(S.round(2)); print("vaqt %.0f s" % (time.time() - t0))
