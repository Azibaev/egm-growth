"""Monte Karlo: uzilish tanlash mezonlarini solishtirish (klassik AIC/BIC va AR(1) xatoli AIC-AR/BIC-AR).

Sintetik qatorlar scripts/mc_forecast.py dagi kabi: haqiqiy O'zbekiston tashqi ta'sirlari bilan ODT yechimi + AR(1) shovqin.
Har bir takror va boshlanish nuqtasi T0 ∈ {2012,…,2024} uchun har bir mezon tanlagan uzilish yili va
shu trend asosidagi ODT+IC hamda ODT+ARIMA(d=1) prognozlarining h=1..3 xatolari yoziladi.

python scripts/mc_breaks.py NREP OUT.csv [PHI]
"""
import sys, pathlib, time
import numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from egm import identify as I, forecast as Fc, breaks as B

D = pd.read_csv(ROOT / "data/uzb_dataset_2000_2025.csv").set_index("year")
BASE = I.Inputs.from_frame(D)
A = P = 1 / 3
ORIGINS = list(range(2012, 2025)); H = 3
SD_E = 0.0187
TRUE = {"break": (9.5174, 0.0385, 0.0242, 2016), "nobreak": (9.5174, 0.0341, None, None)}
CRITS = ("aic", "bic", "aic-ar", "bic-ar")


def synth(scen, rng, phi):
    b0, g1, g2, tb = TRUE[scen]
    lnY = I.simulate(BASE, A, P, b0, g1, g2, tb, dt=0.25)[0]
    sig_u = SD_E * np.sqrt(1 - phi ** 2)
    e = np.zeros(len(lnY)); e[0] = rng.normal(0, SD_E)
    for t in range(1, len(e)):
        e[t] = phi * e[t - 1] + rng.normal(0, sig_u)
    return I.Inputs(BASE.years, lnY + e, BASE.sK, BASE.delta, BASE.L, BASE.h, BASE.K0)


def trend_from(inp, tb, x):
    if tb is None:
        return I.simulate(inp, A, P, x[0], x[1], dt=0.25)[0]
    return I.simulate(inp, A, P, x[0], x[1], x[2], tb, dt=0.25)[0]


def one_rep(args):
    scen, seed, phi = args
    rng = np.random.default_rng(seed); inp = synth(scen, rng, phi)
    yrs, lnY = inp.years, inp.lnY; rows = []
    for T0 in ORIGINS:
        i0 = int(np.where(yrs == T0)[0][0]); Hh = min(H, len(yrs) - 1 - i0)
        for c in CRITS:
            s = B.select_break(inp, T0, crit=c)
            trend = trend_from(inp, s["tb"], s["x"]); e = (lnY - trend)[:i0 + 1]; de = np.diff(e)
            base = trend[i0 + 1:i0 + 1 + Hh]
            fc = {"ODT+IC": base + e[-1]}
            m = Fc.arma_select(de); fc["ODT+ARIMA(d=1)"] = base + e[-1] + np.cumsum(Fc.arma_forecast(m, de, Hh))
            for k, v in fc.items():
                for h in range(Hh):
                    rows.append((scen, phi, seed, T0, h + 1, c, k, float(lnY[i0 + 1 + h] - v[h]), s["tb"] or 0))
        g = np.diff(lnY[:i0 + 1]); rw = lnY[i0] + g.mean() * np.arange(1, Hh + 1)
        for h in range(Hh):
            rows.append((scen, phi, seed, T0, h + 1, "-", "RW+drift", float(lnY[i0 + 1 + h] - rw[h]), 0))
    return rows


if __name__ == "__main__":
    nrep = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/m4_mc_breaks.csv"
    phi = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
    jobs = [(s, 1000 * (i + 1) + (0 if s == "break" else 500), phi) for s in ("break", "nobreak") for i in range(nrep)]
    t0 = time.time()
    with Pool(2) as pool:
        res = pool.map(one_rep, jobs, chunksize=1)
    E = pd.DataFrame([r for rr in res for r in rr], columns=["scen", "phi", "seed", "origin", "h", "crit", "method", "err", "tb"])
    E.to_csv(out, index=False)
    print("vaqt %.0f s" % (time.time() - t0))
