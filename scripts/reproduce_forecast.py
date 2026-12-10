"""§3.3 natijalarini qayta tiklash: siljuvchi boshlanish nuqtali prognoz va 2026–2030 stsenariylari.

python scripts/reproduce_forecast.py  ->  results/ch3_forecast_*.csv
"""
import sys, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from egm import identify as I, forecast as Fc

D = pd.read_csv(ROOT / "data/uzb_dataset_2000_2025.csv").set_index("year")
inp = I.Inputs.from_frame(D); yrs = inp.years; lnY = inp.lnY; X = Fc.exog(inp)
ORIGINS = list(range(2012, 2025))


def d1_forecasts(inp_, T0, H):
    i0 = int(np.where(inp_.years == T0)[0][0])
    tr = Fc.trend_fit(inp_, T0); trend = tr["lnY_hat"]; e = (inp_.lnY - trend)[:i0 + 1]; de = np.diff(e)
    base = trend[i0 + 1:i0 + 1 + H]; m = Fc.arma_select(de)
    fc = {"ODT+IC": base + e[-1], "ODT+ARIMA(d=1)": base + e[-1] + np.cumsum(Fc.arma_forecast(m, de, H))}
    gz, _ = Fc.gbm_fit_forecast(np.r_[0.0, de], Fc.exog(inp_), H); fc["ODT+GBM(d=1)"] = base + e[-1] + np.cumsum(gz)
    gu, _ = Fc.gbm_fit_forecast(np.r_[0.0, m["u"]], Fc.exog(inp_), H); fc["ODT+ARIMA+GBM(d=1)"] = fc["ODT+ARIMA(d=1)"] + np.cumsum(gu)
    return fc, tr, m


rows = Fc.rolling_origin(inp, ORIGINS, H=3)
for T0 in ORIGINS:
    i0 = int(np.where(yrs == T0)[0][0]); Hh = min(3, len(yrs) - 1 - i0)
    fc, tr, _ = d1_forecasts(inp, T0, Hh)
    for k, v in fc.items():
        for h in range(Hh):
            rows.append(dict(origin=T0, h=h + 1, year=int(yrs[i0 + 1 + h]), method=k, err=float(lnY[i0 + 1 + h] - v[h]), tb=tr["tb"]))
E = pd.DataFrame(rows); E.to_csv(ROOT / "results/ch3_forecast_errors.csv", index=False)
S = E.assign(ae=100 * np.abs(1 - np.exp(-E.err)), se=E.err ** 2)
tab = S.groupby(["method", "h"]).agg(RMSE=("se", lambda x: 100 * np.sqrt(x.mean())), MAPE=("ae", "mean")).unstack("h")
tab.to_csv(ROOT / "results/ch3_forecast_accuracy.csv"); print(tab.round(2))
for a, b in [(2013, 2019), (2020, 2025)]:
    sub = E[(E.h == 1) & E.year.between(a, b)]
    print(a, b, sub.groupby("method").err.apply(lambda x: round(100 * np.sqrt((x ** 2).mean()), 2)).to_dict())

# 5 yillik gorizont bo'yicha RMSE (prognoz oraliqlari uchun)
r5 = []
for T0 in ORIGINS:
    i0 = int(np.where(yrs == T0)[0][0]); Hh = min(5, len(yrs) - 1 - i0)
    fc, _, _ = d1_forecasts(inp, T0, Hh)
    for h in range(Hh):
        r5.append(dict(h=h + 1, err=lnY[i0 + 1 + h] - fc["ODT+ARIMA(d=1)"][h]))
rm = pd.DataFrame(r5).groupby("h").err.apply(lambda x: np.sqrt((x ** 2).mean())).values

# 2026–2030 stsenariylari
nF = 5; yF = np.arange(2000, 2031).astype(float)
gL = np.mean(np.diff(np.log(inp.L[-3:]))); gh = np.mean(np.diff(np.log(inp.h[-6:])))
out = pd.DataFrame({"year": range(2026, 2031)})
for sk in (0.30, 0.34, 0.39):
    ie = I.Inputs(yF, np.r_[lnY, np.full(nF, np.nan)], np.r_[inp.sK, np.full(nF, sk)], np.r_[inp.delta, np.full(nF, inp.delta[-1])],
                  np.r_[inp.L, inp.L[-1] * np.exp(gL * np.arange(1, nF + 1))], np.r_[inp.h, inp.h[-1] * np.exp(gh * np.arange(1, nF + 1))], inp.K0)
    f = d1_forecasts(ie, 2025, nF)[0]["ODT+ARIMA(d=1)"]
    out[f"Y_sK{sk}"] = np.exp(f); out[f"g_sK{sk}"] = 100 * np.diff(np.r_[lnY[-1], f])
    if sk == 0.34:
        out["lo95"] = np.exp(f - 1.96 * rm); out["hi95"] = np.exp(f + 1.96 * rm)
out["Y_RW"] = np.exp(lnY[-1] + np.diff(lnY).mean() * np.arange(1, nF + 1))
out.to_csv(ROOT / "results/ch3_forecast_2026_2030.csv", index=False)
print((out.set_index("year") / 1).round(2)); print("RMSE_h, %:", np.round(100 * rm, 2))
