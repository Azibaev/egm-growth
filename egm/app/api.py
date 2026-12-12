"""EGM Studio hisoblash yadrosi: web-interfeys so'rovlarini egm modullariga bog'laydi.

Har bir funksiya JSON'ga aylantiriladigan lug'at qaytaradi. Ma'lumotlar CSV matni ko'rinishida beriladi
(ustunlar: year, Y, K, L, h, sK, delta); berilmasa, paketdagi O'zbekiston ma'lumotlari (2000–2025) olinadi.
"""
from __future__ import annotations
import io, math, pathlib, time
import numpy as np
import pandas as pd
from .. import identify as I, solver as S, optimize as O, forecast as Fc

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "data" / "uzb_dataset_2000_2025.csv"
REQUIRED = ["year", "Y", "K", "L", "h", "sK", "delta"]


def _frame(csv_text=None):
    D = pd.read_csv(io.StringIO(csv_text)) if csv_text else pd.read_csv(DEFAULT_CSV)
    D.columns = [c.strip() for c in D.columns]
    miss = [c for c in REQUIRED if c not in D.columns]
    if miss:
        raise ValueError("CSV faylda ustunlar yetishmaydi: " + ", ".join(miss))
    D = D[REQUIRED].dropna().sort_values("year").set_index("year")
    if len(D) < 10:
        raise ValueError("Kamida 10 yillik ma'lumot kerak")
    if (D[["Y", "K", "L", "h"]] <= 0).any().any():
        raise ValueError("Y, K, L, h musbat bo'lishi kerak")
    return D


def _r(x, k=6):
    return [None if (v is None or (isinstance(v, float) and not math.isfinite(v))) else round(float(v), k) for v in np.ravel(x)]


def data(csv_text=None):
    D = _frame(csv_text)
    return {"years": _r(D.index, 0), **{c: _r(D[c]) for c in D.columns},
            "n": len(D), "source": "foydalanuvchi fayli" if csv_text else "O'zbekiston, 2000–2025 (WDI, PWT 11.0, HDR)"}


def identify(csv_text=None, alpha=1 / 3, phi=1 / 3, brk="auto", dt=0.25, crit="aic"):
    """crit: uzilish yilini tanlash mezoni – "aic", "bic" (mustaqil xatolar) yoki "aic-ar", "bic-ar" (AR(1) xatolar, egm.breaks)."""
    t0 = time.perf_counter()
    D = _frame(csv_text); inp = I.Inputs.from_frame(D); yrs = inp.years; n = len(yrs)
    cands = [None] + list(range(int(yrs[0]) + 5, int(yrs[-1]) - 2))
    if brk == "none":
        cands = [None]
    elif brk not in ("auto", None):
        cands = [int(brk)]
    prof = []; best = None; rho = None
    if crit not in ("aic", "bic", "aic-ar", "bic-ar"):
        raise ValueError("Noma'lum mezon: " + str(crit))
    if brk == "auto" and crit != "aic":
        from .. import breaks as Bk
        sb = Bk.select_break(inp, yrs[-1], alpha, phi, tb_min=int(yrs[0]) + 5, min_after=3, dt=dt, crit=crit)
        tb = sb["tb"]; r = I.fit(inp, alpha, phi, tb=tb, dt=dt); rho = None if np.isnan(sb["rho"]) else float(sb["rho"])
        prof = [{"tb": t, "ssr": None, "aic": v} for t, v in sb["profile"].items()]
        best = (sb["ic"], tb, r); cands = []
    for tb in cands:
        r = I.fit(inp, alpha, phi, tb=tb, dt=dt)
        k = r["k"] + (tb is not None)
        aic = n * math.log(r["ssr"] / n) + 2 * k
        prof.append({"tb": tb, "ssr": r["ssr"], "aic": aic})
        if best is None or aic < best[0]:
            best = (aic, tb, r)
    aic, tb, r = best
    x = r["x"]
    lnYm = I.simulate(inp, alpha, phi, *x, tb, dt=dt)[0] if tb is not None else I.simulate(inp, alpha, phi, *x, dt=dt)[0]
    met = I.metrics(r["resid"], inp.lnY)
    F = None
    if tb is not None:  # uzilish uchun F-statistika (uzilishsiz modelga nisbatan)
        r0 = I.fit(inp, alpha, phi, tb=None, dt=dt)
        F = (r0["ssr"] - r["ssr"]) / (r["ssr"] / (n - 3))
    names = ["lnB0", "gamma"] if tb is None else ["lnB0", "gamma1", "gamma2"]
    return {"years": _r(yrs, 0), "Y": _r(np.exp(inp.lnY), 2), "Yhat": _r(np.exp(lnYm), 2),
            "resid_pct": _r(100 * (inp.lnY - lnYm), 3), "tb": tb,
            "params": [{"name": nm, "value": float(v), "se": float(s)} for nm, v, s in zip(names, x, r["se"])],
            "metrics": {k: float(v) for k, v in met.items()}, "F": F, "aic": aic,
            "profile": [{"tb": p["tb"], "aic": p["aic"]} for p in prof if p["tb"] is not None],
            "aic_nobreak": next((p["aic"] for p in prof if p["tb"] is None), None),
            "crit": crit if brk == "auto" else None, "rho": rho,
            "alpha": alpha, "phi": phi, "seconds": time.perf_counter() - t0}


def solvers(test="bernoulli"):
    """Yaqinlashish tartibi va DP45 ish–aniqlik diagrammasi (analitik yechimli test)."""
    s, a, m, k0, T = 0.30, 1 / 3, 0.085, 1.0, 60.0
    f = lambda t, k: s * k ** a - m * k
    te = np.arange(0, T + 1e-9, 1.0); ex = S.solow_exact(te, k0, s, a, m)
    H = [1, .5, .25, .125, .0625, .03125]
    conv = {}
    for meth in ["euler", "heun", "rk4"]:
        e = [float(np.max(np.abs(S.fixed_step(f, te, [k0], h, meth)["y"][:, 0] - ex) / ex)) for h in H]
        conv[meth] = {"h": H, "err": e, "order": float(np.mean(np.diff(np.log(e)) / np.diff(np.log(H))))}
    exT = S.solow_exact(T, k0, s, a, m); dp = []
    for rt in 10.0 ** -np.arange(3, 13):
        t1 = time.perf_counter(); r = S.dopri45(f, [0, T], [k0], rtol=rt, atol=rt * 1e-3)
        dp.append({"rtol": rt, "err": abs(r["y"][-1, 0] - exT) / exT, "nfev": r["nfev"], "ms": 1000 * (time.perf_counter() - t1)})
    rk = []
    for h in [2, 1, .5, .25, .125, .0625]:
        r = S.fixed_step(f, [0, T], [k0], h, "rk4"); rk.append({"h": h, "err": abs(r["y"][-1, 0] - exT) / exT, "nfev": r["nfev"]})
    return {"conv": conv, "dp45": dp, "rk4": rk}


def optimize(rho=0.03, sH_fixed=0.06, N=20, mode="sK"):
    t0 = time.perf_counter(); p = O.Params()
    A = np.array([[1 - p.alpha, -p.phi], [-p.alpha, 1 - p.phi]])
    a_ = 2.38; b_ = (0.06 / p.mH) * a_ / (0.34 / p.mK)
    lk, lh = np.linalg.solve(A, [math.log(a_), math.log(b_)]); k0, h0 = math.exp(lk), math.exp(lh)
    W0 = O.simulate(p, k0, h0, np.full(N, .34), np.full(N, .06), 100.0, 0.25, rho)
    from scipy.optimize import minimize
    if mode == "both":
        r = O.optimize_path(p, k0, h0, N=N, rho=rho); sK, sH = r.x[:N], r.x[N:]
    else:
        obj = lambda x: -O.simulate(p, k0, h0, x, np.full(N, sH_fixed), 100.0, 0.25, rho)
        r = minimize(obj, np.full(N, 0.3), method="SLSQP", bounds=[(1e-3, 0.9)] * N, options={"ftol": 1e-12, "maxiter": 1000, "eps": 1e-7})
        sK, sH = r.x, np.full(N, sH_fixed)
    from scipy.optimize import minimize_scalar
    if mode == "both":
        mg = list(O.modified_golden_rule(p, rho))
    else:  # s_H qayd etilganda yopiq formula yo'q: eng yaxshi o'zgarmas s_K sonli topiladi
        bc = minimize_scalar(lambda x: -O.simulate(p, k0, h0, np.full(N, x), np.full(N, sH_fixed), 100.0, 0.25, rho),
                             bounds=(0.05, 0.8), method="bounded", options={"xatol": 1e-5})
        mg = [float(bc.x), sH_fixed]
    return {"t": _r(np.arange(N) * 100 / N, 2), "sK": _r(sK, 4), "sH": _r(sH, 4), "mgr": mg, "mode": mode,
            "golden": [p.alpha, p.phi], "cond_golden": p.alpha * (1 - sH_fixed) / (1 - p.phi),
            "ce_pct": O.consumption_equivalent(-r.fun, W0, rho), "nit": int(r.nit), "seconds": time.perf_counter() - t0}


def forecast(csv_text=None, scenarios=(0.30, 0.34, 0.39), H=5, rmse=None):
    """ODT+ARIMA(d=1) stsenariy prognozi; oraliqlar berilgan RMSE_h bo'yicha (bo'lmasa, qoldiq bo'yicha taxminiy)."""
    t0 = time.perf_counter(); D = _frame(csv_text); inp = I.Inputs.from_frame(D); yrs = inp.years
    gL = float(np.mean(np.diff(np.log(inp.L[-3:])))); gh = float(np.mean(np.diff(np.log(inp.h[-6:]))))
    yF = np.r_[yrs, yrs[-1] + np.arange(1, H + 1)]; out = {}
    for sk in scenarios:
        ie = I.Inputs(yF, np.r_[inp.lnY, np.full(H, np.nan)], np.r_[inp.sK, np.full(H, sk)], np.r_[inp.delta, np.full(H, inp.delta[-1])],
                      np.r_[inp.L, inp.L[-1] * np.exp(gL * np.arange(1, H + 1))], np.r_[inp.h, inp.h[-1] * np.exp(gh * np.arange(1, H + 1))], inp.K0)
        tr = Fc.trend_fit(ie, yrs[-1]); trend = tr["lnY_hat"]; n = len(yrs)
        e = (inp.lnY - trend[:n]); de = np.diff(e); m = Fc.arma_select(de)
        f = trend[n:] + e[-1] + np.cumsum(Fc.arma_forecast(m, de, H))
        out[str(sk)] = {"lnY": f.tolist(), "tb": tr["tb"]}
    if rmse is None:
        sd = float(np.std(np.diff(inp.lnY - trend[:n]))); rmse = [sd * math.sqrt(h) for h in range(1, H + 1)]; src = "taxminiy (qoldiq bo'yicha)"
    else:
        rmse = list(rmse)[:H]; src = "siljuvchi sinov"
    base = np.array(out[str(scenarios[len(scenarios) // 2])]["lnY"])
    return {"years_hist": _r(yrs, 0), "Y_hist": _r(np.exp(inp.lnY), 2), "years_f": _r(yF[-H:], 0),
            "scen": {k: _r(np.exp(v["lnY"]), 2) for k, v in out.items()}, "tb": out[str(scenarios[0])]["tb"],
            "lo95": _r(np.exp(base - 1.96 * np.array(rmse)), 2), "hi95": _r(np.exp(base + 1.96 * np.array(rmse)), 2),
            "rmse_src": src, "seconds": time.perf_counter() - t0}


def default_rmse():
    p = ROOT / "results" / "ch3_rmse_h5.csv"
    if p.exists():
        R = pd.read_csv(p); return R["hyb"].tolist()
    return None
