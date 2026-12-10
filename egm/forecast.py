"""Differensial model va qoldiqlarni statistik / mashinali o'qitish modellari asosidagi gibrid prognoz.

ln Y_t = ln Ŷ_t^{ODT}(θ) + e_t;  e_t – ARMA(p,q) va/yoki gradient busting (GBM) bilan modellashtiriladi.

Funksiyalar:
* ``trend_fit``      – o'quv oynasida ODT trendini baholaydi; uzilish yili AIC (yoki crit="bic" bilan BIC) bo'yicha tanlanadi.
* ``arma_fit``, ``arma_forecast`` – shartli kvadratlar yig'indisi (CSS) usulidagi ARMA(p,q), o'rtachasiz.
* ``gbm_fit_forecast`` – lag qoldiqlar va tashqi ta'sirlar o'sishi bo'yicha GBM, rekursiv ko'p qadamli prognoz.
* ``rolling_origin`` – siljuvchi boshlanish nuqtali baholash.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from sklearn.ensemble import GradientBoostingRegressor
from . import identify as I

ALPHA = PHI = 1 / 3
GBM_PARAMS = dict(n_estimators=200, learning_rate=0.05, max_depth=2, subsample=0.8, min_samples_leaf=2, random_state=0)


# ---------------- ODT trendi ----------------
def trend_fit(inp, T0, tb_min=2005, min_after=3, dt=0.25, crit="aic"):
    """inp.years ≤ T0 bo'yicha baholaydi; uzilishsiz va har bir t_b ∈ [tb_min, T0−min_after] varianti AIC bilan solishtiriladi.
    Qaytaradi: dict(lnY_hat butun davr uchun, tb, x, aic)."""
    mask = inp.years <= T0
    n = mask.sum()
    best = None
    cands = [None] + list(range(tb_min, int(T0) - min_after + 1))
    for tb in cands:
        r = I.fit(inp, ALPHA, PHI, tb=tb, mask=mask, dt=dt)
        k = r["k"] + (1 if tb is not None else 0)
        pen = 2 * k if crit == "aic" else k * np.log(n)   # "bic": Shvarts mezoni
        aic = n * np.log(r["ssr"] / n) + pen
        if best is None or aic < best["aic"]:
            best = dict(tb=tb, x=r["x"], aic=aic)
    x = best["x"]
    if best["tb"] is None:
        lnYh = I.simulate(inp, ALPHA, PHI, x[0], x[1], dt=dt)[0]
    else:
        lnYh = I.simulate(inp, ALPHA, PHI, x[0], x[1], x[2], best["tb"], dt=dt)[0]
    best["lnY_hat"] = lnYh
    return best


# ---------------- ARMA (CSS) ----------------
def _arma_innov(par, e, p, q):
    phi, th = par[:p], par[p:p + q]
    u = np.zeros_like(e)
    for t in range(len(e)):
        ar = sum(phi[i] * e[t - 1 - i] for i in range(p) if t - 1 - i >= 0)
        ma = sum(th[j] * u[t - 1 - j] for j in range(q) if t - 1 - j >= 0)
        u[t] = e[t] - ar - ma
    return u[p:]


def arma_fit(e, p, q):
    if p + q == 0:
        u = e.copy()
        return dict(p=0, q=0, par=np.array([]), sigma2=float(u @ u / len(u)), u=u, n=len(u))
    sd = float(np.std(e)) or 1.0  # masshtablash: qoldiqlar ~0,01 bo'lganda optimallashtirish erta to'xtamasligi uchun
    r = least_squares(lambda c: _arma_innov(c, e / sd, p, q), np.full(p + q, 0.3), bounds=(-0.98, 0.98),
                      ftol=1e-12, xtol=1e-12, gtol=1e-12)
    fun = _arma_innov(r.x, e, p, q)
    u_full = np.r_[np.zeros(len(e) - len(fun)), fun]
    return dict(p=p, q=q, par=r.x, sigma2=float(fun @ fun / len(fun)), u=u_full, n=len(fun))


def arma_select(e, orders=((1, 0), (2, 0), (0, 1), (1, 1))):
    best = None
    for p, q in orders:
        m = arma_fit(e, p, q)
        aic = m["n"] * np.log(m["sigma2"]) + 2 * (p + q)
        if best is None or aic < best[0]:
            best = (aic, m)
    return best[1]


def arma_forecast(m, e, H):
    p, q = m["p"], m["q"]; phi, th = m["par"][:p], m["par"][p:]
    ext = list(e); u = list(m["u"])
    for h in range(H):
        ar = sum(phi[i] * ext[-1 - i] for i in range(p))
        ma = sum(th[j] * u[-1 - j] for j in range(q))
        ext.append(ar + ma); u.append(0.0)
    return np.array(ext[len(e):])


# ---------------- GBM ----------------
def _features(z, X, t):
    return [z[t - 1], z[t - 2], *X[t]]


def gbm_fit_forecast(z, X, H, params=GBM_PARAMS):
    """z – maqsad qator (o'quv qismi), X – tashqi belgilar matritsasi (butun davr, o'quv+prognoz),
    rekursiv H qadamli prognoz."""
    n = len(z)
    F = np.array([_features(z, X, t) for t in range(2, n)]); yv = z[2:]
    mdl = GradientBoostingRegressor(**params).fit(F, yv)
    ext = list(z)
    for h in range(H):
        t = n + h
        ext.append(float(mdl.predict(np.array([_features(ext, X, t)]))[0]))
    return np.array(ext[n:]), mdl


def exog(inp):
    """Tashqi belgilar: Δs_K, Δln L, Δln h, Δδ (birinchi yil uchun 0)."""
    d = lambda a: np.r_[0.0, np.diff(a)]
    return np.c_[d(inp.sK), d(np.log(inp.L)), d(np.log(inp.h)), d(inp.delta)]


# ---------------- Siljuvchi baholash ----------------
def rolling_origin(inp, origins, H=3, dt=0.25):
    """Har bir T0 uchun barcha usullarning h=1..H prognoz xatolarini (ln Y, haqiqiy − prognoz) qaytaradi."""
    yrs = inp.years; lnY = inp.lnY; X = exog(inp); rows = []
    for T0 in origins:
        i0 = int(np.where(yrs == T0)[0][0]); Hh = min(H, len(yrs) - 1 - i0)
        if Hh < 1:
            continue
        tr = trend_fit(inp, T0, dt=dt)
        trend = tr["lnY_hat"]; e = (lnY - trend)[:i0 + 1]
        fc = {}
        fc["ODT"] = trend[i0 + 1:i0 + 1 + Hh]
        m1 = arma_fit(e, 1, 0); fc["ODT+AR(1)"] = fc["ODT"] + arma_forecast(m1, e, Hh)
        ma = arma_select(e); fc["ODT+ARIMA"] = fc["ODT"] + arma_forecast(ma, e, Hh)
        gz, _ = gbm_fit_forecast(e, X, Hh); fc["ODT+GBM"] = fc["ODT"] + gz
        ua = ma["u"]  # ARIMA qoldiqlari (innovatsiyalar) GBM bilan
        gu, _ = gbm_fit_forecast(ua, X, Hh)
        fc["ODT+ARIMA+GBM"] = fc["ODT+ARIMA"] + gu
        # etalonlar
        g = np.diff(lnY[:i0 + 1])
        fc["RW+drift"] = lnY[i0] + g.mean() * np.arange(1, Hh + 1)
        ga = g - g.mean(); mg = arma_fit(ga, 1, 0); gf = g.mean() + arma_forecast(mg, ga, Hh)
        fc["ARIMA(1,1,0)"] = lnY[i0] + np.cumsum(gf)
        gg, _ = gbm_fit_forecast(np.r_[0.0, g], X, Hh)
        fc["GBM"] = lnY[i0] + np.cumsum(gg)
        for k, v in fc.items():
            for h in range(Hh):
                rows.append(dict(origin=int(T0), h=h + 1, year=int(yrs[i0 + 1 + h]), method=k,
                                 err=float(lnY[i0 + 1 + h] - v[h]), tb=tr["tb"]))
    return rows


def dm_test(e1, e2, h=1):
    """Diebold–Mariano testi (kvadratik yo'qotish) Harvey–Leybourne–Newbold tuzatishi bilan; t(n−1) bo'yicha p."""
    from scipy import stats
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2; n = len(d); db = d.mean()
    gam = [np.sum((d[k:] - db) * (d[:n - k] - db)) / n for k in range(h)]
    v = (gam[0] + 2 * sum(gam[1:])) / n
    dm = db / np.sqrt(v)
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * k
    return float(stat), float(2 * stats.t.sf(abs(stat), n - 1))
