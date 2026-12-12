"""UOU o'sish sur'atidagi uzilishni avtokorrelyatsiyalangan qoldiqlar sharoitida tanlash.

Klassik yondashuvda (forecast.trend_fit) qoldiqlar mustaqil deb faraz qilinadi va
AIC/BIC = n ln(SSR/n) + pen·k ishlatiladi. Qoldiqlar AR(1) bo'lganda bu mezon
uzilishli modelni ortiqcha tez-tez tanlaydi (soxta uzilishlar).

Bu modulda ODT bilan cheklangan NLS qoldiqlari e_t = ln Y_t − ln Ŷ_t(θ) uchun
AR(1) xato modeli e_t = ρ e_{t−1} + u_t qabul qilinadi va θ, ρ Prais–Uinsten
o'zgartirishi orqali birgalikda baholanadi:

    r_1 = sqrt(1−ρ²) e_1,   r_t = e_t − ρ e_{t−1},  t ≥ 2,

so'ngra aniq Gauss log-haqiqatligi

    ℓ = −n/2 (ln(2π SSR_PW/n) + 1) + ½ ln(1−ρ²)

asosida AIC-AR = −2ℓ + 2k, BIC-AR = −2ℓ + k ln n (k ga ρ ham kiradi) hisoblanadi.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from . import identify as I


def _pw(e, rho):
    return np.r_[np.sqrt(1 - rho ** 2) * e[0], e[1:] - rho * e[:-1]]


def fit_ar1(inp, alpha, phi, tb=None, mask=None, dt=0.25):
    """θ va ρ ni Prais–Uinsten NLS bilan baholaydi. ρ = tanh(z) orqali (−1, 1) da saqlanadi."""
    mask = np.ones(len(inp.years), bool) if mask is None else mask
    r0 = I.fit(inp, alpha, phi, tb=tb, mask=mask, dt=dt)
    e0 = r0["resid"]
    rho0 = float(np.clip(np.corrcoef(e0[1:], e0[:-1])[0, 1], -0.9, 0.9)) if len(e0) > 3 else 0.0

    def resid(q):
        th, rho = q[:-1], np.tanh(q[-1])
        if tb is None:
            m = I.simulate(inp, alpha, phi, th[0], th[1], dt=dt)[0]
        else:
            m = I.simulate(inp, alpha, phi, th[0], th[1], th[2], tb, dt=dt)[0]
        return _pw((m - inp.lnY)[mask], rho)

    r = least_squares(resid, np.r_[r0["x"], np.arctanh(rho0)])
    n = int(mask.sum()); ssr = float(r.fun @ r.fun); rho = float(np.tanh(r.x[-1]))
    ll = -n / 2 * (np.log(2 * np.pi * ssr / n) + 1) + 0.5 * np.log(1 - rho ** 2)
    k = len(r.x)  # θ + ρ
    return dict(x=r.x[:-1], rho=rho, ssr=ssr, ll=ll, n=n, k=k)


def select_break(inp, T0, alpha=1 / 3, phi=1 / 3, tb_min=2005, min_after=3, dt=0.25, crit="bic-ar"):
    """Uzilish yilini tanlaydi. crit: 'aic', 'bic' (mustaqil xatolar) yoki 'aic-ar', 'bic-ar' (AR(1) xatolar).
    Qaytaradi: dict(tb, x, ic, rho, profile={tb: ic})."""
    mask = inp.years <= T0; n = int(mask.sum())
    cands = [None] + list(range(tb_min, int(T0) - min_after + 1))
    prof, best = {}, None
    for tb in cands:
        if crit in ("aic", "bic"):
            r = I.fit(inp, alpha, phi, tb=tb, mask=mask, dt=dt); k = r["k"] + (tb is not None)
            ll = -n / 2 * (np.log(2 * np.pi * r["ssr"] / n) + 1); rho = np.nan
        else:
            r = fit_ar1(inp, alpha, phi, tb=tb, mask=mask, dt=dt); k = r["k"] + (tb is not None); ll = r["ll"]; rho = r["rho"]
        pen = 2 * k if crit.startswith("aic") else k * np.log(n)
        ic = -2 * ll + pen; prof[tb] = ic
        if best is None or ic < best["ic"]:
            best = dict(tb=tb, x=r["x"], ic=ic, rho=rho)
    best["profile"] = prof
    return best
