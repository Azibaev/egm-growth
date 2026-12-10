"""Kengaytirilgan Solou (MRW) modeli parametrlarini identifikatsiya qilish.

Model: dK/dt = s_K(t)·Y − δ(t)·K,  Y = K^α · h^φ · L^(1−α) · B(t),
ln B(t) = ln B0 + γ1 (t − t0) + (γ2 − γ1) · max(t − t_b, 0)   (uzilishsiz holda γ2 = γ1).
ODT o'zgarmas qadamli RK4 bilan yechiladi; yillik kirish qatorlari chiziqli interpolyatsiya qilinadi.
Parametrlar ln Y bo'yicha nochiziqli eng kichik kvadratlar usulida baholanadi.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


@dataclass
class Inputs:
    years: np.ndarray
    lnY: np.ndarray
    sK: np.ndarray
    delta: np.ndarray
    L: np.ndarray
    h: np.ndarray
    K0: float

    @classmethod
    def from_frame(cls, D: pd.DataFrame, sK_col: str = "sK", K0: float | None = None) -> "Inputs":
        return cls(D.index.values.astype(float), np.log(D.Y.values), D[sK_col].values, D.delta.values,
                   D.L.values, D.h.values, float(D.K.iloc[0] if K0 is None else K0))


def simulate(inp: Inputs, alpha, phi, lnB0, g1, g2=None, tb=None, dt=0.05):
    """RK4 bilan K(t) va model ln Y(t) ni yillik nuqtalarda qaytaradi."""
    yrs = inp.years; t0 = yrs[0]; g2 = g1 if g2 is None else g2; tb = yrs[-1] + 1 if tb is None else tb
    lin = lambda a, t: np.interp(t, yrs, a)
    lnB = lambda t: lnB0 + g1 * (t - t0) + (g2 - g1) * np.maximum(t - tb, 0.0)
    def f(t, K):
        Yt = K ** alpha * lin(inp.h, t) ** phi * lin(inp.L, t) ** (1 - alpha) * np.exp(lnB(t))
        return lin(inp.sK, t) * Yt - lin(inp.delta, t) * K
    per = int(round(1 / dt)); n = int(round((yrs[-1] - t0) / dt)); t = t0; K = inp.K0; out = [K]
    for i in range(n):
        k1 = f(t, K); k2 = f(t + dt / 2, K + dt / 2 * k1); k3 = f(t + dt / 2, K + dt / 2 * k2); k4 = f(t + dt, K + dt * k3)
        K += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t = t0 + (i + 1) * dt
        if (i + 1) % per == 0:
            out.append(K)
    Ks = np.array(out)
    lnYm = alpha * np.log(Ks) + phi * np.log(inp.h) + (1 - alpha) * np.log(inp.L) + lnB(yrs)
    return lnYm, Ks


def fit(inp: Inputs, alpha, phi, tb=None, mask=None, dt=0.05):
    """γ (va uzilish bo'lsa γ1, γ2) hamda ln B0 ni NLS bilan baholaydi."""
    mask = np.ones(len(inp.years), bool) if mask is None else mask
    b0 = inp.lnY[0] - (alpha * np.log(inp.K0) + phi * np.log(inp.h[0]) + (1 - alpha) * np.log(inp.L[0]))
    if tb is None:
        res = lambda q: (simulate(inp, alpha, phi, q[0], q[1], dt=dt)[0] - inp.lnY)[mask]; x0 = [b0, 0.03]
    else:
        res = lambda q: (simulate(inp, alpha, phi, q[0], q[1], q[2], tb, dt=dt)[0] - inp.lnY)[mask]; x0 = [b0, 0.03, 0.03]
    r = least_squares(res, x0)
    m = mask.sum(); k = len(x0); s2 = r.fun @ r.fun / (m - k)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(r.jac.T @ r.jac)))
    return dict(x=r.x, se=se, resid=r.fun, ssr=float(r.fun @ r.fun), n=int(m), k=k)


def metrics(resid_log, lnY_obs):
    """Adekvatlik ko'rsatkichlari (qoldiq = model − haqiqiy, logarifmda)."""
    e = np.asarray(resid_log); yo = np.exp(lnY_obs); ym = np.exp(lnY_obs + e)
    return dict(RMSE_log=float(np.sqrt(np.mean(e ** 2))),
                MAPE=float(100 * np.mean(np.abs(ym - yo) / yo)),
                R2=float(1 - np.sum((ym - yo) ** 2) / np.sum((yo - yo.mean()) ** 2)),
                TheilU=float(np.sqrt(np.mean((ym - yo) ** 2)) / (np.sqrt(np.mean(ym ** 2)) + np.sqrt(np.mean(yo ** 2)))),
                DW=float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2)))
