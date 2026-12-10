"""ODT sistemalari uchun aniq Runge–Kutta yechuvchilari.

* ``fixed_step``  – o'zgarmas qadamli Eyler (1-tartib), Xoyn (2-tartib) va klassik RK4 (4-tartib).
* ``dopri45``     – Dormand–Prince 5(4) juftligi: qadam lokal xato bahosi bo'yicha avtomatik tanlanadi,
                    FSAL xossasi tufayli qabul qilingan har bir qadam 6 ta funksiya hisoblashini talab qiladi.

Ikkala yechuvchi ham chiqish nuqtalariga (``t_eval``) aniq tushadi: o'zgarmas qadamda qadam
chiqish oralig'ini butun songa bo'lishi kerak, adaptiv usulda esa qadam keyingi chiqish nuqtasigacha
qisqartiriladi. Bu yillik kirish qatorlari chiziqli interpolyatsiya qilinganda muhim: o'ng tomon
butun yillarda sinadi, va qadam bu nuqtalardan sakrab o'tsa usulning tartibi pasayadi.
"""
from __future__ import annotations
import numpy as np

_TABLEAUX = {
    "euler": (np.zeros((1, 1)), np.array([1.0]), np.array([0.0])),
    "heun": (np.array([[0, 0], [1.0, 0]]), np.array([0.5, 0.5]), np.array([0.0, 1.0])),
    "rk4": (np.array([[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1.0, 0]]),
            np.array([1, 2, 2, 1]) / 6.0, np.array([0.0, 0.5, 0.5, 1.0])),
}
ORDER = {"euler": 1, "heun": 2, "rk4": 4}


def fixed_step(f, t_eval, y0, h, method="rk4"):
    """O'zgarmas h qadam bilan integrallaydi; ``t_eval`` nuqtalaridagi yechimni qaytaradi.

    Natija: dict(t, y [len(t_eval) × dim], nfev).
    """
    A, b, c = _TABLEAUX[method]
    s = len(b)
    t_eval = np.asarray(t_eval, float)
    y = np.atleast_1d(np.asarray(y0, float)).copy()
    out = [y.copy()]
    nfev = 0
    K = np.empty((s, y.size))
    for ta, tb in zip(t_eval[:-1], t_eval[1:]):
        n = int(round((tb - ta) / h))
        if n < 1 or abs(n * h - (tb - ta)) > 1e-9 * max(1.0, tb - ta):
            raise ValueError("h chiqish oralig'ini butun songa bo'lishi kerak")
        for i in range(n):
            t = ta + i * h
            for j in range(s):
                K[j] = f(t + c[j] * h, y + h * (A[j, :j] @ K[:j]))
            y = y + h * (b @ K)
            nfev += s
        out.append(y.copy())
    return dict(t=t_eval, y=np.array(out), nfev=nfev)


# Dormand–Prince 5(4) koeffitsiyentlari (Dormand, Prince, 1980)
_C = np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1])
_A = np.array([
    [0, 0, 0, 0, 0, 0],
    [1 / 5, 0, 0, 0, 0, 0],
    [3 / 40, 9 / 40, 0, 0, 0, 0],
    [44 / 45, -56 / 15, 32 / 9, 0, 0, 0],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
])
_B5 = np.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0])
_B4 = np.array([5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40])
_E = _B5 - _B4


def dopri45(f, t_eval, y0, rtol=1e-6, atol=1e-9, h0=None, hmax=np.inf,
            safety=0.9, fac_min=0.2, fac_max=5.0, max_steps=10**6):
    """Dormand–Prince 5(4) adaptiv usuli (5-tartibli yechim bilan davom etadi, lokal ekstrapolyatsiya).

    Xato normasi: err = sqrt(mean((e_i / (atol + rtol·max(|y_i|, |y_new,i|)))²)); qadam err ≤ 1 bo'lsa qabul qilinadi,
    yangi qadam h·min(fac_max, max(fac_min, safety·err^(−1/5))).
    Natija: dict(t, y, nfev, naccept, nreject, h_hist).
    """
    t_eval = np.asarray(t_eval, float)
    y = np.atleast_1d(np.asarray(y0, float)).copy()
    t = t_eval[0]
    k1 = f(t, y); nfev = 1
    if h0 is None:  # Hairer–Wanner boshlang'ich qadam bahosi
        sc = atol + rtol * np.abs(y)
        d0 = np.sqrt(np.mean((y / sc) ** 2)); d1 = np.sqrt(np.mean((k1 / sc) ** 2))
        h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
        h0 = min(h0, t_eval[-1] - t)
    h = min(h0, hmax)
    out = [y.copy()]; naccept = nreject = 0; h_hist = []
    K = np.empty((7, y.size))
    for tb in t_eval[1:]:
        while t < tb - 1e-12 * max(1.0, abs(tb)):
            if naccept + nreject > max_steps:
                raise RuntimeError("qadamlar soni chegaradan oshdi")
            last = h >= tb - t
            hh = tb - t if last else h
            K[0] = k1
            for j in range(1, 7):
                K[j] = f(t + _C[j] * hh, y + hh * (_A[j, :j] @ K[:j]))
            nfev += 6
            y_new = y + hh * (_B5 @ K)  # = y + hh·Σ a_7j K_j, shuning uchun K[6] = f(t+hh, y_new)
            sc = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
            err = np.sqrt(np.mean((hh * (_E @ K) / sc) ** 2))
            fac = fac_max if err == 0 else min(fac_max, max(fac_min, safety * err ** -0.2))
            if err <= 1.0:
                t = tb if last else t + hh
                y = y_new; k1 = K[6].copy(); naccept += 1; h_hist.append(hh)
                if not last:
                    h = min(hh * fac, hmax)
                # oxirgi (qisqartirilgan) qadam keyingi qadam uzunligini o'zgartirmaydi
            else:
                nreject += 1
                h = hh * max(fac_min, safety * err ** -0.2)
        out.append(y.copy())
    return dict(t=t_eval, y=np.array(out), nfev=nfev, naccept=naccept, nreject=nreject,
                h_hist=np.array(h_hist))


def solow_exact(t, k0, s, alpha, m):
    """dk/dt = s·k^α − m·k (Bernulli tenglamasi) ning aniq yechimi."""
    z = s / m + (k0 ** (1 - alpha) - s / m) * np.exp(-(1 - alpha) * m * np.asarray(t, float))
    return z ** (1 / (1 - alpha))
