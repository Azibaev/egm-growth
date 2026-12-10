"""Jamg'arish me'yorlarini sonli optimallashtirish (kengaytirilgan Solou / MRW modeli).

Effektiv ishchi birligidagi model:
    dk/dt = s_K k^α h^φ − m_K k,   dh/dt = s_H k^α h^φ − m_H h,   m_i = n + g + δ_i,
    c = (1 − s_K − s_H) k^α h^φ.

1) Statik masala ("oltin qoida"): muvozanatdagi iste'mol c*(s_K, s_H) ni maksimallashtirish.
2) Dinamik masala: W = ∫_0^∞ e^{−ρt} ln c dt (T dan keyin oxirgi boshqaruvlar saqlanadi) ni (k, h) holat tenglamalari bilan
   maksimallashtirish; boshqaruvlar s_K(t), s_H(t) N ta teng oraliqda bo'lakli-o'zgarmas (to'g'ri bitta otish).
   Holat va farovonlik integrali birgalikda tugunlarga mos qadamli RK4 bilan integrallanadi.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import minimize


@dataclass
class Params:
    alpha: float = 1 / 3
    phi: float = 1 / 3
    n: float = 0.01
    g: float = 0.02
    dK: float = 0.055
    dH: float = 0.04

    @property
    def mK(self):
        return self.n + self.g + self.dK

    @property
    def mH(self):
        return self.n + self.g + self.dH


def steady_state(p: Params, sK, sH):
    a, f = p.alpha, p.phi
    e = 1.0 / (1 - a - f)
    k = ((sK / p.mK) ** (1 - f) * (sH / p.mH) ** f) ** e
    h = ((sK / p.mK) ** a * (sH / p.mH) ** (1 - a)) ** e
    y = k ** a * h ** f
    return k, h, y, (1 - sK - sH) * y


def golden_rule_numeric(p: Params, x0=(0.2, 0.1)):
    """c* ni SLSQP bilan maksimallashtiradi (ln c* ustida)."""
    obj = lambda s: -math.log(steady_state(p, s[0], s[1])[3])
    cons = [{"type": "ineq", "fun": lambda s: 0.99 - s[0] - s[1]}]
    r = minimize(obj, x0, method="SLSQP", bounds=[(1e-4, 0.99)] * 2, constraints=cons,
                 options={"ftol": 1e-14, "maxiter": 500})
    return r


def modified_golden_rule(p: Params, rho):
    """Diskontlangan masalaning uzoq muddatli yechimi (Eyler shartlari): s_i = β_i m_i / (m_i + ρ)."""
    return p.alpha * p.mK / (p.mK + rho), p.phi * p.mH / (p.mH + rho)


def simulate(p: Params, k0, h0, sK, sH, T=100.0, h=0.25, rho=0.03, terminal=True, path=False, T_ext=200.0):
    """Bo'lakli-o'zgarmas boshqaruvlar (len N) bilan holat va W ni RK4 bilan hisoblaydi."""
    N = len(sK); seg = T / N; m = int(round(seg / h))
    if abs(m * h - seg) > 1e-9:
        raise ValueError("h boshqaruv oralig'ini butun songa bo'lishi kerak")
    a, f, mK, mH = p.alpha, p.phi, p.mK, p.mH
    k, hh, W, t = float(k0), float(h0), 0.0, 0.0
    out = [(0.0, k, hh)] if path else None
    for j in range(N):
        sk, sh = float(sK[j]), float(sH[j]); cs = 1.0 - sk - sh
        def F(t, k, hh):
            y = k ** a * hh ** f
            return sk * y - mK * k, sh * y - mH * hh, math.exp(-rho * t) * math.log(cs * y)
        for i in range(m):
            k1 = F(t, k, hh)
            k2 = F(t + h / 2, k + h / 2 * k1[0], hh + h / 2 * k1[1])
            k3 = F(t + h / 2, k + h / 2 * k2[0], hh + h / 2 * k2[1])
            k4 = F(t + h, k + h * k3[0], hh + h * k3[1])
            k += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            hh += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            W += h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            t = j * seg + (i + 1) * h
            if path:
                out.append((t, k, hh))
    if terminal:
        # Davom ettirish qiymati: oxirgi boshqaruvlar yana T_ext yil saqlanadi (oxirgi oraliqda
        # jamg'armani nolga tushirib "yeb qo'yish" effektining oldini oladi), so'ng qolgan dum ln c/ρ.
        sk, sh = float(sK[-1]), float(sH[-1]); cs = 1.0 - sk - sh; he = 1.0
        for i in range(int(round(T_ext / he))):
            def G(t, k, hh):
                y = k ** a * hh ** f
                return sk * y - mK * k, sh * y - mH * hh, math.exp(-rho * t) * math.log(cs * y)
            k1 = G(t, k, hh); k2 = G(t + he / 2, k + he / 2 * k1[0], hh + he / 2 * k1[1])
            k3 = G(t + he / 2, k + he / 2 * k2[0], hh + he / 2 * k2[1]); k4 = G(t + he, k + he * k3[0], hh + he * k3[1])
            k += he / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); hh += he / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            W += he / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]); t += he
        W += math.exp(-rho * t) * math.log(cs * k ** a * hh ** f) / rho
    return (W, np.array(out)) if path else W


def optimize_path(p: Params, k0, h0, N=20, T=100.0, h=0.25, rho=0.03, x0=None, smax=0.95):
    """W ni s_K(t), s_H(t) bo'yicha maksimallashtiradi (SLSQP, gradient chekli ayirmalar bilan)."""
    if x0 is None:
        x0 = np.r_[np.full(N, 0.3), np.full(N, 0.1)]
    obj = lambda x: -simulate(p, k0, h0, x[:N], x[N:], T, h, rho)
    cons = [{"type": "ineq", "fun": lambda x: smax - x[:N] - x[N:]}]
    r = minimize(obj, x0, method="SLSQP", bounds=[(1e-3, 0.9)] * (2 * N), constraints=cons,
                 options={"ftol": 1e-12, "maxiter": 1000, "eps": 1e-7})
    return r


def consumption_equivalent(W1, W0, rho, T=100.0, terminal=True):
    """W1 siyosatining W0 ga nisbatan iste'mol ekvivalenti, %: ln c ga doimiy ln(1+λ) qo'shilganda."""
    D = 1.0 / rho if terminal else (1 - math.exp(-rho * T)) / rho
    return 100 * (math.exp((W1 - W0) / D) - 1)
