"""Hosila ko'rsatkichlarni qurish: inson kapitali indeksi va kapital zaxirasi."""
from __future__ import annotations
import numpy as np, pandas as pd

def mincer_hc(mys: pd.Series) -> pd.Series:
    """PWT metodikasi: hc = exp(φ(s)); φ – bo'lakli-chiziqli (Psacharopoulos, 1994 daromadlilik baholari):
    s≤4 da 0.134·s; 4<s≤8 da 0.536+0.101(s−4); s>8 da 0.940+0.068(s−8)."""
    s = mys.astype(float)
    phi = np.where(s <= 4, 0.134 * s, np.where(s <= 8, 0.536 + 0.101 * (s - 4), 0.940 + 0.068 * (s - 8)))
    return pd.Series(np.exp(phi), index=s.index, name="hc")

def extend_linear(s: pd.Series, years, fit_window: int = 8) -> pd.Series:
    """Qatorni chiziqli trend bilan orqaga davom ettirish (birinchi `fit_window` yil bo'yicha)."""
    s = s.dropna(); head = s.iloc[:fit_window]
    b, a = np.polyfit(head.index.values, head.values, 1)
    out = s.reindex(sorted(set(years) | set(s.index)))
    miss = out.isna() & (out.index < s.index.min())
    out[miss] = a + b * out.index[miss]
    return out

def perpetual_inventory(I: pd.Series, delta: pd.Series, K0: float, start: int) -> pd.Series:
    """Uzluksiz inventarizatsiya usuli: K_{t+1} = (1−δ_t)K_t + I_t."""
    years = [y for y in I.index if y >= start]
    K = {start: K0}
    for y in years[:-1]:
        K[y + 1] = (1 - delta[y]) * K[y] + I[y]
    return pd.Series(K, name="K")


def build_dataset(raw: pd.DataFrame, start: int = 2000, end: int = 2025, investment: str = "NE.GDI.FTOT.ZS") -> pd.DataFrame:
    """Build the model data set (Y, K, L, h, sK, delta, labsh) from the raw input table.

    raw: indexed by year, columns as in data/raw/uzb_inputs.csv (WDI codes, PWT.* and HDR.mys).
    investment: WDI code of the investment share (gross fixed capital formation by default,
    NE.GDI.TOTL.ZS = gross capital formation for robustness).
    """
    Y = raw["NY.GDP.MKTP.KN"]
    sK = raw[investment] / 100
    I = (sK * Y).loc[1992:end]
    delta = raw["PWT.delta"].reindex(range(raw.index.min(), end + 1)).ffill()
    ky95 = (raw["PWT.rnna"] / raw["PWT.rgdpna"]).loc[1995]
    K = perpetual_inventory(I, delta, ky95 * Y[1995], 1995)
    L = raw["PWT.emp"].reindex(range(raw.index.min(), end + 1)).copy()
    lf = raw["SL.TLF.TOTL.IN"]
    for y in range(int(L.last_valid_index()) + 1, end + 1):
        L[y] = L[y - 1] * lf[y] / lf[y - 1]
    L = L * 1e6
    h = mincer_hc(raw["HDR.mys"])
    D = pd.DataFrame({"Y": Y, "K": K, "L": L, "h": h, "sK": sK, "delta": delta, "labsh": raw["PWT.labsh"]}).loc[start:end]
    D.index.name = "year"
    return D
