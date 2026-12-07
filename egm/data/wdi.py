"""Jahon banki WDI ("API_<ISO>_DS2_en_csv_v2_*.csv") fayllarini o'qish."""
from __future__ import annotations
import csv, glob, os, re
import pandas as pd

def _last_updated(path: str) -> str | None:
    with open(path, encoding="utf-8-sig") as f:
        for _ in range(4):
            row = next(csv.reader([f.readline()]), [])
            if row and row[0].strip() == "Last Updated Date":
                return row[1].strip()
    return None

def read_wdi_csv(path: str, codes: list[str] | None = None) -> pd.DataFrame:
    """WDI faylini uzun ko'rinishga keltiradi: country, code, year, value, wdi_updated, source_file."""
    df = pd.read_csv(path, skiprows=4, encoding="utf-8-sig")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    years = [c for c in df.columns if re.fullmatch(r"\d{4}", str(c))]
    if codes is not None:
        df = df[df["Indicator Code"].isin(codes)]
    long = df.melt(id_vars=["Country Code", "Indicator Code", "Indicator Name"],
                   value_vars=years, var_name="year", value_name="value").dropna(subset=["value"])
    long = long.rename(columns={"Country Code": "country", "Indicator Code": "code",
                                "Indicator Name": "name"})
    long["year"] = long["year"].astype(int)
    long["value"] = long["value"].astype(float)
    long["wdi_updated"] = _last_updated(path)
    long["source_file"] = os.path.basename(path)
    return long.reset_index(drop=True)

def read_wdi_folder(folder: str, codes: list[str] | None = None) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(folder, "**", "API_*_DS2_*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"WDI fayllari topilmadi: {folder}")
    return pd.concat([read_wdi_csv(f, codes) for f in files], ignore_index=True)
