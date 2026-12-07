"""Penn World Table (PWT 11.0) faylini o'qish. Manba: Feenstra, Inklaar, Timmer (2015); DOI 10.34894/FABVLR."""
from __future__ import annotations
import pandas as pd

PWT_VARS = {"rgdpna": "Real YaIM, 2021-yil milliy narxlarida (mln 2021 AQSh dollari)",
            "rnna": "Kapital zaxirasi, 2021-yil milliy narxlarida (mln 2021 AQSh dollari)",
            "emp": "Band aholi (mln kishi)", "hc": "Inson kapitali indeksi",
            "delta": "Kapitalning o'rtacha eskirish me'yori", "labsh": "Mehnat daromadlari ulushi",
            "rtfpna": "Umumiy omil unumdorligi (2021=1)", "avh": "Bir xodimning yillik ish soatlari",
            "pop": "Aholi (mln kishi)", "csh_i": "Kapital shakllanishi ulushi (joriy XQT)"}

def read_pwt(path: str, countries: list[str]) -> pd.DataFrame:
    d = pd.read_excel(path, sheet_name="Data")
    d = d[d.countrycode.isin(countries)]
    long = d.melt(id_vars=["countrycode", "year"], value_vars=list(PWT_VARS),
                  var_name="code", value_name="value").dropna(subset=["value"])
    long = long.rename(columns={"countrycode": "country"})
    long["code"] = "PWT." + long["code"]
    long["wdi_updated"] = "PWT 11.0 (2025-10-07)"
    long["source_file"] = "pwt110.xlsx"
    return long.reset_index(drop=True)
