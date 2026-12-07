"""SQLite ma'lumotlar bazasi: barcha qatorlar manbasi va yuklangan sanasi bilan saqlanadi."""
from __future__ import annotations
import sqlite3
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS series (
    country TEXT NOT NULL, code TEXT NOT NULL, year INTEGER NOT NULL,
    value REAL NOT NULL, source TEXT NOT NULL, retrieved TEXT, source_file TEXT,
    PRIMARY KEY (country, code, year, source));
CREATE TABLE IF NOT EXISTS indicator (
    code TEXT PRIMARY KEY, name TEXT, unit TEXT, role TEXT, short TEXT);
"""

class DataStore:
    def __init__(self, path: str = "egm.sqlite"):
        self.con = sqlite3.connect(path)
        self.con.executescript(SCHEMA)

    def add_wdi(self, long: pd.DataFrame, retrieved: str) -> int:
        rows = [(r.country, r.code, int(r.year), float(r.value), f"WDI ({r.wdi_updated})",
                 retrieved, r.source_file) for r in long.itertuples()]
        self.con.executemany("INSERT OR REPLACE INTO series VALUES (?,?,?,?,?,?,?)", rows)
        self.con.commit()
        return len(rows)

    def add_indicators(self, registry: dict) -> None:
        self.con.executemany("INSERT OR REPLACE INTO indicator VALUES (?,?,?,?,?)",
            [(k, v[1], v[2], v[3], v[0]) for k, v in registry.items()])
        self.con.commit()

    def wide(self, country: str, codes: list[str] | None = None) -> pd.DataFrame:
        q = "SELECT code, year, value FROM series WHERE country=?"
        df = pd.read_sql(q, self.con, params=(country,))
        if codes is not None:
            df = df[df.code.isin(codes)]
        return df.pivot(index="year", columns="code", values="value").sort_index()

    def close(self):
        self.con.close()
