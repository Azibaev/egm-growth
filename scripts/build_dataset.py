"""Build data/uzb_dataset_2000_2025.csv from data/raw/uzb_inputs.csv and check the human-capital index."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from egm.data.construct import build_dataset, mincer_hc

raw = pd.read_csv(ROOT / "data/raw/uzb_inputs.csv", index_col="year")
D = build_dataset(raw)
D.to_csv(ROOT / "data/uzb_dataset_2000_2025.csv")
print("Capital-output ratio K/Y:", (D.K / D.Y).loc[[2000, 2016, 2025]].round(2).to_dict())

v = pd.read_csv(ROOT / "data/raw/hc_validation.csv").dropna()
for c, g in v.groupby("country"):
    ours = mincer_hc(g.set_index("year").mys)
    pwt = g.set_index("year").pwt_hc
    print(f"{c}: mean ratio ours/PWT = {(ours / pwt).mean():.3f}, correlation = {np.corrcoef(ours, pwt)[0, 1]:.2f}")
