# egm-growth

Data and code for the paper

> Azibayev A. G. *Identification of a non-autonomous augmented Solow model by ODE-constrained least squares: a post-reform slowdown of total factor productivity in Uzbekistan* (submitted to Computer Research and Modeling).

The repository contains

- `egm/` – a small Python package:
  - `egm.data.construct` – perpetual-inventory capital stock, Mincerian human-capital index (PWT method), assembly of the model data set;
  - `egm.identify` – the augmented Solow model with time-varying inputs, a fixed-step fourth-order Runge–Kutta solver, ODE-constrained nonlinear least squares, fit statistics (MAPE, R², Theil U, Durbin–Watson);
- `data/raw/uzb_inputs.csv` – the source series for Uzbekistan, 1990–2025, as downloaded (WDI codes, `PWT.*` = Penn World Table 11.0, `HDR.mys` = mean years of schooling);
- `data/raw/hc_validation.csv` – mean years of schooling and PWT human-capital index for Kazakhstan, Kyrgyzstan and Tajikistan (validation of the index);
- `data/uzb_dataset_2000_2025.csv` – the constructed model data set (Y, K, L, h, sK, delta, labsh);
- `scripts/` – scripts that reproduce every number, table and figure of the paper;
- `tests/` – unit tests, including a check of the RK4 solver against a closed-form solution.

## Reproduce the results

Python 3.9 or later.

```bash
pip install -r requirements.txt
python scripts/build_dataset.py       # builds data/uzb_dataset_2000_2025.csv, checks the human-capital index
python scripts/reproduce_results.py   # Tables 2–4, break test, out-of-sample test -> results/*.csv
python scripts/make_figures.py        # Figures 1–2 -> results/*.png
pytest -q
```

Expected key output: Model 2 (break in 2016) gives TFP growth 0.0385 before and 0.0242 after the break, MAPE 1.32 %, F = 41.6.

## Data sources and licences

| Source | Series | Licence |
|---|---|---|
| World Bank, World Development Indicators (release 11 Nov 2026) | NY.GDP.MKTP.KN, NE.GDI.FTOT.ZS, NE.GDI.TOTL.ZS, SL.TLF.TOTL.IN | CC BY 4.0 |
| Penn World Table 11.0, Feenstra, Inklaar and Timmer (2015), DOI 10.34894/FABVLR | rnna, rgdpna, delta, emp, labsh, hc | CC BY 4.0 |
| UNDP Human Development Report 2026, composite indices time series | mean years of schooling | open data, attribution |

Please cite the original sources when reusing the data.

## Citation

If you use this code or data, please cite the paper and this repository (see `CITATION.cff`).

## Licence

Code: MIT License (see `LICENSE`). Constructed data: CC BY 4.0.
