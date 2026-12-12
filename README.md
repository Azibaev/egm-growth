# egm-growth

Data and code for the identification, numerical solution, optimisation and forecasting of a non-autonomous augmented Solow model for Uzbekistan (2000–2025).

The repository accompanies the following manuscripts:

1. Azibaev A. *Identification of a non-autonomous augmented Solow model by ODE-constrained least squares: a post-reform slowdown of total factor productivity in Uzbekistan* (submitted to Computer Research and Modeling).
2. Azibaev A. *Node-aligned Runge–Kutta integration and optimal saving rates in a non-autonomous augmented Solow model* (submitted to Bulletin of the South Ural State University, Series “Mathematical Modelling, Programming & Computer Software”).
3. Azibaev A. *Hybrid ODE–ARIMA–gradient boosting forecasting of GDP under a productivity break: real-time evaluation and Monte Carlo evidence for Uzbekistan* (submitted to Eurasian Journal of Mathematical and Computer Applications).
4. Azibaev A. *Selecting a productivity break in an ODE-constrained growth model with autocorrelated errors: algorithm, Monte Carlo evidence and software* (in preparation for Lobachevskii Journal of Mathematics).

## Quick start: EGM Studio (graphical interface)

Windows: double-click `EGM_Studio.bat` (it checks Python, installs the requirements on first run and opens the interface in the browser).
Linux/macOS: `python -m egm.app` (options: `--port 8800`, `--no-browser`).
The interface runs a local server on 127.0.0.1 only; data never leave the computer. Tabs: Data, Identification (break criteria AIC, BIC, AIC-AR, BIC-AR), Numerical methods, Optimisation, Forecast; Uzbek and English.

## Contents

- `egm/` – a small Python package:
  - `egm.data.construct` – perpetual-inventory capital stock, Mincerian human-capital index (PWT method), assembly of the model data set;
  - `egm.identify` – the augmented Solow model with time-varying inputs, a fixed-step fourth-order Runge–Kutta solver, ODE-constrained nonlinear least squares, fit statistics (MAPE, R², Theil U, Durbin–Watson);
  - `egm.solver` – explicit Runge–Kutta solvers: fixed-step Euler, Heun and RK4, and the adaptive Dormand–Prince 5(4) pair with step truncation at output nodes;
  - `egm.optimize` – steady-state and conditional golden rules, the modified golden rule, and the discounted optimal saving problem solved by control parametrisation (direct single shooting, SLSQP);
  - `egm.forecast` – hybrid forecasting (ODE trend + ARIMA + gradient boosting), rolling-origin evaluation and the Diebold–Mariano test;
  - `egm.breaks` – break-year selection under AR(1) errors: joint Prais–Winsten NLS of the model and the error, exact-likelihood criteria AIC-AR and BIC-AR;
  - `egm.app` – EGM Studio: local HTTP server (`server.py`), JSON API (`api.py`) and the browser interface (`static/index.html`);
- `data/raw/uzb_inputs.csv` – the source series for Uzbekistan, 1990–2025, as downloaded (WDI codes, `PWT.*` = Penn World Table 11.0, `HDR.mys` = mean years of schooling);
- `data/raw/hc_validation.csv` – mean years of schooling and PWT human-capital index for Kazakhstan, Kyrgyzstan and Tajikistan (validation of the index);
- `data/uzb_dataset_2000_2025.csv` – the constructed model data set (Y, K, L, h, sK, delta, labsh);
- `scripts/` – scripts that reproduce every number, table and figure;
- `results/` – the outputs of the scripts;
- `tests/` – unit tests (RK4 against a closed-form solution, convergence orders, Dormand–Prince error control, golden rules, ARMA estimation, AR(1) break selection, the interface API).

## Reproduce the results

Python 3.9 or later.

```bash
pip install -r requirements.txt
python scripts/build_dataset.py       # builds data/uzb_dataset_2000_2025.csv, checks the human-capital index
python scripts/reproduce_results.py   # paper 1: Tables 2–4, break test, out-of-sample test -> results/*.csv
python scripts/make_figures.py        # paper 1: Figures 1–2 -> results/*.png
python scripts/make_figures_m2.py results   # paper 2: solver experiments, optimal saving rates, Figures 1–2
python scripts/reproduce_forecast.py  # paper 3: hybrid forecasts, rolling-origin accuracy, 2026–2030 scenarios
python scripts/mc_forecast.py 100 results/ch3_mc_errors.csv   # paper 3: Monte Carlo of forecast accuracy
python scripts/mc_breaks.py 50 results/m4_mc_breaks.csv 0.7    # paper 4: Monte Carlo of break criteria (~1 h on 2 cores)
python scripts/mc_breaks.py 50 results/m4_mc_breaks_phi09.csv 0.9
pytest -q
```

Expected key output:

- identification: Model 2 (break in 2016) gives TFP growth 0.0385 before and 0.0242 after the break, MAPE 1.32 %, F = 41.6;
- integration: empirical orders 1.00, 2.00 and 4.00 for Euler, Heun and RK4; with steps that cross annual nodes the order of RK4 drops to about 3;
- optimal saving: conditional golden rule s_K = 0.47 at s_H = 0.06; best constant s_K = 0.337 for a discount rate of 0.03;
- break criteria (Monte Carlo, phi = 0.7): spurious breaks without a true break – AIC 73.5 %, BIC-AR 37.4 %; detection of a 2016 break from 2019 on – AIC 98 %, BIC-AR 90 %.

## Data sources and licences

| Source | Series | Licence |
|---|---|---|
| World Bank, World Development Indicators (release 11 Nov 2026) | NY.GDP.MKTP.KN, NE.GDI.FTOT.ZS, NE.GDI.TOTL.ZS, SL.TLF.TOTL.IN | CC BY 4.0 |
| Penn World Table 11.0, Feenstra, Inklaar and Timmer (2015), DOI 10.34894/FABVLR | rnna, rgdpna, delta, emp, labsh, hc | CC BY 4.0 |
| UNDP Human Development Report 2026, composite indices time series | mean years of schooling | open data, attribution |

Please cite the original sources when reusing the data.

## Citation

If you use this code or data, please cite the papers and this repository (see `CITATION.cff`).

## Licence

Code: MIT License (see `LICENSE`). Constructed data: CC BY 4.0.
