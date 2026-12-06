# Pharmacokinetic model of theophylline in Python

A one-compartment pharmacokinetic (PK) model with oral absorption, fitted to the classic
`Theoph` clinical dataset: 12 adults each took one oral dose of theophylline (an asthma drug,
about 320 mg), with 11 blood samples each over 24 h. The project has three parts:

1. **Build and calibrate** an ODE model for each patient, and measure how much patients differ
2. **Sensitivity analysis:** which parameter drives drug exposure
3. **Dosing simulation:** can a fixed dose keep patients in the 10–20 mg/L therapeutic range?

**Notebook:** [`notebooks/theophylline_pk.ipynb`](notebooks/theophylline_pk.ipynb)

## Model

```
pill → [gut] --kₐ--> [blood, volume V] --kₑ--> eliminated        CL = kₑ·V
```

$$\frac{dA_{gut}}{dt} = -k_a A_{gut}, \qquad \frac{dC}{dt} = \frac{k_a A_{gut}}{V} - k_e C$$

* **Solving:** `scipy.integrate.solve_ivp`, checked against the closed-form solution.
* **Fitting:** kₐ, kₑ and V for each patient with `scipy.optimize.least_squares`, on the log
  scale with proportional (relative) residuals.
* **Derived values:** clearance CL = kₑ·V, half-life, peak level Cmax, time of peak Tmax, and
  total exposure AUC, compared with values computed directly from the samples (NCA).
* **Apparent values:** bioavailability F is unknown from oral data, so CL and V are apparent
  values (CL/F, V/F).

## Results

### 1. Model calibration

| Parameter | Median (range) | Variability between patients (CV) |
|---|---|---|
| kₐ, absorption rate (1/h) | 0.95 (0.49–9.9) | 133% |
| CL, clearance (L/h) | 2.9 (1.5–4.0) | 24% |
| V, volume (L) | 33 (23–43) | 17% |
| t½, half-life (h) | 7.7 (6.0–13.6) | 24% |

* **Fit:** pooled R² = 0.87, median relative error 5%. Model AUC is within 1–6% of model-free
  AUC. The one-compartment model underestimates the sharp absorption peak by about 8%.
* **Variability:** clearance varies about 25% between patients, so the same dose gives some
  patients about 2.6 times the total exposure of others.

![Model fits for all 12 patients](figures/fig1_individual_fits.png)

### 2. Sensitivity analysis
Local (±10%) and global (Sobol indices, SALib) sensitivity of Cmax, Tmax and AUC to kₐ, CL and V:

* **Total exposure (AUC) is controlled by clearance** (Sobol S1 ≈ 1.0), because AUC = Dose/CL.
* **Time to peak** is driven by absorption rate (S1 ≈ 0.96).
* **Peak level** is driven mainly by volume (S1 ≈ 0.74).

![Parameter sensitivity](figures/fig2_sensitivity.png)

### 3. Dosing simulation
1,000 virtual patients were simulated on 10 regimens (200–600 mg, every 8 or 12 h) to steady state.

* The best fixed regimen, **300 mg every 8 h**, puts 80% of patients' *average* level in the
  10–20 mg/L range, but **only 32% stay in range for the whole dosing interval**: 48% dip below
  10 mg/L at trough and 20% peak above 20 mg/L.
* Because clearance varies between patients, no single fixed dose fits everyone. That is why
  theophylline doses are adjusted with blood-level monitoring.

![Dosing simulation](figures/fig3_dosing_simulation.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python notebooks/build_notebook.py   # builds and executes the .ipynb, writes figures/
```

The notebook source is `notebooks/theophylline_pk.py` (percent-cell format), which keeps diffs
readable. `build_notebook.py` turns it into the executed `.ipynb`. Model code is in `src/pk.py`.

## Limitations and next steps

* 12 patients with a narrow weight range (55–86 kg), and no smoking or co-medication data.
* Variability is estimated two-stage (fit each patient, then summarize). A nonlinear
  mixed-effects model would separate true variability from estimation noise.
* A lag time or a two-compartment model would capture the sharp absorption peak better.

## Data

`Theoph` from the R `datasets` package (Boeckmann, Sheiner & Beal, NONMEM Users Guide),
loaded via `statsmodels.api.datasets.get_rdataset("Theoph")` and cached in `data/theoph.csv`.
