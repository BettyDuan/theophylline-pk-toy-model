# Theophylline pharmacokinetic model

A one-compartment ODE model fitted to concentration data from **12 subjects**, with sensitivity analysis and repeated-dose simulations in **1,000 virtual subjects**.

**[View the notebook](notebooks/theophylline_pk.ipynb)**

## Model

$$
\frac{dA_{\mathrm{gut}}}{dt}=-k_a A_{\mathrm{gut}},
\qquad
\frac{dC}{dt}=\frac{k_a A_{\mathrm{gut}}}{V}-k_e C.
$$

For a single oral dose $D$, $A_{\mathrm{gut}}(0)=D$ and $C(0)=0$. Here $A_{\mathrm{gut}}$ is the amount awaiting absorption, $C$ is plasma concentration, $k_a$ and $k_e$ are absorption and elimination rate constants, and $V$ denotes apparent volume ($V/F$). Apparent clearance is $CL/F=k_eV$.

## Key findings

| Question | Result |
|---|---|
| Does the model fit the observations? | Pooled **R² = 0.87**, median relative error **5%**; sharp absorption peaks are underestimated by about 8%. |
| How much do subjects differ? | Apparent clearance ranges from **1.5–4.0 L/h**, giving about **2.6-fold variation in exposure** at the same dose. |
| What drives exposure? | **Clearance controls AUC** (Sobol S1 ≈ 1.0). Absorption rate mainly controls peak timing; volume mainly controls peak height over the studied ranges. |
| Can a fixed regimen keep everyone in range? | Among ten tested regimens, **300 mg every 8 h** gives the highest average-concentration coverage: **80%** in the chosen 10–20 mg/L window, but only **32%** remain in range throughout the interval. |

### Figure 1. Individual model fits

![Model fits for all 12 subjects](figures/fig1_individual_fits.png)

### Figure 2. Parameter sensitivity

![Local and global sensitivity analysis](figures/fig2_sensitivity.png)

### Figure 3. Dosing simulation

![Repeated-dose simulation and target attainment](figures/fig3_dosing_simulation.png)

## Methods

- Oral data identify apparent clearance and volume (**CL/F, V/F**).
- Fit absorption rate, elimination rate, and volume per subject using SciPy ODE integration and least squares; check against the analytical solution and non-compartmental summaries.
- Assess local (±10%) and global Sobol sensitivity; simulate repeated doses by superposition in a correlated log-normal virtual population.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python notebooks/build_notebook.py
```

The build script executes the notebook and regenerates figures. Model code: [`src/pk.py`](src/pk.py); notebook source: [`notebooks/theophylline_pk.py`](notebooks/theophylline_pk.py).

## Data

Classic `Theoph` dataset from R `datasets` (Boeckmann, Sheiner & Beal, *NONMEM Users Guide*): one oral dose per subject, 11 samples over 24 hours. Cached in [`data/theoph.csv`](data/theoph.csv).
