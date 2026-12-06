# %% [markdown]
# # Pharmacokinetic model of theophylline: a one-compartment oral-absorption model
#
# **Data:** `Theoph` (R datasets). Twelve adults each took one oral dose of theophylline
# (an asthma drug, about 320 mg), and their plasma levels were sampled 11 times over 24 h.
#
# **Contents**
# 1. Build and calibrate an ODE model for each patient, derive CL, t½, Cmax, Tmax and AUC,
#    and summarize how much patients differ
# 2. Sensitivity analysis: which parameter drives drug exposure (local ±10% and global Sobol indices)
# 3. Dosing simulation against the 10–20 mg/L therapeutic range
#
# Most of the code lives in `src/pk.py`; this notebook calls it and shows the results.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

import pk
import plotstyle as ps

ps.apply()
pd.set_option("display.precision", 2)
df = pk.load_theoph()
df.head()


# %% [markdown]
# Doses are recorded in mg/kg, but every subject actually got about the same amount
# (around 320 mg; subject 9 got 268 mg). I convert to mg so that V is in L and CL in L/h.
# With oral-only data, bioavailability *F* cannot be separated from V and CL, so these are
# apparent values (V/F, CL/F).

# %%
df.groupby("Subject").agg(Wt=("Wt", "first"), Dose_mgkg=("Dose", "first"),
                          DoseMg=("DoseMg", "first"), n_samples=("conc", "size")).T

# %% [markdown]
# ## Part 1: Build and calibrate the model
#
# $$\frac{dA_{gut}}{dt} = -k_a A_{gut}, \qquad \frac{dC}{dt} = \frac{k_a A_{gut}}{V} - k_e C, \qquad A_{gut}(0)=\text{Dose},\; C(0)=0$$
#
# * Solved with `scipy.integrate.solve_ivp` (LSODA).
# * Fitted for each subject with `scipy.optimize.least_squares`. Parameters are fitted
#   **on the log scale** so they stay positive, and residuals are **proportional**
#   (relative error), the usual error model for concentrations.
# * The t = 0 sample is left out of the fit. Several subjects have a small pre-dose level
#   (up to 0.74 mg/L, probably from earlier exposure) that a zero-start model cannot produce.
#
# First, a check that the ODE solver matches the closed-form (Bateman) solution. That
# solution is used later, where thousands of simulations make speed matter.

# %%
t = np.linspace(0, 24, 200)
c_ode = pk.simulate_ode(t, 320, 1.5, 0.08, 32)
c_ana = pk.conc_analytic(t, 320, 1.5, 0.08, 32)
print(f"max |ODE - analytic| = {np.abs(c_ode - c_ana).max():.1e} mg/L")

# %%
fits = pk.fit_all(df)
fits[["Wt", "ka", "ke", "V", "rse_ka", "rse_ke", "rse_V"]]

# %% [markdown]
# `rse_*` is the approximate relative standard error (%) of each estimate, from the Jacobian.
# `ke` and `V` are well determined for everyone. `ka` is the least certain, because only
# 2–4 samples fall on the rising part of each curve.

# %%
subjects = fits.index.to_numpy()
tt = np.linspace(0, 25, 300)
fig, axes = plt.subplots(3, 4, figsize=(12, 8), sharex=True, sharey=True)
for ax, sid in zip(axes.flat, subjects):
    g, p = df[df.Subject == sid], fits.loc[sid]
    ax.plot(tt, pk.simulate_ode(tt, p.DoseMg, p.ka, p.ke, p.V), color=ps.BLUE, label="Model")
    ax.plot(g.Time, g.conc, "o", color=ps.ORANGE, ms=5, mec="white", mew=0.8, label="Observed")
    ax.set_title(f"Subject {sid}  ({p.Wt:.0f} kg)", fontsize=10)
    ax.text(0.97, 0.95, f"ka={p.ka:.2f}/h\nCL={p.CL:.2f} L/h\nV={p.V:.1f} L",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=ps.TEXT2)
for ax in axes[-1]:
    ax.set_xlabel("Time (h)")
for ax in axes[:, 0]:
    ax.set_ylabel("Theophylline (mg/L)")
axes[0, 0].legend(loc="lower right", fontsize=8)
fig.suptitle("Figure 1. One-compartment model fits, all 12 subjects", x=0.01, ha="left",
             fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "fig1_individual_fits.png")
plt.show()


# %% [markdown]
# **Goodness of fit.** Pooled agreement between observed and predicted concentrations.

# %%
pred = []
for sid, g in df[df.Time > 0].groupby("Subject"):
    p = fits.loc[sid]
    pred.append(g.assign(pred=pk.simulate_ode(g.Time, p.DoseMg, p.ka, p.ke, p.V)))
pred = pd.concat(pred)
rel = (pred.conc - pred.pred) / pred.pred  # relative residual
r2 = 1 - ((pred.conc - pred.pred) ** 2).sum() / ((pred.conc - pred.conc.mean()) ** 2).sum()
print(f"Pooled R^2 = {r2:.3f}; median |relative error| = {100*rel.abs().median():.1f}%")

# %% [markdown]
# The fits are good overall. The main miss is around the peak (0.5–2 h): several subjects
# have a sharper peak than a single first-order absorption step can produce, so the model
# **underestimates the observed Cmax by about 9% (median ratio 0.92)**. This is a known limitation of the
# one-compartment model on Theoph. Fixes include an absorption lag time or a two-compartment model.
#
# ### Derived PK parameters
# * CL = kₑ·V,  t½ = ln 2 / kₑ
# * Tmax = ln(kₐ/kₑ)/(kₐ − kₑ), and Cmax = C(Tmax)
# * AUC₀–∞ = Dose / CL
#
# These are compared with non-compartmental values (NCA) computed directly from the samples.

# %%
derived_cols = ["CL", "t_half", "Cmax", "Cmax_obs", "Tmax", "Tmax_obs", "AUC_inf", "AUC_inf_obs"]
fits[derived_cols]

# %% [markdown]
# Model AUC matches NCA within 1–6% for every subject (NCA AUC is slightly higher
# because of the pre-dose levels). Model Tmax runs later than observed Tmax for the same
# reason Cmax runs low: the model's peak is rounder than the real one.
#
# ### How much do patients differ?

# %%
def cv(x):
    return 100 * x.std(ddof=1) / x.mean()

var_cols = ["ka", "CL", "V", "t_half"]
variability = fits[var_cols].agg(["median", "min", "max", cv]).T
variability.columns = ["median", "min", "max", "CV %"]
variability

# %% [markdown]
# * **Clearance varies about 25%** between patients (1.5–4.0 L/h). Since AUC = Dose/CL, the
#   same dose gives some patients about 2.6 times the total exposure of others. This spread
#   is what makes fixed dosing difficult (Part 3).
# * **kₐ is the most variable parameter** (CV > 100%): absorption differs a lot between people,
#   and it is also the least precisely estimated parameter.
# * Subject 1 (CL 1.5 L/h, t½ 13.6 h) is a slow eliminator.
#
# ## Part 2: Sensitivity analysis
#
# Parameterised as (kₐ, CL, V), with kₑ = CL/V. This is how pharmacometricians usually think
# about it, and it shows "what drives exposure" most clearly. Outputs: Cmax, Tmax and AUC₀–∞
# after one 320 mg dose.
#
# ### Local: ±10% around the typical (median) subject


# %%
def outputs(ka, CL, V, dose=320.0):
    """Closed-form Cmax, Tmax, AUC for the 1-cmt oral model (vectorised)."""
    ka, CL, V = map(np.asarray, (ka, CL, V))
    ke = CL / V
    tmax = np.log(ka / ke) / (ka - ke)
    cmax = pk.conc_analytic(tmax, dose, ka, ke, V)
    return np.stack([cmax, tmax, dose / CL], axis=-1)

OUT = ["Cmax", "Tmax", "AUC"]
base = fits[["ka", "CL", "V"]].median()
y0 = outputs(*base)
local = []
for par in ["ka", "CL", "V"]:
    for f in (0.9, 1.1):
        p = base.copy(); p[par] *= f
        y = outputs(*p)
        for o, v, v0 in zip(OUT, y, y0):
            local.append(dict(parameter=par, change=f"{(f-1)*100:+.0f}%", output=o,
                              pct_change=100 * (v - v0) / v0))
local = pd.DataFrame(local)
local_tab = local.pivot_table(index=["parameter", "change"], columns="output",
                              values="pct_change")[OUT]
print("Typical subject:", dict(base.round(2)), "->", dict(zip(OUT, y0.round(2))))
local_tab

# %% [markdown]
# ### Global: Sobol indices (SALib)
# Each parameter is sampled over the range seen across the 12 subjects (Part 1). Sampling is
# **log-uniform**, because PK parameters are positive and right-skewed (kₐ spans 20-fold).
# S1 is the first-order index (the share of output variance due to that parameter alone);
# ST is the total index (including its interactions with the others).

# %%
bounds = np.log(fits[["ka", "CL", "V"]].agg(["min", "max"]).T.to_numpy())
problem = dict(num_vars=3, names=["ka", "CL", "V"], bounds=bounds.tolist())
X = np.exp(sobol_sample.sample(problem, 2**13, calc_second_order=False, seed=42))
Y = outputs(X[:, 0], X[:, 1], X[:, 2])
print(f"{len(X):,} model evaluations")

sob = []
for j, o in enumerate(OUT):
    Si = sobol_analyze.analyze(problem, Y[:, j], calc_second_order=False, seed=42)
    for k, par in enumerate(problem["names"]):
        sob.append(dict(output=o, parameter=par, S1=Si["S1"][k], S1_conf=Si["S1_conf"][k],
                        ST=Si["ST"][k], ST_conf=Si["ST_conf"][k]))
sob = pd.DataFrame(sob)
sob.pivot(index="parameter", columns="output", values=["S1", "ST"]).round(3)

# %%
pars = ["ka", "CL", "V"]
fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
for ax, o in zip(axes[0], OUT):
    d = local[local.output == o]
    lo = d[d.change == "-10%"].set_index("parameter").loc[pars, "pct_change"]
    hi = d[d.change == "+10%"].set_index("parameter").loc[pars, "pct_change"]
    yy = np.arange(len(pars))[::-1]
    ax.barh(yy, lo, height=0.6, color=ps.BLUE, label="−10%", edgecolor="white", lw=2)
    ax.barh(yy, hi, height=0.6, color=ps.ORANGE, label="+10%", edgecolor="white", lw=2)
    ax.axvline(0, color=ps.TEXT2, lw=1)
    ax.set_yticks(yy, pars)
    m = max(abs(lo).max(), abs(hi).max(), 1) * 1.35
    ax.set_xlim(-m, m)
    for y_, a, b in zip(yy, lo, hi):
        for v in (a, b):
            if abs(v) > 0.5:
                ax.text(v + np.sign(v) * m * 0.03, y_, f"{v:+.1f}", va="center",
                        ha="left" if v > 0 else "right", fontsize=8, color=ps.TEXT2)
    ax.set(title=f"Local: {o}", xlabel=f"% change in {o}")
    ax.grid(axis="y", visible=False)
axes[0, 2].legend(loc="upper left", fontsize=8)

for ax, o in zip(axes[1], OUT):
    d = sob[sob.output == o].set_index("parameter").loc[pars]
    x = np.arange(len(pars))
    ax.bar(x - 0.18, d.S1, 0.34, yerr=d.S1_conf, color=ps.BLUE, label="S1 (first order)",
           error_kw=dict(ecolor=ps.TEXT2, lw=1, capsize=2))
    ax.bar(x + 0.18, d.ST, 0.34, yerr=d.ST_conf, color=ps.AQUA, label="ST (total)",
           error_kw=dict(ecolor=ps.TEXT2, lw=1, capsize=2))
    ax.set_xticks(x, pars)
    ax.set(ylim=(0, 1.08), title=f"Global Sobol: {o}", ylabel="Index")
    ax.grid(axis="x", visible=False)
axes[1, 0].legend(loc="upper right", fontsize=8)
fig.suptitle("Figure 2. Parameter sensitivity: local ±10% (top), global Sobol indices (bottom)",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "fig2_sensitivity.png")
plt.show()

# %% [markdown]
# **Result.**
# * **AUC (total exposure) is controlled entirely by clearance**: S1(CL) ≈ 1, because AUC = Dose/CL.
#   A 10% drop in CL raises AUC by 11%.
# * **Tmax is driven by kₐ** (first, then CL), as expected.
# * **Cmax is driven mainly by V** (S1 ≈ 0.74, since V sets the dilution), then kₐ (≈ 0.22,
#   which sets how sharp the peak is). CL barely matters for a single-dose peak (≈ 0.02),
#   because little drug is eliminated before Tmax.
# * ST ≈ S1 for every output, so the parameters act almost additively, with little interaction
#   over these ranges.
# * The local ±10% results give the same ranking around the typical subject.
#
# Practical takeaway: to control **steady-state exposure**, the parameter that matters is
# **clearance**, which is why theophylline dosing is adjusted for things that change CL
# (smoking, liver disease, CYP1A2 inhibitors such as ciprofloxacin).
#
# ## Part 3: Dosing simulation
#
# A virtual population of 1,000 subjects is drawn from a multivariate log-normal fitted to the
# 12 individual (kₐ, CL, V) estimates (keeping their correlations). Repeated oral doses are
# simulated by superposition, which is valid because the model is linear. First, a check that
# superposition matches solve_ivp restarted at every dose:

# %%
p = fits.loc[fits.CL.sub(fits.CL.median()).abs().idxmin()]
t_ode, c_ode = pk.multidose_ode(96, 300, 12, p.ka, p.ke, p.V)
c_sup = pk.multidose_conc(t_ode, 300, 12, 8, p.ka, p.ke, p.V)
print(f"max |ODE - superposition| = {np.abs(c_ode - c_sup).max():.1e} mg/L")

pop = pk.virtual_population(fits, n=1000, seed=0)
pop.describe().loc[["50%", "min", "max"]]

# %%
THERA = (10.0, 20.0)
DAYS = 7
doses = [200, 300, 400, 500, 600]
taus = [8, 12]
ka_, ke_, V_ = (pop[c].to_numpy()[:, None] for c in ["ka", "ke", "V"])

rows, curves = [], {}
for tau in taus:
    n = int(DAYS * 24 / tau)
    t_ss = np.linspace(DAYS * 24 - tau, DAYS * 24, 241)  # last interval, ~steady state
    for d in doses:
        c = pk.multidose_conc(t_ss, d, tau, n, ka_, ke_, V_)
        cmin, cmax, cavg = c.min(1), c.max(1), c.mean(1)
        rows.append(dict(regimen=f"{d} mg q{tau}h", dose=d, tau=tau, daily_mg=d * 24 / tau,
                         median_Cmin=np.median(cmin), median_Cmax=np.median(cmax),
                         pct_whole_interval_in_window=100 * np.mean((cmin >= THERA[0]) & (cmax <= THERA[1])),
                         pct_Cavg_in_window=100 * np.mean((cavg >= THERA[0]) & (cavg <= THERA[1])),
                         pct_above_20=100 * np.mean(cmax > THERA[1]),
                         pct_trough_below_10=100 * np.mean(cmin < THERA[0])))
reg = pd.DataFrame(rows).sort_values("pct_Cavg_in_window", ascending=False).reset_index(drop=True)
reg

# %%
best = reg.iloc[0]
print(f"Best regimen by average level: {best.regimen} "
      f"({best.pct_Cavg_in_window:.0f}% have a steady-state average level in 10–20 mg/L; "
      f"{best.pct_whole_interval_in_window:.0f}% stay inside it for the whole dosing interval)")
best_full = reg.sort_values("pct_whole_interval_in_window", ascending=False).iloc[0]
print(f"Best regimen by whole-interval coverage: {best_full.regimen} "
      f"({best_full.pct_whole_interval_in_window:.0f}%)")

# %%
T = np.linspace(0, DAYS * 24, DAYS * 24 * 10 + 1)
d_best, tau_best = int(best.dose), int(best.tau)
c_all = pk.multidose_conc(T, d_best, tau_best, int(DAYS * 24 / tau_best), ka_, ke_, V_)
q5, q50, q95 = np.percentile(c_all, [5, 50, 95], axis=0)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw=dict(width_ratios=[1.7, 1]))
ax.axhspan(*THERA, color=ps.WINDOW, lw=0, label="Therapeutic range 10–20 mg/L")
for lvl in THERA:
    ax.axhline(lvl, color=ps.TEXT2, lw=1, ls="--")
ax.fill_between(T, q5, q95, color=ps.BLUE, alpha=0.18, lw=0, label="5th–95th percentile")
ax.plot(T, q50, color=ps.BLUE, lw=2, label="Median")
ax.set(xlabel="Time (h)", ylabel="Theophylline (mg/L)", xlim=(0, DAYS * 24),
       title=f"Best regimen: {d_best} mg every {tau_best} h, 1,000 virtual patients")
ax.set_xticks(np.arange(0, DAYS * 24 + 1, 24))
ax.legend(loc="upper left", fontsize=8)

labels = ["Average level in range", "In range for the whole interval",
          "Trough below 10 mg/L", "Peak above 20 mg/L"]
vals = [best.pct_Cavg_in_window, best.pct_whole_interval_in_window,
        best.pct_trough_below_10, best.pct_above_20]
yy = np.arange(len(labels))[::-1]
ax2.barh(yy, vals, height=0.6, color=[ps.BLUE, ps.BLUE, ps.ORANGE, ps.ORANGE])
for y_, v in zip(yy, vals):
    ax2.text(v + 1.5, y_, f"{v:.0f}%", va="center", fontsize=9, color=ps.TEXT2)
ax2.set_yticks(yy, labels)
ax2.set(xlim=(0, 100), xlabel="% of virtual patients at steady state",
        title="Most are in range on average, few all the time")
ax2.grid(axis="y", visible=False)
fig.suptitle("Figure 3. Repeated-dose simulation against the therapeutic range",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "fig3_dosing_simulation.png")
plt.show()

# %% [markdown]
# **Result.** Steady state is reached in about 2 days (5 half-lives ≈ 40 h). Every-12-hour and
# every-8-hour regimens with the same daily dose give the same *average* level, since that
# depends only on daily dose divided by CL. Shorter intervals give smaller swings between peak
# and trough, so more subjects stay inside the window for the **whole** interval. With ~25% CV
# in clearance, no single fixed dose keeps everyone in 10–20 mg/L. The best regimen,
# **300 mg every 8 h (900 mg/day)**, puts about 80% of virtual subjects' *average*
# steady-state level in the window. But only about a third stay inside it for the
# *whole* interval: about half dip below 10 mg/L at trough, and about 20% peak above 20 mg/L.
# Every 8 h beats every 12 h at a similar daily dose (500 mg every 12 h gets 79% on average,
# but only 5% for the whole interval). Fixed dosing works poorly, which is why theophylline is a
# classic **therapeutic drug monitoring** drug: start at a population dose, measure a level,
# then adjust for the individual.
#
# ## Summary
# | Question | Answer |
# |---|---|
# | Typical (median) parameters | kₐ ≈ 0.95 h⁻¹, CL ≈ 2.9 L/h, V ≈ 33 L, t½ ≈ 7.7 h |
# | How much do patients differ? | kₐ most (CV > 100%); CL about 25% |
# | What drives exposure (AUC)? | Clearance (Sobol S1 ≈ 1) |
# | What drives Tmax? | kₐ (S1 ≈ 0.96) |
# | What drives Cmax? | V (S1 ≈ 0.74), then kₐ |
# | Dosing | 300 mg every 8 h is best: about 80% in range on average, about 32% for the whole interval, so blood-level monitoring is needed |
#
# **Limitations:** 12 patients; variability estimated two-stage (fit each patient, then
# summarize) rather than with a mixed-effects model; the one-compartment model underestimates
# the sharp absorption peak; F is unknown (apparent CL and V).
