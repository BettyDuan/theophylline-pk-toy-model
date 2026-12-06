"""One-compartment oral-absorption PK model for the Theoph dataset.

State variables
    A_gut : drug amount in the gut (mg)
    C     : plasma concentration (mg/L)

    dA_gut/dt = -ka * A_gut
    dC/dt     =  ka * A_gut / V - ke * C

Bioavailability F is not identifiable from oral-only data, so V and CL
are really apparent values (V/F, CL/F). Doses are converted from mg/kg
to mg using each subject's weight, so V is in L and CL in L/h.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import least_squares

DATA = Path(__file__).resolve().parents[1] / "data" / "theoph.csv"


# --------------------------------------------------------------------- data
def load_theoph() -> pd.DataFrame:
    """Load Theoph (cached CSV, else download via statsmodels)."""
    if DATA.exists():
        df = pd.read_csv(DATA)
    else:
        import statsmodels.api as sm

        df = sm.datasets.get_rdataset("Theoph").data
        DATA.parent.mkdir(exist_ok=True)
        df.to_csv(DATA, index=False)
    df["Subject"] = df["Subject"].astype(int)
    df["DoseMg"] = df["Dose"] * df["Wt"]  # mg/kg -> mg
    return df.sort_values(["Subject", "Time"]).reset_index(drop=True)


# -------------------------------------------------------------------- model
def _rhs(t, y, ka, ke, V):
    a_gut, c = y
    return [-ka * a_gut, ka * a_gut / V - ke * c]


def simulate_ode(t_eval, dose_mg, ka, ke, V, c0=0.0):
    """Single oral dose at t=0, solved numerically with solve_ivp."""
    t_eval = np.asarray(t_eval, float)
    sol = solve_ivp(
        _rhs, (0.0, float(t_eval.max())), [dose_mg, c0],
        t_eval=t_eval, args=(ka, ke, V), method="LSODA",
        rtol=1e-8, atol=1e-10,
    )
    return sol.y[1]


def conc_analytic(t, dose_mg, ka, ke, V):
    """Closed-form (Bateman) solution of the same ODE, used where speed
    matters (Sobol, population simulation). Checked against simulate_ode."""
    t = np.asarray(t, float)
    tp = np.maximum(t, 0.0)  # before the dose: zero (avoids exp overflow)
    ka = np.where(np.isclose(ka, ke), ka * (1 + 1e-6), ka)
    c = dose_mg * ka / (V * (ka - ke)) * (np.exp(-ke * tp) - np.exp(-ka * tp))
    return np.where(t >= 0, c, 0.0)


# ------------------------------------------------------------------ fitting
PARAMS = ["ka", "ke", "V"]


def fit_subject(t, c, dose_mg, p0=(1.5, 0.08, 30.0)):
    """Fit ka, ke, V for one subject.

    Parameters are estimated on the log scale (keeps them positive and
    well-scaled). Residuals are proportional (relative error), the usual
    choice for concentration data whose noise grows with level. The
    t=0 sample is dropped: a few subjects have small pre-dose levels
    that a zero-initial-condition model cannot explain.
    """
    t, c = np.asarray(t, float), np.asarray(c, float)
    m = t > 0
    t, c = t[m], c[m]

    def resid(logp):
        ka, ke, V = np.exp(logp)
        pred = simulate_ode(t, dose_mg, ka, ke, V)
        return (pred - c) / np.maximum(c, 0.5)

    res = least_squares(resid, np.log(p0), method="trf", x_scale="jac")
    ka, ke, V = np.exp(res.x)
    # ka < ke would be "flip-flop" kinetics; theophylline is absorbed fast.
    if ka < ke:
        res = least_squares(resid, np.log([ke * 1.2, ka * 0.8, V * ka / ke]))
        ka, ke, V = np.exp(res.x)

    # approximate standard errors (log scale) -> %RSE
    dof = max(len(c) - 3, 1)
    s2 = 2 * res.cost / dof
    try:
        cov = np.linalg.inv(res.jac.T @ res.jac) * s2
        rse = 100 * np.sqrt(np.diag(cov))  # SE of log(p) ~ CV
    except np.linalg.LinAlgError:
        rse = np.full(3, np.nan)
    return dict(ka=ka, ke=ke, V=V, rse_ka=rse[0], rse_ke=rse[1], rse_V=rse[2],
                cost=res.cost)


def derived(ka, ke, V, dose_mg, t_end=24.0):
    """Derived PK metrics from fitted parameters."""
    CL = ke * V
    t = np.linspace(0, t_end, 4801)
    c = conc_analytic(t, dose_mg, ka, ke, V)
    i = int(np.argmax(c))
    return dict(
        CL=CL,
        t_half=np.log(2) / ke,
        Cmax=c[i],
        Tmax=np.log(ka / ke) / (ka - ke),  # analytic peak time
        AUC_0_24=trapezoid(c, t),
        AUC_inf=dose_mg / CL,
    )


def nca(t, c):
    """Non-compartmental (model-free) metrics from the observed samples,
    for comparison with the model-derived ones."""
    t, c = np.asarray(t, float), np.asarray(c, float)
    i = int(np.argmax(c))
    tail = slice(-3, None)  # terminal slope from last 3 points
    lz = -np.polyfit(t[tail], np.log(c[tail]), 1)[0]
    auc_last = trapezoid(c, t)
    return dict(Cmax_obs=c[i], Tmax_obs=t[i], AUC_last_obs=auc_last,
                AUC_inf_obs=auc_last + c[-1] / lz, t_half_obs=np.log(2) / lz)


def fit_all(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("Subject"):
        dose = g["DoseMg"].iloc[0]
        p = fit_subject(g["Time"], g["conc"], dose)
        rows.append(dict(Subject=sid, Wt=g["Wt"].iloc[0], Dose_mgkg=g["Dose"].iloc[0],
                         DoseMg=dose, **p,
                         **derived(p["ka"], p["ke"], p["V"], dose),
                         **nca(g["Time"], g["conc"])))
    return pd.DataFrame(rows).set_index("Subject")


# --------------------------------------------------------- multiple dosing
def multidose_conc(t, dose_mg, tau, n_doses, ka, ke, V):
    """Repeated oral dosing every tau hours by superposition (valid because
    the model is linear). Broadcasts over parameter arrays: pass ka, ke, V
    with shape (n_subjects, 1) and t with shape (n_times,)."""
    t = np.asarray(t, float)
    c = np.zeros(np.broadcast(t, ka, ke, V, dose_mg).shape)
    for k in range(n_doses):
        c = c + conc_analytic(t - k * tau, dose_mg, ka, ke, V)
    return c


def multidose_ode(t_end, dose_mg, tau, ka, ke, V, n_eval=2000):
    """Same regimen solved with solve_ivp, restarting at each dose and
    adding the dose to the gut compartment. Used to validate superposition."""
    ts, cs, y = [], [], [0.0, 0.0]
    for t0 in np.arange(0, t_end, tau):
        y = [y[0] + dose_mg, y[1]]
        t1 = min(t0 + tau, t_end)
        te = np.linspace(t0, t1, max(int(n_eval * (t1 - t0) / t_end), 5))
        sol = solve_ivp(_rhs, (t0, t1), y, t_eval=te, args=(ka, ke, V),
                        method="LSODA", rtol=1e-8, atol=1e-10)
        ts.append(sol.t), cs.append(sol.y[1])
        y = sol.y[:, -1]
    return np.concatenate(ts), np.concatenate(cs)


# --------------------------------------------------- virtual population
def virtual_population(fits: pd.DataFrame, n=1000, seed=0):
    """Sample subjects from a multivariate log-normal fitted to the
    individual estimates of (ka, CL, V). This is a two-stage approximation
    of a population model: it carries some estimation noise into the
    between-subject variance, so the spread is slightly overstated."""
    rng = np.random.default_rng(seed)
    logp = np.log(fits[["ka", "CL", "V"]].to_numpy())
    mu, cov = logp.mean(0), np.cov(logp, rowvar=False)
    s = np.exp(rng.multivariate_normal(mu, cov, size=n))
    pop = pd.DataFrame(s, columns=["ka", "CL", "V"])
    pop["ke"] = pop["CL"] / pop["V"]
    return pop
