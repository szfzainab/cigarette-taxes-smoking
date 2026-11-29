"""Small, transparent estimators: OLS and two-stage least squares (2SLS).

Written with NumPy only so every step is visible. Standard errors are either
heteroskedasticity-robust (HC1) or clustered by group.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Fit:
    coef: pd.Series
    se: pd.Series
    nobs: int
    first_stage_F: float | None = None

    def ci(self, name: str, z: float = 1.96) -> tuple[float, float]:
        return self.coef[name] - z * self.se[name], self.coef[name] + z * self.se[name]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"coef": self.coef, "se": self.se, "t": self.coef / self.se})


def _add_const(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X.insert(0, "const", 1.0)
    return X


def _vcov(Xhat: np.ndarray, u: np.ndarray, bread: np.ndarray, groups) -> np.ndarray:
    n, k = Xhat.shape
    if groups is None:  # HC1
        meat = (Xhat * u[:, None] ** 2).T @ Xhat
        return n / (n - k) * bread @ meat @ bread
    g = pd.Series(groups).to_numpy()
    labels = np.unique(g)
    meat = np.zeros((k, k))
    for lab in labels:
        s = Xhat[g == lab].T @ u[g == lab]
        meat += np.outer(s, s)
    G = len(labels)
    adj = G / (G - 1) * (n - 1) / (n - k)
    return adj * bread @ meat @ bread


def ols(y: pd.Series, X: pd.DataFrame, const: bool = True, groups=None) -> Fit:
    X = _add_const(X) if const else X
    Xa, ya = X.to_numpy(float), y.to_numpy(float)
    bread = np.linalg.inv(Xa.T @ Xa)
    b = bread @ Xa.T @ ya
    u = ya - Xa @ b
    V = _vcov(Xa, u, bread, groups)
    return Fit(pd.Series(b, X.columns), pd.Series(np.sqrt(np.diag(V)), X.columns), len(ya))


def tsls(y: pd.Series, endog: pd.DataFrame, exog: pd.DataFrame, instruments: pd.DataFrame,
         groups=None) -> Fit:
    """2SLS. `exog` are included controls (a constant is added); `instruments` are excluded."""
    X = _add_const(pd.concat([endog, exog], axis=1))
    Z = _add_const(pd.concat([instruments, exog], axis=1))
    Xa, Za, ya = X.to_numpy(float), Z.to_numpy(float), y.to_numpy(float)

    # Stage 1: project the regressors on the instruments
    PZ = Za @ np.linalg.solve(Za.T @ Za, Za.T)
    Xhat = PZ @ Xa
    # Stage 2
    bread = np.linalg.inv(Xhat.T @ Xa)
    b = bread @ Xhat.T @ ya
    u = ya - Xa @ b  # residuals use the ORIGINAL regressors, not the fitted ones
    V = _vcov(Xhat, u, np.linalg.inv(Xhat.T @ Xhat), groups)

    # First-stage F on the excluded instruments (robust Wald / q), single endogenous regressor
    fs = ols(endog.iloc[:, 0], pd.concat([instruments, exog], axis=1), groups=groups)
    names = list(instruments.columns)
    Xfs = _add_const(pd.concat([instruments, exog], axis=1)).to_numpy(float)
    bread_fs = np.linalg.inv(Xfs.T @ Xfs)
    ufs = endog.iloc[:, 0].to_numpy(float) - Xfs @ fs.coef.to_numpy()
    Vfs = pd.DataFrame(_vcov(Xfs, ufs, bread_fs, groups), fs.coef.index, fs.coef.index)
    bq = fs.coef[names].to_numpy()
    F = float(bq @ np.linalg.solve(Vfs.loc[names, names].to_numpy(), bq)) / len(names)

    return Fit(pd.Series(b, X.columns), pd.Series(np.sqrt(np.diag(V)), X.columns), len(ya), F)


def demean_twoway(df: pd.DataFrame, cols: list[str], unit: str, time: str, iters: int = 200) -> pd.DataFrame:
    """Remove unit and time fixed effects by alternating projections (exact for balanced panels)."""
    out = df[cols].astype(float).copy()
    for _ in range(iters):
        before = out.copy()
        out = out - out.groupby(df[unit]).transform("mean")
        out = out - out.groupby(df[time]).transform("mean")
        if np.abs((out - before).to_numpy()).max() < 1e-12:
            break
    return out
