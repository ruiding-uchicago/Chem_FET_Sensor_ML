"""Hyper-parameter search over the grid config.TUNE["space"][kind]. Every evaluated candidate is scored by its
accuracy over k-fold CV (train.cv_folds) on the records passed in; the search maximises the mean accuracy.

method "ballet" (config.TUNE["method"]): BALLET, Bayesian optimisation with adaptive level-set estimation
(Zhang et al., ICML 2023), the method of the study.
    1. Evaluate `init` random candidates.
    2. Fit a global Gaussian process to the mean accuracies over the encoded grid; confidence bounds
       mu +/- kappa * sigma.
    3. Region of interest (ROI): candidates whose upper bound reaches the largest lower bound.
    4. Fit a local Gaussian process to the evaluated candidates inside the ROI and evaluate the ROI candidate
       with the largest local upper bound.
    5. Repeat 2-4 until `trials` candidates are evaluated.
method "random": `trials` candidates drawn at random from the grid.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from . import config
from .train import cv_folds, fit

METHODS = ("ballet", "random")


def encode(grid: list[dict], space: dict) -> np.ndarray:
    """Candidates -> [0, 1]^d. Numeric values on a linear axis (log axis when they span >= 10x), others by position."""
    cols = []
    for k, vals in space.items():
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            x = np.array([g[k] for g in grid], float)
            lo, hi = min(vals), max(vals)
            if lo > 0 and hi / lo >= 10:
                x, lo, hi = np.log(x), np.log(lo), np.log(hi)
        else:
            x = np.array([vals.index(g[k]) for g in grid], float)
            lo, hi = 0, len(vals) - 1
        cols.append((x - lo) / (hi - lo) if hi > lo else np.zeros(len(grid)))
    return np.column_stack(cols)


def _gp(X: np.ndarray, y: np.ndarray):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.full(X.shape[1], 0.5), (1e-2, 1e2), nu=2.5)
              + WhiteKernel(1e-3, (1e-6, 1e-1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2).fit(X, y)


def ballet(X: np.ndarray, score, trials: int, init: int, kappa: float) -> list[int]:
    """BALLET over the encoded candidates X; score(i) -> mean accuracy of candidate i. Returns evaluated indices in order."""
    n = len(X)
    trials = min(trials, n)
    seen = [int(i) for i in np.random.permutation(n)[:min(max(init, 1), trials)]]
    ys = [score(i) for i in seen]
    while len(seen) < trials:
        y = np.asarray(ys)
        glob = _gp(X[seen], y)
        mu, sd = glob.predict(X, return_std=True)
        roi = mu + kappa * sd >= (mu - kappa * sd).max()
        inside = [j for j, i in enumerate(seen) if roi[i]]
        local = _gp(X[seen][inside], y[inside]) if len(inside) >= 3 else glob
        mu_l, sd_l = local.predict(X, return_std=True)
        ucb = np.where(roi, mu_l + kappa * sd_l, -np.inf)
        ucb[seen] = -np.inf
        if not np.isfinite(ucb).any():          # every ROI candidate evaluated: continue on the global bound
            ucb = mu + kappa * sd
            ucb[seen] = -np.inf
        nxt = int(np.argmax(ucb))
        seen.append(nxt)
        ys.append(score(nxt))
    return seen


def search(kind: str, train: pd.DataFrame, trials: int | None = None, folds: int | None = None,
           profile: str = "quick", groups: str | None = None, method: str | None = None) -> tuple[dict, pd.DataFrame]:
    """-> (best params, table of evaluated candidates: params, per-fold accuracy, mean, std, evaluation order)."""
    t = config.TUNE
    trials = t["trials"] if trials is None else trials
    folds = t["folds"] if folds is None else folds
    method = t["method"] if method is None else method
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    space = t["space"][kind]
    grid = [dict(zip(space, v)) for v in itertools.product(*space.values())]
    splits = list(cv_folds(train, folds, groups))
    rows = []

    def score(i: int) -> float:
        acc = [accuracy_score(val.ldl_category, fit(kind, part, grid[i], profile).predict(val)) for part, val in splits]
        rows.append({**grid[i], **{f"fold{j + 1}": a for j, a in enumerate(acc)},
                     "mean_accuracy": float(np.mean(acc)), "std_accuracy": float(np.std(acc, ddof=1)),
                     "order": len(rows) + 1})
        return float(np.mean(acc))

    if method == "ballet":
        ballet(encode(grid, space), score, trials, t["ballet"]["init"], t["ballet"]["kappa"])
    else:
        for i in np.random.permutation(len(grid))[:min(trials, len(grid))]:
            score(int(i))
    table = pd.DataFrame(rows).sort_values("mean_accuracy", ascending=False, ignore_index=True)
    best = {k: table.loc[0, k] for k in space}
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()}
    return best, table
