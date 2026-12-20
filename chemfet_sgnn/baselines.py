"""Baselines on the sequential encoding (features.Featurizer.transform(...)["flat"]); settings in config.BASELINES.

    gb    sklearn HistGradientBoostingClassifier
    xgb   xgboost.XGBClassifier          extra [baselines]
    cat   catboost.CatBoostClassifier    extra [baselines]
    mlp   sklearn MLPClassifier
"""
from __future__ import annotations

import contextlib
import importlib.util
import sys

from . import config

REQUIRES = {"xgb": "xgboost", "cat": "catboost"}   # optional packages per model


def missing(kind: str) -> str | None:
    """Name of the optional package `kind` needs and that is not installed, else None."""
    pkg = REQUIRES.get(kind)
    return pkg if pkg and importlib.util.find_spec(pkg) is None else None


def baseline_threads():
    """Single-threaded context for the baselines on macOS (torch and scikit-learn / xgboost each ship an OpenMP runtime)."""
    if sys.platform != "darwin":
        return contextlib.nullcontext()
    from threadpoolctl import threadpool_limits
    return threadpool_limits(1)


def baseline(kind: str, params: dict, rounds: int, mlp_iter: int):
    if kind == "gb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=rounds, **params)
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=rounds, **params)
    if kind == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=rounds, verbose=0, allow_writing_files=False, **params)
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(max_iter=mlp_iter, **params)
    raise ValueError(f"unknown model {kind!r}; choose from {config.MODELS}")
