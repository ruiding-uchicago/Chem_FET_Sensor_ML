"""Train and evaluate LDL-category classifiers.

fit       featurizer + model on the records passed in -> Trained (predict, predict_proba, save, load)
evaluate  repeated train/test runs of one model -> metrics (mean, std, per run)
compare   evaluate for several models; models whose optional dependency is missing are skipped with a warning

Variants are generated for training records only.
"""
from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split

from . import config, data
from .features import Featurizer
from .baselines import baseline, baseline_threads, missing


def params_for(kind: str, params: dict | None = None) -> dict:
    base = dict(config.SGNN) if kind in config.NEURAL else dict(config.BASELINES[kind])
    return {**base, **(params or {})}


def _originals(samples: pd.DataFrame) -> pd.DataFrame:
    return samples[samples.variant == "original"].reset_index(drop=True)


def _group_labels(df: pd.DataFrame, column: str) -> pd.Series:
    """Values of `column` used as groups; text is compared case-insensitively (e.g. DOIs)."""
    col = df[column]
    return col.astype(str).str.strip().str.lower() if pd.api.types.is_string_dtype(col) else col


def with_variants(samples: pd.DataFrame, records, augment: bool = True) -> pd.DataFrame:
    """Rows of `samples` whose `record` is in `records`: originals plus their variants (originals only if not augment)."""
    part = samples[samples.record.isin(set(records))]
    if not augment:
        part = part[part.variant == "original"]
    return part.reset_index(drop=True)


def split(samples: pd.DataFrame, test_size: float | None = None, groups: str | None = None, augment: bool = True):
    """-> (train, test). groups: optional column name for grouped splitting."""
    test_size = config.SPLIT["test_size"] if test_size is None else test_size
    groups = config.SPLIT["groups"] if groups is None else groups
    orig = _originals(samples)
    idx = np.arange(len(orig))
    if groups:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_size).split(idx, groups=_group_labels(orig, groups)))
    else:
        tr, te = train_test_split(idx, test_size=test_size, stratify=orig.ldl_category)
    return with_variants(samples, orig.record.iloc[tr], augment), orig.iloc[te].reset_index(drop=True)


def cv_folds(samples: pd.DataFrame, folds: int | None = None, groups: str | None = None, augment: bool = True):
    """Yield (fit, val) for each fold. groups: optional column name for grouped folds."""
    folds = config.TUNE["folds"] if folds is None else folds
    groups = config.SPLIT["groups"] if groups is None else groups
    orig = _originals(samples)
    y = orig.ldl_category
    if groups:
        it = StratifiedGroupKFold(n_splits=folds, shuffle=True).split(orig, y, groups=_group_labels(orig, groups))
    else:
        it = StratifiedKFold(n_splits=folds, shuffle=True).split(orig, y)
    for a, b in it:
        yield with_variants(samples, orig.record.iloc[a], augment), orig.iloc[b].reset_index(drop=True)


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Trained:
    kind: str
    featurizer: Featurizer
    model: object
    params: dict = field(default_factory=dict)

    def predict_proba(self, df: pd.DataFrame, batch: int = 1024) -> np.ndarray:
        """Class probabilities, columns = categories 1..5."""
        X = self.featurizer.transform(df)
        if self.kind not in config.NEURAL:
            with baseline_threads():
                return self.model.predict_proba(X["flat"])
        import torch
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(df), batch):
                logits = self.model(torch.from_numpy(X["nodes"][i:i + batch]), torch.from_numpy(X["bits"][i:i + batch]))
                out.append(torch.softmax(logits, 1).numpy())
        return np.concatenate(out) if out else np.zeros((0, len(config.CATEGORIES)))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted LDL category (1 = most sensitive ... 5)."""
        return self.predict_proba(df).argmax(1) + 1

    def save(self, path: str):
        with baseline_threads(), open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "Trained":
        with baseline_threads(), open(path, "rb") as f:
            return pickle.load(f)


def _fit_torch(model, X: dict, epochs: int, p: dict):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    dev = _device()
    model.to(dev)
    ds = TensorDataset(torch.from_numpy(X["nodes"]), torch.from_numpy(X["bits"]), torch.from_numpy(X["y"]))
    loader = DataLoader(ds, batch_size=int(p["batch_size"]), shuffle=True)
    opt = getattr(torch.optim, p["optimizer"])(model.parameters(), lr=p["lr"])
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for nodes, bits, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(nodes.to(dev), bits.to(dev)), y.to(dev))
            loss.backward()
            opt.step()
    return model.cpu().eval()


def fit(kind: str, train: pd.DataFrame, params: dict | None = None, profile: str = "quick",
        substances: pd.DataFrame | None = None) -> Trained:
    """Fit the featurizer and the model on `train`."""
    if kind not in config.MODELS:
        raise ValueError(f"unknown model {kind!r}; choose from {config.MODELS}")
    p, prof = params_for(kind, params), config.PROFILES[profile]
    fz = Featurizer(substances, node_fingerprints=(kind == "gnn")).fit(train)
    X = fz.transform(train)
    if kind in config.NEURAL:
        from .models import build
        model = _fit_torch(build(kind, fz.n_node, fz.n_bits, p), X, prof["epochs"], p)
    else:
        with baseline_threads():
            model = baseline(kind, p, prof["boost_rounds"], prof["mlp_iter"]).fit(X["flat"], X["y"])
    return Trained(kind, fz, model, p)


def metrics(y_true, y_pred) -> dict:
    labels = sorted(config.CATEGORIES)
    kw = {"labels": labels, "zero_division": 0}
    per_class = recall_score(y_true, y_pred, average=None, **kw)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", **kw),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", **kw),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", **kw),
        "f1_macro": f1_score(y_true, y_pred, average="macro", **kw),
        **{f"recall_cat{c}": r for c, r in zip(labels, per_class)},
    }


def evaluate(kind: str = "sgnn", profile: str = "quick", repeats: int | None = None, augment: bool = True,
             params: dict | None = None, tune_trials: int = 0, samples: pd.DataFrame | None = None,
             groups: str | None = None) -> dict:
    """Repeated train/test runs (split, fit, predict, metrics) -> mean / std and per-run results.
    tune_trials > 0 adds tune.search with that many candidates to each run."""
    samples = data.load_samples() if samples is None else samples
    repeats = config.PROFILES[profile]["repeats"] if repeats is None else repeats
    runs = []
    for _ in range(repeats):
        train, test = split(samples, groups=groups, augment=augment)
        p = params
        if tune_trials:
            from .tune import search
            p, _ = search(kind, train, trials=tune_trials, profile=profile, groups=groups)
        model = fit(kind, train, p, profile)
        pred = model.predict(test)
        runs.append({**metrics(test.ldl_category, pred), "train_rows": len(train), "test_records": len(test),
                     "confusion": confusion_matrix(test.ldl_category, pred, labels=sorted(config.CATEGORIES)).tolist(),
                     "params": model.params})
    keys = [k for k, v in runs[0].items() if isinstance(v, float)]
    return {"model": kind, "profile": profile, "augment": augment, "groups": groups, "repeats": repeats,
            "mean": {k: float(np.mean([r[k] for r in runs])) for k in keys},
            "std": {k: float(np.std([r[k] for r in runs], ddof=1)) if repeats > 1 else 0.0 for k in keys},
            "runs": runs}


def compare(kinds, profile: str = "quick", **kw) -> dict:
    """evaluate() for each model in `kinds` -> {"models": {kind: result}, "skipped": [...]}.
    Models whose optional dependency is missing are skipped with a warning; RuntimeError if none can be fitted."""
    out, skipped = {}, []
    for kind in kinds:
        pkg = missing(kind)
        if pkg:
            warnings.warn(f"skipping {kind}: {pkg} is not installed (pip install 'chemfet-sgnn[baselines]')")
            skipped.append(kind)
            continue
        out[kind] = evaluate(kind, profile, **kw)
    if not out:
        raise RuntimeError(f"no model could be fitted (skipped: {skipped})")
    return {"models": out, "skipped": skipped}
