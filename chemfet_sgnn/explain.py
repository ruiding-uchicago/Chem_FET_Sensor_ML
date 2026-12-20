"""Feature importance of a trained graph model, and an unsupervised check by random-matrix theory.

integrated_gradients / shap_attributions
    Attributions on the graph-branch inputs (dense descriptors of the target, probe and medium nodes and the
    conditions), for the predicted class of each record; spike inputs are held at their values. For each
    record the top-k features by |attribution| are collected, globally and within each block, and the result
    is their relative frequency (0-1) across records.
rmt
    Standardise the dense features of the original records, keep the eigenvalues of the correlation matrix
    above the Marchenko-Pastur edge (1 + sqrt(p/n))^2, and run sparse PCA with that many components;
    features with non-zero loadings are ranked by their largest |loading|.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, data
from .features import Featurizer

_NODE_BLOCKS = list(config.BLOCKS) + ["conditions"]


def _inputs(trained, df):
    import torch
    if trained.kind not in ("sgnn", "gnn"):
        raise ValueError("attributions need a model with a graph branch (sgnn or gnn)")
    n = config.EXPLAIN["max_samples"]
    df = df.sample(n) if len(df) > n else df
    X = trained.featurizer.transform(df)
    return torch.from_numpy(X["nodes"]), torch.from_numpy(X["bits"])


def _names(fz: Featurizer):
    """(block, feature) for every position of the (4, n_node) node tensor; None for padding."""
    node = fz.node_feature_names()
    out = [[(b, f) for f in node] for b in config.BLOCKS]
    cond = [("conditions", c) for c in config.CONDITIONS]
    out.append(cond + [None] * (fz.n_node - len(cond)))
    return [x for row in out for x in row]


def _frequency(attr: np.ndarray, fz: Featurizer, top_k: int) -> pd.DataFrame:
    """attr: (N, 4, n_node) -> relative frequency of each feature in the per-record top-k."""
    names = _names(fz)
    keep = [i for i, nm in enumerate(names) if nm is not None]
    a = np.abs(attr.reshape(len(attr), -1))[:, keep]
    labels = [names[i] for i in keep]
    blocks = np.array([b for b, _ in labels])
    top = np.argsort(-a, 1)[:, :top_k]
    glob = np.bincount(top.ravel(), minlength=len(labels)) / len(a)
    within = np.zeros(len(labels))
    for b in _NODE_BLOCKS:
        idx = np.flatnonzero(blocks == b)
        sub = idx[np.argsort(-a[:, idx], 1)[:, :top_k]]
        within += np.bincount(sub.ravel(), minlength=len(labels)) / len(a)
    out = pd.DataFrame({"block": blocks, "feature": [f for _, f in labels], "freq_global": glob,
                        "freq_in_block": within, "mean_abs": a.mean(0)})
    out = out[(out.freq_global > 0) | (out.freq_in_block > 0)]
    return out.sort_values(["freq_global", "freq_in_block"], ascending=False, ignore_index=True)


def integrated_gradients(trained, df: pd.DataFrame, steps: int | None = None, top_k: int | None = None) -> pd.DataFrame:
    """Integrated gradients from the all-zero node input (the training mean after standardisation)."""
    import torch
    steps = config.EXPLAIN["ig_steps"] if steps is None else steps
    top_k = config.EXPLAIN["top_k"] if top_k is None else top_k
    nodes, bits = _inputs(trained, df)
    model = trained.model.eval()
    with torch.no_grad():
        cls = model(nodes, bits).argmax(1)
    grads = torch.zeros_like(nodes)
    for a in (torch.arange(steps, dtype=nodes.dtype) + 0.5) / steps:
        x = (a * nodes).requires_grad_(True)
        out = model(x, bits).gather(1, cls[:, None]).sum()
        grads += torch.autograd.grad(out, x)[0]
    return _frequency((nodes * grads / steps).numpy(), trained.featurizer, top_k)


def shap_attributions(trained, df: pd.DataFrame, background: pd.DataFrame, top_k: int | None = None) -> pd.DataFrame:
    """SHAP values (shap.GradientExplainer) of the predicted class; `background` = training records. Extra [explain]."""
    try:
        import shap
    except ImportError:
        raise ImportError("SHAP attributions need shap: pip install 'chemfet-sgnn[explain]'") from None
    import torch
    top_k = config.EXPLAIN["top_k"] if top_k is None else top_k
    nb = config.EXPLAIN["shap_background"]
    bg_nodes, bg_bits = _inputs(trained, background.sample(min(nb, len(background))))
    nodes, bits = _inputs(trained, df)
    model = trained.model.eval()
    with torch.no_grad():
        cls = model(nodes, bits).argmax(1).numpy()
    sv = shap.GradientExplainer(model, [bg_nodes, bg_bits]).shap_values(
        [nodes, bits], nsamples=config.EXPLAIN["shap_nsamples"])[0]   # (N, 4, n_node, classes)
    return _frequency(sv[np.arange(len(cls)), ..., cls], trained.featurizer, top_k)


def rmt(samples: pd.DataFrame | None = None, alpha: float | None = None) -> pd.DataFrame:
    """Marchenko-Pastur filtering + sparse PCA on the dense features of the original records."""
    from sklearn.decomposition import SparsePCA
    alpha = config.RMT["sparse_alpha"] if alpha is None else alpha
    orig = (data.load_samples() if samples is None else samples).query("variant == 'original'")
    fz = Featurizer().fit(orig)
    X = fz.transform(orig)
    n_dense = 3 * fz.n_node + len(config.CONDITIONS)
    names = fz.flat_feature_names()[:n_dense]
    Z = X["flat"][:, :n_dense].astype(float)
    keep = Z.std(0) > 0
    Z, names = Z[:, keep], [nm for nm, k in zip(names, keep) if k]
    Z = (Z - Z.mean(0)) / Z.std(0)
    n, p = Z.shape
    eig = np.linalg.eigvalsh(np.corrcoef(Z, rowvar=False))
    edge = (1 + np.sqrt(p / n)) ** 2
    k = int((eig > edge).sum())
    comp = SparsePCA(n_components=k, alpha=alpha).fit(Z).components_
    score = np.abs(comp).max(0)
    out = pd.DataFrame({"block": [nm.split(":")[0] for nm in names], "feature": [nm.split(":", 1)[1] for nm in names],
                        "max_abs_loading": score, "n_components": (np.abs(comp) > 0).sum(0)})
    out = out[out.max_abs_loading > 0].sort_values("max_abs_loading", ascending=False, ignore_index=True)
    out.attrs.update(n=n, p=p, mp_edge=edge, components_above_edge=k)
    return out
