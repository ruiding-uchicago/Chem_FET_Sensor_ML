"""Encode sensing records for the models.

Graph branch (dense physicochemical descriptors)
    Four nodes: target, probe, medium, conditions. A target/probe/medium node is the concatenation of three
    slots, one per substance type (small molecule | inorganic solid | polymer). A slot holds the mean
    descriptors of the block's substances of that type and is zero when the block has none. Descriptors are
    matched by column name, median-imputed and standardised per substance type.
    The conditions node holds the standardised [T, pH_min, pH_max] in its first three positions, zero-padded.
    Edges T-P, T-M, P-M, C-M are undirected (config.EDGES).

Spike branch (sparse fingerprints)
    Per block, the bitwise OR of its substances' fingerprints, at the same positions for every record:
    [Morgan_128 (small molecules) | morgan_fp_128 | maccs_fp (polymers)] x 3 blocks = 1,269 bits.
    The model turns the bits into spike trains (models.latency_encode).

Sequential encoding (baselines)
    Flattened target/probe/medium nodes + conditions + fingerprint bits.

`Featurizer.fit` learns the imputation and scaling statistics; `transform` applies them to any records
(including screening candidates and new substances).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, data

_FP_COLS = [c for cols in config.FINGERPRINTS.values() for c in cols]


class Featurizer:
    def __init__(self, substances: pd.DataFrame | None = None, node_fingerprints: bool = False):
        """node_fingerprints=True appends each block's fingerprint bits to its graph node (plain GNN encoding)."""
        self.substances = data.load_substances() if substances is None else substances
        self.node_fingerprints = node_fingerprints
        u = self.substances
        numeric = [c for c in u.columns if c not in config.ID_COLUMNS and c not in _FP_COLS]
        self.dense = {t: [c for c in numeric if u.loc[u.type == t, c].notna().any()] for t in config.SUBSTANCE_TYPES}
        self.fp = [(t, c, int(u.loc[u.type == t, c].dropna().str.len().max()))
                   for t, cols in config.FINGERPRINTS.items() for c in cols]
        self.block_bits = sum(n for *_, n in self.fp)
        self.slots = {}
        start = 0
        for t in config.SUBSTANCE_TYPES:
            self.slots[t] = slice(start, start + len(self.dense[t]))
            start += len(self.dense[t])
        self.n_dense = start
        self.n_node = start + (self.block_bits if node_fingerprints else 0)
        self.n_bits = 3 * self.block_bits
        self._cache: dict[str, tuple] = {}
        self.scalers: dict | None = None

    def __getstate__(self):
        return {**self.__dict__, "_cache": {}}

    # ------------------------------------------------------------ substances and blocks
    def add_substances(self, df: pd.DataFrame) -> "Featurizer":
        """Register new substances (columns as in substances.csv; missing descriptors are imputed)."""
        df = df.set_index("name") if "name" in df.columns else df
        self.substances = pd.concat([self.substances.drop(df.index, errors="ignore"), df])
        self._cache.clear()
        return self

    def _block(self, cell: str):
        """Raw encoding of one block: per-type mean descriptors (NaN = missing), presence, OR-ed bits."""
        if cell in self._cache:
            return self._cache[cell]
        sums = {t: np.zeros(len(self.dense[t])) for t in config.SUBSTANCE_TYPES}
        counts = {t: np.zeros(len(self.dense[t])) for t in config.SUBSTANCE_TYPES}
        present = np.zeros(len(config.SUBSTANCE_TYPES), bool)
        bits = np.zeros(self.block_bits, np.float32)
        for name in data.names(cell):
            if name not in self.substances.index:
                raise KeyError(f"unknown substance {name!r}; register it with Featurizer.add_substances()")
            row = self.substances.loc[name]
            t = row["type"]
            present[config.SUBSTANCE_TYPES.index(t)] = True
            v = pd.to_numeric(row[self.dense[t]], errors="coerce").to_numpy(float)
            ok = ~np.isnan(v)
            sums[t][ok] += v[ok]
            counts[t][ok] += 1
            pos = 0
            for ft, col, n in self.fp:
                s = row.get(col)
                if ft == t and isinstance(s, str):
                    bits[pos:pos + n] = np.maximum(bits[pos:pos + n], np.frombuffer(s.encode(), np.uint8) - 48)
                pos += n
        means = {t: np.where(counts[t] > 0, sums[t] / np.maximum(counts[t], 1), np.nan) for t in sums}
        self._cache[cell] = (means, present, bits)
        return self._cache[cell]

    def _raw(self, df: pd.DataFrame):
        blocks = [[self._block(c) for c in df[b]] for b in config.BLOCKS]               # 3 x N
        dense = {t: np.stack([np.stack([r[0][t] for r in blk]) for blk in blocks], 1)   # N x 3 x n_t
                 for t in config.SUBSTANCE_TYPES}
        present = np.stack([np.stack([r[1] for r in blk]) for blk in blocks], 1)        # N x 3 x types
        bits = np.stack([np.stack([r[2] for r in blk]) for blk in blocks], 1)           # N x 3 x block_bits
        cond = df[config.CONDITIONS].to_numpy(float)
        return dense, present, bits, cond

    # ------------------------------------------------------------ fit / transform
    def fit(self, df: pd.DataFrame) -> "Featurizer":
        dense, present, _, cond = self._raw(df)
        self.scalers = {"conditions": StandardScaler().fit(cond)}
        for i, t in enumerate(config.SUBSTANCE_TYPES):
            rows = dense[t][present[:, :, i]]
            self.scalers[t] = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                            StandardScaler()).fit(rows)
        return self

    def transform(self, df: pd.DataFrame) -> dict:
        """-> {"nodes": (N, 4, n_node), "bits": (N, n_bits), "flat": (N, 3*n_node + 3 + n_bits), "y": (N,) if labelled}"""
        if self.scalers is None:
            raise RuntimeError("call fit() first")
        dense, present, bits, cond = self._raw(df)
        n = len(df)
        nodes = np.zeros((n, 4, self.n_node), np.float32)
        for i, t in enumerate(config.SUBSTANCE_TYPES):
            mask = present[:, :, i]
            if mask.any():
                z = np.zeros(dense[t].shape, np.float32)
                z[mask] = self.scalers[t].transform(dense[t][mask])
                nodes[:, :3, self.slots[t]] = z
        if self.node_fingerprints:
            nodes[:, :3, self.n_dense:] = bits
        c = self.scalers["conditions"].transform(cond).astype(np.float32)
        nodes[:, 3, :len(config.CONDITIONS)] = c
        flat_bits = bits.reshape(n, -1)
        out = {"nodes": nodes, "bits": flat_bits,
               "flat": np.concatenate([nodes[:, :3].reshape(n, -1), c, flat_bits], 1)}
        if "ldl_category" in df:
            out["y"] = df["ldl_category"].to_numpy(np.int64) - 1
        return out

    # ------------------------------------------------------------ names
    def node_feature_names(self) -> list[str]:
        """Names of the n_node positions of a target/probe/medium node."""
        names = [c for t in config.SUBSTANCE_TYPES for c in self.dense[t]]
        if self.node_fingerprints:
            names += [f"{c}_{i}" for _, c, n in self.fp for i in range(n)]
        return names

    def flat_feature_names(self) -> list[str]:
        node = self.node_feature_names()
        bit = [f"{c}_{i}" for _, c, n in self.fp for i in range(n)]
        return ([f"{b}:{f}" for b in config.BLOCKS for f in node] + [f"conditions:{c}" for c in config.CONDITIONS]
                + [f"{b}:{f}" for b in config.BLOCKS for f in bit])
