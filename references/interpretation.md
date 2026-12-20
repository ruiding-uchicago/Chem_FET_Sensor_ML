# Interpretation (which descriptors drive the predicted sensitivity)

Code: `explain.py`. Settings: `config.EXPLAIN`, `config.RMT`. SHAP needs `pip install -e '.[explain]'`.

## Attribution frequencies (sgnn or gnn models)

Attributions are computed on the graph-branch inputs: the dense descriptors of the T, P and M nodes (for `gnn` also the fingerprint bits appended to them) and the three conditions; spike inputs stay at their values. The class explained is the predicted one.

| call | method |
|---|---|
| `explain.integrated_gradients(trained, df)` | path integral from the all-zero node input (the training mean after scaling), `ig_steps` = 50 midpoints |
| `explain.shap_attributions(trained, df, background)` | `shap.GradientExplainer` with `shap_background` = 100 training records as reference |

For each record the top-k (`top_k` = 10) features by |attribution| are collected, over all positions and within each block. The returned table has `block`, `feature`, `freq_global` (share of records where the feature is in the global top-k), `freq_in_block` and `mean_abs`. Up to `max_samples` = 500 records are drawn from `df`. A block with ≤ k features (conditions) has `freq_in_block` = 1 for all of them.

CLI: `python -m chemfet_sgnn explain --model m.pkl --method ig|shap` uses the original records and, for SHAP, all records as background.

## Random-matrix check (`explain.rmt`, CLI `rmt`)

1. Encode the original records, take the dense graph features (T/P/M slots + conditions), drop constant columns and standardise globally.
2. Eigenvalues of the correlation matrix above the Marchenko–Pastur edge λ+ = (1 + √(p/n))² carry signal; with n = 1,433 and p = 760 there are 32.
3. Sparse PCA with that many components (`sparse_alpha` = 1); features with non-zero loadings are ranked by their largest |loading|.

The result is model-free and can be compared with the attribution rankings. The CLI prints one JSON object: `n`, `p`, `mp_edge`, `components_above_edge` and the ranked `features`. Runtime is a few minutes (sparse PCA).

## Takeaways used downstream

**Descriptor ranking (SGNN; integrated gradients and SHAP)**
- The target block carries the most important features: mass first, then volume, TPSA and complexity.
- The conditions rank high: temperature in gas sensing, pH in liquid sensing.
- Probe descriptors follow: space group number, bulk modulus, shear modulus and mass.
- Medium descriptors (XLogP, TPSA, mass) have the least influence.
- The random-matrix check selects the same global descriptors.

**Consequences**
- Analyte mass, volume and TPSA shape its interaction with the probe: larger mass and volume strengthen van der Waals contact, a higher TPSA adds hydrogen bonding.
- Probe crystal structure and stiffness (space group, bulk and shear modulus) govern how binding is transduced into an electrical signal.
- The medium acts mainly as a passive environment; the conditions reach the sensing system through it (the C–M edge in `config.EDGES`).
- Probe screening holds the target and conditions constant and varies the probe (`screening.md`).
