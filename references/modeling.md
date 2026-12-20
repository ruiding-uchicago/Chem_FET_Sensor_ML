# LDL-category classification (encodings, SGNN, baselines, training, tuning)

Code: `features.py`, `models.py`, `baselines.py`, `train.py`, `tune.py`. Settings: `config.py` (`SGNN`, `BASELINES`, `PROFILES`, `TUNE`).

## Encodings (`features.Featurizer`)

A record has four blocks: target (T), probe (P), medium (M) and conditions (C).

| encoding | used by | content |
|---|---|---|
| graph | sgnn (graph branch), gnn | 4 nodes × 280 features. A T/P/M node = [small-molecule slot (32) \| inorganic slot (175) \| polymer slot (73)]; each slot is the mean descriptor vector of the block's substances of that type, zero if none. C node = [T, pH_min, pH_max] then zeros. The gnn variant appends the block's 423 fingerprint bits to each T/P/M node. |
| spikes | sgnn (spike branch), snn | per block, the OR of its substances' fingerprints: Morgan_128 (molecules) \| morgan_fp_128 \| maccs_fp (polymers) = 423 bits; 3 blocks = 1,269 bits |
| sequential | gb, xgb, cat, mlp | flattened T/P/M nodes + conditions + 1,269 bits = 2,112 features |

Descriptors are matched by column name. `fit` learns, per substance type, a median imputer and a standard scaler over the blocks where that type is present, and a scaler for the conditions; `transform` applies them to any records.

Graph edges (`config.EDGES`, undirected, equal weights): T–P, T–M, P–M, C–M. Conditions act on the sensing system mainly through the medium.

## SGNN (`models.SGNN`)

- **Spike branch.** Latency encoding over `time_steps` = 16: bit i fires once, at step i mod 16. One LIF layer (`snn_hidden` = 64 neurons): U[t] = β U[t−1] + W x[t] − S[t−1] θ, S[t] = H(U[t] − θ), U[0] = 0, β = 0.5, θ = 1, reset by subtraction. Backward pass: sigmoid surrogate derivative k σ(kx)(1 − σ(kx)), k = `surrogate_slope`. Output: firing rates → linear → 5 logits.
- **Graph branch.** `gnn_layers` = 7 GraphConv layers, x_i' = W_root x_i + W_rel Σ_{j∈N(i)} x_j + b, ReLU, `gnn_hidden` = 64; mean over the 4 nodes → linear → 5 logits.
- **Fusion.** Concatenate both logit vectors (10) → linear → 5 classes.
- Training: Adam (lr 1e-3), cross-entropy, batch 64, `epochs` from the profile (paper 200, quick 3).
- `Trained.predict_proba` returns category probabilities; `Trained.predict` the category.

`snn` and `gnn` are the same module with one branch. Baselines (`baselines.py`): HistGradientBoosting, XGBoost, CatBoost (`boost_rounds` iterations), MLP (256-128, `mlp_iter` epochs). The published setting shared by all seven models is 200 iterations and learning rate 1e-3 (`PROFILES["paper"]`, `SGNN`, `BASELINES`).

## Training and evaluation (`train.evaluate`, `train.compare`)

`evaluate(kind, profile)` fits the featurizer and the model on the training records, predicts the test records and reports accuracy, weighted precision / recall / F1, macro F1, the recall of each category (`train.metrics`) and the confusion matrix. It repeats this `repeats` times (paper 10, quick 1) and returns mean, std and per-run results.

- `--groups COLUMN`: optional column for grouped splitting.
- Variants are generated for training records only. `augment=False` / `--no-augment` trains on the original records.
- `compare(kinds, profile)` runs `evaluate` for several models (CLI: `train --model sgnn snn gnn gb xgb cat mlp`). A model whose optional package is missing (xgb, cat: `[baselines]`) is skipped with a warning and listed in `skipped`. If no model can be fitted, it raises `RuntimeError`.

## Tuning (`tune.search`)

The study tuned each model with BALLET, a Bayesian optimisation framework that adaptively shrinks the search space to a high-confidence region of interest (Zhang et al., ICML 2023). For the SNN the tuned hyper-parameters are the decay rate β and the hidden size. `config.TUNE["method"] = "ballet"` runs it over the grid `config.TUNE["space"][kind]`:

1. Evaluate `ballet["init"]` = 5 random candidates.
2. Fit a global Gaussian process (Matérn 5/2) to their mean CV accuracies. Numeric values are placed on a linear or log axis, other values by grid position. Confidence bounds: μ ± κσ, κ = `ballet["kappa"]` = 2.
3. Region of interest: the candidates whose upper bound reaches the largest lower bound.
4. Fit a local Gaussian process to the evaluated candidates inside the region, and evaluate the region candidate with the largest local upper bound.
5. Repeat 2–4 until `trials` (20) candidates are evaluated. The best mean accuracy gives the hyper-parameters.

Each candidate is scored by mean accuracy over `folds` = 3 CV folds (same `groups` option) on the records passed in. `method="random"` (CLI `tune --method random`) draws `trials` candidates at random. `train --tune n` adds a search to each run of `evaluate`. The `tune` command searches on all records and prints `{"best": ..., "candidates": [...]}`; pass the file or the `best` object to `train --params`.

## Practical use

- `--out model.pkl` refits on all records after evaluation and saves `Trained` (featurizer + model) for `screen` / `explain`. With several models, one file per model (`model_sgnn.pkl`, ...).
- `--params '<json>'` (or a `tune` output file) sets hyper-parameters for one model; keys not given keep the `config` values.
- Full SGNN fit: ~2 s per epoch on a laptop CPU (≈ 7 min for 200 epochs); a GPU is used when available.
- Own data: `--data DIR` / `data.use(DIR)` with `samples.csv` and `substances.csv` in the same columns, or pass `samples=` to `evaluate` / `compare`. The encoders adapt to the descriptor columns present.
