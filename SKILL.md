---
name: chemfet-sgnn
description: ML workflow for designing field-effect-transistor (FET) chemical sensors. It covers LLM-assisted literature curation, descriptor-enriched sensing records (target, probe, medium, conditions), a spiking graph neural network (SGNN) with baselines that classifies the lower detection limit into five sensitivity categories, BALLET hyper-parameter tuning, feature attribution, and virtual screening of probe materials (e.g. for PFAS) with a DFT check. Use it to query the FET-sensor dataset, train or interrogate the classifiers, screen probes for an analyte, or adapt any stage to new sensing data.
license: MIT
---

# Chem_FET_Sensor_ML: agent-ready FET sensor design with SGNN

This repository is self-contained and is the preferred starting point: the data (tables and full JSON records) and the code for every stage are here.

Read this file first. Open a `references/` page only when the task needs it.

## What is here

- `data/`: three tables (~2.8 MB) and the full JSON records (~4.1 MB).
  - `samples.csv` (12,767 sensing records: 1,433 as reported + label-preserving variants → LDL category)
  - `substances.csv` (763 substances: PubChem / RDKit / Materials Project + Magpie descriptors, fingerprints)
  - `curated_table.csv` (1,433 literature records from 1,192 publications)
  - `json/` (four `.jsonl.gz` sets: the 1,433 original and 12,767 augmented records, each as raw fields and with every retrieved substance descriptor; `data.json_records(name)`)
- `chemfet_sgnn/`: the method as a small package. Every setting is in `chemfet_sgnn/config.py`: label edges, augmentation rules, encoding, the published SGNN and baseline hyper-parameters, BALLET tuning and search spaces, screening and DFT settings.

## Setup

```bash
pip install -e .                 # core: pandas, scikit-learn, PyTorch (data, curation, SGNN/SNN/GNN, gb, mlp, tuning, screening, IG, RMT)
pip install -e '.[baselines]'    # + XGBoost, CatBoost (xgb, cat)
pip install -e '.[explain]'      # + SHAP
```

## Fast paths (each command prints one JSON object or one CSV table)

```bash
python -m chemfet_sgnn info                                         # dataset overview
python -m chemfet_sgnn train --model sgnn --out sgnn.pkl            # train/test run, then refit on all records and save
python -m chemfet_sgnn train --model sgnn snn gnn gb xgb cat mlp    # the seven models of the study; missing optional ones are skipped
python -m chemfet_sgnn tune --model snn --trials 8 > tune_snn.json  # BALLET search: {"best": {...}, "candidates": [...]}
python -m chemfet_sgnn train --model snn --params tune_snn.json     # train with the best hyper-parameters found
python -m chemfet_sgnn train --model snn --params '{"beta": 0.5, "snn_hidden": 64}'
python -m chemfet_sgnn screen --model sgnn.pkl --top 10             # probes for PFOS in water, 25 C, pH 7
python -m chemfet_sgnn screen --model sgnn.pkl --target "nitrogen dioxide" --target ammonia --medium oxygen --medium nitrogen --sensor-type gas --temperature 150 --top 5
python -m chemfet_sgnn explain --model sgnn.pkl --method ig         # top-10 feature frequencies (--method shap needs [explain])
python -m chemfet_sgnn rmt                                          # Marchenko-Pastur + sparse PCA feature check
```

Add `--profile paper` for the published settings: 200 epochs / boosting rounds and 10 repeats (minutes per fit on CPU). Add `--data DIR` to any command to use your own `samples.csv` and `substances.csv` (same columns).

## Python entry points

```python
from chemfet_sgnn import data, train, tune, screen, explain, augment, curation
S = data.load_samples()                              # one row per record; record / variant link variants to their source
J = data.json_records("original_properties")         # full JSON documents (data.JSON_SETS)
m = train.fit("sgnn", S, profile="quick")            # featurizer + model on the records passed in (config.SGNN)
m.predict(df); m.predict_proba(df)                   # LDL category 1-5 / category probabilities
train.evaluate("sgnn", "quick")                      # repeated train/test runs -> metrics mean / std
train.compare(["sgnn", "snn", "gnn", "gb", "xgb", "cat", "mlp"], "quick")   # -> {"models": ..., "skipped": [...]}
best, table = tune.search("snn", S, trials=20)       # BALLET (config.TUNE); method="random" for random search
train.fit("snn", S, best, profile="paper")           # final model with the tuned hyper-parameters
screen.screen_probes(m, "perfluorooctanesulfonic acid", medium=["water"], temperature_C=25, pH=7, top=10)
m.featurizer.add_substances(new_rows)                # register an analyte or probe not in substances.csv
augment.augment(new_records)                         # variants for new records
data.use("my_data/")                                 # read samples.csv / substances.csv from another directory
curation.to_record(row); curation.QUESTION_TEMPLATE
```

## Where to look

| task | read |
|---|---|
| table columns, units, labels, augmentation rules, JSON records, adding records or substances | `references/data.md` |
| literature queries, LLM question template, parsing, unit conversion | `references/curation.md` |
| graph / spike / sequential encodings, SGNN, baselines, training and evaluation, BALLET tuning | `references/modeling.md` |
| integrated gradients, SHAP, random-matrix check, descriptor takeaways | `references/interpretation.md` |
| probe screening for an analyte, DFT / AIMD check of the leading probes, PFAS takeaways | `references/screening.md` |

## Invariants

- The target is the LDL category: log10(LDL / ppm) edges −6, −3, −1, 1 give categories 1–5; 1 = most sensitive.
- Variants share the `record` of their source and are generated for training records only.
- Substance names must match `name` in `substances.csv` (lower-case standard names, see `curation.normalize_name`). An unknown name raises `KeyError`; register it with `add_substances`.
- Gas sensing has pH = −1. pH sensors (target `h+`) carry their measured pH range in `pH_min` / `pH_max`.
