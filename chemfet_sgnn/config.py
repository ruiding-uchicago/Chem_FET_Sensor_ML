"""Every setting of the FET-sensor workflow, in one place, including the published model settings.

Sections: labels | augmentation | encoding | split and profiles | SGNN | baselines | tuning (BALLET) |
interpretation | probe screening | DFT validation protocol.
"""

# ---------------------------------------------------------------- labels
# log10(LDL / ppm) boundaries; each bin includes its lower edge.
# category 1 (< -6) = very high sensitivity ... category 5 (>= 1) = very low sensitivity
LDL_EDGES = (-6.0, -3.0, -1.0, 1.0)
CATEGORIES = {1: "very high sensitivity", 2: "high sensitivity", 3: "medium sensitivity",
              4: "low sensitivity", 5: "very low sensitivity"}

# ---------------------------------------------------------------- augmentation (augment.py)
# Label-preserving perturbations of the test conditions; variants are generated for training records only.
AUGMENT = {
    "temp_steps": (-0.10, -0.05, 0.05, 0.10),   # every record: T + T x step
    "gas_swap": ("nitrogen", "argon"),          # gas records with nitrogen in the medium, with and without T variants
    "pH_shifts": (-0.5, 0.5),                   # liquid records except pH sensors, crossed with the T variants
    "pH_sensor_target": "h+",                   # pH sensors get T variants only
}

# ---------------------------------------------------------------- encoding (features.py)
BLOCKS = ("target", "probe", "medium")
SUBSTANCE_TYPES = ("small molecule", "inorganic solid", "polymer")
# substances.csv columns that are identifiers or text, not descriptors
ID_COLUMNS = ["name", "type", "CID", "MolecularFormula", "CanonicalSMILES", "InChIKey",
              "Element Types", "Crystal System", "Magnetic Ordering"]
# sparse binary fingerprints (spike branch); every other numeric column is a dense descriptor (graph branch)
FINGERPRINTS = {"small molecule": ["Morgan_128"], "polymer": ["morgan_fp_128", "maccs_fp"]}
CONDITIONS = ["temperature_C", "pH_min", "pH_max"]       # pH = -1 for gas sensing
NODES = ("target", "probe", "medium", "conditions")
EDGES = [("target", "probe"), ("target", "medium"), ("probe", "medium"), ("conditions", "medium")]  # undirected

# ---------------------------------------------------------------- split and profiles (train.py)
SPLIT = {"test_size": 0.2, "groups": None}    # groups: optional column name (e.g. "doi") for grouped splitting
PROFILES = {
    # published setting: 200 iterations for every model (SGNN / SNN / GNN epochs, boosting rounds, MLP epochs), 10 repeats
    "paper": {"repeats": 10, "epochs": 200, "boost_rounds": 200, "mlp_iter": 200},
    "quick": {"repeats": 1, "epochs": 3, "boost_rounds": 20, "mlp_iter": 20},   # smoke tests / interactive use
}

# ---------------------------------------------------------------- SGNN (models.py)
# Published SGNN (BALLET-tuned): LIF decay 0.5 with 64 neurons, 7 GraphConv layers of 64, Adam lr 1e-3, batch 64.
SGNN = {
    "snn_hidden": 64,          # LIF neurons (hidden size)
    "beta": 0.5,               # membrane decay per time step
    "threshold": 1.0,          # firing threshold theta
    "time_steps": 16,          # latency-encoding window
    "surrogate_slope": 1.0,    # k in the sigmoid surrogate derivative k*s(kx)(1-s(kx))
    "gnn_hidden": 64,
    "gnn_layers": 7,           # GraphConv layers
    "optimizer": "Adam",       # torch.optim class; loss = cross-entropy
    "lr": 1e-3,
    "batch_size": 64,
}
NEURAL = ("sgnn", "snn", "gnn")   # sgnn = both branches + fusion; snn = spike branch; gnn = all descriptors on the graph

# ---------------------------------------------------------------- baselines on the sequential encoding (baselines.py)
# learning rate 1e-3 and 200 iterations (PROFILES["paper"]): published setting shared by all models.
# max_depth (xgb) and depth (cat): library defaults.
BASELINES = {
    "gb": {"learning_rate": 1e-3, "early_stopping": False},           # sklearn HistGradientBoostingClassifier
    "xgb": {"learning_rate": 1e-3, "max_depth": 6, "tree_method": "hist"},   # xgboost.XGBClassifier   [baselines]
    "cat": {"learning_rate": 1e-3, "depth": 6},                      # catboost.CatBoostClassifier [baselines]
    "mlp": {"hidden_layer_sizes": (256, 128), "learning_rate_init": 1e-3, "batch_size": 64},  # sklearn MLPClassifier
}
MODELS = NEURAL + tuple(BASELINES)

# ---------------------------------------------------------------- tuning (tune.py)
# The study tuned each model with BALLET (Zhang et al., ICML 2023): Bayesian optimisation that adaptively
# shrinks the search space to a high-confidence region of interest; for the SNN, the decay beta and the hidden size.
TUNE = {
    "method": "ballet",        # "ballet" (Bayesian optimisation, tune.ballet) | "random" (random search)
    "folds": 3,                # k-fold CV accuracy per candidate
    "trials": 20,              # candidates evaluated per search
    "ballet": {"init": 5,      # random candidates before the first Gaussian-process fit
               "kappa": 2.0},  # confidence bounds mean +/- kappa * std (region of interest and acquisition)
    "space": {
        "sgnn": {"beta": [0.3, 0.5, 0.7, 0.9], "snn_hidden": [32, 64, 128], "gnn_hidden": [32, 64, 128],
                 "gnn_layers": [2, 3, 5, 7], "lr": [3e-4, 1e-3, 3e-3]},
        "snn": {"beta": [0.3, 0.5, 0.7, 0.9], "snn_hidden": [32, 64, 128], "lr": [3e-4, 1e-3, 3e-3]},
        "gnn": {"gnn_hidden": [32, 64, 128], "gnn_layers": [2, 3, 5, 7], "lr": [3e-4, 1e-3, 3e-3]},
        "gb": {"learning_rate": [1e-3, 1e-2, 0.1], "max_leaf_nodes": [15, 31, 63]},
        "xgb": {"learning_rate": [1e-3, 1e-2, 0.1], "max_depth": [4, 6, 8]},
        "cat": {"learning_rate": [1e-3, 1e-2, 0.1], "depth": [4, 6, 8]},
        "mlp": {"hidden_layer_sizes": [(128,), (256, 128), (512, 256)], "learning_rate_init": [3e-4, 1e-3, 3e-3]},
    },
}

# ---------------------------------------------------------------- interpretation (explain.py)
EXPLAIN = {"top_k": 10, "ig_steps": 50, "shap_background": 100, "shap_nsamples": 50, "max_samples": 500}
RMT = {"sparse_alpha": 1.0}     # SparsePCA penalty on the components above the Marchenko-Pastur edge

# ---------------------------------------------------------------- probe screening (screen.py)
SCREEN = {
    "target": "perfluorooctanesulfonic acid",
    "medium": ["water"],
    "sensor_type": "liquid",
    "temperature_C": 25.0,
    "pH": 7.0,
    "top": 5,
}
PFAS = ["perfluorooctanoic acid", "perfluorohexanesulfonamide", "perfluoroundecanoic acid",
        "perfluoropropanesulfonic acid", "perfluorooctadecanoic acid", "perfluorooctanesulfonic acid",
        "perfluorohexanesulfonic acid"]

# ---------------------------------------------------------------- DFT validation of screened probes (screen.py, references/screening.md)
DFT = {
    "analyte": "PFOS", "interferent": "SDS",
    "probes": ["graphene", "zinc oxide", "aluminum oxide", "single-walled carbon nanotube",
               "beta-cyclodextrin", "ferrocenecarboxylic acid", "1H,1H,2H,2H-perfluorodecanethiol",
               "o-phenylenediamine", "aniline (polyaniline)", "pyrrole (polypyrrole)"],
    "periodic": {"functional": "PBE", "spin_polarized": True, "ENCUT": 450, "kpoints": (2, 2, 2),
                 "kpoint_style": "Gamma", "vdw": "DFT-D3", "EDIFF": 1e-4, "EDIFFG": -0.02, "vacuum": 25.0,
                 "models": {"graphene": "128 C supercell", "SWNT": "(6,6), 5 repeat units, 120 C",
                            "ZnO": "(001), 192 atoms, Zn-terminated", "Al2O3": "(001), 120 atoms, Al-terminated"}},
    "molecular": {"opt": "B3LYP/6-31G(d) + frequencies", "single_point": "B3LYP/def2-TZVP, SCF=(tight,XQC)",
                  "implicit": "SCRF, water", "explicit": "12 H2O; pre-opt wB97XD/3-21G, re-opt B3LYP/6-31G(d)"},
    "aimd": {"waters": 168, "vacuum_z": 15.0, "ensemble": "NVT", "equilibration_steps": 1000,
             "production_steps": 1000, "window": 100, "tol_meV_per_atom": 0.5},
}
