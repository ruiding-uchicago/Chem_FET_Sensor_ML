"""Virtual screening of probe materials for a target analyte, and helpers for the DFT check of the hits.

screen_probes: set the target, medium and conditions (config.SCREEN: PFOS in water, 25 C, pH 7), pair the
target with every probe substance recorded in the data, and rank the pairs by predicted LDL category
(lower = more sensitive) and then by the probability of category 1. Candidates are encoded with the
trained model's featurizer.
A target or probe that is not in data/substances.csv can be registered with
`trained.featurizer.add_substances(df)` (same columns, e.g. PubChem descriptors and a Morgan fingerprint).

DFT (config.DFT, references/screening.md): binding energy dE = |E(probe+target) - E(probe) - E(target)|,
selectivity ddE = dE(analyte) - dE(interferent); AIMD free energies are averaged over the first window of
frames whose mean |dE| between successive frames is below n_atoms x 0.5 meV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, data
from .data import SEP


def probe_candidates(samples: pd.DataFrame | None = None) -> list[str]:
    """Every substance that appears in a probe block of an original record."""
    s = data.load_samples(originals_only=True) if samples is None else samples
    return sorted({n for cell in s.probe for n in data.names(cell)})


def screen_probes(trained, target: str | None = None, probes: list[str] | None = None, medium: list[str] | None = None,
                  temperature_C: float | None = None, pH: float | None = None, sensor_type: str | None = None,
                  top: int | None = None) -> pd.DataFrame:
    """Ranked probe candidates for one target (all of them if top=0)."""
    c = config.SCREEN
    target = target or c["target"]
    probes = probes or probe_candidates()
    medium = medium or c["medium"]
    sensor_type = sensor_type or c["sensor_type"]
    t = c["temperature_C"] if temperature_C is None else temperature_C
    ph = c["pH"] if pH is None else pH
    ph = -1.0 if sensor_type == "gas" else ph
    top = c["top"] if top is None else top
    df = pd.DataFrame({"target": target, "probe": probes, "medium": SEP.join(medium), "sensor_type": sensor_type,
                       "temperature_C": t, "pH_min": ph, "pH_max": ph})
    prob = trained.predict_proba(df)
    out = df[["target", "probe"]].assign(predicted_category=prob.argmax(1) + 1,
                                         **{f"p_cat{k}": prob[:, k - 1] for k in sorted(config.CATEGORIES)})
    out = out.sort_values(["predicted_category", "p_cat1"], ascending=[True, False], ignore_index=True)
    return out.head(top) if top else out


def screen_targets(trained, targets: list[str], **kw) -> pd.DataFrame:
    """Top probes for several targets, one row per target (columns probe_1 ... probe_n)."""
    rows = []
    for t in targets:
        r = screen_probes(trained, target=t, **kw)
        rows.append({"target": t, **{f"probe_{i + 1}": p for i, p in enumerate(r.probe)}})
    return pd.DataFrame(rows)


def binding_energy(e_complex: float, e_probe: float, e_target: float) -> float:
    """dE = |E(probe+target) - (E(probe) + E(target))|; larger = more favourable binding."""
    return abs(e_complex - (e_probe + e_target))


def selectivity(de_analyte: float, de_interferent: float) -> float:
    """ddE = dE(analyte) - dE(interferent); positive = the probe prefers the analyte."""
    return de_analyte - de_interferent


def equilibrium_window(energies, n_atoms: int, window: int | None = None, tol_mev: float | None = None) -> slice:
    """First run of `window` frames whose mean |E[i+1] - E[i]| (eV) is below n_atoms * tol_mev meV."""
    a = config.DFT["aimd"]
    window = a["window"] if window is None else window
    tol = (a["tol_meV_per_atom"] if tol_mev is None else tol_mev) * 1e-3 * n_atoms
    step = np.abs(np.diff(np.asarray(energies, float)))
    for i in range(len(step) - window + 2):
        if step[i:i + window - 1].mean() < tol:
            return slice(i, i + window)
    raise ValueError("no equilibrated window found")


def relative_free_energy(g_complex, g_probe, n_atoms_complex: int, n_atoms_probe: int) -> dict:
    """dG_rel = <G(probe-target)> - <G(probe)> over the equilibrated windows of two AIMD runs (eV)."""
    gc = np.asarray(g_complex, float)[equilibrium_window(g_complex, n_atoms_complex)]
    gp = np.asarray(g_probe, float)[equilibrium_window(g_probe, n_atoms_probe)]
    return {"dG_rel": gc.mean() - gp.mean(), "std_complex": gc.std(ddof=1), "std_probe": gp.std(ddof=1)}
