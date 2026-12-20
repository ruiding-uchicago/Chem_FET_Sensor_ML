"""Label-preserving augmentation of sensing records (rules in config.AUGMENT).

Small changes of the test conditions are assumed not to move the LDL category:
- every record: temperature -10 / -5 / +5 / +10 %;
- gas records with nitrogen in the medium: nitrogen -> argon, alone and with each temperature variant;
- liquid records other than pH sensors: pH -0.5 / +0.5, each crossed with the temperature variants;
- pH sensors (target h+): temperature variants only.

data/samples.csv already holds the variants of all 1,433 records; `augment` generates them for new records.
Variants are generated for training records only.
"""
from __future__ import annotations

import pandas as pd

from . import config
from .data import SEP, names


def variants(rec: dict) -> list[dict]:
    """Variants of one record. `target`, `probe`, `medium` are lists of substance names; other keys are copied."""
    a = config.AUGMENT

    def temps(base: dict, prefix: str) -> list[dict]:
        t = base["temperature_C"]
        return [{**base, "temperature_C": t + t * f, "variant": f"{prefix}temp_variation_{t * f:+.1f}"}
                for f in a["temp_steps"]]

    if rec["sensor_type"] == "gas":
        out = temps(rec, "")
        old, new = a["gas_swap"]
        if old in rec["medium"]:
            tag = f"{old}_replaced_with_{new}"
            swapped = {**rec, "medium": [new if m == old else m for m in rec["medium"]]}
            out += [{**swapped, "variant": tag}] + temps(swapped, tag + "_")
        return out
    if a["pH_sensor_target"] in rec["target"]:
        return temps(rec, "")
    out = []
    for s in a["pH_shifts"]:
        shifted = {**rec, "pH_min": rec["pH_min"] + s, "pH_max": rec["pH_max"] + s}
        out += temps(shifted, f"pH_variation_{s:+.1f}_")
    return out


def augment(df: pd.DataFrame) -> pd.DataFrame:
    """Original rows (samples.csv layout) followed by their variants."""
    rows = []
    for rec in df.to_dict("records"):
        rec = {**rec, "variant": "original"}
        rows.append(rec)
        lists = {**rec, **{b: names(rec[b]) for b in config.BLOCKS}}
        rows += [{**v, **{b: SEP.join(v[b]) for b in config.BLOCKS}} for v in variants(lists)]
    return pd.DataFrame(rows, columns=df.columns.union(["variant"], sort=False))
