"""Load the data tables and the full JSON records.

data/samples.csv        12,767 sensing records (1,433 original + label-preserving variants), one row each
data/substances.csv     763 substances with their descriptors and fingerprints
data/curated_table.csv  1,433 literature records as extracted from 1,192 publications
data/json/*.jsonl.gz    every record as a full JSON document: raw fields, or with all retrieved substance
                        descriptors (json_records)

`use(directory)` (CLI `--data DIR`) reads the files from another directory with the same layout.
Column meanings and units: references/data.md.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

from . import config

_PKG = Path(__file__).resolve().parent
DATA_DIR = _PKG / "data" if (_PKG / "data").is_dir() else _PKG.parent / "data"  # installed | source tree
FILES = {"samples": "samples.csv", "substances": "substances.csv", "curated": "curated_table.csv", "json": "json"}
JSON_SETS = ("original_raw", "original_properties", "augmented_raw", "augmented_properties")

SEP = " | "   # separator of substance names inside the target / probe / medium cells
_READ = {"keep_default_na": False, "na_values": [""], "float_precision": "round_trip"}
_TEXT = [c for c in config.ID_COLUMNS if c != "CID"] + [c for v in config.FINGERPRINTS.values() for c in v]


def use(directory) -> Path:
    """Use `directory` for all later loads (files as in FILES, same columns); returns the directory."""
    global DATA_DIR
    DATA_DIR = Path(directory).expanduser().resolve()
    if not (DATA_DIR / FILES["samples"]).is_file():
        raise FileNotFoundError(f"{FILES['samples']} not found in {DATA_DIR}")
    return DATA_DIR


def path(key: str) -> Path:
    """Location of a data file: key in FILES."""
    return DATA_DIR / FILES[key]


def load_samples(originals_only: bool = False) -> pd.DataFrame:
    """All sensing records. `variant == "original"` marks the record as reported; `record` indexes curated_table.csv."""
    df = pd.read_csv(path("samples"), **_READ)
    return df[df.variant == "original"].reset_index(drop=True) if originals_only else df


def load_substances(extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """Substance table indexed by name. `extra` (same columns, e.g. a new analyte) is appended."""
    df = pd.read_csv(path("substances"), dtype={c: str for c in _TEXT}, **_READ)
    if extra is not None:
        df = pd.concat([df[~df.name.isin(extra["name"])], extra], ignore_index=True)
    return df.set_index("name")


def load_curated() -> pd.DataFrame:
    return pd.read_csv(path("curated"), **_READ)


def names(cell: str) -> list[str]:
    """'oxygen | nitrogen' -> ['oxygen', 'nitrogen']"""
    return [s for s in str(cell).split(SEP) if s]


def json_records(name: str) -> list[dict]:
    """Full JSON documents of one set in JSON_SETS, sorted by file name.
    Each dict = {"file": source file name, **all fields of the record}."""
    if name not in JSON_SETS:
        raise ValueError(f"unknown JSON set {name!r}; choose from {JSON_SETS}")
    with gzip.open(path("json") / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def summary() -> dict:
    s, u = load_samples(), load_substances()
    o = s[s.variant == "original"]
    return {
        "records": len(o), "samples_with_variants": len(s), "publications": int(o.doi.str.strip().str.lower().nunique()),
        "sensor_type": o.sensor_type.value_counts().to_dict(),
        "ldl_category (originals)": o.ldl_category.value_counts().sort_index().to_dict(),
        "variants": s.variant.str.replace(r"[-+]\d+(\.\d+)?", "x", regex=True).value_counts().to_dict(),
        "substances": u.type.value_counts().to_dict(),
        "category_names": config.CATEGORIES,
    }
