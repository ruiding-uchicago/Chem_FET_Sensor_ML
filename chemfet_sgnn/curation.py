"""Literature curation: database queries, the LLM question template, and conversion of curated rows to records.

1. QUERIES retrieve FET chemical-sensor articles (2010-2024, English) from PubMed, Scopus and Web of Science.
2. QUESTION_TEMPLATE is appended to the full text of each article and sent to an LLM; `parse_answer`
   turns the reply into fields. Answers are then checked by hand (units, names, excluded substances such as enzymes).
3. `to_record` converts a row of data/curated_table.csv (or a new row in the same layout) into the record
   layout of data/samples.csv. Descriptors for new substances go into substances.csv-style rows
   (see references/data.md).
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import config
from .data import SEP

QUERIES = {
    "pubmed": '((field[Title/Abstract] AND effect[Title/Abstract] AND transistor[Title/Abstract] AND '
              'sensor[Title/Abstract]) AND ("2010/01/01"[Date - Publication] : "2024/12/31"[Date - Publication]) AND '
              '("Chemical Sensors"[All Fields] OR "Sensors"[All Fields] OR "Gas Detectors"[All Fields]) AND (english[Language]))',
    "scopus": 'TITLE-ABS-KEY ( field AND effect AND transistor AND sensor ) AND PUBYEAR > 2009 AND PUBYEAR < 2025 AND '
              '( LIMIT-TO ( DOCTYPE , "ar" ) OR LIMIT-TO ( DOCTYPE , "cp" ) ) AND ( LIMIT-TO ( EXACTKEYWORD , '
              '"Chemical Sensors" ) OR LIMIT-TO ( EXACTKEYWORD , "Sensors" ) OR LIMIT-TO ( EXACTKEYWORD , '
              '"Gas Detectors" ) ) AND ( LIMIT-TO ( LANGUAGE , "English" ) )',
    "web_of_science": 'ALL=(((( FET sensors) OR (field effect transistor sensor )) AND (Chemical sensors)) OR '
                      '((( FET sensors) OR (field effect transistor sensor )) AND (Gas detectors))) AND PY=(2010-2024) '
                      'AND DT=(Article)',
}

_PREAMBLE = ("If this paper synthesized experimentally or simulated theoretically a certain promising material "
             "candidate to be emphasized for Field Effect Transistor (FET) Sensors and its applications as Gas "
             "sensor, or Liquid sensor, or biosensor,")
_NAMES = ("Please only answer with standard chemical name (For example, instead of writing 'NaOH', use 'sodium "
          "hydroxide'. Similarly, also avoid using abbreviation, like use \"Perfluorooctane sulfonic acid\" instead "
          "of \"PFOS\" or \"C8HF17O3S\" for certain organic.)")

QUESTION_TEMPLATE = f"""After reading the above paper content, Only and must answer each question by following the format strictly based on each question required. Important: the answer would be collected for structural data, so never answer with additional sentences. Only response with strict format:"Question #X:(strictly format answer based on each question's requirement)"

Question #1: {_PREAMBLE} Please only answer by one word from these choices. "Gas Sensor" or "Liquid Sensor" or "Biosensor" or "Review paper". "Review paper" is for review paper that include many studies rather than research articles. If not related to FET sensors, answer "No FET sensor".

Question #2: {_PREAMBLE} Please read the paper and find what substance is the sensor designed for detecting, like what type of hazard chemical in water, hazard gas in air, and target biomolecule. {_NAMES} If not related to FET sensors, answer "No FET sensor". After the standard chemical name, do not again use bracket to give another expression.
In the next line, if the paper has mentioned selectivity of this target chemical the sensor is designed for, Please answer the ranking of target chemical to be sensed, using only "Selectivity: #1", or "Selectivity: #2" like this.

Question #3: {_PREAMBLE} Please read the paper and find what substance is the sensor used to detect. Check from the paper, the Lower Detection (response) Limit of the sensor for the target.
Only three types of unit are allowed and check the paper with these values for detection response: (a) ppm/ppb/ppt (b) µM/mM/nM/pM/M (c) mg/L;µg/L;ng/L;g/L;pg/L;mg/mL;µg/mL;ng/mL;g/mL;pg/mL;mg/µL;µg/µL;ng/µL;g/µL;pg/µL;
then strictly answer the value unit after conversion and consideration. "LDL: XX ppm" or "LDL: XX µM" or "LDL: XX mg/L"
In the next line, similarly, find the upper detection limit (UDL) correspondingly, strictly answer "UDL: XX ppm" or "UDL: XX µM" or "UDL: XX mg/L"
If not related to FET sensors, answer "No FET sensor".

Question #4: {_PREAMBLE} to detect a certain substance. Please think the following questions by what material is used in different part of the sensor. {_NAMES} If the material is a mixture, consider the main material/main phase.
What is the probe material. Answer strictly by "Probe Material: XX" with no additional sentence or chemical formula. After the standard chemical name, do not again use bracket to give another expression
for the probe's material, to be noted, related expression in such papers could also be "sensor membrane" or "sensor material".

Question #5: {_PREAMBLE} to detect a certain substance. Please choose and answer the following questions.
First line, what is the operating temperature when the evaluation of performance is conducted. Strictly answer by "Operating Temperature: XX °C" Only one single number value with no approximation like "~" for XX, and if not mentioned, based on description, default think publication describes room temperature 25 °C.
next line, if the sensor is tested in liquid, answer the pH of the medium by "Operating pH: XX". Only one single number value with no approximation like "~" for XX. By default, if the paper does not mention specifically like buffer solution is used to maintain pH at a fixed value (if buffer solution is used, pH number here should also be only one value with no "~", use average value). Then default pH value could be considered 7 for liquid water. and for PBS buffer unless mentioned, it is 7.4.
next line, answer the medium's chemical name. by "Medium Chemical Name: XX" {_NAMES}"""

_FIELDS = {
    "target": r"Question #2:\s*([^\n]+)",
    "selectivity_rank": r"Selectivity:\s*#?(\d+)",
    "ldl": r"LDL:\s*([-+\d.eE]+)\s*([^\s\n]+)",
    "udl": r"UDL:\s*([-+\d.eE]+)\s*([^\s\n]+)",
    "probe": r"Probe Material:\s*([^\n]+)",
    "temperature_C": r"Operating Temperature:\s*([-+\d.]+)",
    "pH": r"Operating pH:\s*([-+\d.]+)",
    "medium": r"Medium Chemical Name:\s*([^\n]+)",
}


def parse_answer(text: str) -> dict:
    """LLM reply to QUESTION_TEMPLATE -> dict of raw fields (None when absent)."""
    out = {"sensor": None}
    m = re.search(r"Question #1:\s*([^\n]+)", text)
    if m:
        out["sensor"] = m.group(1).strip().strip('"')
    for key, pat in _FIELDS.items():
        m = re.search(pat, text)
        if key in ("ldl", "udl"):
            out[f"{key}_value"] = float(m.group(1)) if m else None
            out[f"{key}_unit"] = m.group(2) if m else None
        elif key in ("temperature_C", "pH", "selectivity_rank"):
            out[key] = float(m.group(1)) if m else None
        else:
            out[key] = m.group(1).strip().strip('"') if m else None
    return out


_MASS = {"g": 1e3, "mg": 1.0, "µg": 1e-3, "ug": 1e-3, "ng": 1e-6, "pg": 1e-9}     # -> mg
_VOL = {"L": 1.0, "mL": 1e-3, "µL": 1e-6, "uL": 1e-6}                             # -> L
_MOLAR = {"M": 1.0, "mM": 1e-3, "µM": 1e-6, "uM": 1e-6, "nM": 1e-9, "pM": 1e-12}  # -> mol/L
_FRACTION = {"ppm": 1.0, "ppb": 1e-3, "ppt": 1e-6}


def to_log_ppm(value: float, unit: str, molar_mass: float | None = None) -> float:
    """log10 of a detection limit in ppm. Mass per volume is taken as mg/L = ppm (dilute aqueous media);
    molar units need the analyte molar mass (g/mol)."""
    if unit in _FRACTION:
        ppm = value * _FRACTION[unit]
    elif unit in _MOLAR:
        if molar_mass is None:
            raise ValueError("molar units need molar_mass (g/mol)")
        ppm = value * _MOLAR[unit] * molar_mass * 1e3
    elif "/" in unit:
        mass, vol = unit.split("/")
        ppm = value * _MASS[mass] / _VOL[vol]
    else:
        raise ValueError(f"unsupported unit {unit!r}")
    return math.log10(ppm)


def ldl_category(log_ppm) -> np.ndarray:
    """LDL category 1 (most sensitive) ... 5 from log10(LDL / ppm), edges config.LDL_EDGES."""
    return np.digitize(log_ppm, config.LDL_EDGES) + 1


_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "κ": "kappa", "λ": "lambda",
          "μ": "mu", "ω": "omega"}
_DROP = "′’‘″‴“”–\u200b"


def normalize_name(name: str) -> str:
    """Substance names as used in substances.csv: lower case, Greek letters spelled out, primes dropped."""
    s = name.strip().lower()
    for k, v in _GREEK.items():
        s = s.replace(k, v)
    return "".join(ch for ch in s if ch not in _DROP).strip()


CURATED_COLUMNS = {
    "DOI": "doi", "sensor type (gas/liquid)": "sensor_type", "detect target": "target",
    "lower detection limit (log ppm)": "ldl_log_ppm", "upper detection limit (log ppm)": "udl_log_ppm",
    "probe material": "probe", "test operating temperature (celcius)": "temperature_C",
    "pH value (-1 for gas detect)": "pH", "test medium/electrolyte": "medium",
}


def to_record(row) -> dict:
    """curated_table.csv row -> samples.csv record. Substance lists are split on '/'. A blank pH (pH sensors)
    becomes the measured range: pH_min = 3 - log UDL, pH_max = 3 - log LDL (H+ in ppm)."""
    r = {CURATED_COLUMNS.get(k, k): v for k, v in dict(row).items()}
    rec = {"doi": str(r["doi"]).strip(), "sensor_type": r["sensor_type"]}
    for b in config.BLOCKS:
        rec[b] = SEP.join(normalize_name(s) for s in str(r[b]).split("/") if s.strip())
    ph = r["pH"]
    if ph is None or (isinstance(ph, float) and math.isnan(ph)):
        rec["pH_min"], rec["pH_max"] = 3 - float(r["udl_log_ppm"]), 3 - float(r["ldl_log_ppm"])
    else:
        rec["pH_min"] = rec["pH_max"] = float(ph)
    rec.update(temperature_C=float(r["temperature_C"]), ldl_log_ppm=float(r["ldl_log_ppm"]),
               ldl_category=int(ldl_category(float(r["ldl_log_ppm"]))))
    return rec
