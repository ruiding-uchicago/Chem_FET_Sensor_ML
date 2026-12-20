# Literature curation (queries → LLM extraction → records)

Code: `curation.py`. Output layout: `data/curated_table.csv` → `data/samples.csv` (see `data.md`).

## 1. Retrieval

`curation.QUERIES` holds the three query strings:

| database | scope |
|---|---|
| PubMed | "field effect transistor sensor" in title/abstract, chemical sensors / sensors / gas detectors, 2010–2024, English |
| Scopus | same keywords, articles and conference papers, exact keywords chemical sensors / sensors / gas detectors, 2010–2024, English |
| Web of Science | (FET sensors OR field effect transistor sensor) AND (chemical sensors OR gas detectors), 2010–2024, articles |

Merge the DOI lists and remove duplicates.

## 2. LLM-assisted extraction

Append `curation.QUESTION_TEMPLATE` to the full text of an article and send it to any chat LLM. The five questions ask for:

1. sensor kind: Gas Sensor / Liquid Sensor / Biosensor / Review paper / No FET sensor;
2. target analyte (standard chemical name, no abbreviations) and its selectivity rank;
3. lower and upper detection limits, in ppm/ppb/ppt, molar units or mass per volume;
4. probe material (main phase, standard name);
5. operating temperature (default 25 °C), pH of a liquid medium (default 7, PBS 7.4) and the medium.

`curation.parse_answer(text)` returns these fields as a dict.

## 3. Manual checks and conversion

- Detection limits go to ppm: `curation.to_log_ppm(value, unit, molar_mass=None)`. Mass per volume is taken as mg/L = ppm (dilute aqueous media); molar units need the analyte molar mass.
- Names are standard chemical names, lower case (`curation.normalize_name`). Multiple substances in one block are `/`-separated in the curated table.
- Records whose probe has no retrievable chemical or materials properties (e.g. enzymes) are left out.
- Gas sensing: pH = −1. pH sensors: leave pH blank; `to_record` sets the measured range from the detection limits (pH = 3 − log10 c[H+ / ppm]).

## 4. Records and descriptors

- `curation.to_record(row)` turns a curated row into a `samples.csv` record; `curation.ldl_category(log_ppm)` gives its label.
- Each new substance needs a descriptor row (`data.md`, "Adding data"): PubChem properties and a Morgan fingerprint for molecules, RDKit descriptors plus Morgan/MACCS for polymers (repeat unit), Materials Project properties plus Magpie statistics for inorganic solids.
- Variants for training: `augment.augment`.
