# Data

Three tables in `data/` and the full JSON records in `data/json/`. Load them through `chemfet_sgnn.data` (`load_samples`, `load_substances`, `load_curated`, `json_records`).

| file | rows | content |
|---|---|---|
| `samples.csv` | 12,767 | sensing records, one per row: 1,433 as reported (`variant == "original"`) + 11,334 label-preserving variants |
| `substances.csv` | 763 | every substance named in a target, probe or medium block, with descriptors and fingerprints |
| `curated_table.csv` | 1,433 | literature records as curated from 1,192 publications |

## samples.csv

| column | meaning / unit |
|---|---|
| `record` | row index (0-based) of the source record in `curated_table.csv`; shared by a record and its variants |
| `variant` | `original`, or the perturbation: `temp_variation_±d` (°C), `nitrogen_replaced_with_argon[_temp_variation_±d]`, `pH_variation_±0.5_temp_variation_±d` |
| `doi` | source publication (DOI) |
| `sensor_type` | `gas` or `liquid` |
| `target`, `probe`, `medium` | substance names, `" \| "`-separated when a block has several (`data.names`) |
| `temperature_C` | operating temperature (°C); 25 when the source gives none |
| `pH_min`, `pH_max` | equal for liquid sensing at one pH; −1 for gas sensing; the measured pH range for pH sensors (target `h+`) |
| `ldl_log_ppm` | log10 of the lower detection limit in ppm |
| `ldl_category` | 1–5, the label (below) |

Blocks: 1,432 records have one target (one has two); probes have 1–6 substances, media 1–9.

## Label

| category | log10(LDL / ppm) | sensitivity | originals |
|---|---|---|---|
| 1 | < −6 | very high | 230 |
| 2 | −6 to < −3 | high | 143 |
| 3 | −3 to < −1 | medium | 239 |
| 4 | −1 to < 1 | low | 432 |
| 5 | ≥ 1 | very low | 389 |

Edges are `config.LDL_EDGES`; `curation.ldl_category(log_ppm)` applies them.

## Augmentation (`augment.py`, `config.AUGMENT`)

Small changes of the test conditions are assumed not to move the LDL category.

| record | variants | count each |
|---|---|---|
| gas, nitrogen in the medium | T −10/−5/+5/+10 %; N2 → Ar alone and with each T step | 9 |
| gas, other | T steps | 4 |
| liquid, not a pH sensor | pH ±0.5 × T steps | 8 |
| pH sensor, target `h+` | T steps | 4 |

`samples.csv` holds the variants of all 1,433 records; `augment.augment(df)` generates them for new records. Variants inherit `record`, `doi` and the label, and are generated for training records only.

## substances.csv

One row per substance; `type` is `small molecule` (536), `polymer` (114) or `inorganic solid` (113). Blank = not available.

| block | columns |
|---|---|
| identifiers | `name`, `type`; small molecules: `CID`, `MolecularFormula`, `CanonicalSMILES`, `InChIKey`; inorganic: `Element Types` (`/`-joined), `Crystal System`, `Magnetic Ordering` |
| small molecule, 32 (PubChem) | `MolecularWeight, XLogP, ExactMass, MonoisotopicMass, TPSA, Complexity, Charge, HBondDonorCount, HBondAcceptorCount, RotatableBondCount, HeavyAtomCount, IsotopeAtomCount`, atom/bond stereo counts, `CovalentUnitCount`, 3-D: `Volume3D`, `X/Y/ZStericQuadrupole3D`, `Feature{Acceptor,Donor,Anion,Cation,Ring,Hydrophobe}Count3D`, `ConformerModelRMSD3D`, `EffectiveRotorCount3D`, `ConformerCount3D` |
| polymer, 73 (RDKit on the repeat unit) | `mol_weight, exact_mol_weight, num_h_donors, num_h_acceptors, logP, tpsa, num_rotatable_bonds, fraction_csp3, labute_asa`, `peoe_vsa_1..14`, `smr_vsa_1..10`, `slogp_vsa_1..12`, `*_summary_vsa_{sum,mean,std}`, `kappa1..3`, `chi*`, ring/heteroatom/spiro/bridgehead counts, `phi` |
| inorganic solid, 21 + 154 | number of elements and atoms, lattice a/b/c (Å) and angles (°), cell volume (Å³), density (g/cm³), space group number, band gap (eV), metallic flag, formation energy and energy above hull (eV/atom), energy per atom, total magnetization (μB), bulk and shear modulus (GPa), Fermi and total energy (eV); `MagpieData {minimum, maximum, range, mean, avg_dev, mode, std_dev} <property>` over 22 elemental properties |
| fingerprints (bit strings) | small molecules: `Morgan_128`; polymers: `morgan_fp_128`, `maccs_fp` (167). Read as text (`load_substances` does) |

Every numeric column that is not an identifier or fingerprint is a dense descriptor of its substance type (`features.Featurizer.dense`).

## curated_table.csv

Columns as curated: `DOI`, `sensor type (gas/liquid)`, `detect target`, `lower detection limit (log ppm)`, `upper detection limit (log ppm)`, `probe material`, `test operating temperature (celcius)`, `pH value (-1 for gas detect)`, `test medium/electrolyte`. Multiple substances are `/`-separated; the upper limit is blank where not reported (256 rows); pH is blank for pH sensors. `curation.to_record(row)` converts a row into the `samples.csv` layout (names normalised, pH range of pH sensors = 3 − log10(UDL, LDL / ppm)).

## JSON records (`data/json/`, `data.json_records(name)`, `name` in `data.JSON_SETS`)

| file | documents | content |
|---|---|---|
| `original_raw.jsonl.gz` | 1,433 | records as reported, raw fields |
| `original_properties.jsonl.gz` | 1,433 | the same records, every substance with all retrieved descriptors |
| `augmented_raw.jsonl.gz` | 12,767 | the 1,433 records and their 11,334 variants, raw fields |
| `augmented_properties.jsonl.gz` | 12,767 | the same records, every substance with all retrieved descriptors |

One document per line, sorted by `file` = `<DOI>__row<NNNN>[_<variant>].json` (`/` in the DOI written as `_`): NNNN − 2 is `record` of `samples.csv` and the suffix (augmented sets) is its `variant`. Raw fields correspond to `curated_table.csv`; `properties` fields hold the descriptors of `substances.csv`. Fields found only in the JSON: `IsomericSMILES`, `InChI`, `IUPACName` (small molecules), `LDL_ranking` / `UDL_ranking`, and in the augmented sets the text labels `LDL_category` / `UDL_category`: "Very Low Detection (High Sensitivity)" = category 1, "Low Detection" = 2, "Moderate Detection" = 3, "High Detection (Lower Sensitivity)" = 4, "Very High Detection (Low Sensitivity)" = 5.

## Adding data

- **New record**: build a row in the `samples.csv` layout (or a curated-table row → `curation.to_record`) with its DOI and a new `record` id, and generate its variants with `augment.augment`.
- **New substance** (analyte or probe not in the table): a row with `name`, `type` and whichever descriptor columns are available, e.g. PubChem properties and a 128-bit Morgan fingerprint for a molecule. Register it with `data.load_substances(extra=df)` before fitting, or `trained.featurizer.add_substances(df)` for a fitted model; missing descriptors are imputed with the training medians.
