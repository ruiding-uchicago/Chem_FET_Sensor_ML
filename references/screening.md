# Probe screening and DFT validation (PFAS use case)

Code: `screen.py`. Settings: `config.SCREEN`, `config.PFAS`, `config.DFT`.

## Virtual screening

`screen.screen_probes(trained, target, probes=None, medium=None, temperature_C=None, pH=None, sensor_type=None, top=None)`

1. Set the target, medium and conditions. Default: perfluorooctanesulfonic acid (PFOS) in water, liquid sensing, 25 °C, pH 7.
2. Pair the target with every probe candidate: by default all 528 substances that appear in a probe block (`screen.probe_candidates()`).
3. Encode the pairs with the model's fitted featurizer and predict category probabilities.
4. Rank by predicted category (1 = most sensitive), then by p(category 1). Columns: `target, probe, predicted_category, p_cat1 … p_cat5`.

`screen.screen_targets(trained, targets, top=5)` gives one row per target with its top probes. CLI: `screen --model m.pkl --target A --target B --medium water --sensor-type liquid --temperature 25 --pH 7 --top N`; `--target` and `--medium` are repeatable, omitted options take the `config.SCREEN` defaults, `--top 0` = all probes.

Targets and probes must be in `substances.csv`. Of `config.PFAS`, PFOS is present; register the others (PubChem properties + a 128-bit Morgan fingerprint) with `trained.featurizer.add_substances(df)`.

## DFT check of the leading probes (`config.DFT`)

Analyte PFOS, interferent sodium dodecyl sulfate (SDS). Probes: the screened leaders (graphene, ZnO, Al2O3, single-walled carbon nanotube) and six probes reported for PFOS (β-cyclodextrin, ferrocenecarboxylic acid, 1H,1H,2H,2H-perfluorodecanethiol, o-phenylenediamine, aniline for polyaniline, pyrrole for polypyrrole).

| stage | settings |
|---|---|
| periodic | spin-polarised PBE, 450 eV cutoff, Γ-centred 2×2×2 k-mesh, DFT-D3, forces < 0.02 eV/Å, 25 Å vacuum. Graphene 128 C; SWNT (6,6), 5 repeat units, 120 C; ZnO (001) 192 atoms and Al2O3 (001) 120 atoms with metal-terminated surfaces; molecules centred in a cubic box |
| molecular | B3LYP/6-31G(d) optimisation + frequencies, B3LYP/def2-TZVP single points (tight SCF, XQC); vacuum, implicit water (SCRF) and an explicit 12-water cluster (pre-optimised at ωB97XD/3-21G, re-optimised at B3LYP/6-31G(d)) |
| AIMD | probe and probe–PFOS each in 168 explicit waters, 15 Å vacuum along z, NVT, 1000 steps (1 ps) equilibration + 1000 steps production |

Quantities (`screen.py`):

- `binding_energy(E_complex, E_probe, E_target)` = |E(probe+target) − E(probe) − E(target)|; larger = stronger binding.
- `selectivity(dE_PFOS, dE_SDS)` = ΔΔE; positive = the probe prefers PFOS.
- `equilibrium_window(energies, n_atoms)`: first 100 consecutive frames whose mean |ΔE| between frames is below n_atoms × 0.5 meV.
- `relative_free_energy(G_complex, G_probe, n_complex, n_probe)`: ΔG_rel = ⟨G(probe–PFOS)⟩ − ⟨G(probe)⟩ over the equilibrated windows (the isolated-PFOS term is common to all probes and drops out of the ranking).

## Takeaways used downstream

**Screening (SGNN, seven PFAS in water, 25 °C, pH 7)**
- Graphene ranks first for all seven PFAS targets. Zinc oxide, aluminum oxide and carbon nanotubes recur among the top five; gold, tin dioxide, silicon dioxide and phenol appear for some targets.
- Models trained with and without the variants give consistent leading probes (graphene first in both).
- The rankings agree across PFAS because the targets share perfluorinated chains and acid head groups.

**DFT / AIMD check (PFOS against the interferent SDS)**
- Periodic DFT in vacuum: most probes bind SDS more strongly than PFOS; FcCOOH prefers PFOS. Al2O3 and ZnO bind both analytes strongly but prefer SDS. Graphene and the SWNT show the smallest SDS preference.
- Molecular DFT: FcCOOH is PFOS-selective in vacuum and implicit water, with graphene next. In the explicit 12-water cluster, graphene overtakes FcCOOH in ΔΔE.
- HOMO–LUMO gaps: FcCOOH couples electronically to the sulfonate head group (hydrogen bonding, electrostatics). Graphene binds through π–π stacking, hydrophobic contact and physisorption, with small gap changes.
- AIMD in explicit water: graphene–FcCOOH binds PFOS more strongly than FcCOOH alone, and FcCOOH more strongly than graphene.

**Consequences**
- Graphene (broad adsorption, conductive channel) and FcCOOH (specific binding to the sulfonate head group) are complementary probes. An FcCOOH-functionalised graphene FET channel is the proposed PFOS sensor.
- For a new analyte: screen the probes with the trained SGNN, add probes reported in the literature, and rank the shortlist by ΔE and ΔΔE against a relevant interferent with this protocol.
