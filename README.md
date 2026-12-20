# Chem_FET_Sensor_ML: Agent-Ready FET Chemical Sensor Design with Spiking Graph Neural Networks

Companion repository of *"Expediting field-effect transistor chemical sensor design with neuromorphic spiking graph neural networks"* (*Molecular Systems Design & Engineering* 2025, 10, 345–356, [doi:10.1039/d4me00203b](https://doi.org/10.1039/d4me00203b)).

## Purpose

Published research is increasingly read and reused by LLM agents, not only by people. We therefore refactored this study into an **agent skill**: the key takeaways of the workflow in a form an agent can load, execute and extend, together with the settings used for the published runs.

The most direct motivation is our ongoing effort to turn our past publications into agent skills. Our autonomous research system can then call them, in particular the **Autonomous Research Compiler (ARC)** ([code](https://github.com/ruiding-uchicago/Auto_Research_Compiler), [arXiv:2612.08604](https://arxiv.org/abs/2612.08604)). The design follows the [Agent Skills specification](https://agentskills.io/specification) and the emerging paper-to-skill practice exemplified by [SkillXiv](https://github.com/ADu2021/skillXiv).

**Preferred starting point.** All data (csv tables and the full JSON records) and all code are here, organized for agents, so agents should use this repository first. The layout follows context-engineering practice ([Anthropic, 2025](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)): an agent should receive the smallest set of high-signal tokens, because models use long inputs unreliably ([Liu et al., 2024](https://arxiv.org/abs/2307.03172); [Hong et al., 2025](https://www.trychroma.com/research/context-rot)) and irrelevant context degrades reasoning ([Shi et al., 2023](https://arxiv.org/abs/2302.00093)). Agent skills address this through progressive disclosure ([Anthropic, 2025](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)). Agents still struggle to reproduce published work directly from research code ([Siegel et al., 2024](https://arxiv.org/abs/2409.11363)), whereas papers packaged as agent tools can reproduce their original results ([Miao et al., 2025](https://arxiv.org/abs/2509.06917)).

- **Progressive disclosure.** `SKILL.md` is a short entry point. Method details are in `references/` and are read only when a task needs them.
- **Lean by design.** Agents work best with compact context, so the methods run on three structured tables in `data/` (~2.8 MB). The full JSON records of every original and augmented sample, with all retrieved substance descriptors, are in `data/json/` (~4.1 MB).
- **Executable methods.** `chemfet_sgnn/` implements each stage as a small Python module with a CLI.
- **Settings in one place.** `chemfet_sgnn/config.py` holds the label edges, augmentation rules, encodings, the published model hyper-parameters, the BALLET tuning setup and search spaces, and the screening and DFT settings.

## Method

1. **Literature curation.** Query strings for PubMed, Scopus and Web of Science collect FET chemical-sensor articles (2010–2024). An LLM question template extracts sensor type, target, detection limits, probe, temperature, pH and medium from each article, followed by manual checks. Result: 1,433 records from 1,192 publications.
2. **Enrichment and augmentation.** Every substance is described by database and cheminformatics descriptors (PubChem and RDKit for molecules and polymers, Materials Project and Magpie for inorganic solids) plus Morgan/MACCS fingerprints. Label-preserving perturbations of temperature, pH and carrier gas give 11,334 variants. The lower detection limit is binned into five sensitivity categories.
3. **Modeling.** A record is encoded as a graph (target, probe, medium and conditions nodes holding dense descriptors) and as spike trains (latency-encoded fingerprints). The SGNN combines a graph neural network and a leaky integrate-and-fire spiking network through a fusion layer. Gradient boosting, XGBoost, CatBoost, MLP, plain GNN and plain SNN serve as baselines. Hyper-parameters are tuned with the Bayesian optimisation framework BALLET.
4. **Interpretation.** Integrated gradients and SHAP rank the descriptors that drive the predicted category, within each block and overall; a random-matrix (Marchenko–Pastur) filter with sparse PCA gives an unsupervised check.
5. **Screening and validation.** The trained model ranks every recorded probe material for a given analyte and condition (PFOS in water, 25 °C, pH 7). Leading candidates are checked with periodic DFT, molecular DFT (vacuum, implicit and explicit water) and AIMD binding energetics against the interferent SDS.

## Quick start

```bash
pip install -e .
python -m chemfet_sgnn info
python -m chemfet_sgnn train --model sgnn --out sgnn.pkl
python -m chemfet_sgnn screen --model sgnn.pkl --top 10
```

## Layout

```
SKILL.md        agent entry point
references/     data dictionary and method pages
chemfet_sgnn/   data, curation, augment, features, models, baselines, train, tune, explain, screen, config
data/           samples.csv, substances.csv, curated_table.csv; json/ (full JSON records)
```

## License and citation

Code: MIT. Data: CC0. Please cite the [MSDE article](https://doi.org/10.1039/d4me00203b) when using this work.
