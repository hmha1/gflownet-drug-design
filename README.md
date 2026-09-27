# GFlowNet drug design: BACE1 and AChE

QSAR-guided fragment GFlowNet for proposing molecules against BACE1 and acetylcholinesterase (AChE). The repository includes source data, Python scripts, trained models, and selected outputs.

![Graphical abstract](./assets/graphical_abstract.png)

## Install

Use Python 3.11 and run from the repository root:

```bash
git clone https://github.com/hmha1/gflownet-drug-design.git
cd gflownet-drug-design
python -m pip install -r requirements.txt
```

## Generate molecules with the bundled model

```bash
python scripts/generate_molecules.py --trajectories 1000
```

This loads the saved GFlowNet checkpoint and both QSAR models; no training is required. `--trajectories` counts sampling attempts, so the number of valid, unique molecules may be smaller. Results are written to `outputs/gflownet/generated_fragment_candidates_cli.csv`, with a JSON sampling summary beside it. Use `--output`, `--seed`, `--batch-size`, or `--device cpu` as needed.

## Train a new experiment

In a separate copy, archive the bundled GFlowNet checkpoint (`models/gflownet_fragment_torchgfn.pt`), `models/checkpoints_fragment_gfn/`, and `outputs/gflownet/fragment_vocabulary*` before training. Then run:

```bash
python scripts/00_prepare_data.py
python scripts/01_train_qsar.py
python scripts/02_train_fragment_gflownet.py
python scripts/03_export_docking.py
python scripts/plot_results.py
```

By default, QSAR optimization uses 100 Optuna trials per target; GFlowNet training uses 3,000 steps and samples 20,000 trajectories. These stages can take substantial time. The docking export produces ligand 3D files and a ZIP; running AutoDock Vina requires separate software.

**Reproducibility:** The bundled GFlowNet checkpoint's development-data hash differs from the committed scaffold-split CSVs. Script 02 therefore stops instead of overwriting that checkpoint if run against those CSVs. A new training run creates different artifacts and may not reproduce the bundled results. The bundled SHAP sample indices also do not align with the committed development tables; `plot_results.py` skips the affected directional SHAP panels.

## Other scripts

- Explain one SMILES: `python scripts/explain_molecule.py --smiles "CCOc1ccc2nc(S(N)(=O)=O)sc2c1" --target BOTH`. Atom highlights are an approximate mapping of fingerprint SHAP values.
- Optional literature search: `python scripts/04_pubchem_pubmed_similarity.py` (uses PubChem/PubMed APIs).

`scripts/03_export_docking.py` reads the training pipeline's `outputs/gflownet/generated_fragment_candidates.csv`; it does not automatically read the separate CLI sampling CSV. Source CSVs are in `data/source/`, models in `models/`, and reports and figures in `outputs/`.
