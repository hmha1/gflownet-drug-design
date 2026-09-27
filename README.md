# GFlowNet drug design: BACE1 and AChE

Local Python implementation of the QSAR-guided fragment GFlowNet workflow for proposing compounds against BACE1 and acetylcholinesterase (AChE). The repository contains the source tables, converted Python scripts, reusable modules, existing checkpoints, and selected analysis outputs. No Google Colab or Drive mount is needed.

![Graphical abstract](./assets/graphical_abstract.png)
## Project layout

| Path | Purpose |
| --- | --- |
| `scripts/00_prepare_data.py` | Standardize source CSVs, merge duplicate structures, create scaffold holdouts. |
| `scripts/01_train_qsar.py` | Optimize and fit separate BACE1/AChE XGBoost classifiers; save metrics and SHAP outputs. |
| `scripts/02_train_fragment_gflownet.py` | Build a BRICS fragment vocabulary, train a trajectory balance GFlowNet, generate candidates. |
| `scripts/generate_molecules.py` | Load the bundled checkpoint and sample a requested number of trajectories without retraining. |
| `scripts/03_export_docking.py` | Filter candidates, generate 3D ligands, prepare a separate AutoDock Vina handoff. |
| `scripts/04_pubchem_pubmed_similarity.py` | Optional PubChem/PubMed similarity and literature lookup. Requires network access. |
| `scripts/plot_results.py` | Recreate analysis and publication figures from saved outputs. |
| `scripts/explain_molecule.py` | CLI replacement for the interactive XAI notebook: predict, calculate local SHAP, draw attribution map. |
| `src/` | Shared chemistry, model, GFlowNet, plotting, and path utilities. |
| `data/source/`, `data/processed/` | Bundled raw input CSVs and existing scaffold split CSVs. |
| `models/`, `outputs/` | Supplied models, checkpoints, generated candidates, and figures. |
| `assets/` | Paper graphical abstract and related assets. |
| `third_party/prepare_ligand.py` | Legacy Python 2 AutoDockTools helper; run only through MGLTools `pythonsh`. |

The original notebook calculations are now ordinary `.py` files. Duplicate figure notebooks were consolidated into `plot_results.py`; interactive Colab widgets were replaced with command line arguments in `explain_molecule.py`.

## Requirements and setup

Use **Python 3.11** on Windows, macOS, or Linux (generation was also smoke-tested with Python 3.12 on CPU). A recent CPU with enough memory can run the workflow; a CUDA GPU speeds up GFlowNet training. Installing PyTorch may require a platform-specific wheel; see the official PyTorch installer if `pip install -r requirements.txt` cannot resolve your CUDA setup. Disk use increases during training and figure generation.

```bash
git clone https://github.com/hmha1/gflownet-drug-design.git
cd gflownet-drug-design
python -m venv .venv
```

Activate the environment on macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the commands below from the repository root. Paths resolve relative to each script, so the scripts also work when invoked from elsewhere. To use a different project root, set `GFN_PROJECT_ROOT` to its absolute path before running the training and plotting scripts.

## Train a new pipeline on the source data

Make a separate copy of the repository for a new experiment, or archive the bundled model and output artifacts before running these commands. In the repository as provided, script 02 intentionally stops when its newly prepared data do not match the existing checkpoint. To sample the bundled model immediately, use `generate_molecules.py` below.

```bash
python scripts/00_prepare_data.py
python scripts/01_train_qsar.py
python scripts/02_train_fragment_gflownet.py
python scripts/03_export_docking.py
python scripts/plot_results.py
```

The QSAR script runs **100 Optuna trials per target** and a scaffold cross-validation stage. The GFlowNet script defaults to **3,000 training steps** and **20,000 generated trajectories**. These stages can take substantial time. Edit `COUNT_TRIAL` in script 01 and `TRAIN_STEPS` / `N_GENERATE` in script 02 to perform a smaller local run. If you change parameters, treat the resulting metrics and checkpoints as a different experiment.

The split is molecule and scaffold based; `active = 1` for pIC50 ≥ 6. Each QSAR classifier is trained from its development split. The GFlowNet action vocabulary is derived from development molecules only and is scored by the two QSAR probabilities. The 20% scaffold holdout is reserved for evaluation.

The bundled SHAP sample indices also do not align with the committed development CSVs. `plot_results.py` verifies the fingerprint rows before drawing SHAP bit-frequency and representative-structure panels; it skips those panels when the rows cannot be matched. Regenerate QSAR/SHAP artifacts together with script 01 in a fresh experiment to draw them from a consistent dataset. Other figures use their saved inputs.

The repository includes existing outputs and checkpoints for inspection. The numbered commands run the pipeline on the current source data, but a fresh run is **not guaranteed to reproduce the bundled checkpoint or reported results**. The bundled checkpoint records a development-set hash that does not match the committed scaffold-split CSVs. Running script 00 with a different RDKit version can also change canonical SMILES and the split hash. Script 02 stops before modifying its vocabulary or checkpoint if the development data do not match that checkpoint. For a deliberately new training run, archive the old GFlowNet checkpoint, milestone checkpoint directory, and fragment vocabulary first, then train on the new split and keep the new artifacts together. Rerunning script 01 replaces the bundled QSAR models and can change subsequent scores. Script 02 checks the classifier format and the checkpoint's data, vocabulary, and training settings before resuming. It accepts older vocabulary field names in the bundled step-3000 checkpoint when the values match.

### Generate molecules from the trained model

After installing the requirements, run this from the repository root; no training step is needed when the bundled artifacts are present:

```bash
python scripts/generate_molecules.py --trajectories 1000
```

`--trajectories` is the number of sampling attempts, **not** a guarantee of that many distinct molecules. The command reports valid and unique counts, ranks the unique structures by the lower of the two QSAR probabilities and their geometric mean, and writes `outputs/gflownet/generated_fragment_candidates_cli.csv` plus a `.json` sampling summary. Use `--output path/to/candidates.csv` to choose a different output, `--seed 42` for repeatable sampling, `--batch-size 128` to control memory, and `--device cpu` when CUDA is unavailable. To use a milestone instead of the final checkpoint, pass `--checkpoint models/checkpoints_fragment_gfn/gflownet_fragment_step_03000.pt`. Only load checkpoints and QSAR model files from a source you trust.

The docking export script reads `outputs/gflownet/generated_fragment_candidates.csv` from the training pipeline; it does not automatically use the separate `generated_fragment_candidates_cli.csv`. The optional PubChem/PubMed script reads the docking export, not the raw sampling CSV.

### Explain one molecule

```bash
python scripts/explain_molecule.py --smiles "CCOc1ccc2nc(S(N)(=O)=O)sc2c1" --target BOTH
```

Use `--target BACE1` or `--target ACHE` to select one classifier. The script writes `outputs/xai/xai_predictions.json`, per-target `xai_bits_*.csv`, and `xai_structure_*.png`. Red highlights mark positive SHAP contributions to the model output; blue marks negative contributions. Hashed Morgan bits can collide, so the atom map is an approximate visual explanation.

### Optional PubChem/PubMed search

```bash
python scripts/04_pubchem_pubmed_similarity.py
```

This step reads `outputs/docking/docking_candidates_p070_HBD5_HBA10.csv` and writes under `outputs/similarity_pubchem_pubmed/`. It defaults to `TEST_MODE = False`, which processes the whole input. Set `TEST_MODE = True` to limit a trial run to three compounds, and set `NCBI_EMAIL` before extensive literature requests. Network availability and public API rate limits affect this optional step.

### Docking handoff

Script 03 creates `outputs/docking/Docking_p070_HBD5_HBA10.zip` with filtered candidates and ligand 3D files. The optional PDBQT preparation and Vina run require separately installed **MGLTools/AutoDockTools** and **AutoDock Vina**; see `outputs/docking/Docking/README_DOCKING.txt` after export. `third_party/prepare_ligand.py` is a Python 2 tool intended for MGLTools `pythonsh`; do not run it with this project's Python 3 environment. Docking scores are not part of the QSAR or GFlowNet reward.

## Inputs and generated files

Input tables are `data/source/BACE1/*.csv` and `data/source/ACHE/*.csv`. They require `canonical_SMILES` and `pIC50`. Data preparation writes merged tables, development/test splits, and a summary under `data/processed/`. Training writes `models/qsar_{TARGET}.joblib`, `models/gflownet_fragment_torchgfn.pt`, checkpoints, and CSV/JSON diagnostics. Candidate structures are in `outputs/gflownet/generated_fragment_candidates.csv`. Publication plots go to `outputs/figures/` in PNG and PDF formats.

The graphical abstract is saved at `assets/graphical_abstract.png`. Keep any paper citation and licensing information up to date with the publication and source datasets.

## Troubleshooting

- **Missing file:** run the numbered scripts in order, or check that the bundled source CSVs were downloaded intact.
- **Classifier format error:** rerun script 01, then script 02, since older regression models lack `predict_proba` and `selected_bits`.
- **CUDA out of memory:** run with CPU-only PyTorch or reduce `BATCH_SIZE` in script 02.
- **Figure input missing:** generate the model diagnostics and candidate tables before `plot_results.py`.
- **Dependency mismatch:** create a fresh environment and install the version constraints in `requirements.txt`; the GFlowNet implementation targets `torchgfn==2.4.1` and NumPy 1.26.
