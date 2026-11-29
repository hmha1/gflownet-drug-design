# QSAR-guided BRICS fragment GFlowNet for dual AChE/BACE1 inhibitor design

This repository contains the data, trained models, generation code and principal molecular outputs associated with a computational workflow for designing candidate dual inhibitors of acetylcholinesterase (AChE) and beta-secretase 1 (BACE1). Target-specific QSAR classifiers provide the molecular reward for a BRICS fragment-based Generative Flow Network (GFlowNet), allowing structurally diverse candidates to be sampled in proportion to their predicted dual-target activity.

![Model architecture](assets/model_architecture.svg)

**Figure 1.** Overview of the QSAR-guided fragment GFlowNet. The two target-specific classifiers and the BRICS action vocabulary are derived from development chemistry. During generation, the geometric mean of the AChE and BACE1 active-class probabilities defines the reward.

## Abstract

The workflow combines target-specific QSAR classification with fragment-based molecular generation. AChE and BACE1 classifiers were trained using target-specific ECFP fingerprints and XGBoost, with activity defined at pIC50 ≥ 6.0. Their active-class probabilities were integrated as a geometric-mean reward for a Trajectory Balance GFlowNet operating over a curated vocabulary of 512 BRICS fragments. Sampling 20,000 trajectories produced 19,957 valid molecules (99.79%); all valid structures were unique and absent by exact match from the reference data. The generated set had an ECFP4 internal diversity of 0.863. Probability and hydrogen-bond filters retained 203 candidates for subsequent structure-based evaluation. These outputs are computational predictions and do not establish biochemical activity.

## Repository contents

| Path | Description |
|---|---|
| `data/source/` | Original AChE and BACE1 CSV files used to construct the modeling datasets |
| `scripts/00_prepare_data.py` | Standardization, merging, activity labeling and scaffold splitting |
| `scripts/01_train_qsar.py` | Target-specific QSAR training, optimization and evaluation |
| `scripts/02_train_fragment_gflownet.py` | BRICS vocabulary construction, GFlowNet training and 20,000-trajectory sampling |
| `scripts/generate_molecules.py` | Command-line sampling from the bundled checkpoint |
| `scripts/draw_architecture.py` | Recreates the architecture figure in SVG and 300-dpi PNG formats |
| `src/` | Chemistry, QSAR and GFlowNet implementation modules |
| `models/` | Final AChE/BACE1 QSAR bundles and the final fragment GFlowNet checkpoint |
| `outputs/gflownet/` | Fragment vocabulary, training history, generation audit and generated library |
| `outputs/qsar/` | Cross-validation summaries and independent holdout metrics |
| `outputs/screening/` | The 203 candidates retained after probability, HBD and HBA filtering |

Intermediate checkpoints, hyperparameter-search databases, SHAP tensors and docking bundles are intentionally excluded from this publication-oriented release.

## Data

The bundled source tables retain canonical SMILES, aggregated pIC50 values, document years, measurement counts and source identifiers. The temporal files are:

| Target | Development source | Records | Post-2021 source | Records |
|---|---:|---:|---:|---:|
| AChE | `ACHE_train_before_2022.csv` | 3,735 | `ACHE_test_2022_onward.csv` | 816 |
| BACE1 | `BACE1_train_before_2022.csv` | 2,800 | `BACE1_test_2022_onward.csv` | 120 |

The preparation script merges the temporal sources, assigns binary activity labels at pIC50 ≥ 6.0 and creates an 80% development/20% scaffold holdout split for each target. The GFlowNet fragment vocabulary is learned only from development molecules.

## Model architecture

The optimized AChE and BACE1 classifiers use ECFP6 and ECFP4 fingerprints, respectively, followed by target-specific feature selection and XGBoost classification. For a candidate molecule \(x\), the GFlowNet reward is

\[
R(x)=\sqrt{P_{\mathrm{AChE}}(y=1\mid x)\,P_{\mathrm{BACE1}}(y=1\mid x)}.
\]

The generation policy embeds fragment identifiers into 128-dimensional vectors and processes the fragment sequence using a two-layer GRU with a hidden size of 256. The action space contains 512 curated BRICS fragments plus the stop action. Molecular construction is limited to six fragment additions and a maximum of 50 heavy atoms. The policy is trained with the Trajectory Balance objective implemented in `torchgfn` 2.4.1.

## Principal results

| Analysis | AChE | BACE1 |
|---|---:|---:|
| Independent scaffold-holdout AUROC | 0.860 | 0.902 |
| Independent scaffold-holdout AUPRC | 0.865 | 0.940 |
| Balanced accuracy | 0.777 | 0.836 |

| Generation endpoint | Value |
|---|---:|
| Sampled trajectories | 20,000 |
| Valid terminal molecules | 19,957 (99.79%) |
| Unique molecules among valid outputs | 19,957 (100%) |
| Exact-match novelty relative to reference data | 100% |
| ECFP4 internal diversity | 0.863 |
| Candidates with both rounded probabilities ≥ 0.70 | 272 |
| Candidates after HBD ≤ 5 and HBA ≤ 10 | 203 |

The complete generated library is provided in `outputs/gflownet/generated_fragment_candidates.csv`. The screened subset is provided in `outputs/screening/dual_target_candidates.csv`.

## Installation

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

## Generate molecules from the final checkpoint

```bash
python scripts/generate_molecules.py \
  --trajectories 1000 \
  --seed 42 \
  --device cpu
```

The sampler loads `models/gflownet_fragment_torchgfn.pt`, both target-specific QSAR bundles and the matching fragment vocabulary. By default, results are written to `outputs/gflownet/generated_fragment_candidates_cli.csv`, with a JSON audit file beside it. `--trajectories` is the number of sampling attempts; invalid or duplicate outputs may reduce the final row count.

## Reproduce model training

Use a separate clone or archive the bundled final artifacts before beginning a new experiment. The training code deliberately checks dataset, vocabulary and configuration signatures to prevent an incompatible checkpoint from being silently overwritten.

```bash
python scripts/00_prepare_data.py
python scripts/01_train_qsar.py
python scripts/02_train_fragment_gflownet.py
```

Default settings use 100 Optuna trials per target, 3,000 GFlowNet optimization steps and 20,000 final sampling trajectories. Runtime depends strongly on available CPU/GPU resources.

To recreate the architecture illustration:

```bash
python scripts/draw_architecture.py
```

## Reproducibility notes

- The global random seed is 42.
- Dataset and vocabulary hashes are stored with the final checkpoint and in `fragment_vocabulary_meta.json`.
- The fragment vocabulary is derived from the 80% development chemistry only.
- QED and physicochemical descriptors are recorded for auditing; they are not part of the GFlowNet reward.
- Predicted probabilities and docking scores should be interpreted as prioritization criteria, not experimental evidence of inhibition.

## Citation

If this repository supports your work, please cite the associated manuscript. Full bibliographic information and a DOI can be added here after publication.

## Contact

For questions about the implementation or data organization, open an issue in this repository.
