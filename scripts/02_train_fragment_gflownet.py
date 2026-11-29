from __future__ import annotations
from pathlib import Path
import os
import sys
PROJECT_ROOT = Path(os.environ.get("GFN_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hashlib
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from tqdm.auto import trange

from src.config import SEED, create_project_dirs
from src.gflownet import score_smiles, set_torch_seed, build_fragment_vocabulary, build_torchgfn, normalize_checkpoint_signature
from src.qsar import validate_classifier_bundle

directories = create_project_dirs()
set_torch_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# These files must be XGBClassifier bundles created by script 01_train_qsar.py, with predict_proba
# and selected_bits. Validation stops early if a legacy regression checkpoint remains.
bundle_bace1 = joblib.load(directories["models"] / "qsar_BACE1.joblib")
bundle_ache = joblib.load(directories["models"] / "qsar_ACHE.joblib")
validate_classifier_bundle(bundle_bace1, "BACE1")
validate_classifier_bundle(bundle_ache, "ACHE")

split_b = pd.read_csv(directories["root"] / "data" / "BACE1_dataset.csv")
split_a = pd.read_csv(directories["root"] / "data" / "AChE_dataset.csv")
assert "development_80" in set(split_b["split"])
assert "development_80" in set(split_a["split"])

# Learn the vocabulary only from the 80% development set; the 20% holdout does not leak into the action space.
dev_smiles = sorted(
    set(split_b.loc[split_b["split"] == "development_80", "canonical_SMILES"])
    | set(split_a.loc[split_a["split"] == "development_80", "canonical_SMILES"])
)
all_known = set(split_b["canonical_SMILES"]) | set(split_a["canonical_SMILES"])
dev_hash = hashlib.sha256("\n".join(dev_smiles).encode()).hexdigest()
print(f"Development chemistry: {len(dev_smiles):,} unique molecules")
print("Development hash:", dev_hash[:16])

# Fail before writing a new vocabulary or replacing any checkpoint when the bundled
# training data and the current prepared split do not match. A fresh experiment
# requires moving the old checkpoint out of models/ first.
checkpoint_path = directories["models"] / "gflownet_fragment_torchgfn.pt"
if checkpoint_path.exists():
    saved_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_hash = (saved_checkpoint.get("config_signature") or {}).get("development_hash")
    del saved_checkpoint
    if saved_hash != dev_hash:
        raise RuntimeError(
            "The prepared development split does not match the existing GFlowNet checkpoint. "
            f"Current hash: {dev_hash}; checkpoint hash: {saved_hash}. "
            "Use scripts/generate_molecules.py to sample the bundled model. "
            "For a new training experiment, first archive the old checkpoint, "
            "milestone checkpoints, and fragment vocabulary, then run this script again."
        )

# Save a bounded development-set audit before training so the plotting script can be
# used without rerunning GFlowNet optimization or molecular generation.
dev_audit_path = directories["gflownet"] / "development_audit_for_figures.csv"
if dev_audit_path.exists():
    print(f"Reusing figure-ready development audit: {dev_audit_path}")
else:
    audit_rng = np.random.default_rng(SEED)
    dev_audit_smiles = dev_smiles
    if len(dev_audit_smiles) > 2000:
        dev_audit_smiles = audit_rng.choice(dev_audit_smiles, size=2000, replace=False).tolist()
    dev_audit = score_smiles(dev_audit_smiles, bundle_bace1, bundle_ache)
    dev_audit.to_csv(dev_audit_path, index=False, encoding="utf-8-sig")
    print(f"Saved figure-ready development audit: {dev_audit_path}")


# Keep all vocabulary parameters together so caches and checkpoints remain auditable.
VOCAB_CONFIG = {
    "min_frequency": 8,
    "min_rare_frequency": 20,
    "max_fragments": 512,
    "min_heavy_atoms": 3,
    "max_heavy_atoms": 20,
    "max_dummy_atoms": 3,
}

vocab_path = directories["gflownet"] / "fragment_vocabulary.csv"
meta_path = directories["gflownet"] / "fragment_vocabulary_meta.json"
rebuild = True
legacy_cache = False
if vocab_path.exists() and meta_path.exists():
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    same_data = meta.get("development_hash") == dev_hash
    saved_vocab_config = meta.get("vocabulary_config")
    # Legacy metadata did not store VOCAB_CONFIG, but the previous version used exactly the values
    # hard-coded above. Preserve the CSV/fragment_id mapping so legacy checkpoint actions remain aligned.
    legacy_cache = same_data and saved_vocab_config is None
    rebuild = not same_data or saved_vocab_config not in (None, VOCAB_CONFIG)

if rebuild:
    print("Rebuilding the BRICS vocabulary because the data/configuration changed or the legacy cache lacks a signature...")
    vocab = build_fragment_vocabulary(dev_smiles, **VOCAB_CONFIG)
    vocab.to_csv(vocab_path, index=False, encoding="utf-8-sig")
else:
    vocab = pd.read_csv(vocab_path)
    if legacy_cache:
        print("Preserving the legacy vocabulary and upgrading its metadata without changing checkpoint fragment_id values.")
    else:
        print("Reusing the fragment-vocabulary cache: both the development hash and configuration match.")

# A content hash prevents a checkpoint from being paired with a different vocabulary of the same length.
vocab_hash = hashlib.sha256(
    vocab[["fragment_id", "fragment_smiles", "frequency"]]
    .to_csv(index=False)
    .encode()
).hexdigest()
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(
        {
            "development_hash": dev_hash,
            "n_molecules": len(dev_smiles),
            "n_fragments": len(vocab),
            "vocabulary_hash": vocab_hash,
            "vocabulary_config": VOCAB_CONFIG,
        },
        f,
        ensure_ascii=False,
        indent=2,
    )

print(f"Fragment actions: {len(vocab)} + 1 STOP | vocabulary hash: {vocab_hash[:16]}")
print("Ring fragments:", int(vocab.has_ring.sum()), "| Aromatic:", int(vocab.has_aromatic_ring.sum()))
print("Fragments containing P/S/Br:", int(vocab.contains_P.sum()), int(vocab.contains_S.sum()), int(vocab.contains_Br.sum()))
print(vocab.head(20))


# ----- Molecular construction space -----
MAX_FRAGMENTS = 6             # At most six add-fragment actions.
MIN_FRAGMENTS = 2             # Enable STOP only after at least two fragments.
MAX_HEAVY = 50                # Heavy-atom ceiling during assembly.
MIN_TERMINAL_HEAVY = 12       # Minimum size of a terminal molecule.
MAX_FRAGMENT_REPEAT = 2       # Prevent the policy from over-repeating a fragment.
START_WITH_RING = True        # Require the first action to be a ring-containing fragment when available.

# ----- Policy architecture -----
EMBEDDING_DIM = 128           # fragment_id -> 128-dimensional vector.
HIDDEN_DIM = 256              # GRU hidden state.
N_LAYERS = 2                  # Number of GRU layers.

# ----- Training -----
BATCH_SIZE = 64
TRAIN_STEPS = 3000
LR_POLICY = 3e-4
LR_LOGZ = 5e-2
REWARD_BETA = 1.0             # 1.0 preserves the geometric-mean reward.
EPSILON_START, EPSILON_END = 0.10, 0.02
TEMPERATURE_START, TEMPERATURE_END = 1.20, 1.00
LOG_EVERY = 20
CHECKPOINT_EVERY = 250
MILESTONE_EVERY = 500
RESUME_CHECKPOINT = True

env, gflownet = build_torchgfn(
    vocab,
    bundle_bace1,
    bundle_ache,
    device=device,
    max_fragments=MAX_FRAGMENTS,
    min_fragments=MIN_FRAGMENTS,
    max_heavy_atoms=MAX_HEAVY,
    min_terminal_heavy_atoms=MIN_TERMINAL_HEAVY,
    max_fragment_repeat=MAX_FRAGMENT_REPEAT,
    start_with_ring_fragment=START_WITH_RING,
    reward_beta=REWARD_BETA,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    n_layers=N_LAYERS,
)

optimizer = torch.optim.AdamW([
    {"params": gflownet.pf_pb_parameters(), "lr": LR_POLICY, "weight_decay": 1e-5},
    {"params": gflownet.logz_parameters(), "lr": LR_LOGZ, "weight_decay": 0.0},
])

checkpoint_dir = directories["models"] / "checkpoints_fragment_gfn"
checkpoint_dir.mkdir(parents=True, exist_ok=True)
history_csv_path = directories["gflownet"] / "fragment_training_history.csv"
history_json_path = directories["gflownet"] / "fragment_training_history.json"

# The complete signature prevents resuming a checkpoint with matching tensor sizes but a different protocol.
config_signature = {
    "development_hash": dev_hash,
    "vocabulary_hash": vocab_hash,
    "vocabulary_config": VOCAB_CONFIG,
    "n_fragments": len(vocab),
    "max_fragments": MAX_FRAGMENTS,
    "min_fragments": MIN_FRAGMENTS,
    "max_heavy": MAX_HEAVY,
    "min_terminal_heavy": MIN_TERMINAL_HEAVY,
    "max_fragment_repeat": MAX_FRAGMENT_REPEAT,
    "start_with_ring": START_WITH_RING,
    "reward": "sqrt(p_BACE1*p_ACHE)",
    "reward_beta": REWARD_BETA,
    "library": "torchgfn==2.4.1",
    "embedding_dim": EMBEDDING_DIM,
    "hidden_dim": HIDDEN_DIM,
    "n_layers": N_LAYERS,
    "batch_size": BATCH_SIZE,
    "train_steps": TRAIN_STEPS,
    "lr_policy": LR_POLICY,
    "lr_logz": LR_LOGZ,
    "epsilon_start": EPSILON_START,
    "epsilon_end": EPSILON_END,
    "temperature_start": TEMPERATURE_START,
    "temperature_end": TEMPERATURE_END,
}

# Signature from the version preceding the RNG fix. Use it to migrate matching checkpoints;
# the next save writes the complete signature above.
legacy_signature = {
    "development_hash": dev_hash,
    "n_fragments": len(vocab),
    "max_fragments": 6,
    "min_fragments": 2,
    "max_heavy": 50,
    "reward": "sqrt(p_BACE1*p_ACHE)",
    "reward_beta": 1.0,
    "library": "torchgfn==2.4.1",
    "embedding_dim": 128,
    "hidden_dim": 256,
    "n_layers": 2,
}


def rng_byte_tensor_cpu(state):
    """Convert an RNG state to the CPU uint8 tensor required by PyTorch."""
    if torch.is_tensor(state):
        return state.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    return torch.as_tensor(state, dtype=torch.uint8, device="cpu").contiguous()


history = []
diagnostic_snapshots = {}
start_step = 1

if RESUME_CHECKPOINT and checkpoint_path.exists():
    # map_location=device may move RNG ByteTensors to CUDA; therefore, during restoration,
    # always move RNG states back to CPU through rng_byte_tensor_cpu above.
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved_signature = normalize_checkpoint_signature(ckpt.get("config_signature"))
    if saved_signature in (config_signature, legacy_signature):
        gflownet.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        history = ckpt.get("history", [])
        diagnostic_snapshots = ckpt.get("diagnostic_snapshots", {})
        start_step = int(ckpt.get("step", 0)) + 1

        # RNG restoration must never invalidate the model/optimizer checkpoint. Legacy versions may store
        # one CUDA tensor, while the current version stores a list of CPU ByteTensors for all GPUs.
        try:
            if "rng_state_torch" in ckpt:
                torch.set_rng_state(rng_byte_tensor_cpu(ckpt["rng_state_torch"]))
            if torch.cuda.is_available() and "rng_state_cuda" in ckpt:
                cuda_states = ckpt["rng_state_cuda"]
                if torch.is_tensor(cuda_states):  # legacy single-GPU checkpoint
                    cuda_states = [cuda_states]
                cuda_states = [rng_byte_tensor_cpu(state) for state in cuda_states]
                torch.cuda.set_rng_state_all(cuda_states)
            if "rng_state_numpy" in ckpt:
                np.random.set_state(ckpt["rng_state_numpy"])
            if "rng_state_python" in ckpt:
                random.setstate(ckpt["rng_state_python"])
        except (TypeError, ValueError, RuntimeError) as exc:
            # Resume model weights regardless; reseed only the exploration process if checkpoint RNG data are invalid.
            set_torch_seed(SEED + start_step)
            print(f"Warning: could not restore the legacy RNG state ({exc}); exploration was reseeded without losing the model or optimizer.")

        checkpoint_type = "legacy" if saved_signature == legacy_signature else "current"
        print(f"Resuming fragment GFlowNet from step {start_step} (checkpoint {checkpoint_type}).")
    else:
        raise RuntimeError(
            "The checkpoint does not match the current vocabulary or training settings. "
            "Archive the checkpoint before intentionally training a new model; "
            "refusing to overwrite it with a fresh run."
        )

# Smoke-test the torchgfn contract and TB gradients before running 3,000 updates.
gflownet.train()
optimizer.zero_grad(set_to_none=True)
smoke_trajectories = gflownet.sample_trajectories(
    env,
    n=8,
    save_logprobs=False,
    save_estimator_outputs=True,
    epsilon=0.05,
    temperature=1.10,
)
smoke_loss = gflownet.loss(env, smoke_trajectories, recalculate_all_logprobs=True)
smoke_loss.backward()
policy_grad_l1 = sum(
    float(p.grad.detach().abs().sum().cpu())
    for p in gflownet.pf.parameters()
    if p.grad is not None
)
optimizer.zero_grad(set_to_none=True)
if not np.isfinite(float(smoke_loss.detach().cpu())) or policy_grad_l1 <= 0:
    raise RuntimeError("torchgfn smoke test failed: the TB loss or policy gradients are invalid.")
print(f"Smoke test passed: TB loss={float(smoke_loss.detach()):.4f}; policy |grad|={policy_grad_l1:.4f}")

gflownet.train()
for step in trange(start_step, TRAIN_STEPS + 1):
    frac = (step - 1) / max(TRAIN_STEPS - 1, 1)
    epsilon = EPSILON_START + (EPSILON_END - EPSILON_START) * frac
    temperature = TEMPERATURE_START + (TEMPERATURE_END - TEMPERATURE_START) * frac
    off_policy = epsilon > 0.0 or temperature != 1.0

    trajectories = gflownet.sample_trajectories(
        env,
        n=BATCH_SIZE,
        save_logprobs=not off_policy,
        save_estimator_outputs=off_policy,
        epsilon=float(epsilon),
        temperature=float(temperature),
    )
    loss = gflownet.loss(
        env,
        trajectories,
        recalculate_all_logprobs=off_policy,
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(gflownet.parameters(), 5.0)
    optimizer.step()

    log_now = step == 1 or step % LOG_EVERY == 0
    checkpoint_now = step % CHECKPOINT_EVERY == 0 or step == TRAIN_STEPS

    rewards = None
    smiles_batch = None
    valid_fraction = None
    unique_fraction = None
    if log_now or checkpoint_now:
        with torch.no_grad():
            rewards = env.reward(trajectories.terminating_states).detach().cpu().numpy().astype(float)
            smiles_batch = env.states_to_smiles(trajectories.terminating_states)
            valid_smiles_batch = [s for s in smiles_batch if s is not None]
            valid_fraction = len(valid_smiles_batch) / max(len(smiles_batch), 1)
            unique_fraction = (
                len(set(valid_smiles_batch)) / max(len(valid_smiles_batch), 1)
                if valid_smiles_batch
                else 0.0
            )

    if log_now:
        q10, q25, q50, q75, q90 = np.quantile(rewards, [0.10, 0.25, 0.50, 0.75, 0.90])
        history.append(
            {
                "step": int(step),
                "loss": float(loss.detach().cpu()),
                "reward_mean": float(np.mean(rewards)),
                "reward_std": float(np.std(rewards)),
                "reward_min": float(np.min(rewards)),
                "reward_q10": float(q10),
                "reward_q25": float(q25),
                "reward_median": float(q50),
                "reward_q75": float(q75),
                "reward_q90": float(q90),
                "reward_max": float(np.max(rewards)),
                "valid_fraction": float(valid_fraction),
                "unique_fraction": float(unique_fraction),
                "grad_norm": float(grad_norm.detach().cpu() if torch.is_tensor(grad_norm) else grad_norm),
                "epsilon": float(epsilon),
                "temperature": float(temperature),
                "logZ": float(next(iter(gflownet.logz_parameters())).detach().cpu()),
            }
        )

    if checkpoint_now:
        diagnostic_snapshots[str(step)] = {
            "step": int(step),
            "loss": float(loss.detach().cpu()),
            "reward_batch": rewards.tolist(),
            "terminal_smiles": [None if s is None else str(s) for s in smiles_batch],
            "valid_fraction": float(valid_fraction),
            "unique_fraction": float(unique_fraction),
            "epsilon": float(epsilon),
            "temperature": float(temperature),
            "logZ": float(next(iter(gflownet.logz_parameters())).detach().cpu()),
        }
        payload = {
            "step": int(step),
            "model_state": gflownet.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config_signature": config_signature,
            "history": history,
            "diagnostic_snapshots": diagnostic_snapshots,
            "rng_state_torch": torch.get_rng_state().cpu(),
            "rng_state_numpy": np.random.get_state(),
            "rng_state_python": random.getstate(),
            "torch_version": torch.__version__,
        }
        if torch.cuda.is_available():
            payload["rng_state_cuda"] = [state.cpu() for state in torch.cuda.get_rng_state_all()]

        torch.save(payload, checkpoint_path)
        if step % MILESTONE_EVERY == 0 or step == TRAIN_STEPS:
            torch.save(payload, checkpoint_dir / f"gflownet_fragment_step_{step:05d}.pt")

        hist_df = pd.DataFrame(history)
        hist_df.to_csv(history_csv_path, index=False, encoding="utf-8-sig")
        with open(history_json_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

hist_df = pd.DataFrame(history)
print(hist_df.tail(10))
print(f"History CSV: {history_csv_path}")
print(f"Latest checkpoint: {checkpoint_path}")

N_GENERATE = 20000
GEN_BATCH = 256
all_smiles = []
gflownet.eval()

with torch.inference_mode():
    for start in trange(0, N_GENERATE, GEN_BATCH):
        n = min(GEN_BATCH, N_GENERATE - start)
        trajectories = gflownet.sample_trajectories(
            env, n=n, temperature=1.0, epsilon=0.0
        )
        all_smiles.extend(env.states_to_smiles(trajectories.terminating_states))

valid_smiles = [s for s in all_smiles if s is not None]
if not valid_smiles:
    raise RuntimeError("No valid terminal molecules were generated; inspect the BRICS mask and checkpoint before auditing.")
scored = score_smiles(valid_smiles, bundle_bace1, bundle_ache)
scored = scored.drop_duplicates("SMILES").copy()
scored["novel_to_dataset"] = ~scored["SMILES"].isin(all_known)
scored["p_dual_min"] = scored[["p_BACE1", "p_ACHE"]].min(axis=1)
scored = scored.sort_values(["p_dual_min", "dual_score"], ascending=False).reset_index(drop=True)
scored.insert(0, "ranking", np.arange(1, len(scored) + 1))
scored.to_csv(
    directories["gflownet"] / "generated_fragment_candidates.csv",
    index=False,
    encoding="utf-8-sig",
)

# Estimate internal diversity using at most 2,000 structures to bound the O(n²) cost.
rng = np.random.default_rng(SEED)
div_smiles = scored["SMILES"].tolist()
if len(div_smiles) > 2000:
    div_smiles = rng.choice(div_smiles, size=2000, replace=False).tolist()
fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [fp_gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in div_smiles]
sim_sum = 0.0
sim_n = 0
for i in range(1, len(fps)):
    sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
    sim_sum += float(np.sum(sims))
    sim_n += len(sims)
internal_diversity = 1.0 - sim_sum / sim_n if sim_n else 0.0

audit = {
    "raw_trajectories": int(N_GENERATE),
    "valid_terminal": int(len(valid_smiles)),
    "unique_canonical": int(len(scored)),
    "valid_fraction": float(len(valid_smiles) / N_GENERATE),
    "unique_fraction_of_valid": float(len(scored) / max(len(valid_smiles), 1)),
    "novel_fraction": float(scored["novel_to_dataset"].mean()) if len(scored) else 0.0,
    "internal_diversity_ecfp4": float(internal_diversity),
}
with open(directories["gflownet"] / "generation_audit_fragment.json", "w", encoding="utf-8") as f:
    json.dump(audit, f, ensure_ascii=False, indent=2)

print(json.dumps(audit, ensure_ascii=False, indent=2))
if len(scored):
    print(f"QED >= 0.30: {(scored.QED >= 0.30).mean():.1%}")
    print(f">=1 ring: {(scored.RingCount >= 1).mean():.1%}; >=1 aromatic ring: {(scored.AromaticRings >= 1).mean():.1%}")
    print(f"Contains P/S/Br: {(scored.n_P>0).mean():.1%} / {(scored.n_S>0).mean():.1%} / {(scored.n_Br>0).mean():.1%}")
    print(scored.head(30))

if scored.empty:
    raise RuntimeError("No valid structures are available for auditing.")
if not dev_audit_path.exists():
    raise FileNotFoundError(f"Figure-ready development audit was not saved: {dev_audit_path}")

print(f"Figure-ready development audit: {dev_audit_path}")
print("Completed. Next, run scripts/03_export_docking.py.")
print("Generate all result figures with scripts/plot_results.py.")

