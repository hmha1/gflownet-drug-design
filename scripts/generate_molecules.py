"""Sample new molecules from the bundled, trained fragment GFlowNet checkpoint.

Example: python scripts/generate_molecules.py --trajectories 1000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(os.environ.get("GFN_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.gflownet import build_torchgfn, normalize_checkpoint_signature, score_smiles, set_torch_seed
from src.qsar import validate_classifier_bundle


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("The value must be a positive integer.")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=positive_int, required=True,
                        help="Number of sampling attempts, before validity checks and deduplication.")
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models" / "gflownet_fragment_torchgfn.pt")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "outputs" / "gflownet" / "generated_fragment_candidates_cli.csv")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available. Use --device cpu.")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    set_torch_seed(args.seed)

    vocab_path = PROJECT_ROOT / "outputs" / "gflownet" / "fragment_vocabulary.csv"
    meta_path = PROJECT_ROOT / "outputs" / "gflownet" / "fragment_vocabulary_meta.json"
    model_dir = PROJECT_ROOT / "models"
    required = [vocab_path, meta_path, args.checkpoint,
                model_dir / "qsar_BACE1.joblib", model_dir / "qsar_ACHE.joblib"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("Missing trained artifacts:\n" + "\n".join(missing))

    vocab = pd.read_csv(vocab_path)
    with meta_path.open(encoding="utf-8") as handle:
        meta = json.load(handle)
    vocab_hash = hashlib.sha256(
        vocab[["fragment_id", "fragment_smiles", "frequency"]].to_csv(index=False).encode()
    ).hexdigest()
    if vocab_hash != meta.get("vocabulary_hash") or len(vocab) != meta.get("n_fragments"):
        raise ValueError("Fragment vocabulary differs from its saved metadata; use the original training artifacts.")

    # torch.load is appropriate only for checkpoints supplied by this trusted project.
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    signature = normalize_checkpoint_signature(ckpt.get("config_signature")) or {}
    if not isinstance(signature, dict) or "model_state" not in ckpt:
        raise ValueError("This is not a fragment GFlowNet training checkpoint.")
    if signature.get("n_fragments") != len(vocab):
        raise ValueError("The checkpoint and fragment vocabulary have different action counts.")
    if signature.get("development_hash") != meta.get("development_hash"):
        raise ValueError("The checkpoint and vocabulary were derived from different development sets.")
    if signature.get("vocabulary_hash") not in (None, vocab_hash):
        raise ValueError("The checkpoint uses a different fragment_id mapping.")
    if signature.get("vocabulary_config") not in (None, meta.get("vocabulary_config")):
        raise ValueError("The checkpoint and vocabulary have different selection settings.")

    bundle_bace1 = joblib.load(model_dir / "qsar_BACE1.joblib")
    bundle_ache = joblib.load(model_dir / "qsar_ACHE.joblib")
    validate_classifier_bundle(bundle_bace1, "BACE1")
    validate_classifier_bundle(bundle_ache, "ACHE")

    env, gflownet = build_torchgfn(
        vocab, bundle_bace1, bundle_ache, device=device,
        max_fragments=int(signature.get("max_fragments", 6)),
        min_fragments=int(signature.get("min_fragments", 2)),
        max_heavy_atoms=int(signature.get("max_heavy", 50)),
        min_terminal_heavy_atoms=int(signature.get("min_terminal_heavy", 12)),
        max_fragment_repeat=int(signature.get("max_fragment_repeat", 2)),
        start_with_ring_fragment=bool(signature.get("start_with_ring", True)),
        reward_beta=float(signature.get("reward_beta", 1.0)),
        embedding_dim=int(signature.get("embedding_dim", 128)),
        hidden_dim=int(signature.get("hidden_dim", 256)),
        n_layers=int(signature.get("n_layers", 2)),
    )
    gflownet.load_state_dict(ckpt["model_state"], strict=True)
    gflownet.eval()

    unique_smiles: dict[str, None] = {}
    valid_count = 0
    with torch.inference_mode():
        for start in tqdm(range(0, args.trajectories, args.batch_size), desc="Sampling"):
            n = min(args.batch_size, args.trajectories - start)
            trajectories = gflownet.sample_trajectories(env, n=n, temperature=1.0, epsilon=0.0)
            for smiles in env.states_to_smiles(trajectories.terminating_states):
                if smiles is not None:
                    valid_count += 1
                    unique_smiles.setdefault(smiles, None)
            # Assembly caches are useful within a batch but would otherwise grow with
            # every requested trajectory over a long sampling run.
            env._mol_cache.clear()
            env._mol_cache[()] = None
            env._smiles_cache.clear()

    if not valid_count:
        raise RuntimeError("No valid terminal molecules were sampled. Check the checkpoint and vocabulary.")
    scored = score_smiles(list(unique_smiles), bundle_bace1, bundle_ache)
    if scored.empty:
        raise RuntimeError("No sampled molecules could be scored by the QSAR classifiers.")
    scored["p_dual_min"] = scored[["p_BACE1", "p_ACHE"]].min(axis=1)
    scored = scored.sort_values(["p_dual_min", "dual_score"], ascending=False).reset_index(drop=True)
    scored.insert(0, "ranking", np.arange(1, len(scored) + 1))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False, encoding="utf-8-sig")
    summary = {
        "requested_trajectories": args.trajectories,
        "valid_terminal": valid_count,
        "unique_scored_molecules": len(scored),
        "seed": args.seed,
        "checkpoint_step": ckpt.get("step"),
        "checkpoint": str(args.checkpoint.resolve()),
        "vocabulary_hash": vocab_hash,
        "device": str(device),
        "output_csv": str(args.output.resolve()),
    }
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Molecules: {args.output}\nSampling summary: {summary_path}")


if __name__ == "__main__":
    main()
