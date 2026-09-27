"""Explain local QSAR predictions with Morgan fingerprint and SHAP attribution."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import shap
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator

PROJECT_ROOT = Path(os.environ.get("GFN_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.qsar import validate_classifier_bundle  # noqa: E402


def explain(smiles: str, target: str, output_dir: Path, top_bits: int) -> dict:
    """Write a per-molecule prediction, bit table, and highlighted structure."""
    model_path = PROJECT_ROOT / "models" / f"qsar_{target}.joblib"
    bundle = joblib.load(model_path)
    validate_classifier_bundle(bundle, target)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    selected = np.asarray(bundle["selected_bits"], dtype=int)
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=int(bundle["radius"]), fpSize=int(bundle["n_bits"]), includeChirality=True
    )
    additional = rdFingerprintGenerator.AdditionalOutput()
    additional.AllocateBitInfoMap()
    fingerprint = generator.GetFingerprint(mol, additionalOutput=additional)
    vector = np.zeros(int(bundle["n_bits"]), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, vector)
    features = vector[selected].reshape(1, -1)
    probability = float(bundle["model"].predict_proba(features)[0, 1])

    values = shap.TreeExplainer(bundle["model"]).shap_values(features)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values).reshape(-1)
    bit_info = additional.GetBitInfoMap()
    ranked = sorted(
        ((int(bit), float(value)) for bit, value in zip(selected, values)
         if vector[bit] and bit in bit_info),
        key=lambda entry: abs(entry[1]), reverse=True,
    )[:top_bits]

    weights = np.zeros(mol.GetNumAtoms(), dtype=float)
    rows = []
    for bit, contribution in ranked:
        occurrences = bit_info[bit]
        for center, radius in occurrences:
            bond_ids = Chem.FindAtomEnvironmentOfRadiusN(mol, int(radius), int(center))
            atom_ids = {int(center)}
            for bond_id in bond_ids:
                bond = mol.GetBondWithIdx(int(bond_id))
                atom_ids.update((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
            for atom_id in atom_ids:
                weights[atom_id] += contribution / (len(occurrences) * len(atom_ids))
        rows.append({"bit_id": bit, "shap_value": contribution, "occurrences": len(occurrences)})

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["bit_id", "shap_value", "occurrences"]).to_csv(
        output_dir / f"xai_bits_{target}.csv", index=False
    )
    scale = max(np.max(np.abs(weights)), 1e-12)
    colors = {
        i: (1, 1 - 0.75 * abs(float(value)) / scale, 1 - 0.75 * abs(float(value)) / scale)
        if value > 0 else (1 - 0.75 * abs(float(value)) / scale, 1 - 0.60 * abs(float(value)) / scale, 1)
        for i, value in enumerate(weights) if value
    }
    image = Draw.MolToImage(
        mol, size=(900, 600), highlightAtoms=list(colors), highlightAtomColors=colors,
        legend=f"{target} | P(active) = {probability:.3f} | red: positive, blue: negative",
    )
    image.save(output_dir / f"xai_structure_{target}.png")
    return {
        "target": target, "canonical_smiles": Chem.MolToSmiles(mol, canonical=True),
        "probability_active": probability, "highlighted_bits": len(ranked),
        "attribution_scale": "SHAP tree model output (log odds for binary classifiers)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", required=True, help="Valid input SMILES")
    parser.add_argument("--target", choices=("BACE1", "ACHE", "BOTH"), default="BOTH")
    parser.add_argument("--top-bits", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "xai")
    args = parser.parse_args()
    targets = ("BACE1", "ACHE") if args.target == "BOTH" else (args.target,)
    results = [explain(args.smiles, target, args.output_dir, args.top_bits) for target in targets]
    (args.output_dir / "xai_predictions.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
