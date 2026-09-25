"""Chemoinformatics utilities for standardization, fingerprinting, and scaffold splitting."""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski, QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupShuffleSplit


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def canonicalize_smiles(smiles: str) -> str | None:
    """Standardize a SMILES string with RDKit; return None if it is invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def merge_duplicate_chemicals(df: pd.DataFrame) -> pd.DataFrame:
    """Merge duplicate structures and calculate the weighted mean pIC50."""
    data = df.copy()
    data["canonical_SMILES"] = data["canonical_SMILES"].map(canonicalize_smiles)
    data["pIC50"] = pd.to_numeric(data["pIC50"], errors="coerce")
    if "n_measurements" not in data.columns:
        data["n_measurements"] = 1
    data["n_measurements"] = pd.to_numeric(
        data["n_measurements"], errors="coerce"
    ).fillna(1).clip(lower=1)
    data = data.dropna(subset=["canonical_SMILES", "pIC50"]).reset_index(drop=True)

    def merge_one_group(group: pd.DataFrame) -> pd.Series:
        weight_count = group["n_measurements"].to_numpy(dtype=float)
        pic50 = group["pIC50"].to_numpy(dtype=float)
        result = {
            "canonical_SMILES": group.name,
            "pIC50": float(np.average(pic50, weights=weight_count)),
            "n_measurements": int(weight_count.sum()),
            "merged_record_count": int(len(group)),
        }
        for column, aggregation in [
            ("First Document Year", "min"),
            ("Last Document Year", "max"),
        ]:
            if column in group.columns:
                values = pd.to_numeric(group[column], errors="coerce")
                result[column] = getattr(values, aggregation)()
        for column in [
            "Molecule ChEMBL ID(s)",
            "Target ChEMBL ID(s)",
            "Target Name(s)",
            "Assay Organism",
            "Source File",
        ]:
            if column in group.columns:
                unique_values = sorted(
                    {
                        x.strip()
                        for values in group[column].dropna().astype(str)
                        for x in values.split(";")
                        if x.strip()
                    }
                )
                result[column] = ";".join(unique_values)
        return pd.Series(result)

    result = (
        data.groupby("canonical_SMILES", sort=False, group_keys=False)
        .apply(merge_one_group, include_groups=False)
        .reset_index(drop=True)
    )
    return result.sort_values("canonical_SMILES").reset_index(drop=True)


def get_scaffold(smiles: str) -> str:
    """Return the Bemis–Murcko scaffold; assign each acyclic structure to its own group."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "INVALID_SMILES"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaffold if scaffold else f"ACYCLIC::{Chem.MolToSmiles(mol, canonical=True)}"


def scaffold_split(
    smiles: list[str] | pd.Series,
    train_fraction: float = 0.8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Create a label-agnostic 80:20 scaffold split; retained for backward compatibility."""
    scaffold = [get_scaffold(s) for s in smiles]
    group: dict[str, list[int]] = defaultdict(list)
    for metrics, scaffold_name in enumerate(scaffold):
        group[scaffold_name].append(metrics)

    split_rng = random.Random(seed)
    all_group = list(group.values())
    split_rng.shuffle(all_group)
    all_group.sort(key=len, reverse=True)

    target_train_size = int(round(len(scaffold) * train_fraction))
    train: list[int] = []
    test: list[int] = []
    for one_group in all_group:
        current_size_error = abs(len(train) - target_train_size)
        added_size_error = abs(len(train) + len(one_group) - target_train_size)
        if not train or added_size_error <= current_size_error:
            train.extend(one_group)
        else:
            test.extend(one_group)

    if not test and train:
        scaffold_final = scaffold[train[-1]]
        moved_indices = [i for i in train if scaffold[i] == scaffold_final]
        train = [i for i in train if scaffold[i] != scaffold_final]
        test.extend(moved_indices)
    return np.array(sorted(train)), np.array(sorted(test)), scaffold


def stratified_scaffold_split(
    smiles: list[str] | pd.Series,
    y: np.ndarray | pd.Series,
    train_fraction: float = 0.8,
    seed: int = 42,
    n_candidates: int = 512,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Create an 80:20 scaffold split while preserving the original active/inactive ratio.

    The function evaluates multiple scaffold-level GroupShuffleSplit candidates and
    selects the split with the smallest deviation in test-set size and prevalence.
    No scaffold appears in both the development and test sets.
    """
    y = np.asarray(y, dtype=int)
    scaffold = [get_scaffold(s) for s in smiles]
    if len(np.unique(y)) != 2:
        raise ValueError("The classification task must contain exactly the two classes 0 and 1.")

    test_fraction = 1.0 - float(train_fraction)
    prevalence = float(y.mean())
    splitter = GroupShuffleSplit(
        n_splits=n_candidates,
        test_size=test_fraction,
        random_state=seed,
    )

    best_split = None
    best_score = float("inf")
    x_value = np.zeros((len(y), 1), dtype=np.uint8)
    for train_idx, test_idx in splitter.split(x_value, y, groups=scaffold):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            continue
        size_error = abs(len(test_idx) / len(y) - test_fraction)
        prevalence_error = abs(float(y[test_idx].mean()) - prevalence)
        # Give prevalence slightly more weight because QSAR probabilities are used as rewards.
        score = size_error + 0.75 * prevalence_error
        if score < best_score:
            best_score = score
            best_split = (train_idx, test_idx)

    if best_split is None:
        raise RuntimeError("Could not find an 80:20 scaffold split containing both classes.")

    train_idx, test_idx = best_split
    return np.sort(train_idx), np.sort(test_idx), scaffold


def make_ecfp(
    smiles: list[str] | pd.Series,
    radius: int,
    n_bits: int,
) -> np.ndarray:
    """Create a binary ECFP matrix for a list of SMILES strings."""
    fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=True
    )
    fingerprint_matrix = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at position {i}: {smi}")
        fp = fingerprint_generator.GetFingerprint(mol)
        DataStructs.ConvertToNumpyArray(fp, fingerprint_matrix[i])
    return fingerprint_matrix


def calculate_properties(smiles: str) -> dict[str, float] | None:
    """Calculate properties for post-generation auditing/ranking; not used in the GFlowNet reward."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "MW": float(Descriptors.MolWt(mol)),
        "LogP": float(Descriptors.MolLogP(mol)),
        "HBD": float(Lipinski.NumHDonors(mol)),
        "HBA": float(Lipinski.NumHAcceptors(mol)),
        "TPSA": float(Descriptors.TPSA(mol)),
        "RotB": float(Lipinski.NumRotatableBonds(mol)),
        "QED": float(QED.qed(mol)),
        "HeavyAtoms": float(mol.GetNumHeavyAtoms()),
        "RingCount": float(Lipinski.RingCount(mol)),
        "AromaticRings": float(Lipinski.NumAromaticRings(mol)),
    }


def count_elements(smiles: str) -> dict[str, int]:
    """Count atoms by element symbol to audit the generated library's chemical composition."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    result: dict[str, int] = {}
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        result[symbol] = result.get(symbol, 0) + 1
    return result


def tanimoto(smiles_a: str, smiles_b: str, radius: int = 2, n_bits: int = 2048) -> float:
    """Calculate the Tanimoto similarity between two molecules."""
    fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return 0.0
    return float(
        DataStructs.TanimotoSimilarity(
            fingerprint_generator.GetFingerprint(mol_a), fingerprint_generator.GetFingerprint(mol_b)
        )
    )


def map_representative_ecfp_bits(
    smiles: list[str] | pd.Series,
    bit_ids: list[int] | np.ndarray,
    radius: int,
    n_bits: int,
    max_scanned_molecules: int = 1500,
) -> pd.DataFrame:
    """Find one representative atomic environment for each ECFP bit.

    ECFP is a hashed fingerprint, so one bit may represent multiple environments
    (a collision). This function stores only *one representative example* for SHAP
    interpretation and does not imply a one-to-one mapping.
    """
    requested_bits = {int(x) for x in bit_ids}
    result: dict[int, dict] = {}
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=int(radius),
        fpSize=int(n_bits),
        includeChirality=True,
    )

    for smi in list(smiles)[: int(max_scanned_molecules)]:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.AllocateBitInfoMap()
        _ = generator.GetFingerprint(mol, additionalOutput=ao)
        bit_info = ao.GetBitInfoMap()
        for bit in requested_bits - result.keys():
            if bit not in bit_info or not bit_info[bit]:
                continue
            atom_idx, rad = bit_info[bit][0]
            if int(rad) == 0:
                atom = mol.GetAtomWithIdx(int(atom_idx))
                env_smarts = atom.GetSmarts()
            else:
                bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, int(rad), int(atom_idx))
                atom_map: dict[int, int] = {}
                submol = Chem.PathToSubmol(mol, bonds, atomMap=atom_map)
                env_smarts = Chem.MolToSmarts(submol)
            result[int(bit)] = {
                "bit_id": int(bit),
                "representative_environment": env_smarts,
                "representative_SMILES": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
                "center_atom": int(atom_idx),
                "environment_radius": int(rad),
                "note": "representative only; hashed ECFP collisions possible",
            }
        if len(result) == len(requested_bits):
            break

    rows = []
    for bit in [int(x) for x in bit_ids]:
        rows.append(
            result.get(
                bit,
                {
                    "bit_id": bit,
                    "representative_environment": None,
                    "representative_SMILES": None,
                    "center_atom": None,
                    "environment_radius": None,
                    "note": "not found in scanned development subset",
                },
            )
        )
    return pd.DataFrame(rows)
