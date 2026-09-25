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


def dat_seed(seed: int = 42) -> None:
    """Set deterministic seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def chuan_hoa_smiles(smiles: str) -> str | None:
    """Standardize a SMILES string with RDKit; return None if it is invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def gop_trung_lap_hoa_chat(df: pd.DataFrame) -> pd.DataFrame:
    """Merge duplicate structures and calculate the weighted mean pIC50."""
    du_lieu = df.copy()
    du_lieu["canonical_SMILES"] = du_lieu["canonical_SMILES"].map(chuan_hoa_smiles)
    du_lieu["pIC50"] = pd.to_numeric(du_lieu["pIC50"], errors="coerce")
    if "n_measurements" not in du_lieu.columns:
        du_lieu["n_measurements"] = 1
    du_lieu["n_measurements"] = pd.to_numeric(
        du_lieu["n_measurements"], errors="coerce"
    ).fillna(1).clip(lower=1)
    du_lieu = du_lieu.dropna(subset=["canonical_SMILES", "pIC50"]).reset_index(drop=True)

    def gop_mot_nhom(nhom: pd.DataFrame) -> pd.Series:
        trong_so = nhom["n_measurements"].to_numpy(dtype=float)
        pic50 = nhom["pIC50"].to_numpy(dtype=float)
        ket_qua = {
            "canonical_SMILES": nhom.name,
            "pIC50": float(np.average(pic50, weights=trong_so)),
            "n_measurements": int(trong_so.sum()),
            "so_ban_ghi_gop": int(len(nhom)),
        }
        for cot, ham in [
            ("First Document Year", "min"),
            ("Last Document Year", "max"),
        ]:
            if cot in nhom.columns:
                gia_tri = pd.to_numeric(nhom[cot], errors="coerce")
                ket_qua[cot] = getattr(gia_tri, ham)()
        for cot in [
            "Molecule ChEMBL ID(s)",
            "Target ChEMBL ID(s)",
            "Target Name(s)",
            "Assay Organism",
            "Source File",
        ]:
            if cot in nhom.columns:
                cac_gia_tri = sorted(
                    {
                        x.strip()
                        for gia_tri in nhom[cot].dropna().astype(str)
                        for x in gia_tri.split(";")
                        if x.strip()
                    }
                )
                ket_qua[cot] = ";".join(cac_gia_tri)
        return pd.Series(ket_qua)

    ket_qua = (
        du_lieu.groupby("canonical_SMILES", sort=False, group_keys=False)
        .apply(gop_mot_nhom, include_groups=False)
        .reset_index(drop=True)
    )
    return ket_qua.sort_values("canonical_SMILES").reset_index(drop=True)


def lay_scaffold(smiles: str) -> str:
    """Return the Bemis–Murcko scaffold; assign each acyclic structure to its own group."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "KHONG_HOP_LE"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaffold if scaffold else f"MACH_HO::{Chem.MolToSmiles(mol, canonical=True)}"


def chia_scaffold(
    smiles: list[str] | pd.Series,
    ty_le_train: float = 0.8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Create a label-agnostic 80:20 scaffold split; retained for backward compatibility."""
    scaffold = [lay_scaffold(s) for s in smiles]
    nhom: dict[str, list[int]] = defaultdict(list)
    for chi_so, ten_scaffold in enumerate(scaffold):
        nhom[ten_scaffold].append(chi_so)

    bo_sinh_so = random.Random(seed)
    cac_nhom = list(nhom.values())
    bo_sinh_so.shuffle(cac_nhom)
    cac_nhom.sort(key=len, reverse=True)

    muc_tieu_train = int(round(len(scaffold) * ty_le_train))
    train: list[int] = []
    test: list[int] = []
    for mot_nhom in cac_nhom:
        sai_so_hien_tai = abs(len(train) - muc_tieu_train)
        sai_so_neu_them = abs(len(train) + len(mot_nhom) - muc_tieu_train)
        if not train or sai_so_neu_them <= sai_so_hien_tai:
            train.extend(mot_nhom)
        else:
            test.extend(mot_nhom)

    if not test and train:
        scaffold_cuoi = scaffold[train[-1]]
        chuyen = [i for i in train if scaffold[i] == scaffold_cuoi]
        train = [i for i in train if scaffold[i] != scaffold_cuoi]
        test.extend(chuyen)
    return np.array(sorted(train)), np.array(sorted(test)), scaffold


def chia_scaffold_phan_lop(
    smiles: list[str] | pd.Series,
    y: np.ndarray | pd.Series,
    ty_le_train: float = 0.8,
    seed: int = 42,
    so_ung_vien: int = 512,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Create an 80:20 scaffold split while preserving the original active/inactive ratio.

    The function evaluates multiple scaffold-level GroupShuffleSplit candidates and
    selects the split with the smallest deviation in test-set size and prevalence.
    No scaffold appears in both the development and test sets.
    """
    y = np.asarray(y, dtype=int)
    scaffold = [lay_scaffold(s) for s in smiles]
    if len(np.unique(y)) != 2:
        raise ValueError("The classification task must contain exactly the two classes 0 and 1.")

    muc_tieu_test = 1.0 - float(ty_le_train)
    prevalence = float(y.mean())
    splitter = GroupShuffleSplit(
        n_splits=so_ung_vien,
        test_size=muc_tieu_test,
        random_state=seed,
    )

    tot_nhat = None
    diem_tot_nhat = float("inf")
    x_gia = np.zeros((len(y), 1), dtype=np.uint8)
    for train_idx, test_idx in splitter.split(x_gia, y, groups=scaffold):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            continue
        sai_so_kich_thuoc = abs(len(test_idx) / len(y) - muc_tieu_test)
        sai_so_prevalence = abs(float(y[test_idx].mean()) - prevalence)
        # Give prevalence slightly more weight because QSAR probabilities are used as rewards.
        diem = sai_so_kich_thuoc + 0.75 * sai_so_prevalence
        if diem < diem_tot_nhat:
            diem_tot_nhat = diem
            tot_nhat = (train_idx, test_idx)

    if tot_nhat is None:
        raise RuntimeError("Could not find an 80:20 scaffold split containing both classes.")

    train_idx, test_idx = tot_nhat
    return np.sort(train_idx), np.sort(test_idx), scaffold


def tao_ecfp(
    smiles: list[str] | pd.Series,
    radius: int,
    n_bits: int,
) -> np.ndarray:
    """Create a binary ECFP matrix for a list of SMILES strings."""
    bo_tao = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=True
    )
    ma_tran = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at position {i}: {smi}")
        fp = bo_tao.GetFingerprint(mol)
        DataStructs.ConvertToNumpyArray(fp, ma_tran[i])
    return ma_tran


def tinh_thuoc_tinh(smiles: str) -> dict[str, float] | None:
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


def dem_nguyen_to(smiles: str) -> dict[str, int]:
    """Count atoms by element symbol to audit the generated library's chemical composition."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    ket_qua: dict[str, int] = {}
    for atom in mol.GetAtoms():
        ky_hieu = atom.GetSymbol()
        ket_qua[ky_hieu] = ket_qua.get(ky_hieu, 0) + 1
    return ket_qua


def tanimoto(smiles_a: str, smiles_b: str, radius: int = 2, n_bits: int = 2048) -> float:
    """Calculate the Tanimoto similarity between two molecules."""
    bo_tao = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return 0.0
    return float(
        DataStructs.TanimotoSimilarity(
            bo_tao.GetFingerprint(mol_a), bo_tao.GetFingerprint(mol_b)
        )
    )


def gan_nhan_ecfp_bit_dai_dien(
    smiles: list[str] | pd.Series,
    bit_ids: list[int] | np.ndarray,
    radius: int,
    n_bits: int,
    toi_da_phan_tu_quet: int = 1500,
) -> pd.DataFrame:
    """Find one representative atomic environment for each ECFP bit.

    ECFP is a hashed fingerprint, so one bit may represent multiple environments
    (a collision). This function stores only *one representative example* for SHAP
    interpretation and does not imply a one-to-one mapping.
    """
    bit_can_tim = {int(x) for x in bit_ids}
    ket_qua: dict[int, dict] = {}
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=int(radius),
        fpSize=int(n_bits),
        includeChirality=True,
    )

    for smi in list(smiles)[: int(toi_da_phan_tu_quet)]:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.AllocateBitInfoMap()
        _ = generator.GetFingerprint(mol, additionalOutput=ao)
        bit_info = ao.GetBitInfoMap()
        for bit in bit_can_tim - ket_qua.keys():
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
            ket_qua[int(bit)] = {
                "bit_id": int(bit),
                "representative_environment": env_smarts,
                "representative_SMILES": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
                "center_atom": int(atom_idx),
                "environment_radius": int(rad),
                "note": "representative only; hashed ECFP collisions possible",
            }
        if len(ket_qua) == len(bit_can_tim):
            break

    rows = []
    for bit in [int(x) for x in bit_ids]:
        rows.append(
            ket_qua.get(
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
