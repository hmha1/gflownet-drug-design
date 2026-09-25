from __future__ import annotations
from pathlib import Path
import os
import sys
PROJECT_ROOT = Path(os.environ.get("GFN_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from decimal import Decimal, ROUND_HALF_UP
import json
import shutil

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski
from rdkit.Chem.rdchem import Mol

SEED = 2026
PROBABILITY_THRESHOLD = 0.70
MAX_HBD = 5
MAX_HBA = 10

INPUT_CSV = PROJECT_ROOT / "outputs" / "gflownet" / "generated_fragment_candidates.csv"
DOCKING_DIR = PROJECT_ROOT / "outputs" / "docking"
PACKAGE_DIR = DOCKING_DIR / "Docking"
PDB_DIR = PACKAGE_DIR / "Input"
PDBQT_DIR = PACKAGE_DIR / "Ligand"
RESULTS_DIR = PACKAGE_DIR / "Results"

for directory in [DOCKING_DIR, PACKAGE_DIR, PDB_DIR, PDBQT_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Script 02_train_fragment_gflownet.py output not found: {INPUT_CSV}\n"
        "Run script 02_train_fragment_gflownet.py through the generated_fragment_candidates.csv export before continuing."
    )

candidates = pd.read_csv(INPUT_CSV)
print(f"Loaded {len(candidates):,} structures from script 02_train_fragment_gflownet.py.")
print("Columns:", list(candidates.columns))


REQUIRED_COLUMNS = ["SMILES", "p_BACE1", "p_ACHE"]
missing_column = [c for c in REQUIRED_COLUMNS if c not in candidates.columns]
if missing_column:
    raise KeyError(f"Missing required columns from script 02_train_fragment_gflownet.py: {missing_column}")

data = candidates.copy()
data["p_BACE1_raw"] = pd.to_numeric(data["p_BACE1"], errors="coerce")
data["p_ACHE_raw"] = pd.to_numeric(data["p_ACHE"], errors="coerce")

def calculate_properties(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return {"mol": None, "canonical_SMILES": None, "HBD": np.nan, "HBA": np.nan}
    return {
        "mol": mol,
        "canonical_SMILES": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
        "HBD": int(Lipinski.NumHDonors(mol)),
        "HBA": int(Lipinski.NumHAcceptors(mol)),
    }

properties = data["SMILES"].map(calculate_properties)
data["_mol"] = properties.map(lambda x: x["mol"])
data["canonical_SMILES"] = properties.map(lambda x: x["canonical_SMILES"])
data["HBD"] = properties.map(lambda x: x["HBD"])
data["HBA"] = properties.map(lambda x: x["HBA"])

invalid_mask = (
    data["_mol"].isna()
    | data["p_BACE1_raw"].isna()
    | data["p_ACHE_raw"].isna()
)
data.loc[invalid_mask].drop(columns=["_mol"]).to_csv(
    DOCKING_DIR / "unfilterable_rows.csv", index=False, encoding="utf-8-sig"
)
valid_rows = data.loc[~invalid_mask].copy()

print(f"Valid rows: {len(valid_rows):,}")
print(f"Invalid rows written separately: {int(invalid_mask.sum()):,}")



def round_half_up_2(value: float) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

valid_rows["p_BACE1"] = valid_rows["p_BACE1_raw"].map(round_half_up_2)
valid_rows["p_ACHE"] = valid_rows["p_ACHE_raw"].map(round_half_up_2)

mask_p = (valid_rows["p_BACE1"] >= PROBABILITY_THRESHOLD) & (valid_rows["p_ACHE"] >= PROBABILITY_THRESHOLD)
after_p = valid_rows.loc[mask_p].copy()
after_hbd = after_p.loc[after_p["HBD"] <= MAX_HBD].copy()
result = after_hbd.loc[after_hbd["HBA"] <= MAX_HBA].copy()

result["p_dual_min_rounded"] = result[["p_BACE1", "p_ACHE"]].min(axis=1)
result["p_dual_mean_rounded"] = result[["p_BACE1", "p_ACHE"]].mean(axis=1)
result = result.sort_values(
    ["p_dual_min_rounded", "p_dual_mean_rounded", "p_BACE1_raw", "p_ACHE_raw"],
    ascending=False,
).drop_duplicates("canonical_SMILES", keep="first").reset_index(drop=True)
result.insert(0, "ligand_id", [f"GFN_{i:06d}" for i in range(1, len(result) + 1)])

waterfall = pd.DataFrame(
    {
        "step": [
            "Valid data",
            "Both rounded probabilities >= 0.70",
            "HBD <= 5",
            "HBA <= 10",
            "Remove duplicate standardized SMILES",
        ],
        "remaining_compounds": [
            len(valid_rows), len(after_p), len(after_hbd),
            int((after_hbd["HBA"] <= MAX_HBA).sum()), len(result),
        ],
    }
)
waterfall.to_csv(DOCKING_DIR / "filtering_waterfall.csv", index=False, encoding="utf-8-sig")

if result.empty:
    print(waterfall)
    raise RuntimeError("No compound simultaneously satisfies p_BACE1/p_ACHE >= 0.70, HBD <= 5, and HBA <= 10.")

column_export = [
    "ligand_id", "canonical_SMILES", "p_BACE1", "p_ACHE",
    "p_BACE1_raw", "p_ACHE_raw", "p_dual_min_rounded",
    "p_dual_mean_rounded", "HBD", "HBA",
]
for col in candidates.columns:
    if col not in column_export and col not in {"SMILES", "p_BACE1", "p_ACHE", "HBD", "HBA"}:
        column_export.append(col)

export_table = result[column_export].rename(columns={"canonical_SMILES": "SMILES"})
FILE_CSV = DOCKING_DIR / "docking_candidates_p070_HBD5_HBA10.csv"
FILE_SMI = DOCKING_DIR / "docking_candidates_p070_HBD5_HBA10.smi"
export_table.to_csv(FILE_CSV, index=False, encoding="utf-8-sig")
with open(FILE_SMI, "w", encoding="utf-8") as f:
    for row in export_table.itertuples(index=False):
        f.write(f"{row.SMILES}\t{row.ligand_id}\n")

# Include the ID-to-SMILES mapping table in the downloadable ZIP archive.
export_table.to_csv(
    PACKAGE_DIR / "ligand_id_smiles_mapping.csv", index=False, encoding="utf-8-sig"
)
shutil.copy2(FILE_SMI, PACKAGE_DIR / "ligand_id_smiles_mapping.smi")

print(waterfall)
print(export_table.head(20))
print(f"Compounds meeting all criteria: {len(export_table):,} compounds")
print(f"CSV: {FILE_CSV}")
print(f"SMI: {FILE_SMI}")


print("Generate the filtering figure later with scripts/plot_results.py.")


# Remove only PDB files generated by a previous run to avoid docking stale ligands.
for old_pdb in PDB_DIR.glob("GFN_*.pdb"):
    old_pdb.unlink()

failed_conformers = []
successful_ligands = []

def make_3d_conformer(mol_2d: Mol, seed: int) -> tuple[Mol, str, int]:
    mol = Chem.AddHs(Chem.Mol(mol_2d))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useRandomCoords = True
    params.enforceChirality = True
    embed_status = AllChem.EmbedMolecule(mol, params)
    if embed_status != 0:
        raise RuntimeError(f"ETKDGv3 failed with code {embed_status}")

    if AllChem.MMFFHasAllMoleculeParams(mol):
        optimize_status = AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        force_field = "MMFF94"
    else:
        optimize_status = AllChem.UFFOptimizeMolecule(mol, maxIters=500)
        force_field = "UFF"
    return mol, force_field, int(optimize_status)

for i, row in result.iterrows():
    ligand_id = row["ligand_id"]
    pdb_path = PDB_DIR / f"{ligand_id}.pdb"
    try:
        mol3d, force_field, optimize_status = make_3d_conformer(row["_mol"], SEED + i)
        mol3d.SetProp("_Name", ligand_id)
        Chem.MolToPDBFile(mol3d, str(pdb_path))
        if not pdb_path.exists() or pdb_path.stat().st_size == 0:
            raise RuntimeError("PDB file is empty after writing")
        successful_ligands.append(
            {
                "ligand_id": ligand_id,
                "SMILES": row["canonical_SMILES"],
                "p_BACE1": float(row["p_BACE1"]),
                "p_ACHE": float(row["p_ACHE"]),
                "p_BACE1_raw": float(row["p_BACE1_raw"]),
                "p_ACHE_raw": float(row["p_ACHE_raw"]),
                "HBD": int(row["HBD"]),
                "HBA": int(row["HBA"]),
                "pdb_file": f"Input/{pdb_path.name}",
                "pdbqt_file": f"Ligand/{ligand_id}.pdbqt",
                "force_field": force_field,
                "optimize_status": optimize_status,
            }
        )
    except Exception as exc:
        failed_conformers.append({"ligand_id": ligand_id, "SMILES": row["canonical_SMILES"], "reason": str(exc)})

    if (i + 1) % 100 == 0 or (i + 1) == len(result):
        print(f"Processed 3D structures: {i + 1:,}/{len(result):,}")

pd.DataFrame(successful_ligands).to_csv(PACKAGE_DIR / "ligand_manifest.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(failed_conformers, columns=["ligand_id", "SMILES", "reason"]).to_csv(
    PACKAGE_DIR / "conformer_failures.csv", index=False, encoding="utf-8-sig"
)

print(f"PDB files created successfully: {len(successful_ligands):,}")
print(f"Failed conformers: {len(failed_conformers):,}")
if not successful_ligands:
    raise RuntimeError("No PDB files were created; inspect conformer_failures.csv.")



PREPARE_WRAPPER = r'''from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "Input"
OUTPUT_DIR = ROOT / "Ligand"
PREPARE_SCRIPT = ROOT / "prepare_ligand.py"

COMMON_PYTHONSH = [
    Path(r"C:\Program Files\MGLTools-1.5.7\pythonsh.exe"),
    Path(r"C:\Program Files (x86)\MGLTools-1.5.7\pythonsh.exe"),
    Path(r"C:\Program Files\MGLTools-1.5.6\pythonsh.exe"),
    Path(r"C:\Program Files (x86)\MGLTools-1.5.6\pythonsh.exe"),
    Path(r"C:\Program Files (x86)\The Scripps Research Institute\MGLTools 1.5.6\pythonsh.exe"),
]

def find_pythonsh(explicit: Optional[str]) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("MGLTOOLS_PYTHONSH"):
        candidates.append(Path(os.environ["MGLTOOLS_PYTHONSH"]))
    located = shutil.which("pythonsh.exe") or shutil.which("pythonsh")
    if located:
        candidates.append(Path(located))
    candidates.extend(COMMON_PYTHONSH)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "MGLTools pythonsh was not found. Run again with:\n"
        r'python prepare_ligands_windows.py --pythonsh "C:\path\to\pythonsh.exe"'
    )

def pdbqt_is_valid(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    text = path.read_text(encoding="utf-8", errors="ignore")
    return ("ATOM" in text or "HETATM" in text) and "TORSDOF" in text

def main() -> int:
    parser = argparse.ArgumentParser(description="Convert all Input/*.pdb files to Ligand/*.pdbqt with AutoDockTools.")
    parser.add_argument("--pythonsh", help="Path to the MGLTools/AutoDockTools pythonsh.exe")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing PDBQT files")
    args = parser.parse_args()

    if not PREPARE_SCRIPT.is_file():
        raise FileNotFoundError(f"Missing {PREPARE_SCRIPT}")
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Missing directory {INPUT_DIR}")
    pdb_files = sorted(INPUT_DIR.glob("*.pdb"))
    if not pdb_files:
        raise FileNotFoundError(f"No PDB files found in {INPUT_DIR}")

    pythonsh = find_pythonsh(args.pythonsh)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    ok_count = 0

    print(f"pythonsh: {pythonsh}")
    print(f"Input PDB files: {len(pdb_files)}")
    for index, pdb_file in enumerate(pdb_files, start=1):
        out_file = OUTPUT_DIR / f"{pdb_file.stem}.pdbqt"
        if out_file.exists() and not args.overwrite and pdbqt_is_valid(out_file):
            rows.append({"ligand": pdb_file.stem, "status": "skipped", "message": "A valid PDBQT file already exists"})
            ok_count += 1
            continue

        command = [
            str(pythonsh), str(PREPARE_SCRIPT),
            "-l", str(pdb_file), "-o", str(out_file), "-A", "hydrogens",
        ]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, errors="replace")
        valid = completed.returncode == 0 and pdbqt_is_valid(out_file)
        message = (completed.stderr or completed.stdout or "").strip().replace("\n", " | ")
        rows.append({"ligand": pdb_file.stem, "status": "ok" if valid else "failed", "message": message})
        ok_count += int(valid)
        if not valid and out_file.exists():
            out_file.unlink()
        print(f"[{index:>5}/{len(pdb_files)}] {pdb_file.name}: {'OK' if valid else 'FAILED'}")

    log_path = ROOT / "ligand_preparation_log.csv"
    with log_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ligand", "status", "message"])
        writer.writeheader()
        writer.writerows(rows)

    failed = len(pdb_files) - ok_count
    print(f"Completed: {ok_count}/{len(pdb_files)} valid PDBQT files. Log: {log_path}")
    return 0 if failed == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
'''

RUN_VINA_REQUIRED = r'''@echo off
setlocal
cd /d "%~dp0"

if not exist "vina.exe" (
  echo [ERROR] vina.exe was not found in %CD%
  exit /b 1
)
if not exist "config.txt" (
  echo [ERROR] config.txt was not found in %CD%
  exit /b 1
)
if not exist "Ligand\*.pdbqt" (
  echo [ERROR] No PDBQT ligands were found in Ligand
  exit /b 1
)
if not exist "Results" mkdir "Results"

for %%a in ("%~dp0Ligand\*.pdbqt") do (
  echo Docking %%~nxa
  "vina.exe" --ligand "%%~fa" --config "config.txt" --out "Results\%%~na_out.pdbqt" --log "Results\%%~na_log.txt"
  if errorlevel 1 echo [FAILED] %%~nxa
)

echo Completed. Results are stored in the Results directory.
pause
'''

README = r'''WINDOWS / VS CODE INSTRUCTIONS

1. Extract the complete package to:
   the extracted Docking directory

2. Ensure that the following files/directories exist:
   Docking\Input\*.pdb
   Docking\prepare_ligand.py
   Docking\prepare_ligands_windows.py

3. Install MGLTools/AutoDockTools. prepare_ligand.py is a Python 2 script and must
   be run with the MGLTools pythonsh, not directly with the Python 3 interpreter in VS Code.

4. Open the Docking directory in VS Code, open a terminal, and run:
   python prepare_ligands_windows.py

   If the script cannot locate pythonsh automatically:
   python prepare_ligands_windows.py --pythonsh "C:\path\to\MGLTools-1.5.6\pythonsh.exe"

   To regenerate existing PDBQT files:
   python prepare_ligands_windows.py --overwrite

5. Inspect Ligand\*.pdbqt and ligand_preparation_log.csv.

6. Place vina.exe and config.txt in the Docking directory, then run run_vina.bat.

The script writes the ZIP archive to outputs/docking in this project.
'''

(PACKAGE_DIR / "prepare_ligands_windows.py").write_text(PREPARE_WRAPPER, encoding="utf-8")
(PACKAGE_DIR / "run_vina.bat").write_text(RUN_VINA_REQUIRED, encoding="utf-8")
(PACKAGE_DIR / "README_DOCKING.txt").write_text(README, encoding="utf-8")

# prepare_ligand.py is expected in the project root. Copy it into the package when available.
prepare_source = PROJECT_ROOT / "third_party" / "prepare_ligand.py"
if prepare_source.exists():
    shutil.copy2(prepare_source, PACKAGE_DIR / "prepare_ligand.py")
    print("Included prepare_ligand.py in the package.")
else:
    print(f"WARNING: missing {prepare_source}. Copy prepare_ligand.py into the Docking directory after extraction.")

summary = {
    "input_rows": int(len(candidates)),
    "valid_rows": int(len(valid_rows)),
    "probability_rule": "ROUND_HALF_UP(2); p_BACE1 >= 0.70 AND p_ACHE >= 0.70",
    "property_rules": "HBD <= 5 AND HBA <= 10",
    "selected_unique_compounds": int(len(result)),
    "pdb_written": int(len(successful_ligands)),
    "conformer_failures": int(len(failed_conformers)),
}
(PACKAGE_DIR / "export_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)

# Create the archive outside the Docking directory so the ZIP does not include itself.
ZIP_BASE = DOCKING_DIR / "Docking_p070_HBD5_HBA10"
ZIP_FILE = Path(shutil.make_archive(str(ZIP_BASE), "zip", root_dir=PACKAGE_DIR))
print(json.dumps(summary, ensure_ascii=False, indent=2))
print(f"ZIP ready for download: {ZIP_FILE}")
