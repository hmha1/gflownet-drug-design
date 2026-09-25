from __future__ import annotations
from pathlib import Path
import os
import sys
PROJECT_ROOT = Path(os.environ.get("GFN_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import (
    ACTIVE_PIC50_THRESHOLD,
    SEED,
    DEVELOPMENT_FRACTION,
    create_project_dirs,
    get_source_data_dir,
)
from src.chemistry import stratified_scaffold_split, merge_duplicate_chemicals

directories = create_project_dirs()
source_dir = get_source_data_dir()

source_files = {
    "BACE1": [
        source_dir / "BACE1" / "BACE1_train_before_2022.csv",
        source_dir / "BACE1" / "BACE1_test_2022_onward.csv",
    ],
    "ACHE": [
        source_dir / "ACHE" / "ACHE_train_before_2022.csv",
        source_dir / "ACHE" / "ACHE_test_2022_onward.csv",
    ],
}

print(f"Source data: {source_dir}")
for target, all_file in source_files.items():
    for file in all_file:
        if not file.exists():
            raise FileNotFoundError(f"Missing source file for {target}: {file}")
        print(f"  {target}: {file.name}")


def write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write through a temporary file to avoid incomplete CSV output."""
    file_temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(file_temporary, index=False, encoding="utf-8-sig")
    file_temporary.replace(path)


summary = []
merged_by_target = {}
split_by_target = {}

for target, all_file in source_files.items():
    all_frame = []
    for file in all_file:
        frame = pd.read_csv(file, encoding="utf-8-sig")
        required_columns = {"canonical_SMILES", "pIC50"}
        missing_columns = required_columns - set(frame.columns)
        if missing_columns:
            raise ValueError(f"{file.name} is missing columns: {sorted(missing_columns)}")
        frame["Source File"] = file.name
        all_frame.append(frame)

    combined_data = pd.concat(all_frame, ignore_index=True, sort=False)
    merged_data = merge_duplicate_chemicals(combined_data)
    merged_data["target"] = target
    merged_data["active"] = (merged_data["pIC50"] >= ACTIVE_PIC50_THRESHOLD).astype("int8")

    idx_dev, idx_test, scaffold = stratified_scaffold_split(
        merged_data["canonical_SMILES"],
        merged_data["active"],
        train_fraction=DEVELOPMENT_FRACTION,
        seed=SEED,
    )
    split_data = merged_data.copy()
    split_data["scaffold"] = scaffold
    split_data["split"] = "test_scaffold_20"
    split_data.loc[idx_dev, "split"] = "development_80"

    dev = split_data.loc[idx_dev].reset_index(drop=True)
    test = split_data.loc[idx_test].reset_index(drop=True)
    scaffold_chung = set(dev["scaffold"]) & set(test["scaffold"])

    assert len(dev) + len(test) == len(split_data)
    assert set(dev["active"].unique()) == {0, 1}
    assert set(test["active"].unique()) == {0, 1}
    assert not scaffold_chung

    write_csv_atomic(merged_data, directories["data"] / f"{target}_merged.csv")
    write_csv_atomic(split_data, directories["data"] / f"{target}_scaffold_split.csv")
    write_csv_atomic(dev, directories["data"] / f"{target}_development_80.csv")
    write_csv_atomic(test, directories["data"] / f"{target}_test_scaffold_20.csv")

    merged_by_target[target] = merged_data
    split_by_target[target] = split_data
    summary.append({
        "target": target,
        "raw_records": len(combined_data),
        "unique_structures": len(merged_data),
        "development_n": len(dev),
        "holdout_n": len(test),
        "development_fraction": len(dev) / len(merged_data),
        "active_fraction_all": merged_data["active"].mean(),
        "active_fraction_dev": dev["active"].mean(),
        "active_fraction_holdout": test["active"].mean(),
        "scaffolds_all": split_data["scaffold"].nunique(),
        "scaffolds_dev": dev["scaffold"].nunique(),
        "scaffolds_holdout": test["scaffold"].nunique(),
        "scaffold_overlap": len(scaffold_chung),
    })

summary_table = pd.DataFrame(summary)
write_csv_atomic(summary_table, directories["data"] / "merge_split_summary.csv")
print(summary_table.round(4))


for target, frame in split_by_target.items():
    split_file = directories["data"] / f"{target}_scaffold_split.csv"
    loaded_data = pd.read_csv(split_file, encoding="utf-8-sig")
    dev = loaded_data[loaded_data["split"] == "development_80"]
    test = loaded_data[loaded_data["split"] == "test_scaffold_20"]

    assert len(loaded_data) == len(frame)
    assert loaded_data["canonical_SMILES"].notna().all()
    assert loaded_data["pIC50"].notna().all()
    assert not loaded_data["canonical_SMILES"].duplicated().any()
    assert set(loaded_data["active"].unique()) == {0, 1}
    assert not (set(dev["scaffold"]) & set(test["scaffold"]))

    print(
        f"{target}: total={len(loaded_data):,}; "
        f"development={len(dev):,}; holdout={len(test):,}; scaffold overlap=0"
    )

print("\nCOMPLETED: merged and split the data, then re-read and verified all CSV files.")
print("Next, run scripts/01_train_qsar.py. Generate figures later with scripts/plot_results.py.")
