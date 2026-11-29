"""Shared project paths and training constants."""

from pathlib import Path

PROJECT_NAME = "gflownet-drug-design"
SEED = 42
ACTIVE_PIC50_THRESHOLD = 6.0
DEVELOPMENT_FRACTION = 0.80
SCAFFOLD_FOLDS = 5


def get_project_root() -> Path:
    """Return the project directory, optionally overridden by an environment variable."""
    import os

    return Path(os.environ.get("GFN_PROJECT_ROOT", str(Path(__file__).resolve().parents[1])))


def get_source_data_dir() -> Path:
    """Return the directory containing the two merged target datasets."""
    path = get_project_root() / "data"
    if not path.exists():
        raise FileNotFoundError(f"Merged data directory not found: {path}")
    return path


def create_project_dirs() -> dict[str, Path]:
    """Create and return the project's standard output directories."""
    root = get_project_root()
    directories = {
        "root": root,
        "data": root / "data" / "processed",
        "models": root / "models",
        "qsar": root / "outputs" / "qsar",
        "gflownet": root / "outputs" / "gflownet",
        "docking": root / "outputs" / "docking",
        "figures": root / "outputs" / "figures",
    }
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories
