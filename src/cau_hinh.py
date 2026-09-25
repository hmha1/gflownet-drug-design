"""Shared project paths and training constants."""

from pathlib import Path

TEN_PROJECT = "gflownet-basic-github"
SEED = 42
NGUONG_ACTIVE_PIC50 = 6.0
TY_LE_DEVELOPMENT = 0.80
SO_FOLD_SCAFFOLD = 5


def lay_thu_muc_goc() -> Path:
    """Return the project directory, optionally overridden by an environment variable."""
    import os

    return Path(os.environ.get("GFN_PROJECT_ROOT", str(Path(__file__).resolve().parents[1])))


def tim_thu_muc_du_lieu_nguon() -> Path:
    """Return the bundled source CSV directory."""
    path = lay_thu_muc_goc() / "data" / "source"
    if not path.exists():
        raise FileNotFoundError(f"Source data directory not found: {path}")
    return path


def tao_cay_thu_muc() -> dict[str, Path]:
    """Create and return the project's standard output directories."""
    goc = lay_thu_muc_goc()
    thu_muc = {
        "goc": goc,
        "du_lieu": goc / "data" / "processed",
        "mo_hinh": goc / "models",
        "qsar": goc / "outputs" / "qsar",
        "gflownet": goc / "outputs" / "gflownet",
        "docking": goc / "outputs" / "docking",
        "hinh": goc / "outputs" / "figures",
    }
    for duong_dan in thu_muc.values():
        duong_dan.mkdir(parents=True, exist_ok=True)
    return thu_muc
