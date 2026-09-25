"""XGBoost QSAR classification with ECFP, feature selection, and Optuna."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import optuna
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from .hoa_tin_hoc import lay_scaffold, tao_ecfp


@dataclass
class KetQuaCV:
    """Store per-fold metrics and the best number of trees."""

    chi_so: pd.DataFrame
    so_cay_tot_nhat: list[int]


def tao_nhan_phan_lop(pic50: np.ndarray | pd.Series, nguong: float = 6.0) -> np.ndarray:
    """Set active = 1 when pIC50 meets the threshold; 6.0 corresponds to IC50 <= 1 µM."""
    return (np.asarray(pic50, dtype=float) >= float(nguong)).astype(np.int8)


def tinh_chi_so(y_that: np.ndarray, p_active: np.ndarray, nguong: float = 0.5) -> dict[str, float]:
    """Calculate classification and probabilistic-quality metrics."""
    y_that = np.asarray(y_that, dtype=int)
    p_active = np.clip(np.asarray(p_active, dtype=float), 1e-7, 1 - 1e-7)
    y_du_doan = (p_active >= nguong).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_that, y_du_doan, labels=[0, 1]).ravel()
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return {
        "AUROC": float(roc_auc_score(y_that, p_active)),
        "AUPRC": float(average_precision_score(y_that, p_active)),
        "LogLoss": float(log_loss(y_that, p_active, labels=[0, 1])),
        "Brier": float(brier_score_loss(y_that, p_active)),
        "Accuracy": float(accuracy_score(y_that, y_du_doan)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_that, y_du_doan)),
        "MCC": float(matthews_corrcoef(y_that, y_du_doan)),
        "F1": float(f1_score(y_that, y_du_doan, zero_division=0)),
        "Precision": float(precision_score(y_that, y_du_doan, zero_division=0)),
        "Sensitivity": float(sensitivity),
        "Specificity": float(specificity),
    }


def lay_sieu_tham_so(trial: optuna.Trial) -> dict:
    """Define a search space covering the fingerprint, feature count, and XGBoost."""
    return {
        "radius": trial.suggest_categorical("radius", [2, 3]),
        "n_bits": trial.suggest_categorical("n_bits", [1024, 2048]),
        "n_features": trial.suggest_categorical("n_features", [128, 256, 512, 1024]),
        "n_estimators": trial.suggest_int("n_estimators", 300, 2200, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.25, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.2, 20.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.55, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 30.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
    }


def tao_xgboost(
    tham_so: dict,
    seed: int,
    early_stopping_rounds: int | None = None,
) -> XGBClassifier:
    """Initialize XGBClassifier without class weights to keep probabilities interpretable."""
    bo_qua = {"radius", "n_bits", "n_features"}
    p = {k: v for k, v in tham_so.items() if k not in bo_qua}
    return XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
        eval_metric="logloss",
        early_stopping_rounds=early_stopping_rounds,
        **p,
    )


def xep_hang_feature_mi(x_train: np.ndarray, y_train: np.ndarray, seed: int) -> np.ndarray:
    """Rank ECFP bits by mutual information using only the training portion of a fold."""
    diem = mutual_info_classif(
        x_train,
        y_train,
        discrete_features=True,
        random_state=seed,
    )
    return np.argsort(-np.asarray(diem, dtype=float))


def chon_feature_tu_xep_hang(xep_hang: np.ndarray, n_features: int, n_bits: int) -> np.ndarray:
    """Select the top-k bits, capped automatically when the fingerprint has only 1,024 bits."""
    k = min(int(n_features), int(n_bits), len(xep_hang))
    return np.asarray(xep_hang[:k], dtype=int)


def tao_objective(
    smiles_train: pd.Series,
    y_train: np.ndarray,
    seed: int = 42,
) -> Callable[[optuna.Trial], float]:
    """Five-fold scaffold-CV objective that minimizes mean log loss.

    Fingerprints and feature rankings are cached by configuration/fold so that 100
    trials remain practical in Colab. Feature selection is always fitted only on
    the training fold.
    """
    smiles_train = pd.Series(smiles_train).reset_index(drop=True)
    y_train = np.asarray(y_train, dtype=int)
    groups = np.asarray([lay_scaffold(s) for s in smiles_train], dtype=object)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_indices = list(cv.split(np.zeros(len(y_train)), y_train, groups))

    bo_nho_fp: dict[tuple[int, int], np.ndarray] = {}
    bo_nho_xep_hang: dict[tuple[int, int, int], np.ndarray] = {}

    def objective(trial: optuna.Trial) -> float:
        tham_so = lay_sieu_tham_so(trial)
        khoa_fp = (int(tham_so["radius"]), int(tham_so["n_bits"]))
        if khoa_fp not in bo_nho_fp:
            bo_nho_fp[khoa_fp] = tao_ecfp(smiles_train, *khoa_fp)
        x = bo_nho_fp[khoa_fp]

        metrics = []
        best_iterations = []
        for fold, (idx_fit, idx_val) in enumerate(fold_indices, start=1):
            khoa_rank = (*khoa_fp, fold)
            if khoa_rank not in bo_nho_xep_hang:
                bo_nho_xep_hang[khoa_rank] = xep_hang_feature_mi(
                    x[idx_fit], y_train[idx_fit], seed + fold
                )
            selected = chon_feature_tu_xep_hang(
                bo_nho_xep_hang[khoa_rank], tham_so["n_features"], tham_so["n_bits"]
            )
            model = tao_xgboost(tham_so, seed + fold, early_stopping_rounds=80)
            model.fit(
                x[idx_fit][:, selected],
                y_train[idx_fit],
                eval_set=[(x[idx_val][:, selected], y_train[idx_val])],
                verbose=False,
            )
            p = model.predict_proba(x[idx_val][:, selected])[:, 1]
            metrics.append(tinh_chi_so(y_train[idx_val], p))
            best_iterations.append(int(getattr(model, "best_iteration", tham_so["n_estimators"] - 1)) + 1)

        bang = pd.DataFrame(metrics)
        for cot in ["AUROC", "AUPRC", "LogLoss", "Brier", "MCC", "BalancedAccuracy"]:
            trial.set_user_attr(f"{cot}_mean", float(bang[cot].mean()))
            trial.set_user_attr(f"{cot}_sd", float(bang[cot].std(ddof=1)))
        trial.set_user_attr("best_iterations", best_iterations)
        return float(bang["LogLoss"].mean())

    return objective


def danh_gia_cv(
    smiles_train: pd.Series,
    y_train: np.ndarray,
    tham_so: dict,
    seed: int = 42,
) -> KetQuaCV:
    """Re-evaluate the best configuration on the same five scaffold folds and report mean ± SD."""
    smiles_train = pd.Series(smiles_train).reset_index(drop=True)
    y_train = np.asarray(y_train, dtype=int)
    x = tao_ecfp(smiles_train, int(tham_so["radius"]), int(tham_so["n_bits"]))
    groups = np.asarray([lay_scaffold(s) for s in smiles_train], dtype=object)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

    rows = []
    best_iterations = []
    for fold, (idx_fit, idx_val) in enumerate(cv.split(x, y_train, groups), start=1):
        ranking = xep_hang_feature_mi(x[idx_fit], y_train[idx_fit], seed + fold)
        selected = chon_feature_tu_xep_hang(
            ranking, tham_so["n_features"], tham_so["n_bits"]
        )
        model = tao_xgboost(tham_so, seed + fold, early_stopping_rounds=80)
        model.fit(
            x[idx_fit][:, selected],
            y_train[idx_fit],
            eval_set=[(x[idx_val][:, selected], y_train[idx_val])],
            verbose=False,
        )
        p = model.predict_proba(x[idx_val][:, selected])[:, 1]
        rows.append({"fold": fold, "n_train": len(idx_fit), "n_valid": len(idx_val), **tinh_chi_so(y_train[idx_val], p)})
        best_iterations.append(int(getattr(model, "best_iteration", tham_so["n_estimators"] - 1)) + 1)

    return KetQuaCV(pd.DataFrame(rows), best_iterations)


def tom_tat_cv(chi_so_cv: pd.DataFrame) -> pd.DataFrame:
    """Summarize five-fold metrics as mean and standard deviation."""
    cac_cot = [c for c in chi_so_cv.columns if c not in {"fold", "n_train", "n_valid"}]
    return pd.DataFrame({"mean": chi_so_cv[cac_cot].mean(), "sd": chi_so_cv[cac_cot].std(ddof=1)})


def fit_feature_selector_cuoi(
    smiles_train: pd.Series,
    y_train: np.ndarray,
    radius: int,
    n_bits: int,
    n_features: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit feature selection on the full 80% development set after locking the configuration."""
    x = tao_ecfp(smiles_train, radius, n_bits)
    ranking = xep_hang_feature_mi(x, np.asarray(y_train, dtype=int), seed)
    selected = chon_feature_tu_xep_hang(ranking, n_features, n_bits)
    return x, selected


def du_doan_xac_suat_goi_mo_hinh(
    goi_mo_hinh: dict,
    smiles: list[str] | pd.Series,
) -> np.ndarray:
    """Predict active-class probabilities with a saved QSAR package."""
    kiem_tra_goi_mo_hinh_phan_lop(goi_mo_hinh)
    x = tao_ecfp(smiles, int(goi_mo_hinh["radius"]), int(goi_mo_hinh["n_bits"]))
    selected = np.asarray(goi_mo_hinh["selected_bits"], dtype=int)
    return goi_mo_hinh["model"].predict_proba(x[:, selected])[:, 1]


def kiem_tra_goi_mo_hinh_phan_lop(goi_mo_hinh: dict, target: str | None = None) -> None:
    """Reject legacy or regression QSAR checkpoints before running the GFlowNet."""
    if not isinstance(goi_mo_hinh, dict):
        raise TypeError("The QSAR package must be a dictionary created by the current notebook 01.")
    bat_buoc = {"model", "radius", "n_bits", "selected_bits", "task", "target"}
    thieu = sorted(bat_buoc - set(goi_mo_hinh))
    if thieu:
        raise ValueError(
            "The QSAR checkpoint is outdated or incomplete; missing fields: "
            + ", ".join(thieu)
            + ". Rerun 01_qsar_xgboost_optuna.ipynb before notebook 02."
        )
    if goi_mo_hinh.get("task") != "classification":
        raise ValueError(
            "The QSAR checkpoint is not a classifier. Rerun notebook 01 to "
            "replace the legacy regression model."
        )
    if target is not None and str(goi_mo_hinh.get("target")) != str(target):
        raise ValueError(
            f"Incorrect target in checkpoint: expected {target}, received {goi_mo_hinh.get('target')}."
        )
    if not hasattr(goi_mo_hinh["model"], "predict_proba"):
        raise TypeError("The QSAR model has no predict_proba method; XGBClassifier is required.")
    selected = np.asarray(goi_mo_hinh["selected_bits"], dtype=int)
    if selected.ndim != 1 or len(selected) == 0:
        raise ValueError("selected_bits in the QSAR checkpoint is empty or has an invalid format.")
    if selected.min() < 0 or selected.max() >= int(goi_mo_hinh["n_bits"]):
        raise ValueError("selected_bits contains indices outside the fingerprint range.")


# Alias retained so legacy notebooks do not fail on import; the return value is now the active probability.
du_doan_goi_mo_hinh = du_doan_xac_suat_goi_mo_hinh
