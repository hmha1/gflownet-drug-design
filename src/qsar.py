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

from .chemistry import get_scaffold, make_ecfp


@dataclass
class CVResult:
    """Store per-fold metrics and the best number of trees."""

    metrics: pd.DataFrame
    best_tree_count: list[int]


def make_activity_labels(pic50: np.ndarray | pd.Series, threshold: float = 6.0) -> np.ndarray:
    """Set active = 1 when pIC50 meets the threshold; 6.0 corresponds to IC50 <= 1 µM."""
    return (np.asarray(pic50, dtype=float) >= float(threshold)).astype(np.int8)


def calculate_metrics(y_true: np.ndarray, p_active: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Calculate classification and probabilistic-quality metrics."""
    y_true = np.asarray(y_true, dtype=int)
    p_active = np.clip(np.asarray(p_active, dtype=float), 1e-7, 1 - 1e-7)
    y_data_predict = (p_active >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_data_predict, labels=[0, 1]).ravel()
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return {
        "AUROC": float(roc_auc_score(y_true, p_active)),
        "AUPRC": float(average_precision_score(y_true, p_active)),
        "LogLoss": float(log_loss(y_true, p_active, labels=[0, 1])),
        "Brier": float(brier_score_loss(y_true, p_active)),
        "Accuracy": float(accuracy_score(y_true, y_data_predict)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_true, y_data_predict)),
        "MCC": float(matthews_corrcoef(y_true, y_data_predict)),
        "F1": float(f1_score(y_true, y_data_predict, zero_division=0)),
        "Precision": float(precision_score(y_true, y_data_predict, zero_division=0)),
        "Sensitivity": float(sensitivity),
        "Specificity": float(specificity),
    }


def get_hyperparameters(trial: optuna.Trial) -> dict:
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


def build_xgboost(
    parameter_count: dict,
    seed: int,
    early_stopping_rounds: int | None = None,
) -> XGBClassifier:
    """Initialize XGBClassifier without class weights to keep probabilities interpretable."""
    excluded_params = {"radius", "n_bits", "n_features"}
    p = {k: v for k, v in parameter_count.items() if k not in excluded_params}
    return XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
        eval_metric="logloss",
        early_stopping_rounds=early_stopping_rounds,
        **p,
    )


def rank_features_by_mi(x_train: np.ndarray, y_train: np.ndarray, seed: int) -> np.ndarray:
    """Rank ECFP bits by mutual information using only the training portion of a fold."""
    score = mutual_info_classif(
        x_train,
        y_train,
        discrete_features=True,
        random_state=seed,
    )
    return np.argsort(-np.asarray(score, dtype=float))


def select_ranked_features(ranking: np.ndarray, n_features: int, n_bits: int) -> np.ndarray:
    """Select the top-k bits, capped automatically when the fingerprint has only 1,024 bits."""
    k = min(int(n_features), int(n_bits), len(ranking))
    return np.asarray(ranking[:k], dtype=int)


def make_objective(
    smiles_train: pd.Series,
    y_train: np.ndarray,
    seed: int = 42,
) -> Callable[[optuna.Trial], float]:
    """Five-fold scaffold-CV objective that minimizes mean log loss.

    Fingerprints and feature rankings are cached by configuration/fold so that 100
    trials remain practical in a local environment. Feature selection is always fitted only on
    the training fold.
    """
    smiles_train = pd.Series(smiles_train).reset_index(drop=True)
    y_train = np.asarray(y_train, dtype=int)
    groups = np.asarray([get_scaffold(s) for s in smiles_train], dtype=object)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_indices = list(cv.split(np.zeros(len(y_train)), y_train, groups))

    fingerprint_cache: dict[tuple[int, int], np.ndarray] = {}
    ranking_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def objective(trial: optuna.Trial) -> float:
        parameter_count = get_hyperparameters(trial)
        key_fp = (int(parameter_count["radius"]), int(parameter_count["n_bits"]))
        if key_fp not in fingerprint_cache:
            fingerprint_cache[key_fp] = make_ecfp(smiles_train, *key_fp)
        x = fingerprint_cache[key_fp]

        metrics = []
        best_iterations = []
        for fold, (idx_fit, idx_val) in enumerate(fold_indices, start=1):
            key_rank = (*key_fp, fold)
            if key_rank not in ranking_cache:
                ranking_cache[key_rank] = rank_features_by_mi(
                    x[idx_fit], y_train[idx_fit], seed + fold
                )
            selected = select_ranked_features(
                ranking_cache[key_rank], parameter_count["n_features"], parameter_count["n_bits"]
            )
            model = build_xgboost(parameter_count, seed + fold, early_stopping_rounds=80)
            model.fit(
                x[idx_fit][:, selected],
                y_train[idx_fit],
                eval_set=[(x[idx_val][:, selected], y_train[idx_val])],
                verbose=False,
            )
            p = model.predict_proba(x[idx_val][:, selected])[:, 1]
            metrics.append(calculate_metrics(y_train[idx_val], p))
            best_iterations.append(int(getattr(model, "best_iteration", parameter_count["n_estimators"] - 1)) + 1)

        frame = pd.DataFrame(metrics)
        for column in ["AUROC", "AUPRC", "LogLoss", "Brier", "MCC", "BalancedAccuracy"]:
            trial.set_user_attr(f"{column}_mean", float(frame[column].mean()))
            trial.set_user_attr(f"{column}_sd", float(frame[column].std(ddof=1)))
        trial.set_user_attr("best_iterations", best_iterations)
        return float(frame["LogLoss"].mean())

    return objective


def evaluate_cv(
    smiles_train: pd.Series,
    y_train: np.ndarray,
    parameter_count: dict,
    seed: int = 42,
) -> CVResult:
    """Re-evaluate the best configuration on the same five scaffold folds and report mean ± SD."""
    smiles_train = pd.Series(smiles_train).reset_index(drop=True)
    y_train = np.asarray(y_train, dtype=int)
    x = make_ecfp(smiles_train, int(parameter_count["radius"]), int(parameter_count["n_bits"]))
    groups = np.asarray([get_scaffold(s) for s in smiles_train], dtype=object)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

    rows = []
    best_iterations = []
    for fold, (idx_fit, idx_val) in enumerate(cv.split(x, y_train, groups), start=1):
        ranking = rank_features_by_mi(x[idx_fit], y_train[idx_fit], seed + fold)
        selected = select_ranked_features(
            ranking, parameter_count["n_features"], parameter_count["n_bits"]
        )
        model = build_xgboost(parameter_count, seed + fold, early_stopping_rounds=80)
        model.fit(
            x[idx_fit][:, selected],
            y_train[idx_fit],
            eval_set=[(x[idx_val][:, selected], y_train[idx_val])],
            verbose=False,
        )
        p = model.predict_proba(x[idx_val][:, selected])[:, 1]
        rows.append({"fold": fold, "n_train": len(idx_fit), "n_valid": len(idx_val), **calculate_metrics(y_train[idx_val], p)})
        best_iterations.append(int(getattr(model, "best_iteration", parameter_count["n_estimators"] - 1)) + 1)

    return CVResult(pd.DataFrame(rows), best_iterations)


def summarize_cv(metric_count_cv: pd.DataFrame) -> pd.DataFrame:
    """Summarize five-fold metrics as mean and standard deviation."""
    all_column = [c for c in metric_count_cv.columns if c not in {"fold", "n_train", "n_valid"}]
    return pd.DataFrame({"mean": metric_count_cv[all_column].mean(), "sd": metric_count_cv[all_column].std(ddof=1)})


def fit_final_feature_selector(
    smiles_train: pd.Series,
    y_train: np.ndarray,
    radius: int,
    n_bits: int,
    n_features: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit feature selection on the full 80% development set after locking the configuration."""
    x = make_ecfp(smiles_train, radius, n_bits)
    ranking = rank_features_by_mi(x, np.asarray(y_train, dtype=int), seed)
    selected = select_ranked_features(ranking, n_features, n_bits)
    return x, selected


def predict_model_proba(
    model_bundle: dict,
    smiles: list[str] | pd.Series,
) -> np.ndarray:
    """Predict active-class probabilities with a saved QSAR package."""
    validate_classifier_bundle(model_bundle)
    x = make_ecfp(smiles, int(model_bundle["radius"]), int(model_bundle["n_bits"]))
    selected = np.asarray(model_bundle["selected_bits"], dtype=int)
    return model_bundle["model"].predict_proba(x[:, selected])[:, 1]


def validate_classifier_bundle(model_bundle: dict, target: str | None = None) -> None:
    """Reject legacy or regression QSAR checkpoints before running the GFlowNet."""
    if not isinstance(model_bundle, dict):
        raise TypeError("The QSAR package must be a dictionary created by the current script 01_train_qsar.py.")
    start_step = {"model", "radius", "n_bits", "selected_bits", "task", "target"}
    missing = sorted(start_step - set(model_bundle))
    if missing:
        raise ValueError(
            "The QSAR checkpoint is outdated or incomplete; missing fields: "
            + ", ".join(missing)
            + ". Rerun scripts/01_train_qsar.py before script 02_train_fragment_gflownet.py."
        )
    if model_bundle.get("task") != "classification":
        raise ValueError(
            "The QSAR checkpoint is not a classifier. Rerun script 01_train_qsar.py to "
            "replace the legacy regression model."
        )
    if target is not None and str(model_bundle.get("target")) != str(target):
        raise ValueError(
            f"Incorrect target in checkpoint: expected {target}, received {model_bundle.get('target')}."
        )
    if not hasattr(model_bundle["model"], "predict_proba"):
        raise TypeError("The QSAR model has no predict_proba method; XGBClassifier is required.")
    selected = np.asarray(model_bundle["selected_bits"], dtype=int)
    if selected.ndim != 1 or len(selected) == 0:
        raise ValueError("selected_bits in the QSAR checkpoint is empty or has an invalid format.")
    if selected.min() < 0 or selected.max() >= int(model_bundle["n_bits"]):
        raise ValueError("selected_bits contains indices outside the fingerprint range.")


# Alias retained so legacy imports remain usable; the return value is now the active probability.
predict_model_bundle = predict_model_proba
