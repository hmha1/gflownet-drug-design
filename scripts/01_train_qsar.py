from __future__ import annotations
from pathlib import Path
import os
import sys
PROJECT_ROOT = Path(os.environ.get("GFN_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import warnings

import joblib
import numpy as np
import optuna
import pandas as pd
import shap
from optuna.trial import TrialState

from src.config import ACTIVE_PIC50_THRESHOLD, SEED, create_project_dirs
from src.chemistry import map_representative_ecfp_bits
from src.qsar import (
    evaluate_cv,
    predict_model_proba,
    fit_final_feature_selector,
    validate_classifier_bundle,
    make_objective,
    build_xgboost,
    calculate_metrics,
    summarize_cv,
)

warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.INFO)

COUNT_TRIAL = 100
SHAP_SAMPLE = 1000
directories = create_project_dirs()
print(f"Cutoff active: pIC50 >= {ACTIVE_PIC50_THRESHOLD}")
print(f"Optuna: {COUNT_TRIAL} trial/target; outer report: 5-fold scaffold CV")


def train_one_target(target: str):
    print("=" * 90)
    print(f"START {target}")
    split_file = directories["data"] / f"{target}_scaffold_split.csv"
    if not split_file.exists():
        raise FileNotFoundError(f"Missing {split_file.name}; run script 00_prepare_data.py first.")
    data = pd.read_csv(split_file, encoding="utf-8-sig")
    required_columns = {"canonical_SMILES", "pIC50", "active", "scaffold", "split"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"{split_file.name} is missing columns: {sorted(missing_columns)}. Rerun script 00_prepare_data.py.")

    dev = data[data["split"] == "development_80"].reset_index(drop=True)
    test = data[data["split"] == "test_scaffold_20"].reset_index(drop=True)
    if len(dev) + len(test) != len(data):
        raise ValueError("The split column contains unexpected values; rerun script 00_prepare_data.py.")

    assert not (set(dev["scaffold"]) & set(test["scaffold"]))
    assert set(dev["active"].unique()) == {0, 1}
    assert set(test["active"].unique()) == {0, 1}
    print(f"Development: {len(dev):,} ({len(dev)/len(data):.1%}), active={dev.active.mean():.1%}")
    print(f"Holdout:     {len(test):,} ({len(test)/len(data):.1%}), active={test.active.mean():.1%}")
    print(f"Scaffold overlap = {len(set(dev.scaffold) & set(test.scaffold))}")

    db = directories["qsar"] / f"optuna_classification_{target}.db"
    study = optuna.create_study(
        study_name=f"xgb_cls_scaffold_v2_{target}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True),
        storage=f"sqlite:///{db}",
        load_if_exists=True,
    )
    done = sum(t.state == TrialState.COMPLETE for t in study.trials)
    remaining = max(0, COUNT_TRIAL - done)
    print(f"Optuna already has {done} completed trials; running {remaining}.")
    if remaining:
        study.optimize(
            make_objective(dev["canonical_SMILES"], dev["active"].to_numpy(), seed=SEED),
            n_trials=remaining,
            gc_after_trial=True,
            show_progress_bar=True,
        )

    trials_df = study.trials_dataframe()
    trials_df.to_csv(
        directories["qsar"] / f"optuna_trials_{target}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    best = dict(study.best_trial.params)
    print("Best params:")
    print(json.dumps(best, ensure_ascii=False, indent=2))

    # Report five-fold mean ± SD using scaffold groups in the 80% development set.
    result_cv = evaluate_cv(dev["canonical_SMILES"], dev["active"].to_numpy(), best, seed=SEED)
    cv_summary = summarize_cv(result_cv.metrics)
    result_cv.metrics.to_csv(
        directories["qsar"] / f"cv_folds_{target}.csv", index=False, encoding="utf-8-sig"
    )
    cv_summary.to_csv(directories["qsar"] / f"cv_summary_{target}.csv", encoding="utf-8-sig")
    print("\n5-fold scaffold CV (mean ± SD):")
    for metric, row in cv_summary.iterrows():
        print(f"  {metric:18s} {row['mean']:.4f} ± {row['sd']:.4f}")

    # Fix the number of trees at the median across early-stopping folds, then refit the full 80% development set.
    final_params = dict(best)
    final_params["n_estimators"] = int(max(50, round(float(np.median(result_cv.best_tree_count)))))
    x_dev, selected = fit_final_feature_selector(
        dev["canonical_SMILES"],
        dev["active"].to_numpy(),
        radius=int(final_params["radius"]),
        n_bits=int(final_params["n_bits"]),
        n_features=int(final_params["n_features"]),
        seed=SEED,
    )
    model = build_xgboost(final_params, SEED, early_stopping_rounds=None)
    model.fit(x_dev[:, selected], dev["active"].to_numpy(), verbose=False)

    package = {
        "model": model,
        "target": target,
        "task": "classification",
        "active_cutoff_pIC50": float(ACTIVE_PIC50_THRESHOLD),
        "radius": int(final_params["radius"]),
        "n_bits": int(final_params["n_bits"]),
        "n_features": int(len(selected)),
        "selected_bits": selected.astype(int),
        "best_params": final_params,
        "training_scope": "development_80_scaffold_only",
        "feature_selection": "mutual_information_fit_on_training_only",
        "optuna_objective": "mean_5fold_scaffold_logloss",
    }
    validate_classifier_bundle(package, target)
    model_path = directories["models"] / f"qsar_{target}.joblib"
    model_tmp = model_path.with_suffix(".joblib.tmp")
    joblib.dump(package, model_tmp)
    model_tmp.replace(model_path)
    pd.DataFrame({"selected_bit": selected}).to_csv(
        directories["qsar"] / f"selected_bits_{target}.csv", index=False
    )

    # Access the 20% scaffold holdout only at this stage.
    p_test = predict_model_proba(package, test["canonical_SMILES"])
    holdout_metrics = calculate_metrics(test["active"].to_numpy(), p_test)
    with open(directories["qsar"] / f"holdout_metrics_{target}.json", "w", encoding="utf-8") as f:
        json.dump(holdout_metrics, f, ensure_ascii=False, indent=2)
    pred = test[["canonical_SMILES", "pIC50", "active", "scaffold"]].copy()
    pred["p_active"] = p_test
    pred.to_csv(
        directories["qsar"] / f"holdout_predictions_{target}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("\n20% scaffold holdout (one-shot):")
    print(json.dumps({k: round(v, 4) for k, v in holdout_metrics.items()}, indent=2))

    # Calculate SHAP on a development subset; the holdout is not used for interpretation or model selection.
    rng = np.random.default_rng(SEED)
    n_shap = min(SHAP_SAMPLE, len(dev))
    idx_shap = rng.choice(len(dev), size=n_shap, replace=False)
    x_shap = x_dev[idx_shap][:, selected]
    feature_names = [f"ECFP bit {int(b)}" for b in selected]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_shap)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    mean_abs = np.abs(shap_values).mean(axis=0)
    shap_imp = pd.DataFrame(
        {
            "selected_bit": selected.astype(int),
            "feature": feature_names,
            "mean_abs_SHAP": mean_abs,
        }
    ).sort_values("mean_abs_SHAP", ascending=False)
    shap_imp.to_csv(
        directories["qsar"] / f"shap_importance_{target}.csv", index=False, encoding="utf-8-sig"
    )
    np.savez_compressed(
        directories["qsar"] / f"shap_values_{target}.npz",
        shap_values=shap_values,
        X=x_shap,
        selected_bits=selected,
        sample_indices=idx_shap,
    )

    top_bits = shap_imp.head(50)["selected_bit"].to_numpy(dtype=int)
    bit_map = map_representative_ecfp_bits(
        dev["canonical_SMILES"].tolist(),
        top_bits,
        radius=int(final_params["radius"]),
        n_bits=int(final_params["n_bits"]),
    ).rename(columns={"bit_id": "selected_bit"})
    bit_map = shap_imp.head(50).merge(bit_map, on="selected_bit", how="left")
    bit_map.to_csv(
        directories["qsar"] / f"shap_top_bits_structures_{target}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return {"target": target, "best": best, "cv": cv_summary, "holdout": holdout_metrics}


paper_high_bace1 = train_one_target("BACE1")
paper_high_ache = train_one_target("ACHE")
print("\nSaved both QSAR classifiers, performance tables, predictions, and SHAP arrays.")
print("Generate the result figures with scripts/plot_results.py, then run script 02_train_fragment_gflownet.py.")
