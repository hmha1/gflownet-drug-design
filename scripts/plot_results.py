from __future__ import annotations
from pathlib import Path
import os
import sys
PROJECT_ROOT = Path(os.environ.get("GFN_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from decimal import Decimal, ROUND_HALF_UP
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from src.plotting import PAPER_COLORS, set_paper_plot_style, label_panels, save_figure
from src.chemistry import make_ecfp
from src.config import ACTIVE_PIC50_THRESHOLD, SEED, create_project_dirs

paths = create_project_dirs()
set_paper_plot_style()


def require_files(*required_paths: Path) -> None:
    # Report missing inputs from earlier scripts.
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Run the required upstream scripts. Missing:\n- " + "\n- ".join(missing))


def save_show_close(fig, relative_stem: str) -> tuple[Path, Path]:
    # Save one figure as 600-dpi PNG and vector PDF, then display and close it.
    png_path, pdf_path = save_figure(fig, paths["figures"] / relative_stem)
    plt.show()
    plt.close(fig)
    print("Saved:", png_path)
    print("Saved:", pdf_path)
    return png_path, pdf_path


print(f"Project: {PROJECT_ROOT}")
print(f"Figure output: {paths['figures']}")


summary_path = paths["data"] / "merge_split_summary.csv"
merged_paths = {
    target: paths["data"] / f"{target}_merged.csv"
    for target in ["BACE1", "ACHE"]
}
require_files(summary_path, *merged_paths.values())

summary = pd.read_csv(summary_path, encoding="utf-8-sig")
merged = {
    target: pd.read_csv(path, encoding="utf-8-sig")
    for target, path in merged_paths.items()
}

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, target in zip(axes[0, :], ["BACE1", "ACHE"]):
    table = merged[target].copy()
    table["class"] = table["active"].map({0: "Inactive", 1: "Active"})
    sns.histplot(
        data=table,
        x="pIC50",
        hue="class",
        hue_order=["Inactive", "Active"],
        palette=[PAPER_COLORS["inactive"], PAPER_COLORS["active"]],
        bins=32,
        stat="density",
        common_norm=False,
        element="step",
        alpha=0.35,
        ax=ax,
    )
    ax.axvline(ACTIVE_PIC50_THRESHOLD, color="red", linestyle="--", linewidth=1)
    ax.set(title=f"{target}", xlabel="pIC50", ylabel="Density")

split_sizes = summary.set_index("target")[["development_n", "holdout_n"]]
split_sizes.columns = ["Training set", "Test set"]
split_sizes.plot(
    kind="bar",
    stacked=True,
    color=["#486F88", "#D39B5F"],
    width=0.65,
    ax=axes[1, 0],
)
axes[1, 0].set(title="Scaffold split", xlabel="Target", ylabel="Compounds")

scaffold_counts = summary.set_index("target")[["scaffolds_dev", "scaffolds_holdout"]]
scaffold_counts.columns = ["Training set", "Test set"]
scaffold_counts.plot(kind="bar", color=["#486F88", "#D39B5F"], width=0.72, ax=axes[1, 1])
axes[1, 1].set(title="Unique Bemis–Murcko scaffolds", xlabel="Target", ylabel="Scaffolds")
axes[1, 1].text(
    0.98, 0.98, "Overlap = 0",
    transform=axes[1, 1].transAxes, ha="right", va="top", fontsize=9,
)

for ax in axes.ravel():
    ax.tick_params(axis="x", rotation=0)

label_panels(axes.ravel())
fig.tight_layout()
save_show_close(fig, "00_data/figure_00_merge_and_scaffold_split")


def plot_optuna_convergence(target: str):
    trial_path = paths["qsar"] / f"optuna_trials_{target}.csv"
    require_files(trial_path)
    trials = pd.read_csv(trial_path)
    complete = trials[trials["state"].astype(str).str.upper() == "COMPLETE"].copy()
    complete = complete.sort_values("number")
    if complete.empty:
        raise RuntimeError(f"{target}: no completed Optuna trials are available.")
    complete["best_so_far"] = complete["value"].cummin()

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(complete["number"], complete["value"], s=16, alpha=0.35, color="#8B969E", label="Trial")
    ax.plot(
        complete["number"], complete["best_so_far"],
        color=PAPER_COLORS[target], linewidth=2, label="Best so far",
    )
    ax.set(xlabel="Trial", ylabel="Mean log-loss", title=f"Optuna convergence — {target}")
    ax.legend()
    fig.tight_layout()
    return save_show_close(fig, f"01_qsar/figure_01_optuna_{target}")


# Figure 2a — BACE1 Optuna convergence
plot_optuna_convergence("BACE1")


# Figure 2b — AChE Optuna convergence
plot_optuna_convergence("ACHE")


from PIL import Image
from pathlib import Path

def concat_images_horizontally():
    img1_path = PROJECT_ROOT / "outputs/figures/01_qsar/figure_01_optuna_BACE1.png"
    img2_path = PROJECT_ROOT / "outputs/figures/01_qsar/figure_01_optuna_ACHE.png"

    img1 = Image.open(img1_path)
    img2 = Image.open(img2_path)

    # Match both image heights.
    target_height = min(img1.height, img2.height)

    def resize_to_height(img, target_height):
        new_width = int(img.width * target_height / img.height)
        return img.resize((new_width, target_height))

    img1 = resize_to_height(img1, target_height)
    img2 = resize_to_height(img2, target_height)

    # Create the combined canvas.
    combined_width = img1.width + img2.width
    combined_height = target_height
    combined = Image.new("RGB", (combined_width, combined_height), "white")

    # Place images side by side.
    combined.paste(img1, (0, 0))
    combined.paste(img2, (img1.width, 0))

    out_path = PROJECT_ROOT / "outputs/figures/01_qsar/figure_01_optuna_BACE1_ACHE_horizontal.png"
    combined.save(out_path, dpi=(300, 300))

    return out_path

concat_images_horizontally()


out_path = concat_images_horizontally()
print(Image.open(out_path))


from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve


def plot_qsar_performance(target: str):
    cv_path = paths["qsar"] / f"cv_summary_{target}.csv"
    prediction_path = paths["qsar"] / f"holdout_predictions_{target}.csv"
    require_files(cv_path, prediction_path)

    cv_summary = pd.read_csv(cv_path, index_col=0)
    predictions = pd.read_csv(prediction_path)
    y_test = predictions["active"].to_numpy(dtype=int)
    p_test = predictions["p_active"].to_numpy(dtype=float)
    metrics = ["AUROC", "AUPRC", "BalancedAccuracy", "MCC"]
    labels = ["AUROC", "AUPRC", "Balanced accuracy", "MCC"]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.4))
    y_positions = np.arange(len(metrics))
    axes[0, 0].errorbar(
        cv_summary.loc[metrics, "mean"],
        y_positions,
        xerr=cv_summary.loc[metrics, "sd"],
        fmt="o",
        color=PAPER_COLORS[target],
        markersize=3,
        capsize=3,
    )
    axes[0, 0].set_yticks(y_positions, labels)
    axes[0, 0].set(xlim=(-0.05, 1.05), xlabel="5-fold mean", title="Cross-validation")
    axes[0, 0].invert_yaxis()

    fpr, tpr, _ = roc_curve(y_test, p_test)
    axes[0, 1].plot(fpr, tpr, color=PAPER_COLORS[target], linewidth=2)
    axes[0, 1].plot([0, 1], [0, 1], "--", color="#9AA0A6", linewidth=1)
    axes[0, 1].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC")

    precision, recall, _ = precision_recall_curve(y_test, p_test)
    axes[1, 0].plot(recall, precision, color=PAPER_COLORS[target], linewidth=2)
    axes[1, 0].axhline(y_test.mean(), linestyle="--", color="black", linewidth=1)
    axes[1, 0].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")

    n_bins = min(10, max(4, len(y_test) // 50))
    fraction_positive, mean_prediction = calibration_curve(
        y_test, p_test, n_bins=n_bins, strategy="quantile"
    )
    axes[1, 1].plot([0, 1], [0, 1], "--", color="#9AA0A6", linewidth=1)
    axes[1, 1].plot(mean_prediction, fraction_positive, "o-", color=PAPER_COLORS[target], linewidth=1.8)
    axes[1, 1].set(
        xlabel="Mean predicted probability",
        ylabel="Observed active fraction",
        title="Probability calibration",
    )

    for ax in axes.ravel():
        ax.set_box_aspect(1)
    label_panels(axes.ravel())
    fig.suptitle(f"QSAR performance - {target}", y=1.01, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save_show_close(fig, f"01_qsar/figure_01_qsar_performance_{target}")


# Figure 3a — BACE1 QSAR performance
plot_qsar_performance("BACE1")


# Figure 3b — AChE QSAR performance
plot_qsar_performance("ACHE")


def plot_global_shap(target: str, plot_type: str):
    shap_path = paths["qsar"] / f"shap_values_{target}.npz"
    require_files(shap_path)
    saved = np.load(shap_path)
    shap_values = saved["shap_values"]
    x_values = saved["X"]
    selected_bits = saved["selected_bits"].astype(int)
    feature_names = [f"ECFP bit {bit}" for bit in selected_bits]

    if plot_type == "bar":
        plt.figure(figsize=(7.2, 7.2))
        shap.summary_plot(
            shap_values, x_values, feature_names=feature_names,
            plot_type="bar", max_display=25, show=False,
        )
        file_suffix = "bar"
    elif plot_type == "beeswarm":
        plt.figure(figsize=(8.0, 7.4))
        shap.summary_plot(
            shap_values, x_values, feature_names=feature_names,
            max_display=25, show=False,
        )
        file_suffix = "beeswarm"
    else:
        raise ValueError("plot_type must be 'bar' or 'beeswarm'.")

    fig = plt.gcf()
    fig.tight_layout()
    return save_show_close(fig, f"01_qsar/figure_01_shap_{file_suffix}_{target}")


# Figure 4a — BACE1 SHAP bar plot
plot_global_shap("BACE1", "bar")


# Figure 4b — AChE SHAP bar plot
plot_global_shap("ACHE", "bar")


# Figure 4c — BACE1 SHAP beeswarm
plot_global_shap("BACE1", "beeswarm")


# Figure 4d — AChE SHAP beeswarm
plot_global_shap("ACHE", "beeswarm")


from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


ECFP_CMAP = ListedColormap([
    "#1565C0",  # Bit = 0
    "#FF0000",  # Bit = 1
])


def load_global_shap(target: str):
    """Load and validate saved SHAP data for one target."""
    shap_path = paths["qsar"] / f"shap_values_{target}.npz"
    require_files(shap_path)

    saved = np.load(shap_path)

    shap_values = np.asarray(saved["shap_values"])
    x_values = np.asarray(saved["X"])
    selected_bits = saved["selected_bits"].astype(int)

    # Handle SHAP outputs containing a class dimension.
    # Class 1 is treated as the active class.
    if shap_values.ndim == 3:
        if shap_values.shape[:2] == x_values.shape:
            shap_values = shap_values[:, :, 1]
        elif shap_values.shape[1:] == x_values.shape:
            shap_values = shap_values[1]

    shap_values = np.squeeze(shap_values)

    if shap_values.shape != x_values.shape:
        raise ValueError(
            f"{target}: SHAP shape {shap_values.shape} does not match "
            f"X shape {x_values.shape}."
        )

    if x_values.shape[1] != len(selected_bits):
        raise ValueError(
            f"{target}: X has {x_values.shape[1]} features, but "
            f"selected_bits has {len(selected_bits)} entries."
        )

    # Use only bit numbers on the y-axis, as in the reference figure.
    feature_names = [str(bit) for bit in selected_bits]

    return shap_values, x_values, feature_names


def plot_shap_beeswarm_separate(
    target: str,
    max_display: int = 10,
    panel_label: str | None = None,
):
    """
    Draw one standalone SHAP beeswarm plot.

    Red: ECFP4 bit = 1
    Blue: ECFP4 bit = 0
    """
    shap_values, x_values, feature_names = load_global_shap(target)

    plt.figure(figsize=(7, 6))

    shap.summary_plot(
        shap_values=shap_values,
        features=x_values,
        feature_names=feature_names,
        max_display=max_display,
        color=ECFP_CMAP,
        color_bar=False,
        plot_size=None,
        show=False,
    )

    fig = plt.gcf()
    ax = plt.gca()

    ax.set_xlabel("SHAP value")
    ax.set_ylabel("ECFP")
    ax.axvline(0, color="#777777", linewidth=0.8, zorder=0)

    ax.grid(
        axis="both",
        color="#D9D9D9",
        linewidth=0.55,
        alpha=0.65,
    )
    ax.set_axisbelow(True)

    legend_handles = [
        Patch(facecolor="#FF0000", edgecolor="none", label="1"),
        Patch(facecolor="#1565C0", edgecolor="none", label="0"),
    ]

    ax.legend(
        handles=legend_handles,
        title="ECFP value",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=True,
        borderaxespad=0,
    )

    if panel_label:
        ax.text(
            -0.20,
            1.04,
            panel_label,
            transform=ax.transAxes,
            fontsize=18,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

    # Leave room for the external legend.
    fig.subplots_adjust(left=0.22, right=0.78, bottom=0.15, top=0.95)

    return save_show_close(
        fig,
        f"01_qsar/figure_01_shap_beeswarm_{target}",
    )


# Panel a: BACE1
plot_shap_beeswarm_separate(
    target="BACE1",
    max_display=10,
    panel_label="a",
)

# Panel b: AChE
plot_shap_beeswarm_separate(
    target="ACHE",
    max_display=10,
    panel_label="b",
)


# ============================================================
# Figures c–f: class-specific bit counts and bit structures
# ============================================================

from matplotlib.patches import Patch
from rdkit import Chem
from rdkit.Chem import Draw, rdDepictor


FINGERPRINT_NAME = {
    "BACE1": "ECFP4",
    "ACHE": "ECFP6",
}

TARGET_DISPLAY = {
    "BACE1": "BACE1",
    "ACHE": "AChE",
}


class ShapDataAlignmentError(ValueError):
    """Saved SHAP rows cannot be safely joined to the current development data."""


def load_directional_shap_data(target: str, top_n: int = 5):
    """
    Connect the saved SHAP subset to the correct development-set rows.

    A positive directional score supports the active prediction.
    A negative directional score supports the inactive prediction.

    Only present fingerprint bits are considered because absent bits
    cannot be mapped to a molecular substructure.
    """
    shap_path = paths["qsar"] / f"shap_values_{target}.npz"
    development_path = paths["data"] / f"{target}_development_80.csv"
    structures_path = paths["qsar"] / f"shap_top_bits_structures_{target}.csv"

    require_files(
        shap_path,
        development_path,
        structures_path,
    )

    saved = np.load(shap_path)

    required_arrays = {
        "shap_values",
        "X",
        "selected_bits",
        "sample_indices",
    }
    missing_arrays = required_arrays - set(saved.files)

    if missing_arrays:
        raise ValueError(
            f"{target}: missing arrays in {shap_path.name}: "
            f"{sorted(missing_arrays)}. Rerun script 01_train_qsar.py."
        )

    shap_values = np.asarray(saved["shap_values"])
    x_values = np.asarray(saved["X"])
    selected_bits = saved["selected_bits"].astype(int)
    sample_indices = saved["sample_indices"].astype(int)

    # Select the positive-class SHAP values if a class axis exists.
    if shap_values.ndim == 3:
        if shap_values.shape[:2] == x_values.shape:
            shap_values = shap_values[:, :, 1]
        elif shap_values.shape[1:] == x_values.shape:
            shap_values = shap_values[1]

    shap_values = np.squeeze(shap_values)

    if shap_values.shape != x_values.shape:
        raise ValueError(
            f"{target}: SHAP shape {shap_values.shape} does not match "
            f"X shape {x_values.shape}."
        )

    if x_values.shape[1] != len(selected_bits):
        raise ValueError(
            f"{target}: X has {x_values.shape[1]} columns, but "
            f"selected_bits contains {len(selected_bits)} entries."
        )

    if len(sample_indices) != len(x_values):
        raise ValueError(
            f"{target}: sample_indices has {len(sample_indices)} rows, "
            f"but X contains {len(x_values)} rows."
        )

    development = pd.read_csv(
        development_path,
        encoding="utf-8-sig",
    ).reset_index(drop=True)

    if sample_indices.min() < 0 or sample_indices.max() >= len(development):
        raise ShapDataAlignmentError(
            f"{target}: SHAP sample_indices are outside the current development table."
        )

    sampled_development = (
        development.iloc[sample_indices]
        .reset_index(drop=True)
    )

    # Bounds alone do not prove row alignment when a data preparation run has
    # changed the order or canonical SMILES of the development molecules.
    model_bundle = joblib.load(paths["models"] / f"qsar_{target}.joblib")
    if not np.array_equal(np.asarray(model_bundle["selected_bits"]), selected_bits):
        raise ShapDataAlignmentError(f"{target}: selected bits differ from the saved model.")
    expected_x = make_ecfp(
        sampled_development["canonical_SMILES"].tolist(),
        radius=int(model_bundle["radius"]),
        n_bits=int(model_bundle["n_bits"]),
    )[:, selected_bits]
    if not np.array_equal(expected_x, x_values):
        raise ShapDataAlignmentError(
            f"{target}: SHAP fingerprint rows do not match the current development table."
        )

    y_values = sampled_development["active"].to_numpy(dtype=int)

    structures = pd.read_csv(
        structures_path,
        encoding="utf-8-sig",
    )

    structures["selected_bit"] = structures["selected_bit"].astype(int)
    available_structures = set(
        structures.loc[
            structures["representative_environment"].notna(),
            "selected_bit",
        ]
    )

    # Contribution of a bit when the bit is present.
    present_mask = x_values == 1
    directional_score = (
        shap_values * present_mask
    ).mean(axis=0)

    feature_table = pd.DataFrame({
        "column_position": np.arange(x_values.shape[1]),
        "selected_bit": selected_bits,
        "directional_score": directional_score,
        "presence_count": present_mask.sum(axis=0),
    })

    feature_table = feature_table[
        feature_table["selected_bit"].isin(available_structures)
        & (feature_table["presence_count"] > 0)
    ].copy()

    inactive_bits = (
        feature_table[
            feature_table["directional_score"] < 0
        ]
        .nsmallest(top_n, "directional_score")
        .reset_index(drop=True)
    )

    active_bits = (
        feature_table[
            feature_table["directional_score"] > 0
        ]
        .nlargest(top_n, "directional_score")
        .reset_index(drop=True)
    )

    if len(inactive_bits) < top_n or len(active_bits) < top_n:
        raise RuntimeError(
            f"{target}: fewer than {top_n} mappable bits were found "
            "for one of the SHAP directions."
        )

    return {
        "shap_values": shap_values,
        "X": x_values,
        "y": y_values,
        "selected_bits": selected_bits,
        "sampled_development": sampled_development,
        "structures": structures,
        "inactive_bits": inactive_bits,
        "active_bits": active_bits,
    }


def plot_shap_bit_counts(
    target: str,
    top_n: int = 5,
    panel_label: str | None = None,
):
    """
    Plot the numbers of inactive and active compounds containing each
    class-specific influential fingerprint bit.
    """
    data = load_directional_shap_data(target, top_n=top_n)

    x_values = data["X"]
    y_values = data["y"]

    ranking_rows = [
        data["inactive_bits"],
        data["active_bits"],
    ]

    row_directions = [
        "inactive",
        "active",
    ]

    fig, axes = plt.subplots(
        2,
        top_n,
        figsize=(2.35 * top_n, 5.6),
        squeeze=False,
    )

    class_colors = [
        PAPER_COLORS["inactive"],
        PAPER_COLORS["active"],
    ]

    for row_index, (ranking, direction) in enumerate(
        zip(ranking_rows, row_directions)
    ):
        for column_index, bit_row in ranking.iterrows():
            ax = axes[row_index, column_index]

            bit = int(bit_row["selected_bit"])
            feature_position = int(bit_row["column_position"])

            bit_present = x_values[:, feature_position] == 1

            counts = np.array([
                np.sum(bit_present & (y_values == 0)),
                np.sum(bit_present & (y_values == 1)),
            ])

            ax.bar(
                [0, 1],
                counts,
                width=0.72,
                color=class_colors,
                edgecolor="none",
                zorder=2,
            )

            # Connecting line reproduces the style of the reference figure.
            ax.plot(
                [0, 1],
                counts,
                color="#E53935",
                linewidth=1.6,
                marker="o",
                markersize=2.8,
                zorder=3,
            )

            ax.set_title(f"Bit {bit}", fontsize=9, pad=4)
            ax.set_xticks([])
            ax.set_xlim(-0.55, 1.55)
            ax.set_ylim(0, max(counts.max() * 1.18, 1))

            ax.grid(
                axis="y",
                color="#D9D9D9",
                linewidth=0.5,
                alpha=0.65,
            )
            ax.set_axisbelow(True)

            if column_index == 0:
                ax.set_ylabel("Count")
            else:
                ax.set_ylabel("")

    fingerprint = FINGERPRINT_NAME[target]
    target_name = TARGET_DISPLAY[target]

    fig.text(
        0.07,
        0.955,
        (
            f"Top {top_n} influential {fingerprint} bits supporting "
            f"inactive {target_name} predictions"
        ),
        fontsize=10,
        ha="left",
        va="top",
    )

    fig.text(
        0.07,
        0.505,
        (
            f"Top {top_n} influential {fingerprint} bits supporting "
            f"active {target_name} predictions"
        ),
        fontsize=10,
        ha="left",
        va="top",
    )

    legend_handles = [
        Patch(
            facecolor=PAPER_COLORS["inactive"],
            edgecolor="none",
            label="Inactive",
        ),
        Patch(
            facecolor=PAPER_COLORS["active"],
            edgecolor="none",
            label="Active",
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )

    if panel_label:
        fig.text(
            0.012,
            0.985,
            panel_label,
            fontsize=18,
            fontweight="bold",
            ha="left",
            va="top",
        )

    fig.subplots_adjust(
        left=0.07,
        right=0.99,
        bottom=0.13,
        top=0.88,
        wspace=0.38,
        hspace=0.75,
    )

    return save_show_close(
        fig,
        f"01_qsar/figure_01_shap_bit_counts_{target}",
    )


def fingerprint_environment_image(
    environment_smarts: str,
    size: tuple[int, int] = (420, 260),
):
    """Render one representative fingerprint environment."""
    if pd.isna(environment_smarts):
        return None

    environment_mol = Chem.MolFromSmarts(
        str(environment_smarts)
    )

    if environment_mol is None:
        return None

    try:
        rdDepictor.Compute2DCoords(environment_mol)

        return Draw.MolToImage(
            environment_mol,
            size=size,
            kekulize=False,
        )
    except Exception:
        return None


def plot_shap_bit_structures(
    target: str,
    top_n: int = 5,
    panel_label: str | None = None,
):
    """
    Draw representative atomic environments for the influential bits.

    These are representative examples because Morgan fingerprints are
    hashed and one bit can correspond to more than one environment.
    """
    data = load_directional_shap_data(target, top_n=top_n)

    structure_map = (
        data["structures"]
        .drop_duplicates("selected_bit")
        .set_index("selected_bit")
    )

    ranking_rows = [
        data["inactive_bits"],
        data["active_bits"],
    ]

    fig, axes = plt.subplots(
        2,
        top_n,
        figsize=(2.45 * top_n, 5.2),
        squeeze=False,
    )

    for row_index, ranking in enumerate(ranking_rows):
        for column_index, bit_row in ranking.iterrows():
            ax = axes[row_index, column_index]

            bit = int(bit_row["selected_bit"])
            environment_smarts = structure_map.loc[
                bit,
                "representative_environment",
            ]

            image = fingerprint_environment_image(
                environment_smarts
            )

            if image is not None:
                ax.imshow(image)
            else:
                ax.text(
                    0.5,
                    0.5,
                    "Structure\nnot available",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#777777",
                )

            ax.set_title(
                f"Bit {bit}",
                fontsize=9,
                pad=2,
            )
            ax.set_axis_off()

    fingerprint = FINGERPRINT_NAME[target]
    target_name = TARGET_DISPLAY[target]

    fig.text(
        0.06,
        0.965,
        (
            f"Representative {fingerprint} environments supporting "
            f"inactive {target_name} predictions"
        ),
        fontsize=10,
        ha="left",
        va="top",
    )

    fig.text(
        0.06,
        0.505,
        (
            f"Representative {fingerprint} environments supporting "
            f"active {target_name} predictions"
        ),
        fontsize=10,
        ha="left",
        va="top",
    )

    if panel_label:
        fig.text(
            0.012,
            0.99,
            panel_label,
            fontsize=18,
            fontweight="bold",
            ha="left",
            va="top",
        )

    fig.text(
        0.5,
        0.015,
        (
            "Each drawing is one representative environment; "
            "hashed fingerprint collisions may occur."
        ),
        fontsize=8,
        color="#555555",
        ha="center",
        va="bottom",
    )

    fig.subplots_adjust(
        left=0.055,
        right=0.995,
        bottom=0.07,
        top=0.89,
        wspace=0.08,
        hspace=0.55,
    )

    return save_show_close(
        fig,
        f"01_qsar/figure_01_shap_bit_structures_{target}",
    )


# a–b: binary SHAP beeswarm
plot_shap_beeswarm_separate(
    "BACE1",
    max_display=10,
    panel_label="a",
)

plot_shap_beeswarm_separate(
    "ACHE",
    max_display=10,
    panel_label="b",
)

# c–f require SHAP rows to match the development table and saved model.
generated_directional_figures = []
for target, count_label, structure_label in (("BACE1", "c", "e"), ("ACHE", "d", "f")):
    try:
        load_directional_shap_data(target, top_n=5)
    except ShapDataAlignmentError as exc:
        print(f"Skipping directional SHAP figures for {target}: {exc} Rerun script 01 for matching artifacts.")
        continue
    plot_shap_bit_counts(target, top_n=5, panel_label=count_label)
    plot_shap_bit_structures(target, top_n=5, panel_label=structure_label)
    generated_directional_figures.extend([
        f"01_qsar/figure_01_shap_bit_counts_{target}",
        f"01_qsar/figure_01_shap_bit_structures_{target}",
    ])


vocabulary_path = paths["gflownet"] / "fragment_vocabulary.csv"
require_files(vocabulary_path)
vocabulary = pd.read_csv(vocabulary_path, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
vocabulary_rank = vocabulary.sort_values("frequency", ascending=False).reset_index(drop=True)
axes[0].plot(
    np.arange(1, len(vocabulary_rank) + 1), vocabulary_rank["frequency"],
    color="#486F88", linewidth=1.6,
)
axes[0].set(xlabel="Fragment rank", ylabel="Molecule frequency", title="Vocabulary frequency")
axes[0].set_yscale("log")

sns.histplot(vocabulary["heavy_atoms"], discrete=True, color="#6B8E7D", ax=axes[1])
axes[1].set(xlabel="Heavy atoms per fragment", ylabel="Count", title="Fragment size")

label_panels(axes)
fig.tight_layout()
save_show_close(fig, "02_gflownet/figure_02_fragment_vocabulary")


history_path = paths["gflownet"] / "fragment_training_history.csv"
require_files(history_path)
history = pd.read_csv(history_path, encoding="utf-8-sig")
if history.empty:
    raise RuntimeError("The GFlowNet training-history table is empty.")

fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.4))
window = max(3, min(15, len(history) // 8 if len(history) >= 8 else 3))
loss_smooth = history["loss"].rolling(window=window, min_periods=1, center=True).median()
axes[0, 0].plot(history["step"], history["loss"], color="black", linewidth=1.5, alpha=0.65)
axes[0, 0].set(xlabel="Training step", ylabel="TB loss", title="Trajectory Balance loss")
axes[0, 0].legend()

axes[0, 1].plot(history["step"], history["reward_mean"], color="#2F6B5F", linewidth=2, label="Mean")
axes[0, 1].plot(history["step"], history["reward_median"], color="#A45A3A", linewidth=1.5, label="Median")
axes[0, 1].plot(history["step"], history["reward_q90"], color="#6F7893", linewidth=1.2, linestyle="--", label="90th percentile")
axes[0, 1].fill_between(
    history["step"].to_numpy(),
    history["reward_q25"].to_numpy(),
    history["reward_q75"].to_numpy(),
    color="#2F6B5F", alpha=0.15, label="IQR",
)
axes[0, 1].set(xlabel="Training step", ylabel="Reward", title="Reward during training")
axes[0, 1].legend(ncol=2, fontsize=7)

axes[1, 0].plot(history["step"], history["valid_fraction"], color="#486F88", linewidth=1.8, label="Valid")
axes[1, 0].plot(history["step"], history["unique_fraction"], color="#A45A3A", linewidth=1.8, label="Unique within batch")
axes[1, 0].set(xlabel="Training step", ylabel="Fraction", ylim=(0, 1.02), title="Sampling quality")
axes[1, 0].legend()

axes[1, 1].plot(history["step"], history["grad_norm"], color="#755C8C", linewidth=1.5, label="Gradient norm")
axes[1, 1].set(xlabel="Training step", ylabel="Gradient norm", title="Optimization diagnostics")
right_axis = axes[1, 1].twinx()
right_axis.plot(history["step"], history["logZ"], color="#9A7B4F", linewidth=1.5, label="logZ")
right_axis.set_ylabel("logZ")
lines = axes[1, 1].get_lines() + right_axis.get_lines()
axes[1, 1].legend(lines, [line.get_label() for line in lines], loc="best")

label_panels(axes.ravel())
fig.tight_layout()
save_show_close(fig, "02_gflownet/figure_02_training_diagnostics")


generated_path = paths["gflownet"] / "generated_fragment_candidates.csv"
development_audit_path = paths["gflownet"] / "development_audit_for_figures.csv"
generation_audit_path = paths["gflownet"] / "generation_audit_fragment.json"

# AUTO-REPAIR: create the development audit on demand for legacy GFlowNet outputs.
# The generated library and its generation audit must already exist. They are true
# GFlowNet outputs and are never reconstructed inside a plotting script.
require_files(generated_path, generation_audit_path)

# Backward-compatible repair for projects generated before script 02_train_fragment_gflownet.py started
# saving development_audit_for_figures.csv. This only re-scores at most 2,000
# development molecules with the already-trained QSAR classifiers.
if not development_audit_path.exists():
    import math
    import joblib

    from src.chemistry import canonicalize_smiles, count_elements, calculate_properties
    from src.qsar import (
        predict_model_proba,
        validate_classifier_bundle,
    )

    model_bace1_path = paths["models"] / "qsar_BACE1.joblib"
    model_ache_path = paths["models"] / "qsar_ACHE.joblib"
    split_bace1_path = paths["data"] / "BACE1_scaffold_split.csv"
    split_ache_path = paths["data"] / "ACHE_scaffold_split.csv"
    require_files(
        model_bace1_path,
        model_ache_path,
        split_bace1_path,
        split_ache_path,
    )

    print(
        "development_audit_for_figures.csv is missing. "
        "Reconstructing it from saved QSAR models; GFlowNet training will NOT run."
    )

    bundle_bace1 = joblib.load(model_bace1_path)
    bundle_ache = joblib.load(model_ache_path)
    validate_classifier_bundle(bundle_bace1, "BACE1")
    validate_classifier_bundle(bundle_ache, "ACHE")

    split_b = pd.read_csv(split_bace1_path, encoding="utf-8-sig")
    split_a = pd.read_csv(split_ache_path, encoding="utf-8-sig")

    for target, table in [("BACE1", split_b), ("ACHE", split_a)]:
        required_columns = {"split", "canonical_SMILES"}
        missing_columns = required_columns - set(table.columns)
        if missing_columns:
            raise ValueError(
                f"{target} scaffold split is missing columns: "
                f"{sorted(missing_columns)}. Rerun script 00_prepare_data.py."
            )
        if "development_80" not in set(table["split"].astype(str)):
            raise ValueError(
                f"{target} scaffold split has no development_80 rows. "
                "Rerun script 00_prepare_data.py."
            )

    dev_smiles = sorted(
        set(
            split_b.loc[
                split_b["split"].astype(str) == "development_80",
                "canonical_SMILES",
            ].dropna().astype(str)
        )
        | set(
            split_a.loc[
                split_a["split"].astype(str) == "development_80",
                "canonical_SMILES",
            ].dropna().astype(str)
        )
    )

    audit_rng = np.random.default_rng(SEED)
    if len(dev_smiles) > 2000:
        dev_smiles = audit_rng.choice(
            dev_smiles,
            size=2000,
            replace=False,
        ).tolist()

    # Match script 02_train_fragment_gflownet.py's scoring semantics: canonicalize first, predict active
    # probabilities, then calculate post-generation physicochemical audit fields.
    canonical = [canonicalize_smiles(s) for s in dev_smiles]
    canonical = list(dict.fromkeys(s for s in canonical if s is not None))
    if not canonical:
        raise RuntimeError(
            "No valid development molecules are available for the Figure 7 audit."
        )

    p_bace1 = predict_model_proba(bundle_bace1, canonical)
    p_ache = predict_model_proba(bundle_ache, canonical)

    audit_rows = []
    for smi, pb, pa in zip(canonical, p_bace1, p_ache):
        props = calculate_properties(smi)
        if props is None:
            continue
        atoms = count_elements(smi)
        audit_rows.append({
            "SMILES": smi,
            "p_BACE1": float(pb),
            "p_ACHE": float(pa),
            "dual_score": float(
                math.sqrt(max(float(pb), 1e-8) * max(float(pa), 1e-8))
            ),
            **props,
            "n_P": int(atoms.get("P", 0)),
            "n_S": int(atoms.get("S", 0)),
            "n_Br": int(atoms.get("Br", 0)),
        })

    development_audit = pd.DataFrame(audit_rows)
    if development_audit.empty:
        raise RuntimeError(
            "Development audit reconstruction produced no valid rows."
        )

    development_audit_path.parent.mkdir(parents=True, exist_ok=True)
    development_audit.to_csv(
        development_audit_path,
        index=False,
        encoding="utf-8-sig",
    )
    print(
        f"Saved reconstructed development audit: {development_audit_path} "
        f"({len(development_audit):,} molecules)"
    )
else:
    print(f"Using existing development audit: {development_audit_path}")

generated = pd.read_csv(generated_path, encoding="utf-8-sig")
development_audit = pd.read_csv(
    development_audit_path,
    encoding="utf-8-sig",
)
with generation_audit_path.open(encoding="utf-8") as handle:
    generation_audit = json.load(handle)

if generated.empty:
    raise RuntimeError("The generated-library table is empty.")
if development_audit.empty:
    raise RuntimeError("The development-audit table is empty.")

required_generated_columns = {
    "p_BACE1", "p_ACHE", "QED", "dual_score"
}
required_development_columns = {"QED", "dual_score"}
missing_generated = required_generated_columns - set(generated.columns)
missing_development = required_development_columns - set(development_audit.columns)
if missing_generated:
    raise ValueError(
        "Generated-library table is missing columns: "
        f"{sorted(missing_generated)}. Rerun script 02_train_fragment_gflownet.py."
    )
if missing_development:
    raise ValueError(
        "Development-audit table is missing columns: "
        f"{sorted(missing_development)}."
    )

required_audit_keys = {
    "valid_fraction",
    "unique_fraction_of_valid",
    "novel_fraction",
    "internal_diversity_ecfp4",
}
missing_audit_keys = required_audit_keys - set(generation_audit)
if missing_audit_keys:
    raise ValueError(
        "Generation audit is missing keys: "
        f"{sorted(missing_audit_keys)}. Rerun the generation/audit section of script 02_train_fragment_gflownet.py."
    )

generated_plot = generated.sample(
    min(5000, len(generated)),
    random_state=SEED,
)

fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.8))
scatter = axes[0, 0].scatter(
    generated_plot["p_BACE1"],
    generated_plot["p_ACHE"],
    c=generated_plot["QED"],
    cmap="viridis",
    s=10,
    alpha=0.55,
    linewidths=0,
)
axes[0, 0].axvline(
    0.70,
    color="#777777",
    linestyle="--",
    linewidth=1,
)
axes[0, 0].axhline(
    0.70,
    color="#777777",
    linestyle="--",
    linewidth=1,
)
axes[0, 0].set(
    xlabel="P(active) BACE1",
    ylabel="P(active) AChE",
    title="Generated dual-activity landscape",
)
fig.colorbar(
    scatter,
    ax=axes[0, 0],
    label="QED",
    fraction=0.046,
    pad=0.04,
)

sns.kdeplot(
    development_audit["dual_score"],
    color="#8D969C",
    fill=True,
    alpha=0.20,
    label="Development",
    ax=axes[0, 1],
)
sns.kdeplot(
    generated_plot["dual_score"],
    color=PAPER_COLORS["generated"],
    fill=True,
    alpha=0.25,
    label="Generated",
    ax=axes[0, 1],
)
axes[0, 1].set(
    xlabel="Geometric-mean QSAR score",
    ylabel="Density",
    title="Reward-space shift",
)
axes[0, 1].legend()

sns.kdeplot(
    development_audit["QED"],
    color="#8D969C",
    fill=True,
    alpha=0.20,
    label="Development",
    ax=axes[1, 0],
)
sns.kdeplot(
    generated_plot["QED"],
    color=PAPER_COLORS["generated"],
    fill=True,
    alpha=0.25,
    label="Generated",
    ax=axes[1, 0],
)
axes[1, 0].set(
    xlabel="QED (post-generation audit)",
    ylabel="Density",
    title="Drug-likeness distribution",
)
axes[1, 0].legend()

audit_values = pd.Series({
    "Valid": generation_audit["valid_fraction"],
    "Unique": generation_audit["unique_fraction_of_valid"],
    "Novel": generation_audit["novel_fraction"],
    "Internal\ndiversity": generation_audit["internal_diversity_ecfp4"],
})
bars = axes[1, 1].bar(
    audit_values.index,
    audit_values.values,
    color=["#486F88", "#6B8E7D", "#A45A3A", "#755C8C"],
)
axes[1, 1].set(
    ylabel="Fraction",
    ylim=(0, 1.05),
    title="Generated-library audit",
)
axes[1, 1].bar_label(
    bars,
    fmt="%.2f",
    padding=2,
    fontsize=8,
)

label_panels(axes.ravel())
fig.tight_layout()
save_show_close(
    fig,
    "02_gflownet/figure_02_generated_library",
)


generated_path = paths["gflownet"] / "generated_fragment_candidates.csv"
waterfall_path = paths["docking"] / "filtering_waterfall.csv"
selected_path = paths["docking"] / "docking_candidates_p070_HBD5_HBA10.csv"
require_files(generated_path, waterfall_path, selected_path)

all_candidates = pd.read_csv(generated_path, encoding="utf-8-sig")
waterfall = pd.read_csv(waterfall_path, encoding="utf-8-sig")
selected = pd.read_csv(selected_path, encoding="utf-8-sig")

def round_half_up_two(value: float) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

valid = all_candidates.copy()
valid["p_BACE1"] = pd.to_numeric(valid["p_BACE1"], errors="coerce")
valid["p_ACHE"] = pd.to_numeric(valid["p_ACHE"], errors="coerce")
valid = valid.dropna(subset=["SMILES", "p_BACE1", "p_ACHE"]).copy()
valid["p_BACE1"] = valid["p_BACE1"].map(round_half_up_two)
valid["p_ACHE"] = valid["p_ACHE"].map(round_half_up_two)

fig, axes = plt.subplots(1, 1, figsize=(10, 5))

axes.scatter(valid["p_BACE1"], valid["p_ACHE"], s=9, alpha=0.18, color="#8A9499", label="Valid data")
axes.scatter(selected["p_BACE1"], selected["p_ACHE"], s=16, alpha=0.75, color="#B54B4B", label="Meets all criteria")
axes.axvline(0.70, color="black", linestyle="--", linewidth=1)
axes.axhline(0.70, color="black", linestyle="--", linewidth=1)
axes.set(
    xlabel="pBACE1",
    ylabel="pACHE",
)
axes.legend(frameon=False)

label_panels([axes])
fig.tight_layout()
save_show_close(fig, "03_docking/figure_03_candidate_selection")


expected_stems = [
    "00_data/figure_00_merge_and_scaffold_split",
    "01_qsar/figure_01_optuna_BACE1",
    "01_qsar/figure_01_optuna_ACHE",
    "01_qsar/figure_01_qsar_performance_BACE1",
    "01_qsar/figure_01_qsar_performance_ACHE",
    "01_qsar/figure_01_shap_bar_BACE1",
    "01_qsar/figure_01_shap_bar_ACHE",
    "01_qsar/figure_01_shap_beeswarm_BACE1",
    "01_qsar/figure_01_shap_beeswarm_ACHE",
    "02_gflownet/figure_02_fragment_vocabulary",
    "02_gflownet/figure_02_training_diagnostics",
    "02_gflownet/figure_02_generated_library",
    "03_docking/figure_03_candidate_selection",
]
expected_stems.extend(generated_directional_figures)

check_rows = []
for stem in expected_stems:
    png = paths["figures"] / f"{stem}.png"
    pdf = paths["figures"] / f"{stem}.pdf"
    check_rows.append({
        "figure": stem,
        "PNG exists": png.exists(),
        "PDF exists": pdf.exists(),
        "PNG path": str(png),
    })

figure_check = pd.DataFrame(check_rows)
print(figure_check)
if not figure_check[["PNG exists", "PDF exists"]].all().all():
    print("Some figures are missing. Run the corresponding plotting cells above.")
else:
    print("All figures generated in this run are available in PNG and PDF formats.")
    if len(generated_directional_figures) < 4:
        print("Directional SHAP figures were skipped because their saved samples do not match the development data.")
