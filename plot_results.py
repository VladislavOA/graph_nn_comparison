"""Regenerate final-report figures and the corrected variance summary from CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATASETS = ["Cora", "CiteSeer", "PubMed"]


def write_corrected_variance_summary() -> pd.DataFrame:
    paired = pd.read_csv(RESULTS / "random_split_paired.csv")
    summary = pd.read_csv(RESULTS / "random_split_summary.csv")
    corrected = []
    for dataset in DATASETS:
        splits = paired.loc[paired["Dataset"] == dataset]
        row = summary.loc[summary["Dataset"] == dataset].iloc[0].to_dict()
        observed_between = float(splits["GCN_acc"].var(ddof=1))
        within = float(np.mean(splits["GCN_seed_sd"].to_numpy() ** 2))
        between = max(0.0, observed_between - within / 5)
        row["GCN_split_var"] = between
        row["GCN_seed_var"] = within
        row["GCN_split_var_share_pct"] = (
            100 * between / (between + within) if between + within else 0.0
        )
        corrected.append(row)
    result = pd.DataFrame(corrected)
    result.to_csv(RESULTS / "random_split_summary.csv", index=False)
    return result


def plot_split_results(summary: pd.DataFrame) -> None:
    paired = pd.read_csv(RESULTS / "random_split_paired.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    boxes = [
        paired.loc[paired["Dataset"] == name, "paired_delta"].to_numpy()
        for name in DATASETS
    ]
    axes[0].boxplot(boxes, tick_labels=DATASETS, showmeans=True)
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Paired test accuracy difference (GCN - SGC), pp")
    axes[0].set_title("Paired differences across 100 train-rest splits")
    axes[0].grid(axis="y", alpha=0.25)

    shares = summary["GCN_split_var_share_pct"].to_numpy()
    axes[1].bar(DATASETS, shares, label="Split component")
    axes[1].bar(DATASETS, 100 - shares, bottom=shares, label="Initialization component")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Estimated share of GCN accuracy variance (%)")
    axes[1].set_title("Split vs. initialization variance")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_split_variance.png", dpi=180)
    plt.close(fig)


def plot_homophily_trend() -> None:
    trend = pd.read_csv(RESULTS / "homophily_trend.csv").sort_values("Homophily")
    heterophily = pd.read_csv(RESULTS / "heterophily_results.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))

    feature_only = heterophily.loc[heterophily["Model"] == "SGC_K0"]
    feature_only = feature_only.merge(
        heterophily.loc[heterophily["Model"] == "MLP", ["Dataset", "Accuracy_pct"]],
        on="Dataset",
        suffixes=("", "_MLP"),
    )
    ax.scatter(
        feature_only["Homophily"],
        feature_only["Accuracy_pct"] - feature_only["Accuracy_pct_MLP"],
        label="SGC K=0 - MLP (feature-only)",
        marker="^",
        color="tab:green",
        s=64,
        zorder=2,
    )
    ax.scatter(
        trend["Homophily"],
        trend["SGC_minus_MLP"],
        label="SGC K=2 - MLP",
        marker="s",
        color="tab:orange",
        s=42,
        zorder=3,
    )
    ax.scatter(
        trend["Homophily"],
        trend["GCN_minus_MLP"],
        label="GCN - MLP",
        marker="o",
        facecolors="none",
        edgecolors="tab:blue",
        linewidths=1.5,
        s=72,
        zorder=4,
    )
    for _, row in trend.iterrows():
        label_y = row["SGC_minus_MLP"]
        if row["Dataset"] == "Roman-empire":
            label_y = float(
                feature_only.loc[
                    feature_only["Dataset"] == "roman_empire", "Accuracy_pct"
                ].iloc[0]
                - feature_only.loc[
                    feature_only["Dataset"] == "roman_empire",
                    "Accuracy_pct_MLP",
                ].iloc[0]
            )
        ax.annotate(
            row["Dataset"],
            (row["Homophily"], label_y),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Edge homophily (descriptive across datasets)")
    ax.set_ylabel("Test accuracy difference from MLP (percentage points)")
    ax.set_title("Model accuracy relative to MLP; K=0 is feature-only")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_homophily_trend.png", dpi=180)
    plt.close(fig)


def plot_csbm_sweep() -> None:
    csbm = pd.read_csv(RESULTS / "csbm_homophily_sweep.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model in ["GCN", "SGC_K2", "SGC_K0", "MLP"]:
        subset = csbm.loc[csbm["Model"] == model].sort_values("Target_h")
        ax.plot(
            subset["Target_h"],
            subset["Accuracy_pct"],
            marker="o",
            label=model,
        )
    ax.set_xlabel("Target edge homophily")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("CSBM sweep (feature-only controls reach ceiling)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_csbm_sweep.png", dpi=180)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    summary = write_corrected_variance_summary()
    plot_split_results(summary)
    plot_homophily_trend()
    plot_csbm_sweep()
    print(f"Regenerated figures and corrected variance summary in {ROOT}")


if __name__ == "__main__":
    main()
