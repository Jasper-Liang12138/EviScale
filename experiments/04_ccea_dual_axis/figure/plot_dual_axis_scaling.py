#!/usr/bin/env python3
"""Render the CCEA candidate/evidence scaling figure."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42

mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
    }
)

BASE_DIR = Path(__file__).resolve().parent

COLORS = {
    "coverage": "#174A7E",
    "accuracy": "#2A9D8F",
    "regret": "#D9827C",
    "grid": "#D9DDE2",
    "text": "#252525",
}


def _load_axis(path: Path, scale_key: str) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "scale": np.array([int(row[scale_key]) for row in rows]),
        "coverage": np.array([float(row["coverage"]) * 100 for row in rows]),
        "accuracy": np.array([float(row["accuracy"]) * 100 for row in rows]),
        "regret": np.array([float(row["selection_regret"]) * 100 for row in rows]),
    }


def load_data(candidate_path: Path, evidence_path: Path) -> dict[str, dict[str, np.ndarray]]:
    return {
        "Candidate axis": _load_axis(candidate_path, "k_c"),
        "Evidence axis": _load_axis(evidence_path, "k_E"),
    }


def annotate_values(
    ax: plt.Axes,
    x: np.ndarray,
    values: np.ndarray,
    color: str,
    offset: float,
    va: str,
) -> None:
    for x_value, value in zip(x, values):
        ax.text(
            x_value,
            value + offset,
            f"{value:.1f}",
            color=color,
            fontsize=6.5,
            fontweight="semibold",
            ha="center",
            va=va,
        )


def plot_panel(
    ax: plt.Axes,
    panel_data: dict[str, np.ndarray],
    title: str,
    xlabel: str,
    panel_label: str,
    ylim: tuple[float, float],
    yticks: np.ndarray,
) -> None:
    x = panel_data["scale"]
    coverage = panel_data["coverage"]
    accuracy = panel_data["accuracy"]

    ax.fill_between(
        x,
        accuracy,
        coverage,
        color=COLORS["regret"],
        alpha=0.20,
        linewidth=0,
        zorder=1,
    )
    ax.plot(
        x,
        coverage,
        color=COLORS["coverage"],
        marker="o",
        markersize=4.5,
        markeredgecolor="white",
        markeredgewidth=0.7,
        linewidth=1.8,
        label="Candidate coverage",
        zorder=3,
    )
    ax.plot(
        x,
        accuracy,
        color=COLORS["accuracy"],
        marker="s",
        markersize=4.2,
        markeredgecolor="white",
        markeredgewidth=0.7,
        linewidth=1.8,
        label="Final accuracy",
        zorder=3,
    )

    annotate_values(ax, x, coverage, COLORS["coverage"], 0.50, "bottom")
    annotate_values(ax, x, accuracy, COLORS["accuracy"], -0.62, "top")

    ax.set_title(title, loc="left", pad=8, fontweight="semibold", color=COLORS["text"])
    ax.set_xlabel(xlabel, labelpad=5)
    ax.set_xticks([1, 2, 3])
    ax.set_xlim(0.78, 3.22)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6, alpha=0.75)
    ax.tick_params(axis="both", length=3, width=0.7, color="#555555")
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.text(
        -0.14,
        1.08,
        panel_label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="top",
        color="#111111",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render dual-axis scaling results.")
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--evidence-csv", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()

    data = load_data(args.candidate_csv, args.evidence_csv)
    values = np.concatenate([
        data["Candidate axis"][metric]
        for metric in ("coverage", "accuracy")
    ] + [
        data["Evidence axis"][metric]
        for metric in ("coverage", "accuracy")
    ])
    lower = max(0.0, float(np.floor(values.min() - 2.0)))
    upper = min(100.0, float(np.ceil(values.max() + 2.0)))
    ylim = (lower, upper)
    yticks = np.linspace(lower, upper, 6)
    width_mm = 183
    fig, axes = plt.subplots(1, 2, figsize=(width_mm / 25.4, 3.15), sharey=True)

    plot_panel(
        axes[0],
        data["Candidate axis"],
        r"Candidate scaling (fixed $k_E=1$)",
        r"Number of candidate sources, $k_C$",
        "a",
        ylim,
        yticks,
    )
    plot_panel(
        axes[1],
        data["Evidence axis"],
        r"Evidence scaling (fixed $k_C=3$)",
        r"Number of evidence sources, $k_E$",
        "b",
        ylim,
        yticks,
    )

    axes[0].set_ylabel("Performance (%)", labelpad=6)
    axes[1].tick_params(labelleft=False)

    axes[0].text(
        0.86,
        0.50,
        "Selection\nregret",
        transform=axes[0].transAxes,
        color="#8E4E49",
        fontsize=6.5,
        ha="center",
        va="center",
        linespacing=1.05,
    )
    axes[1].text(
        0.86,
        0.50,
        "Regret\nnarrows",
        transform=axes[1].transAxes,
        color="#8E4E49",
        fontsize=6.5,
        ha="center",
        va="center",
        linespacing=1.05,
    )

    axes[0].annotate(
        f"{data['Candidate axis']['coverage'][-1] - data['Candidate axis']['coverage'][0]:+.1f} pp coverage",
        xy=(data["Candidate axis"]["scale"][-1], data["Candidate axis"]["coverage"][-1]),
        xytext=(0.34, 0.90),
        textcoords="axes fraction",
        fontsize=6.5,
        color=COLORS["coverage"],
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": COLORS["coverage"]},
        ha="left",
        va="center",
    )
    axes[1].annotate(
        f"{data['Evidence axis']['regret'][-1] - data['Evidence axis']['regret'][0]:+.1f} pp regret",
        xy=(data["Evidence axis"]["scale"][-1], data["Evidence axis"]["accuracy"][-1]),
        xytext=(0.32, 0.90),
        textcoords="axes fraction",
        fontsize=6.5,
        color="#8E4E49",
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#8E4E49"},
        ha="left",
        va="center",
    )

    legend_handles = [
        mpl.lines.Line2D(
            [],
            [],
            color=COLORS["coverage"],
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            label="Candidate coverage",
        ),
        mpl.lines.Line2D(
            [],
            [],
            color=COLORS["accuracy"],
            marker="s",
            markersize=4.2,
            linewidth=1.8,
            label="Final accuracy",
        ),
        mpl.patches.Patch(
            facecolor=COLORS["regret"],
            alpha=0.20,
            edgecolor="none",
            label="Selection regret",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        handlelength=2.2,
        columnspacing=1.5,
    )

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.19, top=0.82, wspace=0.16)
    save_options = {"facecolor": "white", "bbox_inches": "tight", "pad_inches": 0.03}
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_stem.with_suffix(".svg"), **save_options)
    fig.savefig(args.output_stem.with_suffix(".pdf"), **save_options)
    fig.savefig(args.output_stem.with_suffix(".png"), dpi=600, **save_options)
    fig.savefig(
        args.output_stem.with_suffix(".tiff"),
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
        **save_options,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
