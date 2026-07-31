#!/usr/bin/env python3
"""Render the CCEA candidate/evidence scaling figure."""

from __future__ import annotations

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
DATA_PATH = BASE_DIR / "dual_axis_scaling_data.csv"
OUTPUT_STEM = BASE_DIR / "ccea_dual_axis_scaling"

COLORS = {
    "coverage": "#174A7E",
    "accuracy": "#2A9D8F",
    "regret": "#D9827C",
    "grid": "#D9DDE2",
    "text": "#252525",
}


def load_data() -> dict[str, dict[str, np.ndarray]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    with DATA_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            grouped.setdefault(row["axis"], []).append(row)

    parsed: dict[str, dict[str, np.ndarray]] = {}
    for axis_name, rows in grouped.items():
        parsed[axis_name] = {
            "scale": np.array([int(row["scale"]) for row in rows]),
            "coverage": np.array([float(row["coverage"]) for row in rows]),
            "accuracy": np.array([float(row["accuracy"]) for row in rows]),
            "regret": np.array([float(row["selection_regret"]) for row in rows]),
        }
    return parsed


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
    ax.set_ylim(68.5, 82.0)
    ax.set_yticks([70, 72, 74, 76, 78, 80, 82])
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
    data = load_data()
    width_mm = 183
    fig, axes = plt.subplots(1, 2, figsize=(width_mm / 25.4, 3.15), sharey=True)

    plot_panel(
        axes[0],
        data["Candidate axis"],
        r"Candidate scaling (fixed $k_E=1$)",
        r"Number of candidate sources, $k_C$",
        "a",
    )
    plot_panel(
        axes[1],
        data["Evidence axis"],
        r"Evidence scaling (fixed $k_C=3$)",
        r"Number of evidence sources, $k_E$",
        "b",
    )

    axes[0].set_ylabel("Performance (%)", labelpad=6)
    axes[1].tick_params(labelleft=False)

    axes[0].text(
        2.03,
        75.1,
        "Selection\nregret",
        color="#8E4E49",
        fontsize=6.5,
        ha="center",
        va="center",
        linespacing=1.05,
    )
    axes[1].text(
        2.02,
        76.4,
        "Regret\nnarrows",
        color="#8E4E49",
        fontsize=6.5,
        ha="center",
        va="center",
        linespacing=1.05,
    )

    axes[0].annotate(
        "+9.0 pp coverage",
        xy=(3, 80.0),
        xytext=(1.55, 81.15),
        fontsize=6.5,
        color=COLORS["coverage"],
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": COLORS["coverage"]},
        ha="left",
        va="center",
    )
    axes[1].annotate(
        "-3.7 pp regret",
        xy=(3, 78.0),
        xytext=(1.42, 78.25),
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
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), **save_options)
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"), **save_options)
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=600, **save_options)
    fig.savefig(
        OUTPUT_STEM.with_suffix(".tiff"),
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
        **save_options,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
