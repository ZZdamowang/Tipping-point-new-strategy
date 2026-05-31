# -*- coding: utf-8 -*-
"""
Plot PHQ-9 tipping-point results.

Input:
    analysis_output/phq_tipping_point/<tag>/tipping_point_k_terms.csv

Outputs:
    figures/FigTP1_Mk7_significance_rate.png/pdf
    figures/FigTP2_Mk7_OR_distribution.png/pdf
    figures/FigTP3_Mk7_direction_flip.png/pdf
    figures/FigTP4_Mk4_Mk7_significance_compare.png/pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


WORKDIR = Path(__file__).resolve().parent.parent
BASE_DIR = WORKDIR / "analysis_output" / "phq_tipping_point"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_data(tag: str) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    run_dir = BASE_DIR / tag
    terms_path = run_dir / "tipping_point_k_terms.csv"
    tipping_path = run_dir / "tipping_points.csv"
    if not terms_path.exists():
        raise FileNotFoundError(f"Missing {terms_path}")
    terms = pd.read_csv(terms_path)
    tipping = pd.read_csv(tipping_path) if tipping_path.exists() else pd.DataFrame()
    return run_dir, terms, tipping


def event_rate_percent(df: pd.DataFrame) -> pd.Series:
    return df["C_event_rate"] * 100.0


def save_fig(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(figures_dir / f"{stem}.png")
    fig.savefig(figures_dir / f"{stem}.pdf")
    fig.savefig(figures_dir / f"{stem}.svg")
    plt.close(fig)


def _threshold_label(row: pd.Series) -> tuple[float, str, str]:
    threshold = float(row["threshold"])
    rate = float(row["observed_min_evaluated_C_event_rate"]) * 100.0
    label = f"{int(round(threshold * 100))}% = {rate:.2f}%"
    color = "#b91c1c" if threshold >= 0.95 else "#7c3aed"
    return rate, label, color


def add_tipping_x_markers(ax: plt.Axes, tipping: pd.DataFrame) -> None:
    if tipping.empty:
        return
    for _, row in tipping.iterrows():
        if row.get("status") == "found" and not pd.isna(row.get("binary_tipping_K")):
            rate, label, color = _threshold_label(row)
            ax.axvline(rate, color=color, lw=1.1, alpha=0.68, ls="--")
            ax.text(
                rate,
                0.035,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8,
                color=color,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
            )


def add_threshold_lines(ax: plt.Axes, tipping: pd.DataFrame, n_c: int) -> None:
    for y, label in [(95, "95% stability"), (50, "50% majority")]:
        ax.axhline(y, color="#6b7280", lw=1.1, ls="--")
        ax.text(0.99, y + 1.5, label, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8)
    if tipping.empty:
        return
    for _, row in tipping.iterrows():
        if row.get("status") == "found" and not pd.isna(row.get("binary_tipping_K")):
            rate, label, color = _threshold_label(row)
            ax.axvline(rate, color=color, lw=1.2, alpha=0.75, ls="--")
            ax.text(
                rate,
                2.2,
                label,
                ha="center",
                va="bottom",
                fontsize=8,
                color=color,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
            )


def plot_significance(terms: pd.DataFrame, tipping: pd.DataFrame, figures_dir: Path) -> None:
    mk7 = terms.loc[terms["term"] == "logMk7_z"].sort_values("K")
    n_c = int(round((mk7["K"] / mk7["C_event_rate"]).median()))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(event_rate_percent(mk7), mk7["P_lt_005_rate"] * 100, color="#0f766e", marker="o", ms=3.5, lw=1.8)
    add_threshold_lines(ax, tipping, n_c)
    ax.set_xlabel("Control PHQ-9 moderate-or-above event rate (%)")
    ax.set_ylabel("Mk-7 assignments with P < 0.05 (%)")
    ax.set_title("Tipping-point curve for Mk-7 statistical significance")
    ax.set_ylim(-2, 102)
    ax.set_xlim(max(0, event_rate_percent(mk7).min() - 2), min(100, event_rate_percent(mk7).max() + 2))
    save_fig(fig, figures_dir, "FigTP1_Mk7_significance_rate")


def plot_or_distribution(terms: pd.DataFrame, tipping: pd.DataFrame, figures_dir: Path) -> None:
    mk7 = terms.loc[terms["term"] == "logMk7_z"].sort_values("K")
    x = event_rate_percent(mk7).to_numpy()
    y = mk7["OR_median"].to_numpy()
    lo = mk7["OR_q025"].to_numpy()
    hi = mk7["OR_q975"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.fill_between(x, lo, hi, color="#99f6e4", alpha=0.45, label="2.5-97.5% assignment range")
    ax.plot(x, y, color="#0f766e", marker="o", ms=3.5, lw=1.8, label="Median OR")
    ax.axhline(1.0, color="#6b7280", lw=1.1, ls="--")
    ax.set_xlabel("Control PHQ-9 moderate-or-above event rate (%)")
    ax.set_ylabel("Mk-7 odds ratio")
    ax.set_title("Mk-7 OR distribution across control-event assignments")
    ax.legend(frameon=False, loc="best")
    add_tipping_x_markers(ax, tipping)
    save_fig(fig, figures_dir, "FigTP2_Mk7_OR_distribution")


def plot_direction(terms: pd.DataFrame, tipping: pd.DataFrame, figures_dir: Path) -> None:
    mk7 = terms.loc[terms["term"] == "logMk7_z"].sort_values("K")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(event_rate_percent(mk7), mk7["direction_positive_rate"] * 100, color="#7c3aed", marker="o", ms=3.5, lw=1.8)
    ax.axhline(50, color="#6b7280", lw=1.1, ls="--")
    ax.set_xlabel("Control PHQ-9 moderate-or-above event rate (%)")
    ax.set_ylabel("Mk-7 assignments with OR > 1 (%)")
    ax.set_title("Direction reversal curve for Mk-7")
    ax.set_ylim(-2, 102)
    add_tipping_x_markers(ax, tipping)
    save_fig(fig, figures_dir, "FigTP3_Mk7_direction_flip")


def plot_compare(terms: pd.DataFrame, tipping: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    colors = {"logMk4_z": "#334155", "logMk7_z": "#0f766e"}
    labels = {"logMk4_z": "Mk-4", "logMk7_z": "Mk-7"}
    for term in ["logMk4_z", "logMk7_z"]:
        sub = terms.loc[terms["term"] == term].sort_values("K")
        ax.plot(event_rate_percent(sub), sub["P_lt_005_rate"] * 100, marker="o", ms=3.2, lw=1.7, color=colors[term], label=labels[term])
    n_c = int(round((terms["K"] / terms["C_event_rate"]).median()))
    add_threshold_lines(ax, tipping, n_c)
    ax.set_xlabel("Control PHQ-9 moderate-or-above event rate (%)")
    ax.set_ylabel("Assignments with P < 0.05 (%)")
    ax.set_title("Significance-rate comparison for Mk-4 and Mk-7")
    ax.set_ylim(-2, 102)
    ax.legend(frameon=False, loc="best")
    save_fig(fig, figures_dir, "FigTP4_Mk4_Mk7_significance_compare")


def write_plot_log(run_dir: Path, figures_dir: Path, terms: pd.DataFrame, tipping: pd.DataFrame) -> None:
    log = {
        "figures_dir": str(figures_dir),
        "n_k_values": int(terms["K"].nunique()),
        "k_values": [int(x) for x in sorted(terms["K"].unique())],
        "terms": sorted(terms["term"].unique().tolist()),
        "tipping_points": tipping.to_dict(orient="records") if not tipping.empty else [],
    }
    (figures_dir / "plot_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="tipping_1m")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_style()
    run_dir, terms, tipping = load_data(args.tag)
    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_significance(terms, tipping, figures_dir)
    plot_or_distribution(terms, tipping, figures_dir)
    plot_direction(terms, tipping, figures_dir)
    plot_compare(terms, tipping, figures_dir)
    write_plot_log(run_dir, figures_dir, terms, tipping)
    print(f"Figures written to: {figures_dir}")


if __name__ == "__main__":
    main()
