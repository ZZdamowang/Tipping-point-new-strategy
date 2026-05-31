# -*- coding: utf-8 -*-
"""
Focused three-category quota-window sampling for manuscript interpretation.

Compared with the full 0..104 quota grid, this script restricts the displayed
control-group quota window to:

    k12 = 0..40
    k34 = 0..40

It also avoids the global 2-df omnibus result for the primary display. Instead,
it reports:

1. Disease-related 34_vs_0 significance in the expected direction:
   P(34_vs_0 for logMk7_z < 0.05 AND beta_34_vs_0 < 0)
2. Strict intersection significance in the expected direction:
   P(12_vs_0 < 0.05 AND 34_vs_0 < 0.05 AND both betas < 0)

The direction is not inverted: beta < 0 / OR < 1 means higher Mk-7 is associated
with lower odds of higher symptom category relative to category 0.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


WORKDIR = Path(__file__).resolve().parent.parent
OUT_BASE = WORKDIR / "analysis_output" / "tri_multinomial_grid_sampling"


def import_grid_module():
    path = Path(__file__).resolve().parent / "19_tri_grid_heatmap_sampling.py"
    spec = importlib.util.spec_from_file_location("tri_grid_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import helper module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GRID = import_grid_module()
TRI = GRID.TRI


def setup_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.5,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )


def save_fig(fig, out_dir: Path, stem: str) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def output_tag(max_k12: int, max_k34: int, samples_per_cell: int) -> str:
    if samples_per_cell % 1000 == 0:
        sample_tag = f"{samples_per_cell // 1000}k"
    else:
        sample_tag = str(samples_per_cell)
    return f"window_k12_{max_k12}_k34_{max_k34}_{sample_tag}"


def build_window_grid(n_c: int, max_k12: int, max_k34: int) -> pd.DataFrame:
    rows = []
    cell_id = 0
    for n34 in range(max_k34 + 1):
        for n12 in range(max_k12 + 1):
            if n12 + n34 > n_c:
                continue
            n0 = n_c - n12 - n34
            log10_space = (
                math.lgamma(n_c + 1)
                - math.lgamma(n0 + 1)
                - math.lgamma(n12 + 1)
                - math.lgamma(n34 + 1)
            ) / math.log(10)
            rows.append(
                {
                    "cell_id": cell_id,
                    "n0": int(n0),
                    "n12": int(n12),
                    "n34": int(n34),
                    "log10_assignment_space": float(log10_space),
                }
            )
            cell_id += 1
    return pd.DataFrame(rows)


def run_outcome(
    outcome: str,
    cells: pd.DataFrame,
    samples_per_cell: int,
    seed: int,
    batch_size: int,
    device_name: str,
    max_iter: int,
    tol: float,
    ridge: float,
    use_float64: bool,
) -> tuple[pd.DataFrame, dict]:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use a CUDA-enabled PyTorch environment.")

    payload = TRI.prepare_design(outcome)
    n_c = int(payload["n_c"])
    if int(cells[["n12", "n34"]].sum(axis=1).max()) > n_c:
        raise ValueError("Quota window exceeds number of controls")

    n_cells = len(cells)
    device = torch.device(device_name)
    dtype = torch.float64 if use_float64 else torch.float32
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    X = torch.tensor(payload["X"], device=device, dtype=dtype)
    e_y = torch.tensor(payload["e_y"], device=device, dtype=torch.long)
    term_idx = int(payload["term_indices"]["logMk7_z"])

    count = np.zeros(n_cells, dtype=np.int64)
    converged_count = np.zeros(n_cells, dtype=np.int64)

    sig12_count = np.zeros(n_cells, dtype=np.int64)
    sig34_count = np.zeros(n_cells, dtype=np.int64)
    sig12_neg_count = np.zeros(n_cells, dtype=np.int64)
    sig34_neg_count = np.zeros(n_cells, dtype=np.int64)
    both_sig_count = np.zeros(n_cells, dtype=np.int64)
    both_sig_neg_count = np.zeros(n_cells, dtype=np.int64)
    neg12_count = np.zeros(n_cells, dtype=np.int64)
    neg34_count = np.zeros(n_cells, dtype=np.int64)

    p12_sum = np.zeros(n_cells, dtype=np.float64)
    p34_sum = np.zeros(n_cells, dtype=np.float64)
    beta12_sum = np.zeros(n_cells, dtype=np.float64)
    beta34_sum = np.zeros(n_cells, dtype=np.float64)
    or12_sum = np.zeros(n_cells, dtype=np.float64)
    or34_sum = np.zeros(n_cells, dtype=np.float64)

    n12_by_cell = cells["n12"].to_numpy(dtype=np.int16)
    n34_by_cell = cells["n34"].to_numpy(dtype=np.int16)

    processed = 0
    current_cell = 0
    current_remaining = samples_per_cell
    start = time.time()

    while current_cell < n_cells:
        segments, current_cell, current_remaining = GRID.make_segments(
            cells=cells,
            start_cell=current_cell,
            current_remaining=current_remaining,
            samples_per_cell=samples_per_cell,
            batch_size=batch_size,
        )
        if not segments:
            break

        cell_rows = np.concatenate(
            [np.full(take, cell_id, dtype=np.int32) for cell_id, take in segments]
        )
        n12_rows = n12_by_cell[cell_rows]
        n34_rows = n34_by_cell[cell_rows]

        Y = GRID.sample_y_onehot_variable(e_y, n_c, n12_rows, n34_rows, device, dtype, generator)
        beta, cov, converged = TRI.batched_multinomial_newton(
            X,
            Y,
            max_iter=max_iter,
            tol=tol,
            ridge=ridge,
        )
        pvals = TRI.p_values(beta, cov)

        beta_mk7 = beta[:, :, term_idx]
        p_mk7 = pvals[:, :, term_idx]

        beta_np = beta_mk7.detach().cpu().numpy()
        p_np = p_mk7.detach().cpu().numpy()
        conv_np = converged.detach().cpu().numpy()

        offset = 0
        for cell_id, take in segments:
            sl = slice(offset, offset + take)
            p12 = p_np[sl, 0]
            p34 = p_np[sl, 1]
            b12 = beta_np[sl, 0]
            b34 = beta_np[sl, 1]

            sig12 = p12 < 0.05
            sig34 = p34 < 0.05
            neg12 = b12 < 0
            neg34 = b34 < 0
            both = sig12 & sig34
            both_neg = both & neg12 & neg34

            count[cell_id] += take
            converged_count[cell_id] += int(np.sum(conv_np[sl]))
            sig12_count[cell_id] += int(np.sum(sig12))
            sig34_count[cell_id] += int(np.sum(sig34))
            sig12_neg_count[cell_id] += int(np.sum(sig12 & neg12))
            sig34_neg_count[cell_id] += int(np.sum(sig34 & neg34))
            both_sig_count[cell_id] += int(np.sum(both))
            both_sig_neg_count[cell_id] += int(np.sum(both_neg))
            neg12_count[cell_id] += int(np.sum(neg12))
            neg34_count[cell_id] += int(np.sum(neg34))

            p12_sum[cell_id] += float(np.sum(p12))
            p34_sum[cell_id] += float(np.sum(p34))
            beta12_sum[cell_id] += float(np.sum(b12))
            beta34_sum[cell_id] += float(np.sum(b34))
            or12_sum[cell_id] += float(np.sum(np.exp(b12)))
            or34_sum[cell_id] += float(np.sum(np.exp(b34)))

            offset += take

        processed += len(cell_rows)

    rows = []
    for row in cells.itertuples(index=False):
        n = int(count[row.cell_id])
        rows.append(
            {
                "outcome": outcome,
                "cell_id": int(row.cell_id),
                "n0": int(row.n0),
                "n12": int(row.n12),
                "n34": int(row.n34),
                "log10_assignment_space": float(row.log10_assignment_space),
                "sample_size_per_cell": int(samples_per_cell),
                "sampled_assignments": n,
                "converged_count": int(converged_count[row.cell_id]),
                "converged_rate": float(converged_count[row.cell_id] / n) if n else np.nan,
                "sig12_rate": float(sig12_count[row.cell_id] / n) if n else np.nan,
                "sig34_rate": float(sig34_count[row.cell_id] / n) if n else np.nan,
                "sig12_negative_rate": float(sig12_neg_count[row.cell_id] / n) if n else np.nan,
                "sig34_negative_rate": float(sig34_neg_count[row.cell_id] / n) if n else np.nan,
                "both_sig_rate": float(both_sig_count[row.cell_id] / n) if n else np.nan,
                "both_sig_negative_rate": float(both_sig_neg_count[row.cell_id] / n) if n else np.nan,
                "direction12_negative_rate": float(neg12_count[row.cell_id] / n) if n else np.nan,
                "direction34_negative_rate": float(neg34_count[row.cell_id] / n) if n else np.nan,
                "P12_mean": float(p12_sum[row.cell_id] / n) if n else np.nan,
                "P34_mean": float(p34_sum[row.cell_id] / n) if n else np.nan,
                "beta12_mean": float(beta12_sum[row.cell_id] / n) if n else np.nan,
                "beta34_mean": float(beta34_sum[row.cell_id] / n) if n else np.nan,
                "OR12_mean": float(or12_sum[row.cell_id] / n) if n else np.nan,
                "OR34_mean": float(or34_sum[row.cell_id] / n) if n else np.nan,
            }
        )

    elapsed = time.time() - start
    log = {
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "tri_multinomial_quota_window_intersection_sampling",
        "outcome": outcome,
        "n_C": n_c,
        "grid_cells": int(n_cells),
        "samples_per_cell": int(samples_per_cell),
        "total_sampled_assignments": int(n_cells * samples_per_cell),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "device": device_name,
        "dtype": str(dtype).replace("torch.", ""),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "ridge": float(ridge),
        "elapsed_minutes": float(elapsed / 60),
        "assignments_per_second": float(processed / elapsed) if elapsed > 0 else np.nan,
        "model": "Outcome_3cat ~ logMk4_z + logMk7_z + Years_z + Sex_male; multinomial baseline=0",
        "primary_metrics": {
            "sig34_negative_rate": "P(34_vs_0 p<0.05 and beta<0)",
            "both_sig_negative_rate": "P(12_vs_0 p<0.05 and 34_vs_0 p<0.05 and both betas<0)",
        },
        "data_info": payload["info"],
    }
    return pd.DataFrame(rows), log


def pivot_metric(df: pd.DataFrame, metric: str, max_k12: int, max_k34: int) -> np.ndarray:
    mat = np.full((max_k34 + 1, max_k12 + 1), np.nan, dtype=float)
    for row in df.itertuples(index=False):
        mat[int(row.n34), int(row.n12)] = float(getattr(row, metric)) * 100.0
    return mat


def add_contours(ax, mat: np.ndarray) -> None:
    finite = mat[np.isfinite(mat)]
    if finite.size == 0:
        return
    levels = [50, 95]
    valid_levels = [level for level in levels if finite.min() <= level <= finite.max()]
    if not valid_levels:
        return
    yy, xx = np.mgrid[0 : mat.shape[0], 0 : mat.shape[1]]
    cs = ax.contour(xx, yy, mat, levels=valid_levels, colors="#1f2937", linewidths=0.8)
    labels = {level: f"{level:.0f}%" for level in cs.levels}
    ax.clabel(cs, cs.levels, inline=True, fontsize=7, fmt=labels)


def heatmap_panel(
    ax,
    df: pd.DataFrame,
    metric: str,
    title: str,
    max_k12: int,
    max_k34: int,
    add_contour_lines: bool = True,
):
    mat = pivot_metric(df, metric, max_k12, max_k34)
    im = ax.imshow(
        mat,
        origin="lower",
        interpolation="nearest",
        cmap="viridis",
        vmin=0,
        vmax=100,
        extent=[-0.5, max_k12 + 0.5, -0.5, max_k34 + 0.5],
        aspect="equal",
    )
    if add_contour_lines:
        add_contours(ax, mat)
    ax.set_xlim(-0.5, max_k12 + 0.5)
    ax.set_ylim(-0.5, max_k34 + 0.5)
    ax.set_xticks(np.arange(0, max_k12 + 1, 10))
    ax.set_yticks(np.arange(0, max_k34 + 1, 10))
    ax.set_xlabel("C quota for category 12")
    ax.set_ylabel("C quota for category 34")
    ax.set_title(title, fontsize=9, pad=5)
    ax.tick_params(length=2.5, width=0.7)
    return im


def make_figures(df: pd.DataFrame, fig_dir: Path, max_k12: int, max_k34: int) -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    setup_style()

    metric_specs = [
        (
            "sig34_negative_rate",
            "FigTriWindow1_Mk7_34vs0_disease_significance_heatmap",
            "Assignments with 34 vs 0 P < 0.05 and OR < 1 (%)",
            "34 vs 0, P<0.05 and OR<1",
        ),
        (
            "both_sig_negative_rate",
            "FigTriWindow2_Mk7_intersection_significance_heatmap",
            "Assignments with both contrasts P < 0.05 and OR < 1 (%)",
            "Intersection: 12 vs 0 and 34 vs 0",
        ),
    ]

    for metric, stem, cbar_label, title_suffix in metric_specs:
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.1), constrained_layout=True)
        im = None
        for ax, outcome in zip(axes, ["PHQ-9", "GAD-7"]):
            sub = df.loc[df["outcome"] == outcome]
            im = heatmap_panel(
                ax,
                sub,
                metric,
                f"{outcome}: {title_suffix}",
                max_k12=max_k12,
                max_k34=max_k34,
                add_contour_lines=True,
            )
        assert im is not None
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
        cbar.set_label(cbar_label)
        save_fig(fig, fig_dir, stem)

    # Single panel matching the user-identified clinically interpretable panel.
    phq = df.loc[df["outcome"] == "PHQ-9"]
    fig, ax = plt.subplots(figsize=(4.8, 4.1), constrained_layout=True)
    im = heatmap_panel(
        ax,
        phq,
        "sig34_negative_rate",
        "PHQ-9: 34 vs 0, P<0.05 and OR<1",
        max_k12=max_k12,
        max_k34=max_k34,
        add_contour_lines=True,
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.03)
    cbar.set_label("Assignments with P < 0.05 and OR < 1 (%)")
    save_fig(fig, fig_dir, "FigTriWindow3_PHQ9_Mk7_34vs0_focused_heatmap")

    gad = df.loc[df["outcome"] == "GAD-7"]
    fig, ax = plt.subplots(figsize=(4.8, 4.1), constrained_layout=True)
    im = heatmap_panel(
        ax,
        gad,
        "sig34_negative_rate",
        "GAD-7: 34 vs 0, P<0.05 and OR<1",
        max_k12=max_k12,
        max_k34=max_k34,
        add_contour_lines=True,
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.03)
    cbar.set_label("Assignments with P < 0.05 and OR < 1 (%)")
    save_fig(fig, fig_dir, "FigTriWindow4_GAD7_Mk7_34vs0_focused_heatmap")


def summarize(df: pd.DataFrame, out_dir: Path, max_k12: int, max_k34: int) -> pd.DataFrame:
    rows = []
    for outcome, sub in df.groupby("outcome"):
        for metric in ["sig34_negative_rate", "both_sig_negative_rate", "sig34_rate", "both_sig_rate"]:
            vals = sub[metric]
            rows.append(
                {
                    "outcome": outcome,
                    "metric": metric,
                    "cells": int(len(vals)),
                    "mean": float(vals.mean()),
                    "median": float(vals.median()),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "cells_ge_95pct": int((vals >= 0.95).sum()),
                    "cells_ge_50pct": int((vals >= 0.50).sum()),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / f"window_k12_{max_k12}_k34_{max_k34}_mk7_metric_summary.csv", index=False, encoding="utf-8-sig")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-k12", type=int, default=40)
    parser.add_argument("--max-k34", type=int, default=40)
    parser.add_argument("--samples-per-cell", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=65_536)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--float64", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = OUT_BASE / output_tag(args.max_k12, args.max_k34, args.samples_per_cell)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    combined_path = out_dir / f"window_k12_{args.max_k12}_k34_{args.max_k34}_mk7_intersection_summary.csv"

    if args.plot_only:
        if not combined_path.exists():
            raise FileNotFoundError(combined_path)
        combined = pd.read_csv(combined_path)
        make_figures(combined, fig_dir, args.max_k12, args.max_k34)
        print(f"Figures: {fig_dir}")
        return

    # Prepare cells from the PHQ design just to get n_C, then reuse for GAD.
    phq_payload = TRI.prepare_design("PHQ-9")
    cells = build_window_grid(int(phq_payload["n_c"]), args.max_k12, args.max_k34)

    all_rows = []
    logs = []
    seeds = {"PHQ-9": 20260518, "GAD-7": 21260521}
    for outcome in ["PHQ-9", "GAD-7"]:
        start = time.time()
        result, log = run_outcome(
            outcome=outcome,
            cells=cells,
            samples_per_cell=args.samples_per_cell,
            seed=seeds[outcome],
            batch_size=args.batch_size,
            device_name=args.device,
            max_iter=args.max_iter,
            tol=args.tol,
            ridge=args.ridge,
            use_float64=args.float64,
        )
        all_rows.append(result)
        logs.append(log)
        result.to_csv(out_dir / f"window_k12_{args.max_k12}_k34_{args.max_k34}_{outcome.lower().replace('-', '').replace(' ', '')}.csv", index=False, encoding="utf-8-sig")
        print(f"{outcome}: {len(cells) * args.samples_per_cell:,} assignments, elapsed {(time.time()-start)/60:.2f} min")

    combined = pd.concat(all_rows, ignore_index=True)
    combined.to_csv(combined_path, index=False, encoding="utf-8-sig")
    metric_summary = summarize(combined, out_dir, args.max_k12, args.max_k34)

    with pd.ExcelWriter(out_dir / f"window_k12_{args.max_k12}_k34_{args.max_k34}_mk7_intersection_summary.xlsx", engine="openpyxl") as writer:
        combined.to_excel(writer, sheet_name="cell_summary", index=False)
        metric_summary.to_excel(writer, sheet_name="metric_summary", index=False)

    (out_dir / "run_logs.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(logs).to_csv(out_dir / "run_logs.csv", index=False, encoding="utf-8-sig")
    if not args.skip_figures:
        make_figures(combined, fig_dir, args.max_k12, args.max_k34)

    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
