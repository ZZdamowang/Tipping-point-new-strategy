# -*- coding: utf-8 -*-
"""
GPU Monte Carlo sampling over the full three-category C-group quota grid.

For each valid C-group quota pair:

    k12 = number of controls assigned to category 12
    k34 = number of controls assigned to category 34
    k0  = n_C - k12 - k34

the script samples fixed-quota assignments with replacement, fits the same
multinomial logistic model used in the exact three-category runs, and retains
only cell-level summaries. The primary heatmap quantity is the proportion of
sampled assignments with P < 0.05.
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
OUT_DIR = WORKDIR / "analysis_output" / "tri_multinomial_grid_sampling"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_exact_module():
    path = Path(__file__).resolve().parent / "16_tri_gpu_multinomial_exact.py"
    spec = importlib.util.spec_from_file_location("tri_exact_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import helper module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRI = load_exact_module()
EXPOSURES = TRI.EXPOSURES
CLASS_LABELS = TRI.CLASS_LABELS
CONTRAST_LABELS = ["12_vs_0", "34_vs_0", "global_2df"]


def outcome_prefix(outcome: str) -> str:
    return "phq" if outcome == "PHQ-9" else "gad"


def grid_tag(samples_per_cell: int) -> str:
    if samples_per_cell % 1_000_000 == 0:
        return f"grid_{samples_per_cell // 1_000_000}m"
    if samples_per_cell % 1_000 == 0:
        return f"grid_{samples_per_cell // 1_000}k"
    return f"grid_{samples_per_cell}"


def build_grid(n_c: int, max_total_nonzero: int | None = None) -> pd.DataFrame:
    rows = []
    cell_id = 0
    max_nonzero = n_c if max_total_nonzero is None else min(max_total_nonzero, n_c)
    for n34 in range(max_nonzero + 1):
        max_n12 = min(n_c - n34, max_nonzero - n34)
        for n12 in range(max_n12 + 1):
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


def sample_y_onehot_variable(
    e_y: torch.Tensor,
    n_c: int,
    n12_rows: np.ndarray,
    n34_rows: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> torch.Tensor:
    batch_size = int(len(n12_rows))
    perm = torch.rand((batch_size, n_c), device=device, generator=generator).argsort(dim=1)
    rank = torch.empty_like(perm)
    order = torch.arange(n_c, device=device, dtype=perm.dtype).unsqueeze(0).expand(batch_size, -1)
    rank.scatter_(1, perm, order)

    n12 = torch.as_tensor(n12_rows, device=device, dtype=perm.dtype).unsqueeze(1)
    n34 = torch.as_tensor(n34_rows, device=device, dtype=perm.dtype).unsqueeze(1)
    y_c = torch.zeros((batch_size, n_c), device=device, dtype=torch.long)
    y_c[rank < n12] = 1
    y_c[(rank >= n12) & (rank < n12 + n34)] = 2

    e_part = e_y.unsqueeze(0).expand(batch_size, -1)
    y = torch.cat([e_part, y_c], dim=1)
    return torch.stack([(y == 1), (y == 2)], dim=2).to(dtype)


def global_wald_p(beta: torch.Tensor, cov: torch.Tensor, term_idx: int) -> torch.Tensor:
    """Two-degree Wald test for one exposure across both non-baseline logits."""
    p = beta.shape[2]
    indices = torch.tensor([term_idx, p + term_idx], device=beta.device, dtype=torch.long)
    beta_vec = beta[:, :, term_idx]
    cov_sub = cov.index_select(1, indices).index_select(2, indices)
    inv_cov = torch.linalg.inv(cov_sub)
    stat = torch.einsum("bi,bij,bj->b", beta_vec, inv_cov, beta_vec).clamp_min(0)
    return torch.exp(-0.5 * stat).clamp(0, 1)


def make_segments(
    cells: pd.DataFrame,
    start_cell: int,
    current_remaining: int,
    samples_per_cell: int,
    batch_size: int,
) -> tuple[list[tuple[int, int]], int, int]:
    segments: list[tuple[int, int]] = []
    total = 0
    cell_id = start_cell
    remaining = current_remaining
    n_cells = len(cells)

    while cell_id < n_cells and total < batch_size:
        take = min(remaining, batch_size - total)
        segments.append((cell_id, take))
        total += take
        remaining -= take
        if remaining == 0:
            cell_id += 1
            remaining = samples_per_cell

    return segments, cell_id, remaining


def run_outcome(
    outcome: str,
    samples_per_cell: int,
    seed: int,
    batch_size: int,
    device_name: str,
    max_iter: int,
    tol: float,
    ridge: float,
    use_float64: bool,
    max_total_nonzero: int | None,
    progress: bool,
    report_every: int,
) -> tuple[pd.DataFrame, dict]:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use a CUDA-enabled PyTorch environment.")

    payload = TRI.prepare_design(outcome)
    n_c = int(payload["n_c"])
    cells = build_grid(n_c, max_total_nonzero=max_total_nonzero)
    n_cells = len(cells)
    n_exposures = len(EXPOSURES)
    n_contrasts = len(CONTRAST_LABELS)

    count = np.zeros(n_cells, dtype=np.int64)
    converged_count = np.zeros(n_cells, dtype=np.int64)
    p_lt_005_count = np.zeros((n_cells, n_contrasts, n_exposures), dtype=np.int64)
    p_sum = np.zeros((n_cells, n_contrasts, n_exposures), dtype=np.float64)
    beta_sum = np.full((n_cells, 2, n_exposures), np.nan, dtype=np.float64)
    or_sum = np.full((n_cells, 2, n_exposures), np.nan, dtype=np.float64)
    direction_positive_count = np.zeros((n_cells, 2, n_exposures), dtype=np.int64)
    beta_sum[:, :, :] = 0.0
    or_sum[:, :, :] = 0.0

    device = torch.device(device_name)
    dtype = torch.float64 if use_float64 else torch.float32
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    X = torch.tensor(payload["X"], device=device, dtype=dtype)
    e_y = torch.tensor(payload["e_y"], device=device, dtype=torch.long)
    term_indices = payload["term_indices"]
    term_idx_values = [term_indices[exposure] for exposure in EXPOSURES]
    term_idx_tensor = torch.tensor(term_idx_values, device=device, dtype=torch.long)

    total_samples = n_cells * samples_per_cell
    processed = 0
    current_cell = 0
    current_remaining = samples_per_cell
    last_report = 0
    start = time.time()

    n12_by_cell = cells["n12"].to_numpy(dtype=np.int16)
    n34_by_cell = cells["n34"].to_numpy(dtype=np.int16)

    while current_cell < n_cells:
        segments, current_cell, current_remaining = make_segments(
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

        Y = sample_y_onehot_variable(e_y, n_c, n12_rows, n34_rows, device, dtype, generator)
        beta, cov, converged = TRI.batched_multinomial_newton(
            X,
            Y,
            max_iter=max_iter,
            tol=tol,
            ridge=ridge,
        )
        pvals = TRI.p_values(beta, cov)

        beta_sel = beta.index_select(2, term_idx_tensor)
        p_sel = pvals.index_select(2, term_idx_tensor)
        global_ps = torch.stack([global_wald_p(beta, cov, idx) for idx in term_idx_values], dim=1)

        beta_np = beta_sel.detach().cpu().numpy()
        p_np = p_sel.detach().cpu().numpy()
        global_p_np = global_ps.detach().cpu().numpy()
        converged_np = converged.detach().cpu().numpy()

        offset = 0
        for cell_id, take in segments:
            sl = slice(offset, offset + take)
            count[cell_id] += take
            converged_count[cell_id] += int(np.sum(converged_np[sl]))

            p_lt_005_count[cell_id, 0:2, :] += np.sum(p_np[sl] < 0.05, axis=0)
            p_sum[cell_id, 0:2, :] += np.sum(p_np[sl], axis=0)
            p_lt_005_count[cell_id, 2, :] += np.sum(global_p_np[sl] < 0.05, axis=0)
            p_sum[cell_id, 2, :] += np.sum(global_p_np[sl], axis=0)

            beta_seg = beta_np[sl]
            beta_sum[cell_id, :, :] += np.sum(beta_seg, axis=0)
            or_sum[cell_id, :, :] += np.sum(np.exp(beta_seg), axis=0)
            direction_positive_count[cell_id, :, :] += np.sum(beta_seg > 0, axis=0)
            offset += take

        processed += int(len(cell_rows))
        if progress and (processed - last_report >= report_every or processed == total_samples):
            elapsed = time.time() - start
            rate = processed / max(elapsed, 1e-9)
            eta = (total_samples - processed) / max(rate, 1e-9)
            print(
                f"{outcome}: {processed:,}/{total_samples:,} "
                f"({100 * processed / total_samples:.2f}%), ETA {eta / 60:.1f} min"
            )
            last_report = processed

    elapsed = time.time() - start
    rows = []
    for _, cell in cells.iterrows():
        cell_id = int(cell["cell_id"])
        n = int(count[cell_id])
        for exposure_idx, exposure in enumerate(EXPOSURES):
            for contrast_idx, contrast in enumerate(CONTRAST_LABELS):
                is_global = contrast == "global_2df"
                base = {
                    "outcome": outcome,
                    "cell_id": cell_id,
                    "n0": int(cell["n0"]),
                    "n12": int(cell["n12"]),
                    "n34": int(cell["n34"]),
                    "log10_assignment_space": float(cell["log10_assignment_space"]),
                    "sample_size_per_cell": int(samples_per_cell),
                    "sampled_assignments": n,
                    "converged_count": int(converged_count[cell_id]),
                    "converged_rate": float(converged_count[cell_id] / n) if n else np.nan,
                    "contrast": contrast,
                    "term": exposure,
                    "P_mean": float(p_sum[cell_id, contrast_idx, exposure_idx] / n) if n else np.nan,
                    "P_lt_005_rate": float(p_lt_005_count[cell_id, contrast_idx, exposure_idx] / n) if n else np.nan,
                }
                if is_global:
                    base.update(
                        {
                            "beta_mean": np.nan,
                            "OR_mean": np.nan,
                            "direction_positive_rate": np.nan,
                        }
                    )
                else:
                    base.update(
                        {
                            "beta_mean": float(beta_sum[cell_id, contrast_idx, exposure_idx] / n) if n else np.nan,
                            "OR_mean": float(or_sum[cell_id, contrast_idx, exposure_idx] / n) if n else np.nan,
                            "direction_positive_rate": float(direction_positive_count[cell_id, contrast_idx, exposure_idx] / n) if n else np.nan,
                        }
                    )
                rows.append(base)

    summary = pd.DataFrame(rows)
    run_log = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "tri_multinomial_full_quota_grid_monte_carlo_age12_50",
        "sampling_scheme": "with_replacement_uniform_fixed_quota",
        "outcome": outcome,
        "n_C": int(n_c),
        "grid_cells": int(n_cells),
        "samples_per_cell": int(samples_per_cell),
        "total_sampled_assignments": int(total_samples),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "device": str(device),
        "dtype": str(dtype),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "ridge": float(ridge),
        "elapsed_minutes": float(elapsed / 60),
        "assignments_per_second": float(total_samples / elapsed) if elapsed > 0 else None,
        "model": "Outcome_3cat ~ logMk4_z + logMk7_z + Years_z + Sex_male; multinomial baseline=0",
        "contrasts": CONTRAST_LABELS,
        "data_info": payload["info"],
    }
    torch.cuda.empty_cache() if device.type == "cuda" else None
    return summary, run_log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outcome", choices=["PHQ-9", "GAD-7", "ALL"], default="ALL")
    parser.add_argument("--samples-per-cell", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--batch-size", type=int, default=65_536)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--float64", action="store_true")
    parser.add_argument("--max-total-nonzero", type=int, default=-1)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--report-every", type=int, default=5_000_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outcomes = ["PHQ-9", "GAD-7"] if args.outcome == "ALL" else [args.outcome]
    max_total_nonzero = None if args.max_total_nonzero < 0 else args.max_total_nonzero
    run_dir = OUT_DIR / grid_tag(args.samples_per_cell)
    run_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    logs = []
    for i, outcome in enumerate(outcomes):
        run_seed = args.seed + i * 1_000_003
        print("=" * 80)
        print(
            f"Running {outcome}: samples_per_cell={args.samples_per_cell:,}, "
            f"seed={run_seed}, batch_size={args.batch_size:,}"
        )
        summary, run_log = run_outcome(
            outcome=outcome,
            samples_per_cell=args.samples_per_cell,
            seed=run_seed,
            batch_size=args.batch_size,
            device_name=args.device,
            max_iter=args.max_iter,
            tol=args.tol,
            ridge=args.ridge,
            use_float64=args.float64,
            max_total_nonzero=max_total_nonzero,
            progress=args.progress,
            report_every=args.report_every,
        )
        prefix = outcome_prefix(outcome)
        summary.to_csv(run_dir / f"summary_terms_{prefix}.csv", index=False, encoding="utf-8-sig")
        (run_dir / f"run_log_{prefix}.json").write_text(
            json.dumps(run_log, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        pd.DataFrame([{k: v for k, v in run_log.items() if k != "data_info"}]).to_csv(
            run_dir / f"run_log_{prefix}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        summaries.append(summary)
        logs.append({k: v for k, v in run_log.items() if k != "data_info"})
        print(
            f"{outcome} finished in {run_log['elapsed_minutes']:.2f} min; "
            f"{run_log['assignments_per_second']:.0f} assignments/s"
        )

    if summaries:
        combined = pd.concat(summaries, ignore_index=True)
        combined.to_csv(run_dir / "summary_terms.csv", index=False, encoding="utf-8-sig")
        combined.loc[combined["term"] == "logMk7_z"].to_csv(
            run_dir / "summary_mk7_terms.csv",
            index=False,
            encoding="utf-8-sig",
        )
        with pd.ExcelWriter(run_dir / "tri_grid_heatmap_summary.xlsx", engine="openpyxl") as writer:
            combined.to_excel(writer, sheet_name="all_terms", index=False)
            combined.loc[combined["term"] == "logMk7_z"].to_excel(writer, sheet_name="mk7", index=False)
            pd.DataFrame(logs).to_excel(writer, sheet_name="run_logs", index=False)
    if logs:
        pd.DataFrame(logs).to_csv(run_dir / "run_logs.csv", index=False, encoding="utf-8-sig")

    print(f"Output: {run_dir}")


if __name__ == "__main__":
    main()
