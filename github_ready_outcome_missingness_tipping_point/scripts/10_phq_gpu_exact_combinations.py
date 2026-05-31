# -*- coding: utf-8 -*-
"""
Exact GPU enumeration for PHQ-9 01 vs 234 with Table 1 age-filtered controls.

This script exhaustively enumerates all binary assignments in which exactly
K control participants are assigned to the PHQ-9 moderate-or-above event
group. It uses batched tensor IRLS for Model A:

    PHQ9_01_vs_234 ~ logMk4_z + logMk7_z + Years_z + Sex_male

No Group covariate is used. Only compact arrays of OR/P values are stored
for exact summary quantiles; no per-model CSV is written.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch


WORKDIR = Path(__file__).resolve().parent.parent
OUT_DIR = WORKDIR / "analysis_output" / "phq_gpu_exact"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_SEED = 20260517
TERMS = ["logMk4_z", "logMk7_z"]
MODEL_COVARIATES = ["logMk4_z", "logMk7_z", "Years_z", "Sex_male"]


def find_clean_workbook() -> Path:
    candidates = sorted(WORKDIR.glob("E_C_*.xlsx"), key=lambda p: (len(p.name), p.name))
    if not candidates:
        raise FileNotFoundError("No E_C_*.xlsx workbook found.")
    return max(candidates, key=lambda p: len(p.name))


def zscore(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").astype(float)
    sd = vals.std()
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.zeros(len(vals)), index=series.index, dtype=float)
    return (vals - vals.mean()) / sd


def prepare_design() -> dict:
    path = find_clean_workbook()
    df = pd.read_excel(path, sheet_name=0)
    df = df.rename(columns={"Mk-4": "Mk4", "Mk-7": "Mk7"})
    for col in ["PHQ-9", "Mk4", "Mk7", "Years"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_raw = len(df)
    df = df[df["Years"].between(12, 50, inclusive="both")].copy()
    n_age_filtered = len(df)
    df["Sex_male"] = (df["Sex"].astype(str).str.upper() == "M").astype(float)
    df["logMk4"] = np.log(df["Mk4"].clip(lower=1e-9))
    df["logMk7"] = np.log(df["Mk7"].clip(lower=1e-9))
    df["logMk4_z"] = zscore(df["logMk4"])
    df["logMk7_z"] = zscore(df["logMk7"])
    df["Years_z"] = zscore(df["Years"])

    e_mask = df["Group"].astype(str).str.upper() == "E"
    c_mask = df["Group"].astype(str).str.upper() == "C"
    e_df = df.loc[e_mask].copy()
    c_df = df.loc[c_mask].copy()
    phq = pd.to_numeric(e_df["PHQ-9"], errors="coerce")
    e_valid = phq.notna()
    e_df = e_df.loc[e_valid].copy()
    e_y = (phq.loc[e_valid] >= 2).astype(int).to_numpy()

    combined = pd.concat([e_df, c_df], axis=0).copy()
    X_df = combined[MODEL_COVARIATES].replace([np.inf, -np.inf], np.nan)
    valid = X_df.notna().all(axis=1).to_numpy()
    if not valid.all():
        X_df = X_df.loc[valid]

    X = sm.add_constant(X_df.astype(float), has_constant="add")
    columns = list(X.columns)
    term_indices = {term: columns.index(term) for term in TERMS}
    info = {
        "source_file": path.name,
        "age_filter": "12-50 years",
        "n_raw": int(n_raw),
        "n_after_age_filter": int(n_age_filtered),
        "n_E_with_PHQ": int(len(e_df)),
        "n_C": int(len(c_df)),
        "e_events": int(e_y.sum()),
        "columns": columns,
        "term_indices": term_indices,
    }
    return {
        "X": X.to_numpy(dtype=np.float64),
        "columns": columns,
        "term_indices": term_indices,
        "e_y": e_y.astype(np.float64),
        "n_e": len(e_df),
        "n_c": len(c_df),
        "valid": valid,
        "info": info,
    }


def batched_logistic_irls(
    X: torch.Tensor,
    Y: torch.Tensor,
    max_iter: int,
    tol: float,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = Y.shape[0]
    p = X.shape[1]
    beta = torch.zeros((batch_size, p), device=X.device, dtype=X.dtype)
    eye = torch.eye(p, device=X.device, dtype=X.dtype).unsqueeze(0)
    converged = torch.zeros(batch_size, device=X.device, dtype=torch.bool)

    for _ in range(max_iter):
        eta = beta @ X.T
        mu = torch.sigmoid(eta).clamp(1e-6, 1 - 1e-6)
        grad = (Y - mu) @ X
        w = mu * (1 - mu)
        Xw = X.unsqueeze(0) * w.unsqueeze(2)
        hess = torch.matmul(Xw.transpose(1, 2), X.unsqueeze(0)) + ridge * eye
        step = torch.linalg.solve(hess, grad.unsqueeze(2)).squeeze(2)
        beta = beta + step
        delta = torch.max(torch.abs(step), dim=1).values
        converged |= delta < tol
        if bool(torch.all(converged)):
            break

    eta = beta @ X.T
    mu = torch.sigmoid(eta).clamp(1e-6, 1 - 1e-6)
    w = mu * (1 - mu)
    Xw = X.unsqueeze(0) * w.unsqueeze(2)
    hess = torch.matmul(Xw.transpose(1, 2), X.unsqueeze(0)) + ridge * eye
    cov = torch.linalg.inv(hess)
    return beta, cov, converged


def p_values_from_beta(beta: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    se = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2).clamp_min(1e-12))
    z = beta / se
    return torch.erfc(torch.abs(z) / math.sqrt(2.0)).clamp(0, 1)


def make_y_batch(events_np: np.ndarray, e_y: torch.Tensor, n_c: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    events = torch.as_tensor(events_np.astype(np.int64, copy=False), device=device)
    b = events.shape[0]
    c_y = torch.zeros((b, n_c), device=device, dtype=dtype)
    c_y.scatter_(1, events, 1.0)
    e_part = e_y.unsqueeze(0).expand(b, -1)
    return torch.cat([e_part, c_y], dim=1)


def summarize_array(arr: np.memmap) -> dict:
    # np.quantile on this memmap is exact for the stored float32 values.
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.quantile(arr, 0.5)),
        "q025": float(np.quantile(arr, 0.025)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "q975": float(np.quantile(arr, 0.975)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def run_exact(args: argparse.Namespace) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use .venv_cuda or set --device cpu for testing.")

    payload = prepare_design()
    n_c = int(payload["n_c"])
    if not (0 <= args.c_events <= n_c):
        raise ValueError(f"Require 0 <= --c-events <= n_C ({n_c}).")
    total_combinations = math.comb(n_c, args.c_events)
    target_total = total_combinations
    if args.max_combinations:
        if args.max_combinations < 1:
            raise ValueError("--max-combinations must be positive when provided.")
        target_total = min(args.max_combinations, total_combinations)

    run_dir = OUT_DIR / args.tag
    values_dir = run_dir / "values"
    values_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = torch.float64 if args.float64 else torch.float32

    payload["info"]["n_C_events_per_assignment"] = int(args.c_events)
    payload["info"]["total_combinations"] = int(total_combinations)
    payload["info"]["total_events_per_assignment"] = int(payload["e_y"].sum() + args.c_events)
    X = torch.tensor(payload["X"], device=device, dtype=dtype)
    e_y = torch.tensor(payload["e_y"], device=device, dtype=dtype)
    term_indices = payload["term_indices"]

    memmaps = {}
    for term in TERMS:
        memmaps[(term, "OR")] = np.memmap(values_dir / f"{term}_OR.float32.dat", mode="w+", dtype=np.float32, shape=(target_total,))
        memmaps[(term, "P")] = np.memmap(values_dir / f"{term}_P.float32.dat", mode="w+", dtype=np.float32, shape=(target_total,))

    buffer = np.empty((args.batch_size, args.c_events), dtype=np.int16)
    fill = 0
    pos = 0
    converged_count = 0
    start = time.time()
    last_report = 0

    def flush(current_fill: int) -> int:
        nonlocal pos, converged_count, last_report
        if current_fill == 0:
            return 0
        events_np = buffer[:current_fill]
        Y = make_y_batch(events_np, e_y, payload["n_c"], device, dtype)
        beta, cov, converged = batched_logistic_irls(
            X,
            Y,
            max_iter=args.max_iter,
            tol=args.tol,
            ridge=args.ridge,
        )
        pvals = p_values_from_beta(beta, cov)
        converged_count += int(converged.sum().item())
        end = pos + current_fill
        for term in TERMS:
            idx = term_indices[term]
            memmaps[(term, "OR")][pos:end] = torch.exp(beta[:, idx]).detach().cpu().numpy().astype(np.float32, copy=False)
            memmaps[(term, "P")][pos:end] = pvals[:, idx].detach().cpu().numpy().astype(np.float32, copy=False)
        pos = end
        if args.progress and (pos - last_report >= args.report_every or pos == target_total):
            elapsed = time.time() - start
            rate = pos / max(elapsed, 1e-9)
            eta = (target_total - pos) / max(rate, 1e-9)
            print(f"Progress {pos:,}/{target_total:,} ({100 * pos / target_total:.2f}%), ETA {eta / 60:.1f} min")
            last_report = pos
        return 0

    for combo in itertools.combinations(range(n_c), args.c_events):
        if pos + fill >= target_total:
            break
        buffer[fill, :] = combo
        fill += 1
        if fill == args.batch_size:
            fill = flush(fill)

    if fill:
        fill = flush(fill)

    for mmap in memmaps.values():
        mmap.flush()

    if pos != target_total:
        raise RuntimeError(f"Enumerated {pos}, expected {target_total}")

    rows = []
    for term in TERMS:
        ors = memmaps[(term, "OR")]
        ps = memmaps[(term, "P")]
        or_stats = summarize_array(ors)
        p_stats = summarize_array(ps)
        rows.append(
            {
                "term": term,
                "n": int(target_total),
                "OR_mean": or_stats["mean"],
                "OR_median": or_stats["median"],
                "OR_q025": or_stats["q025"],
                "OR_q25": or_stats["q25"],
                "OR_q75": or_stats["q75"],
                "OR_q975": or_stats["q975"],
                "OR_min": or_stats["min"],
                "OR_max": or_stats["max"],
                "P_mean": p_stats["mean"],
                "P_median": p_stats["median"],
                "P_q025": p_stats["q025"],
                "P_q975": p_stats["q975"],
                "P_min": p_stats["min"],
                "P_max": p_stats["max"],
                "P_lt_005_rate": float(np.mean(ps < 0.05)),
                "direction_positive_rate": float(np.mean(ors > 1)),
            }
        )

    elapsed = time.time() - start
    summary = pd.DataFrame(rows)
    summary.to_csv(run_dir / "summary_terms.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(run_dir / "summary_results.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="terms", index=False)

    run_log = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": f"PHQ9_exact_C{n_c}_choose{args.c_events}_age12_50",
        "endpoint": "01_vs_234",
        "is_full_exact": target_total == total_combinations,
        "enumerated_combinations": target_total,
        "total_combinations": total_combinations,
        "batch_size": args.batch_size,
        "device": str(device),
        "dtype": str(dtype),
        "max_iter": args.max_iter,
        "tol": args.tol,
        "ridge": args.ridge,
        "converged_count": converged_count,
        "elapsed_minutes": elapsed / 60,
        "combinations_per_second": target_total / elapsed if elapsed > 0 else None,
        "values_dir": str(values_dir),
        "data_info": payload["info"],
    }
    (run_dir / "run_log.json").write_text(json.dumps(run_log, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([run_log]).drop(columns=["data_info"]).to_csv(run_dir / "run_log.csv", index=False, encoding="utf-8-sig")

    print(summary.to_string(index=False))
    print(f"Elapsed: {elapsed / 60:.2f} min")
    print(f"Output: {run_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=131072)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tag", type=str, default="exact_age12_50_choose4")
    parser.add_argument("--c-events", type=int, default=4)
    parser.add_argument("--max-iter", type=int, default=25)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--float64", action="store_true")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--report-every", type=int, default=5_000_000)
    parser.add_argument("--max-combinations", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_exact(args)


if __name__ == "__main__":
    main()
