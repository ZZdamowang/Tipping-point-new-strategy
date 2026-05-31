# -*- coding: utf-8 -*-
"""
GPU tipping-point analysis for GAD-7 01 vs 234.

This is the GAD-7 counterpart of the mature PHQ-9 tipping-point workflow.
The control-group event count K is varied. For each K, the script samples
control event assignments uniformly, fits Model A with batched tensor IRLS,
and summarizes Mk-4/Mk-7 OR and P-value distributions.

Model A:
    GAD7_01_vs_234 ~ logMk4_z + logMk7_z + Years_z + Sex_male

No Group covariate is used.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch


warnings.filterwarnings("ignore")

WORKDIR = Path(__file__).resolve().parent.parent
OUT_DIR = WORKDIR / "analysis_output" / "gad_tipping_point"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_SEED = 20260517
TERMS = ["logMk4_z", "logMk7_z"]
MODEL_COVARIATES = ["logMk4_z", "logMk7_z", "Years_z", "Sex_male"]
OUTCOME_COL = "GAD-7"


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
    for col in [OUTCOME_COL, "Mk4", "Mk7", "Years"]:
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

    outcome = pd.to_numeric(e_df[OUTCOME_COL], errors="coerce")
    e_valid = outcome.notna()
    e_df = e_df.loc[e_valid].copy()
    e_y = (outcome.loc[e_valid] >= 2).astype(int).to_numpy()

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
        "outcome": OUTCOME_COL,
        "endpoint": "01_vs_234",
        "age_filter": "12-50 years",
        "n_raw": int(n_raw),
        "n_after_age_filter": int(n_age_filtered),
        "n_E_with_GAD": int(len(e_df)),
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


def make_y_batch(
    e_y: torch.Tensor,
    n_c: int,
    k: int,
    batch_size: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if k == 0:
        c_y = torch.zeros((batch_size, n_c), device=device, dtype=dtype)
    elif k == n_c:
        c_y = torch.ones((batch_size, n_c), device=device, dtype=dtype)
    else:
        scores = torch.rand((batch_size, n_c), generator=generator, device=device)
        if k <= n_c - k:
            idx = torch.topk(scores, k=k, dim=1).indices
            c_y = torch.zeros((batch_size, n_c), device=device, dtype=dtype)
            c_y.scatter_(1, idx, 1.0)
        else:
            idx = torch.topk(scores, k=n_c - k, dim=1, largest=False).indices
            c_y = torch.ones((batch_size, n_c), device=device, dtype=dtype)
            c_y.scatter_(1, idx, 0.0)
    e_part = e_y.unsqueeze(0).expand(batch_size, -1)
    return torch.cat([e_part, c_y], dim=1)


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
        w = (mu * (1 - mu)).to(X.dtype)
        Xw = X.unsqueeze(0) * w.unsqueeze(2)
        hess = torch.matmul(Xw.transpose(1, 2), X.unsqueeze(0)) + ridge * eye
        try:
            step = torch.linalg.solve(hess, grad.unsqueeze(2)).squeeze(2)
        except RuntimeError:
            hess = hess + 1e-4 * eye
            step = torch.linalg.solve(hess, grad.unsqueeze(2)).squeeze(2)
        beta = beta + step
        delta = torch.max(torch.abs(step), dim=1).values
        converged |= delta < tol
        if bool(torch.all(converged)):
            break

    eta = beta @ X.T
    mu = torch.sigmoid(eta).clamp(1e-6, 1 - 1e-6)
    w = (mu * (1 - mu)).to(X.dtype)
    Xw = X.unsqueeze(0) * w.unsqueeze(2)
    hess = torch.matmul(Xw.transpose(1, 2), X.unsqueeze(0)) + ridge * eye
    cov = torch.linalg.inv(hess)
    return beta, cov, converged


def p_values_from_beta(beta: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    se = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2).clamp_min(1e-12))
    z = beta / se
    return torch.erfc(torch.abs(z) / math.sqrt(2.0)).clamp(0, 1)


def summarize_arrays(values: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.quantile(values, 0.5)),
        "q025": float(np.quantile(values, 0.025)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "q975": float(np.quantile(values, 0.975)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def unique_assignment_count(n_c: int, k: int) -> int:
    return math.comb(n_c, k)


def run_single_k(args: argparse.Namespace, payload: dict, k: int) -> tuple[pd.DataFrame, dict]:
    device = torch.device(args.device)
    dtype = torch.float64 if args.float64 else torch.float32
    X = torch.tensor(payload["X"], device=device, dtype=dtype)
    e_y = torch.tensor(payload["e_y"], device=device, dtype=dtype)
    term_indices = payload["term_indices"]
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed + 1009 * k)

    unique_n = unique_assignment_count(payload["n_c"], k)
    samples_to_run = 1 if unique_n == 1 else args.samples

    store = {term: {"OR": [], "P": []} for term in TERMS}
    converged_count = 0
    done = 0
    start = time.time()

    while done < samples_to_run:
        b = min(args.batch_size, samples_to_run - done)
        Y = make_y_batch(e_y, payload["n_c"], k, b, generator, device, dtype)
        beta, cov, converged = batched_logistic_irls(
            X,
            Y,
            max_iter=args.max_iter,
            tol=args.tol,
            ridge=args.ridge,
        )
        pvals = p_values_from_beta(beta, cov)
        converged_count += int(converged.sum().item())

        for term in TERMS:
            idx = term_indices[term]
            store[term]["OR"].append(torch.exp(beta[:, idx]).detach().cpu().numpy())
            store[term]["P"].append(pvals[:, idx].detach().cpu().numpy())

        done += b

    rows = []
    for term in TERMS:
        ors = np.concatenate(store[term]["OR"])
        ps = np.concatenate(store[term]["P"])
        or_stats = summarize_arrays(ors)
        p_stats = summarize_arrays(ps)
        rows.append(
            {
                "K": k,
                "C_event_rate": k / payload["n_c"],
                "term": term,
                "samples_requested": int(args.samples),
                "samples_run": int(samples_to_run),
                "unique_assignments": int(unique_n),
                "n_E_with_GAD": int(payload["n_e"]),
                "n_C": int(payload["n_c"]),
                "E_events": int(payload["e_y"].sum()),
                "C_events": int(k),
                "total_events": int(payload["e_y"].sum() + k),
                "converged_count": int(converged_count),
                "converged_rate": float(converged_count / samples_to_run),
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
    run_info = {
        "K": int(k),
        "samples_requested": int(args.samples),
        "samples_run": int(samples_to_run),
        "unique_assignments": int(unique_n),
        "elapsed_seconds": elapsed,
        "samples_per_second": samples_to_run / elapsed if elapsed > 0 else None,
        "converged_count": int(converged_count),
    }
    if args.progress:
        mk7_rate = [row for row in rows if row["term"] == "logMk7_z"][0]["P_lt_005_rate"]
        print(
            f"K={k:3d}, C event={100 * k / payload['n_c']:.2f}%, "
            f"Mk7 P<0.05={100 * mk7_rate:.2f}%, elapsed={elapsed:.1f}s"
        )
    return pd.DataFrame(rows), run_info


def mk7_sig_rate(results_by_k: dict[int, pd.DataFrame], k: int) -> float:
    row = results_by_k[k].loc[results_by_k[k]["term"] == "logMk7_z"].iloc[0]
    return float(row["P_lt_005_rate"])


def parse_thresholds(raw: str) -> list[float]:
    values = []
    for item in raw.split(","):
        item = item.strip()
        if item:
            values.append(float(item))
    if not values:
        raise ValueError("At least one threshold is required.")
    return values


def build_initial_grid(low: int, high: int, step: int) -> set[int]:
    if step <= 0:
        return {low, high}
    grid = set(range(low, high + 1, step))
    grid.add(low)
    grid.add(high)
    return {k for k in grid if low <= k <= high}


def run_tipping_point(args: argparse.Namespace) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use .venv_cuda with CUDA-enabled PyTorch.")

    thresholds = parse_thresholds(args.thresholds)
    run_dir = OUT_DIR / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = prepare_design()
    n_c = int(payload["n_c"])
    if not (0 <= args.low < args.high <= n_c):
        raise ValueError(f"Require 0 <= low < high <= n_C ({n_c}).")

    results_by_k: dict[int, pd.DataFrame] = {}
    run_infos: list[dict] = []
    search_trace: list[dict] = []

    def ensure_k(k: int, reason: str) -> float:
        if k not in results_by_k:
            df, info = run_single_k(args, payload, k)
            info["reason"] = reason
            results_by_k[k] = df
            run_infos.append(info)
        return mk7_sig_rate(results_by_k, k)

    tipping_rows = []
    for threshold in thresholds:
        low_rate = ensure_k(args.low, f"binary_threshold_{threshold}_low")
        high_rate = ensure_k(args.high, f"binary_threshold_{threshold}_high")
        if low_rate < threshold:
            tipping_rows.append(
                {
                    "threshold": threshold,
                    "binary_tipping_K": args.low,
                    "status": "already_below_at_low",
                    "low_K": args.low,
                    "low_rate": low_rate,
                    "high_K": args.high,
                    "high_rate": high_rate,
                }
            )
            continue
        if high_rate >= threshold:
            tipping_rows.append(
                {
                    "threshold": threshold,
                    "binary_tipping_K": np.nan,
                    "status": "not_found_within_range",
                    "low_K": args.low,
                    "low_rate": low_rate,
                    "high_K": args.high,
                    "high_rate": high_rate,
                }
            )
            continue

        lo = args.low
        hi = args.high
        while hi - lo > 1:
            mid = (lo + hi) // 2
            mid_rate = ensure_k(mid, f"binary_threshold_{threshold}_mid")
            search_trace.append(
                {
                    "threshold": threshold,
                    "low_K": lo,
                    "high_K": hi,
                    "mid_K": mid,
                    "mid_Mk7_P_lt_005_rate": mid_rate,
                }
            )
            if mid_rate < threshold:
                hi = mid
            else:
                lo = mid
        tipping_rows.append(
            {
                "threshold": threshold,
                "binary_tipping_K": hi,
                "status": "found",
                "low_K": lo,
                "low_rate": mk7_sig_rate(results_by_k, lo),
                "high_K": hi,
                "high_rate": mk7_sig_rate(results_by_k, hi),
            }
        )

    scheduled = build_initial_grid(args.low, args.high, args.grid_step)
    for row in tipping_rows:
        if row["status"] == "found":
            k_tip = int(row["binary_tipping_K"])
            for k in range(max(args.low, k_tip - args.local_window), min(args.high, k_tip + args.local_window) + 1):
                scheduled.add(k)

    for k in sorted(scheduled):
        ensure_k(k, "grid_or_local_scan")

    result_df = pd.concat([results_by_k[k] for k in sorted(results_by_k)], ignore_index=True)

    observed_rows = []
    mk7 = result_df.loc[result_df["term"] == "logMk7_z"].sort_values("K")
    for threshold in thresholds:
        below = mk7.loc[mk7["P_lt_005_rate"] < threshold]
        observed_k = int(below["K"].min()) if not below.empty else None
        observed_rows.append(
            {
                "threshold": threshold,
                "observed_min_evaluated_K_below_threshold": observed_k,
                "observed_min_evaluated_C_event_rate": observed_k / payload["n_c"] if observed_k is not None else np.nan,
            }
        )

    tipping_df = pd.DataFrame(tipping_rows).merge(pd.DataFrame(observed_rows), on="threshold", how="left")
    trace_df = pd.DataFrame(search_trace)
    run_info_df = pd.DataFrame(run_infos)

    result_df.to_csv(run_dir / "tipping_point_k_terms.csv", index=False, encoding="utf-8-sig")
    tipping_df.to_csv(run_dir / "tipping_points.csv", index=False, encoding="utf-8-sig")
    trace_df.to_csv(run_dir / "binary_search_trace.csv", index=False, encoding="utf-8-sig")
    run_info_df.to_csv(run_dir / "k_run_log.csv", index=False, encoding="utf-8-sig")

    run_log = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tag": args.tag,
        "outcome": OUTCOME_COL,
        "endpoint": "01_vs_234",
        "samples_per_k": args.samples,
        "batch_size": args.batch_size,
        "device": args.device,
        "dtype": "torch.float64" if args.float64 else "torch.float32",
        "seed": args.seed,
        "low": args.low,
        "high": args.high,
        "thresholds": thresholds,
        "grid_step": args.grid_step,
        "local_window": args.local_window,
        "evaluated_K": sorted(int(k) for k in results_by_k),
        "n_evaluated_K": len(results_by_k),
        "model": "GAD7_01_vs_234 ~ logMk4_z + logMk7_z + Years_z + Sex_male",
        "group_covariate": False,
        "data_info": payload["info"],
    }
    (run_dir / "run_log.json").write_text(json.dumps(run_log, ensure_ascii=False, indent=2), encoding="utf-8")

    with pd.ExcelWriter(run_dir / "tipping_point_results.xlsx", engine="openpyxl") as writer:
        result_df.to_excel(writer, sheet_name="k_terms", index=False)
        tipping_df.to_excel(writer, sheet_name="tipping_points", index=False)
        trace_df.to_excel(writer, sheet_name="binary_search", index=False)
        run_info_df.to_excel(writer, sheet_name="k_run_log", index=False)
        pd.DataFrame([run_log]).drop(columns=["data_info", "evaluated_K"]).to_excel(writer, sheet_name="run", index=False)

    print("\nTipping points:")
    print(tipping_df.to_string(index=False))
    print(f"\nEvaluated K values: {sorted(results_by_k)}")
    print(f"Output: {run_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--tag", type=str, default="tipping_1m")
    parser.add_argument("--max-iter", type=int, default=25)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--float64", action="store_true")
    parser.add_argument("--low", type=int, default=4)
    parser.add_argument("--high", type=int, default=35)
    parser.add_argument("--thresholds", type=str, default="0.95,0.50")
    parser.add_argument("--grid-step", type=int, default=5)
    parser.add_argument("--local-window", type=int, default=5)
    parser.add_argument("--progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_tipping_point(args)


if __name__ == "__main__":
    main()
