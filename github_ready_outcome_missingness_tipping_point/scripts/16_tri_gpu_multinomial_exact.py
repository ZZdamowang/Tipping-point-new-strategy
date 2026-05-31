# -*- coding: utf-8 -*-
"""
Exact GPU enumeration for three-category PHQ-9/GAD-7 control assignments.

Outcome categories:
    0  -> original level 0
    12 -> original levels 1 or 2
    34 -> original levels 3 or 4

Model:
    Outcome_3cat ~ logMk4_z + logMk7_z + Years_z + Sex_male

The model is a multinomial logistic regression with category 0 as baseline.
For each fixed C-group quota (n0, n12, n34), all assignments are enumerated.
By default only compact summaries are retained; temporary value arrays are
deleted after exact quantiles are computed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch


WORKDIR = Path(__file__).resolve().parent.parent
OUT_DIR = WORKDIR / "analysis_output" / "tri_multinomial_exact"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_COVARIATES = ["logMk4_z", "logMk7_z", "Years_z", "Sex_male"]
EXPOSURES = ["logMk4_z", "logMk7_z"]
CLASS_LABELS = {1: "12_vs_0", 2: "34_vs_0"}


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


def tri_category(values: pd.Series) -> pd.Series:
    vals = pd.to_numeric(values, errors="coerce")
    out = pd.Series(np.nan, index=values.index, dtype=float)
    out.loc[vals == 0] = 0
    out.loc[vals.isin([1, 2])] = 1
    out.loc[vals.isin([3, 4])] = 2
    return out


def prepare_design(outcome: str) -> dict:
    path = find_clean_workbook()
    df = pd.read_excel(path, sheet_name=0)
    df = df.rename(columns={"Mk-4": "Mk4", "Mk-7": "Mk7"})
    for col in [outcome, "Mk4", "Mk7", "Years"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_raw = len(df)
    df = df[df["Years"].between(12, 50, inclusive="both")].copy()
    n_after_age_filter = len(df)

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

    y_e = tri_category(e_df[outcome])
    e_valid = y_e.notna()
    e_df = e_df.loc[e_valid].copy()
    y_e = y_e.loc[e_valid].astype(int).to_numpy()

    combined = pd.concat([e_df, c_df], axis=0).copy()
    X_df = combined[MODEL_COVARIATES].replace([np.inf, -np.inf], np.nan)
    valid = X_df.notna().all(axis=1).to_numpy()
    if not valid.all():
        X_df = X_df.loc[valid]

    X = sm.add_constant(X_df.astype(float), has_constant="add")
    columns = list(X.columns)
    term_indices = {term: columns.index(term) for term in EXPOSURES}

    info = {
        "source_file": path.name,
        "outcome": outcome,
        "endpoint": "3cat_0_12_34",
        "age_filter": "12-50 years",
        "n_raw": int(n_raw),
        "n_after_age_filter": int(n_after_age_filter),
        "n_E_valid": int(len(e_df)),
        "n_C": int(len(c_df)),
        "E_category_counts": {
            "0": int(np.sum(y_e == 0)),
            "12": int(np.sum(y_e == 1)),
            "34": int(np.sum(y_e == 2)),
        },
        "columns": columns,
        "term_indices": term_indices,
    }
    return {
        "X": X.to_numpy(dtype=np.float64),
        "columns": columns,
        "term_indices": term_indices,
        "e_y": y_e.astype(np.int64),
        "n_e": len(e_df),
        "n_c": len(c_df),
        "info": info,
    }


def enumerate_assignments(n_c: int, n12: int, n34: int, batch_size: int):
    """Yield batches of mild and severe C-group indices."""
    mild_buf = np.empty((batch_size, n12), dtype=np.int16) if n12 else np.empty((batch_size, 0), dtype=np.int16)
    severe_buf = np.empty((batch_size, n34), dtype=np.int16) if n34 else np.empty((batch_size, 0), dtype=np.int16)
    fill = 0
    all_indices = tuple(range(n_c))

    severe_iter = itertools.combinations(all_indices, n34) if n34 else [()]
    for severe in severe_iter:
        severe_set = set(severe)
        remaining = tuple(i for i in all_indices if i not in severe_set)
        mild_iter = itertools.combinations(remaining, n12) if n12 else [()]
        for mild in mild_iter:
            if n12:
                mild_buf[fill, :] = mild
            if n34:
                severe_buf[fill, :] = severe
            fill += 1
            if fill == batch_size:
                yield mild_buf[:fill].copy(), severe_buf[:fill].copy()
                fill = 0
    if fill:
        yield mild_buf[:fill].copy(), severe_buf[:fill].copy()


def make_y_onehot(
    e_y: torch.Tensor,
    mild_np: np.ndarray,
    severe_np: np.ndarray,
    n_c: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    b = mild_np.shape[0]
    y_c = torch.zeros((b, n_c), device=device, dtype=torch.long)
    if mild_np.shape[1] > 0:
        mild = torch.as_tensor(mild_np.astype(np.int64, copy=False), device=device)
        y_c.scatter_(1, mild, 1)
    if severe_np.shape[1] > 0:
        severe = torch.as_tensor(severe_np.astype(np.int64, copy=False), device=device)
        y_c.scatter_(1, severe, 2)
    e_part = e_y.unsqueeze(0).expand(b, -1)
    y = torch.cat([e_part, y_c], dim=1)
    return torch.stack([(y == 1), (y == 2)], dim=2).to(dtype)


def batched_multinomial_newton(
    X: torch.Tensor,
    Y: torch.Tensor,
    max_iter: int,
    tol: float,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = Y.shape[0]
    p = X.shape[1]
    r = 2
    beta = torch.zeros((batch_size, r, p), device=X.device, dtype=X.dtype)
    eye = torch.eye(r * p, device=X.device, dtype=X.dtype).unsqueeze(0)
    converged = torch.zeros(batch_size, device=X.device, dtype=torch.bool)

    for _ in range(max_iter):
        eta = torch.einsum("brp,np->bnr", beta, X)
        probs_all = torch.softmax(torch.cat([torch.zeros_like(eta[:, :, :1]), eta], dim=2), dim=2)
        probs = probs_all[:, :, 1:]
        grad = torch.einsum("bnr,np->brp", Y - probs, X).reshape(batch_size, r * p)

        hess = torch.zeros((batch_size, r * p, r * p), device=X.device, dtype=X.dtype)
        for a in range(r):
            for b in range(r):
                coeff = probs[:, :, a] * ((1.0 if a == b else 0.0) - probs[:, :, b])
                block = torch.einsum("bn,np,nq->bpq", coeff, X, X)
                hess[:, a * p : (a + 1) * p, b * p : (b + 1) * p] = block
        hess = hess + ridge * eye
        step = torch.linalg.solve(hess, grad.unsqueeze(2)).squeeze(2)
        beta = beta + step.reshape(batch_size, r, p)
        delta = torch.max(torch.abs(step), dim=1).values
        converged |= delta < tol
        if bool(torch.all(converged)):
            break

    eta = torch.einsum("brp,np->bnr", beta, X)
    probs_all = torch.softmax(torch.cat([torch.zeros_like(eta[:, :, :1]), eta], dim=2), dim=2)
    probs = probs_all[:, :, 1:]
    hess = torch.zeros((batch_size, r * p, r * p), device=X.device, dtype=X.dtype)
    for a in range(r):
        for b in range(r):
            coeff = probs[:, :, a] * ((1.0 if a == b else 0.0) - probs[:, :, b])
            block = torch.einsum("bn,np,nq->bpq", coeff, X, X)
            hess[:, a * p : (a + 1) * p, b * p : (b + 1) * p] = block
    hess = hess + ridge * eye
    cov = torch.linalg.inv(hess)
    return beta, cov, converged


def p_values(beta: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    p = beta.shape[2]
    flat_beta = beta.reshape(beta.shape[0], -1)
    se = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2).clamp_min(1e-12))
    z = flat_beta / se
    return torch.erfc(torch.abs(z) / math.sqrt(2.0)).clamp(0, 1).reshape(beta.shape)


def summarize_array(arr: np.memmap) -> dict:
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


def run_quota(args: argparse.Namespace) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use .venv_cuda with CUDA-enabled PyTorch.")

    payload = prepare_design(args.outcome)
    n_c = int(payload["n_c"])
    n0 = n_c - args.n12 - args.n34
    if n0 < 0:
        raise ValueError("n12 + n34 cannot exceed n_C.")
    total = math.factorial(n_c) // (math.factorial(n0) * math.factorial(args.n12) * math.factorial(args.n34))
    target_total = min(total, args.max_assignments) if args.max_assignments else total

    tag = args.tag or f"{args.outcome.replace('-', '').lower()}_n0_{n0}_n12_{args.n12}_n34_{args.n34}"
    run_dir = OUT_DIR / tag
    values_dir = run_dir / "values_tmp"
    values_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    dtype = torch.float64 if args.float64 else torch.float32
    X = torch.tensor(payload["X"], device=device, dtype=dtype)
    e_y = torch.tensor(payload["e_y"], device=device, dtype=torch.long)
    term_indices = payload["term_indices"]

    memmaps = {}
    for class_idx, class_label in CLASS_LABELS.items():
        for exposure in EXPOSURES:
            key = (class_idx, exposure)
            stem = f"{class_label}_{exposure}"
            memmaps[(key, "OR")] = np.memmap(values_dir / f"{stem}_OR.float32.dat", mode="w+", dtype=np.float32, shape=(target_total,))
            memmaps[(key, "P")] = np.memmap(values_dir / f"{stem}_P.float32.dat", mode="w+", dtype=np.float32, shape=(target_total,))

    pos = 0
    converged_count = 0
    start = time.time()
    last_report = 0

    for mild_np, severe_np in enumerate_assignments(n_c, args.n12, args.n34, args.batch_size):
        remaining = target_total - pos
        if remaining <= 0:
            break
        if len(mild_np) > remaining:
            mild_np = mild_np[:remaining]
            severe_np = severe_np[:remaining]
        b = len(mild_np)
        Y = make_y_onehot(e_y, mild_np, severe_np, n_c, device, dtype)
        beta, cov, converged = batched_multinomial_newton(
            X,
            Y,
            max_iter=args.max_iter,
            tol=args.tol,
            ridge=args.ridge,
        )
        pvals = p_values(beta, cov)
        converged_count += int(converged.sum().item())
        end = pos + b
        for class_idx, _class_label in CLASS_LABELS.items():
            beta_class = class_idx - 1
            for exposure in EXPOSURES:
                idx = term_indices[exposure]
                key = (class_idx, exposure)
                memmaps[(key, "OR")][pos:end] = torch.exp(beta[:, beta_class, idx]).detach().cpu().numpy().astype(np.float32, copy=False)
                memmaps[(key, "P")][pos:end] = pvals[:, beta_class, idx].detach().cpu().numpy().astype(np.float32, copy=False)
        pos = end
        if args.progress and (pos - last_report >= args.report_every or pos == target_total):
            elapsed = time.time() - start
            rate = pos / max(elapsed, 1e-9)
            eta = (target_total - pos) / max(rate, 1e-9)
            print(f"Progress {pos:,}/{target_total:,} ({100 * pos / target_total:.2f}%), ETA {eta / 60:.1f} min")
            last_report = pos
        if pos >= target_total:
            break

    for mmap in memmaps.values():
        mmap.flush()

    rows = []
    for class_idx, class_label in CLASS_LABELS.items():
        for exposure in EXPOSURES:
            key = (class_idx, exposure)
            ors = memmaps[(key, "OR")]
            ps = memmaps[(key, "P")]
            or_stats = summarize_array(ors)
            p_stats = summarize_array(ps)
            rows.append(
                {
                    "outcome": args.outcome,
                    "contrast": class_label,
                    "term": exposure,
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
        "mode": "tri_multinomial_exact_age12_50",
        "outcome": args.outcome,
        "n0": int(n0),
        "n12": int(args.n12),
        "n34": int(args.n34),
        "enumerated_assignments": int(target_total),
        "total_assignments": int(total),
        "is_full_exact": target_total == total,
        "batch_size": args.batch_size,
        "device": str(device),
        "dtype": str(dtype),
        "max_iter": args.max_iter,
        "tol": args.tol,
        "ridge": args.ridge,
        "converged_count": int(converged_count),
        "elapsed_minutes": elapsed / 60,
        "assignments_per_second": target_total / elapsed if elapsed > 0 else None,
        "model": "Outcome_3cat ~ logMk4_z + logMk7_z + Years_z + Sex_male; multinomial baseline=0",
        "data_info": payload["info"],
    }
    (run_dir / "run_log.json").write_text(json.dumps(run_log, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([run_log]).drop(columns=["data_info"]).to_csv(run_dir / "run_log.csv", index=False, encoding="utf-8-sig")

    if not args.keep_values:
        shutil.rmtree(values_dir, ignore_errors=True)

    print(summary.to_string(index=False))
    print(f"Elapsed: {elapsed / 60:.2f} min")
    print(f"Output: {run_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outcome", choices=["PHQ-9", "GAD-7"], required=True)
    parser.add_argument("--n12", type=int, required=True)
    parser.add_argument("--n34", type=int, required=True)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--float64", action="store_true")
    parser.add_argument("--keep-values", action="store_true")
    parser.add_argument("--max-assignments", type=int, default=0)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--report-every", type=int, default=1_000_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_quota(args)


if __name__ == "__main__":
    main()
