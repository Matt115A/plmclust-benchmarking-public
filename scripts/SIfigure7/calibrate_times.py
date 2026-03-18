#!/usr/bin/env python3
"""Calibrate GH11 patristic distances to time (MYA) using scaling anchors."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from ete3 import Tree


REQUIRED_CAL_COLS = ["label", "tipA", "tipB", "Tcal_Mya", "Tcal_sd_Mya", "source"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--treefile", default="results/gh11_bacillales.treefile")
    p.add_argument("--patristic-csv", default="results/patristic_to_ref.csv")
    p.add_argument("--calibrations-csv", default="results/calibrations.csv")
    p.add_argument("--qc-flags-csv", default="results/qc_flags.csv")
    p.add_argument("--use-qc-flags", action="store_true")
    p.add_argument("--exclude-outliers", action="store_true")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="results/bacillus_time_to_ref.csv")
    p.add_argument("--summary", default="results/phase_4_summary.md")
    return p.parse_args()


def resolve_tip(leaf_names: List[str], selector: str) -> str:
    if selector in leaf_names:
        return selector
    substring = [x for x in leaf_names if selector in x]
    if len(substring) == 1:
        return substring[0]
    raise ValueError(f"Could not uniquely resolve tip selector '{selector}' in tree")


def load_calibrations(path: Path) -> pd.DataFrame:
    cal = pd.read_csv(path)
    for c in REQUIRED_CAL_COLS:
        if c not in cal.columns:
            raise ValueError(f"Missing calibration column: {c}")
    cal["Tcal_Mya"] = pd.to_numeric(cal["Tcal_Mya"], errors="coerce")
    cal["Tcal_sd_Mya"] = pd.to_numeric(cal["Tcal_sd_Mya"], errors="coerce")
    if (cal["Tcal_Mya"].isna()).any():
        bad = cal.loc[cal["Tcal_Mya"].isna(), "label"].astype(str).tolist()
        raise ValueError(f"Calibration rows with invalid Tcal_Mya: {bad}")
    return cal


def collect_valid_calibrations(tree: Tree, cal: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    leaves = [x.name for x in tree.iter_leaves()]
    valid_rows: List[Dict[str, object]] = []
    skipped: List[str] = []

    for _, row in cal.iterrows():
        label = str(row["label"])
        try:
            tip_a = resolve_tip(leaves, str(row["tipA"]))
            tip_b = resolve_tip(leaves, str(row["tipB"]))
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{label}: tip resolution failed ({exc})")
            continue

        dcal = float(tree.get_distance(tip_a, tip_b))
        if dcal <= 0:
            skipped.append(f"{label}: Dcal <= 0 ({dcal})")
            continue

        tcal = float(row["Tcal_Mya"])
        if tcal <= 0:
            skipped.append(f"{label}: Tcal_Mya <= 0 ({tcal})")
            continue

        sd = row["Tcal_sd_Mya"]
        sd_val = float(sd) if pd.notna(sd) and float(sd) > 0 else np.nan

        valid_rows.append(
            {
                "label": label,
                "tipA": tip_a,
                "tipB": tip_b,
                "Dcal": dcal,
                "Tcal_Mya": tcal,
                "Tcal_sd_Mya": sd_val,
                "source": str(row["source"]),
            }
        )

    if not valid_rows:
        raise ValueError("No valid calibrations remain after tree matching and sanity checks")

    return pd.DataFrame(valid_rows), skipped


def attach_qc_flags(df: pd.DataFrame, qc_path: Path, use_qc: bool) -> pd.DataFrame:
    out = df.copy()
    out["is_outlier"] = False

    if not use_qc:
        return out
    if not qc_path.exists():
        raise FileNotFoundError(f"--use-qc-flags was set, but missing file: {qc_path}")

    qc = pd.read_csv(qc_path)
    if "seq_id" not in qc.columns or "is_outlier" not in qc.columns:
        raise ValueError("qc_flags file must contain seq_id and is_outlier")
    qc = qc[["seq_id", "is_outlier"]].copy()
    qc["is_outlier"] = qc["is_outlier"].astype(bool)

    out = out.merge(qc, on="seq_id", how="left", suffixes=("", "_qc"))
    out["is_outlier"] = out["is_outlier_qc"].fillna(False)
    out = out.drop(columns=["is_outlier_qc"])
    return out


def calibrate(df: pd.DataFrame, valid_cal: pd.DataFrame, bootstrap: int, seed: int) -> pd.DataFrame:
    d_ref = df["patristic_subs_per_site"].to_numpy(dtype=float)
    dcal = valid_cal["Dcal"].to_numpy(dtype=float)
    tcal = valid_cal["Tcal_Mya"].to_numpy(dtype=float)
    tcal_sd = valid_cal["Tcal_sd_Mya"].to_numpy(dtype=float)
    n_cal = len(valid_cal)

    factors = d_ref[:, None] / dcal[None, :]
    point_est = np.median(factors * tcal[None, :], axis=1)

    rng = np.random.default_rng(seed)
    boot = np.empty((len(df), bootstrap), dtype=float)

    for b in range(bootstrap):
        idx = rng.integers(0, n_cal, size=n_cal)
        tcal_sample = tcal[idx].copy()
        has_sd = ~np.isnan(tcal_sd[idx])
        if np.any(has_sd):
            tcal_sample[has_sd] = rng.normal(tcal_sample[has_sd], tcal_sd[idx][has_sd])
        tcal_sample = np.clip(tcal_sample, 1e-9, None)
        boot[:, b] = np.median(factors[:, idx] * tcal_sample[None, :], axis=1)

    low = np.quantile(boot, 0.025, axis=1)
    high = np.quantile(boot, 0.975, axis=1)

    out = df[["seq_id", "patristic_subs_per_site", "is_outlier"]].copy()
    out["time_Mya"] = point_est
    out["time_low"] = low
    out["time_high"] = high
    out["n_calibrations_used"] = n_cal
    out["notes"] = np.where(out["is_outlier"], "qc_outlier", "")
    out = out.drop(columns=["is_outlier"])
    return out


def write_summary(
    path: Path,
    args: argparse.Namespace,
    input_rows: int,
    analyzed_rows: int,
    valid_cal: pd.DataFrame,
    skipped: List[str],
) -> None:
    now = dt.datetime.now().isoformat(timespec="seconds")
    lines = [
        "# Phase 4 Summary - Time Calibration",
        "",
        f"- Timestamp: `{now}`",
        f"- Treefile: `{args.treefile}`",
        f"- Patristic CSV: `{args.patristic_csv}`",
        f"- Calibrations CSV: `{args.calibrations_csv}`",
        f"- Output CSV: `{args.output}`",
        f"- Bootstrap replicates: `{args.bootstrap}`",
        f"- Random seed: `{args.seed}`",
        f"- Using QC flags: `{args.use_qc_flags}`",
        f"- Excluding outliers: `{args.exclude_outliers}`",
        f"- Input sequences: `{input_rows}`",
        f"- Sequences analyzed: `{analyzed_rows}`",
        f"- Valid calibrations used: `{len(valid_cal)}`",
        "",
        "## Calibration rows used",
    ]

    for _, r in valid_cal.iterrows():
        lines.append(
            f"- `{r['label']}`: `{r['tipA']}` vs `{r['tipB']}`, "
            f"`Dcal={r['Dcal']:.6f}`, `Tcal_Mya={r['Tcal_Mya']}`"
        )

    if skipped:
        lines.extend(["", "## Calibration rows skipped"])
        lines.extend([f"- {msg}" for msg in skipped])

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()

    tree = Tree(str(args.treefile), format=1)
    pat = pd.read_csv(args.patristic_csv)
    if "seq_id" not in pat.columns or "patristic_subs_per_site" not in pat.columns:
        raise ValueError("patristic CSV must contain seq_id and patristic_subs_per_site")

    pat = attach_qc_flags(pat, Path(args.qc_flags_csv), args.use_qc_flags)
    input_rows = len(pat)
    if args.exclude_outliers:
        pat = pat[~pat["is_outlier"]].copy()

    cal = load_calibrations(Path(args.calibrations_csv))
    valid_cal, skipped = collect_valid_calibrations(tree, cal)

    out = calibrate(pat, valid_cal, bootstrap=args.bootstrap, seed=args.seed)
    out.to_csv(args.output, index=False)

    write_summary(
        Path(args.summary),
        args,
        input_rows=input_rows,
        analyzed_rows=len(pat),
        valid_cal=valid_cal,
        skipped=skipped,
    )

    print(f"Wrote {args.output} and {args.summary}")


if __name__ == "__main__":
    main()
