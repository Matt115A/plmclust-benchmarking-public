#!/usr/bin/env python3
"""Summarize sensitivity of time estimates with vs without QC outliers."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all-times", default="results/bacillus_time_to_ref.csv")
    p.add_argument("--filtered-times", default="results/bacillus_time_to_ref.no_outliers.csv")
    p.add_argument("--qc-flags", default="results/qc_flags.csv")
    p.add_argument("--output", default="results/qc_sensitivity.md")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    all_df = pd.read_csv(args.all_times)
    filt_df = pd.read_csv(args.filtered_times)
    qc_df = pd.read_csv(args.qc_flags)

    merge = all_df[["seq_id", "time_Mya"]].merge(
        filt_df[["seq_id", "time_Mya"]], on="seq_id", how="inner", suffixes=("_all", "_filtered")
    )
    merge["abs_diff_Mya"] = (merge["time_Mya_all"] - merge["time_Mya_filtered"]).abs()
    merge["rel_diff_pct"] = np.where(
        merge["time_Mya_all"] > 0,
        100.0 * merge["abs_diff_Mya"] / merge["time_Mya_all"],
        np.nan,
    )

    n_outliers = int(pd.Series(qc_df.get("is_outlier", pd.Series(dtype=bool))).fillna(False).astype(bool).sum())
    med_abs = float(merge["abs_diff_Mya"].median()) if len(merge) else float("nan")
    p95_abs = float(merge["abs_diff_Mya"].quantile(0.95)) if len(merge) else float("nan")
    max_abs = float(merge["abs_diff_Mya"].max()) if len(merge) else float("nan")

    top = merge.sort_values("abs_diff_Mya", ascending=False).head(20)

    now = dt.datetime.now().isoformat(timespec="seconds")
    lines = [
        "# QC Sensitivity Report",
        "",
        f"- Timestamp: `{now}`",
        f"- Input all-times: `{args.all_times}`",
        f"- Input filtered-times: `{args.filtered_times}`",
        f"- QC flags: `{args.qc_flags}`",
        f"- Number of QC outliers flagged: `{n_outliers}`",
        f"- Tips compared across both runs: `{len(merge)}`",
        f"- Median absolute change (MYA): `{med_abs:.6f}`",
        f"- 95th percentile absolute change (MYA): `{p95_abs:.6f}`",
        f"- Max absolute change (MYA): `{max_abs:.6f}`",
        "",
        "## Top 20 changes",
    ]
    for _, r in top.iterrows():
        lines.append(
            f"- `{r['seq_id']}`: all=`{r['time_Mya_all']:.6f}`, "
            f"filtered=`{r['time_Mya_filtered']:.6f}`, "
            f"abs_diff=`{r['abs_diff_Mya']:.6f}`, rel_diff_pct=`{r['rel_diff_pct']:.3f}`"
        )

    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
