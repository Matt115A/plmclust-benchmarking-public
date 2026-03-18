#!/usr/bin/env python3
"""Flag long-branch outliers by midpoint-rooted root-to-tip distances."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from ete3 import Tree


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--treefile", default="results/gh11_bacillales.treefile")
    p.add_argument("--output", default="results/qc_flags.csv")
    p.add_argument("--summary", default="results/phase_5_summary.md")
    p.add_argument("--z-threshold", type=float, default=4.0)
    p.add_argument("--upper-quantile", type=float, default=0.995)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    t = Tree(str(args.treefile), format=1)
    outgroup = t.get_midpoint_outgroup()
    if outgroup is not None:
        t.set_outgroup(outgroup)

    root = t
    leaves = list(t.iter_leaves())
    seq_ids = [leaf.name for leaf in leaves]
    dists = np.array([root.get_distance(leaf) for leaf in leaves], dtype=float)

    mu = float(np.mean(dists))
    sigma = float(np.std(dists))
    if sigma > 0:
        z = (dists - mu) / sigma
    else:
        z = np.zeros_like(dists)

    cutoff = float(np.quantile(dists, args.upper_quantile))
    z_flag = z > args.z_threshold
    q_flag = dists >= cutoff
    is_outlier = z_flag | q_flag

    reason = np.where(z_flag & q_flag, "z_and_quantile", np.where(z_flag, "zscore", np.where(q_flag, "quantile", "")))

    df = pd.DataFrame(
        {
            "seq_id": seq_ids,
            "root_to_tip_subs_per_site": dists,
            "z_score": z,
            "z4_flag": z_flag,
            "top005_flag": q_flag,
            "is_outlier": is_outlier,
            "reason": reason,
        }
    ).sort_values("root_to_tip_subs_per_site", ascending=False)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    n_outliers = int(is_outlier.sum())
    now = dt.datetime.now().isoformat(timespec="seconds")
    lines = [
        "# Phase 5 Summary - QC Outlier Flagging",
        "",
        f"- Timestamp: `{now}`",
        f"- Treefile: `{args.treefile}`",
        "- Rooting for QC diagnostic: `midpoint`",
        f"- z-threshold: `{args.z_threshold}`",
        f"- upper quantile threshold: `{args.upper_quantile}`",
        f"- root-to-tip quantile cutoff: `{cutoff:.6f}`",
        f"- total tips: `{len(df)}`",
        f"- outliers flagged: `{n_outliers}`",
        "",
        "## Top 20 longest root-to-tip tips",
    ]
    for _, row in df.head(20).iterrows():
        lines.append(
            f"- `{row['seq_id']}`: dist=`{row['root_to_tip_subs_per_site']:.6f}`, "
            f"z=`{row['z_score']:.3f}`, outlier=`{bool(row['is_outlier'])}`"
        )

    Path(args.summary).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} and {args.summary}")


if __name__ == "__main__":
    main()
