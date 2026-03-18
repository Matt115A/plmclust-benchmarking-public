#!/usr/bin/env python3
"""Compute patristic distances (subs/site) from all tips to a reference tip."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import List

import pandas as pd
from ete3 import Tree


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--treefile", default="results/gh11_bacillales.treefile")
    p.add_argument("--ref-selector", default="BsGH11")
    p.add_argument("--output", default="results/patristic_to_ref.csv")
    p.add_argument("--summary", default="results/phase_3_summary.md")
    p.add_argument("--top-n", type=int, default=20)
    return p.parse_args()


def resolve_reference_tip(leaf_names: List[str], selector: str) -> str:
    exact = [x for x in leaf_names if x == selector]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"Multiple exact matches for selector '{selector}': {exact[:10]}")

    substring = [x for x in leaf_names if selector in x]
    if len(substring) == 1:
        return substring[0]

    starts = [x for x in substring if x.startswith(selector + "|")]
    if len(starts) == 1:
        return starts[0]

    if not substring:
        raise ValueError(f"No leaf matches selector '{selector}'")
    raise ValueError(
        f"Ambiguous selector '{selector}'. Candidate leaves: {substring[:20]}"
    )


def write_summary(summary_path: Path, treefile: Path, ref_tip: str, df: pd.DataFrame, top_n: int) -> None:
    now = dt.datetime.now().isoformat(timespec="seconds")
    df_nonref = df[df["seq_id"] != ref_tip].copy()
    df_nonref = df_nonref.sort_values("patristic_subs_per_site", ascending=False)

    max_tip = df_nonref.iloc[0] if not df_nonref.empty else None
    top = df_nonref.head(top_n)

    lines = [
        "# Phase 3 Summary - Patristic Distances to Reference",
        "",
        f"- Timestamp: `{now}`",
        f"- Input tree: `{treefile}`",
        f"- Reference tip resolved to: `{ref_tip}`",
        f"- Number of tips scored: `{len(df)}`",
        "",
    ]

    if max_tip is not None:
        lines.extend(
            [
                "## Most divergent tip from reference",
                f"- `seq_id`: `{max_tip['seq_id']}`",
                f"- `patristic_subs_per_site`: `{max_tip['patristic_subs_per_site']:.6f}`",
                "",
            ]
        )

    lines.extend(["## Top farthest tips", ""])
    for _, row in top.iterrows():
        lines.append(f"- `{row['seq_id']}`: `{row['patristic_subs_per_site']:.6f}`")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()

    treefile = Path(args.treefile)
    output = Path(args.output)
    summary = Path(args.summary)

    t = Tree(str(treefile), format=1)
    leaf_nodes = list(t.iter_leaves())
    leaf_names = [leaf.name for leaf in leaf_nodes]
    ref_tip = resolve_reference_tip(leaf_names, args.ref_selector)
    ref_node = next(leaf for leaf in leaf_nodes if leaf.name == ref_tip)

    rows = []
    for leaf in leaf_nodes:
        d = t.get_distance(ref_node, leaf)
        rows.append({"seq_id": leaf.name, "patristic_subs_per_site": float(d)})

    df = pd.DataFrame(rows).sort_values("patristic_subs_per_site", ascending=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    write_summary(summary, treefile, ref_tip, df, args.top_n)
    print(f"Wrote {output} and {summary}")


if __name__ == "__main__":
    main()
