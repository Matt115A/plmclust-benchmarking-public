#!/usr/bin/env python3
"""Dereplicate an aligned FASTA by high identity while preserving key tips."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord


@dataclass
class Assign:
    seq_id: str
    rep_id: str
    identity_to_rep: float
    overlap_sites: int
    is_representative: bool


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-aln", required=True, help="Input aligned FASTA")
    p.add_argument("--out-aln", required=True, help="Output representative aligned FASTA")
    p.add_argument("--map-csv", required=True, help="Output mapping CSV")
    p.add_argument("--summary", required=True, help="Output markdown summary")
    p.add_argument("--identity-threshold", type=float, default=0.995)
    p.add_argument("--min-overlap", type=int, default=120)
    p.add_argument("--preserve", default="BsGH11", help="Comma-separated selectors to force-keep")
    return p.parse_args()


def load_alignment(path: Path) -> List[SeqRecord]:
    recs = list(SeqIO.parse(str(path), "fasta"))
    if not recs:
        raise ValueError(f"No records in alignment: {path}")
    aln_len = len(recs[0].seq)
    if any(len(r.seq) != aln_len for r in recs):
        raise ValueError("Input FASTA is not a fixed-length alignment")
    return recs


def to_array(seq: str) -> np.ndarray:
    return np.frombuffer(seq.encode("ascii"), dtype=np.uint8)


def identity_overlapping(a: np.ndarray, b: np.ndarray, gap: int = ord("-")) -> tuple[float, int]:
    mask = (a != gap) & (b != gap)
    denom = int(mask.sum())
    if denom == 0:
        return 0.0, 0
    ident = float((a[mask] == b[mask]).sum()) / float(denom)
    return ident, denom


def is_preserved(seq_id: str, selectors: Sequence[str]) -> bool:
    return any(sel and (seq_id == sel or sel in seq_id) for sel in selectors)


def main() -> None:
    args = parse_args()
    in_aln = Path(args.in_aln)
    out_aln = Path(args.out_aln)
    map_csv = Path(args.map_csv)
    summary = Path(args.summary)

    preserve_selectors = [x.strip() for x in args.preserve.split(",") if x.strip()]
    recs = load_alignment(in_aln)
    seq_arrays = {r.id: to_array(str(r.seq)) for r in recs}

    preserved = [r for r in recs if is_preserved(r.id, preserve_selectors)]
    others = [r for r in recs if r.id not in {x.id for x in preserved}]
    # Keep longer non-gap sequences first so representatives are informative.
    others.sort(key=lambda r: (str(r.seq).count("-"), -len(str(r.seq))), reverse=False)
    ordered = preserved + others

    representatives: List[str] = []
    assignments: List[Assign] = []

    for rec in ordered:
        seq_id = rec.id
        arr = seq_arrays[seq_id]
        force_rep = is_preserved(seq_id, preserve_selectors)

        best_rep = None
        best_ident = -1.0
        best_ov = 0
        for rep_id in representatives:
            ident, ov = identity_overlapping(arr, seq_arrays[rep_id])
            if ov < args.min_overlap:
                continue
            if ident > best_ident:
                best_ident = ident
                best_rep = rep_id
                best_ov = ov

        if force_rep or best_rep is None or best_ident < args.identity_threshold:
            representatives.append(seq_id)
            assignments.append(
                Assign(
                    seq_id=seq_id,
                    rep_id=seq_id,
                    identity_to_rep=1.0,
                    overlap_sites=len(arr),
                    is_representative=True,
                )
            )
        else:
            assignments.append(
                Assign(
                    seq_id=seq_id,
                    rep_id=best_rep,
                    identity_to_rep=best_ident,
                    overlap_sites=best_ov,
                    is_representative=False,
                )
            )

    rep_set = set(representatives)
    rep_records = [r for r in recs if r.id in rep_set]

    out_aln.parent.mkdir(parents=True, exist_ok=True)
    SeqIO.write(rep_records, str(out_aln), "fasta")

    map_csv.parent.mkdir(parents=True, exist_ok=True)
    with map_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq_id", "rep_id", "identity_to_rep", "overlap_sites", "is_representative"])
        for a in assignments:
            w.writerow(
                [
                    a.seq_id,
                    a.rep_id,
                    f"{a.identity_to_rep:.6f}",
                    a.overlap_sites,
                    str(bool(a.is_representative)),
                ]
            )

    cluster_sizes: dict[str, int] = {}
    for a in assignments:
        cluster_sizes[a.rep_id] = cluster_sizes.get(a.rep_id, 0) + 1
    largest = sorted(cluster_sizes.items(), key=lambda kv: kv[1], reverse=True)[:20]
    nonrep_id = [a.identity_to_rep for a in assignments if not a.is_representative]

    lines = [
        "# Dereplication Summary",
        "",
        f"- Input alignment: `{in_aln}`",
        f"- Identity threshold: `{args.identity_threshold}`",
        f"- Min overlap: `{args.min_overlap}`",
        f"- Preserve selectors: `{','.join(preserve_selectors) if preserve_selectors else '(none)'}`",
        f"- Input sequences: `{len(recs)}`",
        f"- Representative sequences: `{len(rep_records)}`",
        f"- Reduction: `{100.0 * (1 - len(rep_records)/len(recs)):.2f}%`",
        "",
        "## Identity-to-representative (non-representatives)",
    ]
    if nonrep_id:
        arr = np.array(nonrep_id, dtype=float)
        lines.extend(
            [
                f"- median: `{np.median(arr):.6f}`",
                f"- p10: `{np.quantile(arr, 0.10):.6f}`",
                f"- p90: `{np.quantile(arr, 0.90):.6f}`",
                f"- min: `{np.min(arr):.6f}`",
            ]
        )
    else:
        lines.append("- none")

    lines.extend(["", "## Largest clusters"])
    for rep_id, size in largest:
        lines.append(f"- `{rep_id}`: `{size}` members")

    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {out_aln}")
    print(f"Wrote {map_csv}")
    print(f"Wrote {summary}")


if __name__ == "__main__":
    main()
