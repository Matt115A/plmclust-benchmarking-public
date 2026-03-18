#!/usr/bin/env python3
"""Filter GH11 protein FASTA to clear Bacillales members and append canonical reference."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

# Bacillales-focused genera, including Bacillus split/renamed groups used in modern taxonomy.
BACILLALES_KEYWORDS = {
    "bacillales",
    "bacillus",
    "geobacillus",
    "parageobacillus",
    "anoxybacillus",
    "caldibacillus",
    "aeribacillus",
    "weizmannia",
    "priestia",
    "cytobacillus",
    "metabacillus",
    "mesobacillus",
    "neobacillus",
    "peribacillus",
    "alkalihalobacillus",
    "rossellomorea",
    "paenibacillus",
    "brevibacillus",
    "lysinibacillus",
    "oceanobacillus",
    "virgibacillus",
    "alicyclobacillus",
    "sporolactobacillus",
    "fictibacillus",
    "amphibacillus",
    "halobacillus",
    "gracilibacillus",
    "staphylococcus",
    "listeria",
    "planococcus",
    "solibacillus",
    "jeotgalibacillus",
    "ureibacillus",
}

AMBIGUOUS_KEYWORDS = {
    "unclassified",
    "uncultured",
    "metagenome",
    "environmental sample",
    "environmental",
    "candidate division",
    "bacterium",
    "mixed culture",
    "synthetic construct",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pool-fasta",
        default="other_sequences_to_date/combined_hits_bsgh11_trimmed.fasta",
        help="Input GH11 FASTA to filter.",
    )
    p.add_argument(
        "--reference-fasta",
        default="reference_sequence/BsGH11.fasta",
        help="Reference FASTA with canonical reference sequence.",
    )
    p.add_argument(
        "--output-fasta",
        default="results/gh11_bacillales.fasta",
        help="Filtered output FASTA.",
    )
    p.add_argument(
        "--summary",
        default="results/phase_1_summary.md",
        help="Markdown phase summary path.",
    )
    p.add_argument(
        "--ref-selector",
        default="BsGH11",
        help="Canonical reference selector/token.",
    )
    p.add_argument(
        "--min-aa",
        type=int,
        default=150,
        help="Minimum amino-acid length to retain.",
    )
    return p.parse_args()


def is_ambiguous(text: str) -> bool:
    return any(k in text for k in AMBIGUOUS_KEYWORDS)


def is_clearly_bacillales(description: str) -> bool:
    text = description.lower()
    if is_ambiguous(text):
        return False
    return any(k in text for k in BACILLALES_KEYWORDS)


def build_canonical_reference(ref_record: SeqRecord, canonical_id: str) -> SeqRecord:
    rec = SeqRecord(ref_record.seq, id=canonical_id, name=canonical_id, description=canonical_id)
    return rec


def write_summary(
    summary_path: Path,
    pool_fasta: Path,
    ref_fasta: Path,
    output_fasta: Path,
    ref_selector: str,
    min_aa: int,
    kept: int,
    total: int,
    reason_counts: Dict[str, int],
) -> None:
    now = dt.datetime.now().isoformat(timespec="seconds")
    lines = [
        "# Phase 1 Summary - Bacillales Filter",
        "",
        f"- Timestamp: `{now}`",
        f"- Input pool FASTA: `{pool_fasta}`",
        f"- Input reference FASTA: `{ref_fasta}`",
        f"- Output FASTA: `{output_fasta}`",
        f"- Canonical reference selector: `{ref_selector}`",
        f"- Minimum retained length (aa): `{min_aa}`",
        "",
        "## Results",
        f"- Total pool sequences scanned: `{total}`",
        f"- Sequences kept (including canonical reference): `{kept}`",
        f"- Sequences excluded: `{total + 1 - kept}`",
        "",
        "## Exclusion counts",
    ]

    for key in sorted(reason_counts):
        lines.append(f"- `{key}`: `{reason_counts[key]}`")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()

    pool_fasta = Path(args.pool_fasta)
    ref_fasta = Path(args.reference_fasta)
    output_fasta = Path(args.output_fasta)
    summary_path = Path(args.summary)

    ref_records = list(SeqIO.parse(str(ref_fasta), "fasta"))
    if not ref_records:
        raise ValueError(f"No reference sequence found in {ref_fasta}")

    ref_record = ref_records[0]
    canonical_id = args.ref_selector
    canonical_ref = build_canonical_reference(ref_record, canonical_id)
    ref_seq = str(ref_record.seq)

    kept_records: List[SeqRecord] = [canonical_ref]
    reason_counts: Dict[str, int] = {
        "non_bacillales_or_ambiguous": 0,
        "too_short": 0,
        "duplicate_canonical_ref": 0,
    }

    total = 0
    seen_ids = {canonical_id}

    for rec in SeqIO.parse(str(pool_fasta), "fasta"):
        total += 1
        desc_lc = rec.description.lower()

        if len(rec.seq) < args.min_aa:
            reason_counts["too_short"] += 1
            continue

        if not is_clearly_bacillales(rec.description):
            reason_counts["non_bacillales_or_ambiguous"] += 1
            continue

        # Avoid carrying duplicate copies of the exact reference under alternate labels.
        if args.ref_selector.lower() in desc_lc and str(rec.seq) == ref_seq:
            reason_counts["duplicate_canonical_ref"] += 1
            continue

        if rec.id in seen_ids:
            reason_counts["duplicate_canonical_ref"] += 1
            continue

        seen_ids.add(rec.id)
        kept_records.append(rec)

    output_fasta.parent.mkdir(parents=True, exist_ok=True)
    SeqIO.write(kept_records, str(output_fasta), "fasta")

    write_summary(
        summary_path=summary_path,
        pool_fasta=pool_fasta,
        ref_fasta=ref_fasta,
        output_fasta=output_fasta,
        ref_selector=args.ref_selector,
        min_aa=args.min_aa,
        kept=len(kept_records),
        total=total,
        reason_counts=reason_counts,
    )

    print(f"Wrote {len(kept_records)} sequences to {output_fasta}")


if __name__ == "__main__":
    main()
