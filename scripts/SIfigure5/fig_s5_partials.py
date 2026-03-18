#!/usr/bin/env python3
"""
Analyze proportion of sequences labeled 'partial' in each cluster FASTA.
Outputs a bar plot and summary CSV.
"""

from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Bio import SeqIO

# Set plotting style
sns.set_style("ticks")
sns.set_context("paper", font_scale=1.0)
sns.set_palette("deep")
plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.size': 3,
    'ytick.major.size': 3,
})


def is_partial(header: str) -> bool:
    return bool(re.search(r"\bpartial\b", header, flags=re.IGNORECASE))


def main():
    input_dir = Path("data/SIfigure5")
    output_dir = Path("results/SIfigure5")
    output_dir.mkdir(parents=True, exist_ok=True)

    fasta_files = sorted(input_dir.glob("*.fasta"))
    if not fasta_files:
        raise FileNotFoundError(f"No FASTA files found in {input_dir}")

    rows = []
    for fp in fasta_files:
        total = 0
        partial = 0
        for record in SeqIO.parse(fp, "fasta"):
            total += 1
            if is_partial(record.description):
                partial += 1
        rows.append({
            "cluster": fp.stem,
            "total": total,
            "partial": partial,
            "partial_fraction": (partial / total) if total else 0.0,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("cluster")
    df.to_csv(output_dir / "partial_counts.csv", index=False)

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(data=df, x="cluster", y="partial_fraction", hue="cluster", palette="deep", legend=False)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Fraction partial")
    ax.set_title("Partial sequence fraction by cluster")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "partial_fraction_by_cluster.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_dir / 'partial_counts.csv'}")
    print(f"Saved: {output_dir / 'partial_fraction_by_cluster.png'}")


if __name__ == "__main__":
    main()
