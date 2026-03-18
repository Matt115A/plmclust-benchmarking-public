#!/usr/bin/env python3
"""
Compute pairwise sequence identity grid for cluster FASTA files.
Outputs per-cluster identity heatmaps and an overall combined heatmap.
"""

from pathlib import Path
from Bio import SeqIO, pairwise2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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


def seq_identity(a, b):
    alignments = pairwise2.align.globalxx(a, b, one_alignment_only=True)
    if not alignments:
        return 0.0
    score = alignments[0].score
    return score / max(len(a), len(b)) if max(len(a), len(b)) else 0.0


def identity_matrix(seqs):
    n = len(seqs)
    mat = np.zeros((n, n))
    for i in range(n):
        mat[i, i] = 1.0
        for j in range(i + 1, n):
            ident = seq_identity(seqs[i], seqs[j])
            mat[i, j] = ident
            mat[j, i] = ident
    return mat


def plot_heatmap(mat, labels, out_path, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        mat,
        cmap="viridis",
        vmin=0,
        vmax=1,
        square=True,
        cbar_kws={'label': 'Sequence identity'},
        ax=ax
    )
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    input_dir = Path("data/SIfigure8")
    output_dir = Path("results/SIfigure8")
    output_dir.mkdir(parents=True, exist_ok=True)

    fasta_files = sorted(input_dir.glob("*.fasta"))
    if not fasta_files:
        raise FileNotFoundError(f"No FASTA files found in {input_dir}")

    combined_seqs = []
    combined_labels = []

    for fp in fasta_files:
        records = list(SeqIO.parse(fp, "fasta"))
        seqs = [str(r.seq) for r in records]
        if not seqs:
            continue
        mat = identity_matrix(seqs)
        plot_heatmap(
            mat,
            [r.id for r in records],
            output_dir / f"{fp.stem}_identity_heatmap.png",
            f"Sequence identity: {fp.stem}"
        )
        combined_seqs.extend(seqs)
        combined_labels.extend([r.id for r in records])

    # Combined heatmap across all sequences (may be large)
    if combined_seqs:
        mat = identity_matrix(combined_seqs)
        plot_heatmap(
            mat,
            combined_labels,
            output_dir / "all_sequences_identity_heatmap.png",
            "Sequence identity: all sequences"
        )

    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()
