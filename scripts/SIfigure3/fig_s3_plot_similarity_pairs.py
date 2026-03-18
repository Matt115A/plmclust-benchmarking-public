import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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


def make_plots(df, columns, out_dir, color):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmap = LinearSegmentedColormap.from_list("pink", ["#FFFFFF", color])

    for i, col_x in enumerate(columns):
        for col_y in columns[i + 1:]:
            base = f"{col_x}_vs_{col_y}"

            # Scatter
            fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=200)
            ax.scatter(df[col_x], df[col_y], s=8, alpha=0.6, c=color, edgecolors="none")
            ax.set_xlabel(col_x)
            ax.set_ylabel(col_y)
            ax.set_title(base)
            fig.tight_layout()
            fig.savefig(out_dir / f"{base}_scatter.png")
            plt.close(fig)

            # 2D histogram
            fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=200)
            ax.hist2d(df[col_x], df[col_y], bins=60, cmap=cmap)
            ax.set_xlabel(col_x)
            ax.set_ylabel(col_y)
            ax.set_title(base)
            fig.tight_layout()
            fig.savefig(out_dir / f"{base}_hist2d.png")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/SIfigure3/pairwise_sample.csv")
    parser.add_argument("--out-dir", default="results/SIfigure3/plots")
    parser.add_argument("--color", default="#F77189")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        fallback = Path("data/SIfigure3/pairwise_sample.csv")
        if fallback.exists():
            input_path = fallback
        else:
            raise FileNotFoundError(f"Input not found: {args.input} (also tried {fallback})")

    df = pd.read_csv(input_path)
    cols = [
        "sim_paper",
        "sim_paper_last8",
        "sim_uht",
        "seq_identity",
        "sim_rand",
    ]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in input: {missing}")

    make_plots(df, cols, Path(args.out_dir), args.color)


if __name__ == "__main__":
    main()
