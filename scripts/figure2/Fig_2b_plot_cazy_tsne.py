"""
CAZy tSNE plotting script.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logging
from pathlib import Path

# -----------------------------------------------------------------------------
# Local config (self-contained)
# -----------------------------------------------------------------------------

PROJECT_NAME = "Figure 2b CAZy tSNE"
INPUT_FILES = {
    "tsne_coordinates": "data/figure2/2b/tsne_coordinates_cazy_large.csv",
}

OUTPUT_DIR = Path("results/figure2/2b")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILES = {
    "report": str(OUTPUT_DIR / "cazy_tsne_report.txt"),
}

PLOT_OUTPUTS = {}

PLOT_CONFIG = {
    "figure_size": (12, 9),
    "alpha": 0.6,
    "dpi": 300,
    "marker_size": {
        "single_family": 12,
        "multi_family": 10,
        "unlabeled": 8,
    },
    "legend": {
        "frameon": True,
        "framealpha": 0.9,
        "edgecolor": "#333333",
    },
    "colors": {
        "family_type": {
            "GH": "#E41A1C",
            "GT": "#377EB8",
            "PL": "#4DAF4A",
            "CE": "#984EA3",
            "AA": "#FF7F00",
            "CBM": "#A65628",
            "multi": "#7F7F7F",
            "none": "#BDBDBD",
        },
        "custom_palette": {
            "GH": "#E41A1C",
            "GT": "#377EB8",
        },
    },
}

CAZY_CONFIG = {
    "separator": ";",
    "filter_options": {
        "drop_multi_family": False,
        "drop_unlabeled": False,
    },
}

LOGGING_CONFIG = {
    "level": logging.INFO,
}


def setup_logging(cfg):
    logging.basicConfig(
        level=cfg.get("level", logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("plot_cazy_tsne")


def extract_cazy_families(text: str) -> list:
    """
    Extract CAZy family codes from a header/annotation string.
    Supports explicit codes (e.g., GH98) and verbal forms (e.g., glycosyl hydrolase family 98).
    """
    if not isinstance(text, str):
        return []
    cleaned = text.lstrip(">").strip()

    families = set()

    # Explicit codes like GH98, GT2, CBM20
    for match in re.finditer(r"\b(GH|GT|PL|CE|AA|CBM)\s*([0-9]+)\b", cleaned, flags=re.IGNORECASE):
        fam = f"{match.group(1).upper()}{match.group(2)}"
        families.add(fam)

    # Verbal forms mapped to CAZy prefixes
    verbal_patterns = [
        (r"glycosyl hydrolase family\s*([0-9]+)", "GH"),
        (r"glycoside hydrolase family\s*([0-9]+)", "GH"),
        (r"glycosyltransferase family\s*([0-9]+)", "GT"),
        (r"glycosyl transferase family\s*([0-9]+)", "GT"),
        (r"polysaccharide lyase family\s*([0-9]+)", "PL"),
        (r"carbohydrate esterase family\s*([0-9]+)", "CE"),
        (r"auxiliary activity family\s*([0-9]+)", "AA"),
        (r"carbohydrate-binding module family\s*([0-9]+)", "CBM"),
    ]
    for pat, prefix in verbal_patterns:
        for m in re.finditer(pat, cleaned, flags=re.IGNORECASE):
            families.add(f"{prefix}{m.group(1)}")

    return sorted(families)


def parse_tsne_data(tsne_csv: str) -> pd.DataFrame:
    df = pd.read_csv(tsne_csv)
    if "header" not in df.columns:
        raise ValueError(f"Expected 'header' column in {tsne_csv}")

    df["Families"] = df["header"].apply(extract_cazy_families)
    df["n_families"] = df["Families"].apply(len)
    return df


def filter_dataframe(df: pd.DataFrame, filter_opts: dict) -> pd.DataFrame:
    if filter_opts.get("drop_multi_family"):
        df = df[df["n_families"] <= 1].copy()
    if filter_opts.get("drop_unlabeled"):
        df = df[df["n_families"] > 0].copy()
    return df


def setup_plot_style(config: dict) -> None:
    plt.style.use("default")
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["savefig.dpi"] = config.get("dpi", 300)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def style_axes(ax, config: dict, title: str) -> None:
    ax.set_title(title)
    ax.set_xlabel("tSNE 1")
    ax.set_ylabel("tSNE 2")
    ax.grid(False)


def plot_cazy_tsne(df: pd.DataFrame, config: dict, plot_outputs: dict, filter_options: dict) -> None:
    logger = logging.getLogger("plot_cazy_tsne")
    setup_plot_style(config)

    logger.debug("Skipping family-type plot (disabled).")


def plot_gh_gt_only(df: pd.DataFrame, config: dict, plot_outputs: dict) -> None:
    """
    Generate t-SNE plot for GH and GT families only with modern styling.
    
    Args:
        df: DataFrame with t-SNE coordinates and family information
        config: Plotting configuration
        plot_outputs: Dictionary of output file paths
    """
    logger = logging.getLogger('plot_cazy_tsne')
    
    # Setup modern plot style
    setup_plot_style(config)
    
    # Filter for only GH and GT families, single-family only
    df_gh_gt = df[df['n_families'] == 1].copy()
    def prefix_only(families):
        if not families:
            return 'None'
        m = re.match(r'^[A-Z]+', families[0])
        return m.group(0) if m else 'None'

    df_gh_gt['family_type'] = df_gh_gt['Families'].apply(prefix_only)
    df_gh_gt = df_gh_gt[df_gh_gt['family_type'].isin(['GH', 'GT'])].copy()
    df_gh_gt = df_gh_gt.reset_index(drop=True)
    
    logger.info(f"Creating GH vs GT plot with {len(df_gh_gt)} sequences")
    logger.info(f"GH: {len(df_gh_gt[df_gh_gt['family_type'] == 'GH'])}")
    logger.info(f"GT: {len(df_gh_gt[df_gh_gt['family_type'] == 'GT'])}")
    
    # Create plot
    fig, ax = plt.subplots(figsize=config['figure_size'])
    
    # Get colors from custom palette if available
    custom_palette = config['colors'].get('custom_palette', {})
    gh_color = custom_palette.get('GH', '#E41A1C')  # Red
    gt_color = custom_palette.get('GT', '#377EB8')  # Blue
    edge_width = config.get('edge_width', 0.3)
    
    # Plot GH and GT points
    gh_data = df_gh_gt[df_gh_gt['family_type'] == 'GH']
    gt_data = df_gh_gt[df_gh_gt['family_type'] == 'GT']
    
    ax.scatter(gh_data['Dim1'], gh_data['Dim2'], 
              color=gh_color, alpha=config['alpha'], 
              s=config['marker_size']['single_family'], marker='o', 
              edgecolors=gh_color, linewidths=edge_width,
              label='GH', zorder=2)
    ax.scatter(gt_data['Dim1'], gt_data['Dim2'], 
              color=gt_color, alpha=config['alpha'], 
              s=config['marker_size']['single_family'], marker='o', 
              edgecolors=gt_color, linewidths=edge_width,
              label='GT', zorder=2)
    
    # Calculate and plot centroids with modern styling
    gh_coords = gh_data[['Dim1', 'Dim2']].values
    gt_coords = gt_data[['Dim1', 'Dim2']].values
    
    if len(gh_coords) > 0:
        gh_centroid = np.mean(gh_coords, axis=0)
        ax.scatter(gh_centroid[0], gh_centroid[1], 
                  color=gh_color, s=400, marker='*', 
                  label='GH Centroid', edgecolors='#212121', 
                  linewidths=1.5, zorder=10, alpha=0.95)
    
    if len(gt_coords) > 0:
        gt_centroid = np.mean(gt_coords, axis=0)
        ax.scatter(gt_centroid[0], gt_centroid[1], 
                  color=gt_color, s=400, marker='*', 
                  label='GT Centroid', edgecolors='#212121', 
                  linewidths=1.5, zorder=10, alpha=0.95)
    
    # Apply modern styling
    style_axes(ax, config, title='CAZy t-SNE: GH vs GT Families')
    
    # Modern legend styling
    legend = ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left',
                      frameon=config['legend']['frameon'],
                      framealpha=config['legend']['framealpha'],
                      edgecolor=config['legend']['edgecolor'])
    legend.set_zorder(100)
    
    plt.tight_layout()
    plt.savefig(plot_outputs['gh_gt_only'], dpi=config['dpi'], 
               bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    
    logger.info(f"GH vs GT plot saved to {plot_outputs['gh_gt_only']}")


def main():
    """Main function for CAZy tSNE plotting pipeline."""
    
    # Setup logging
    logger = setup_logging(LOGGING_CONFIG)
    logger.info(f"Starting {PROJECT_NAME} tSNE plotting pipeline")
    
    # Parse tSNE data and extract CAZy family information
    df = parse_tsne_data(INPUT_FILES['tsne_coordinates'])
    
    # Generate plots
    # Family-type plot disabled; only GH vs GT plot is generated.
    
    # Generate GH vs GT only plot
    gh_gt_output = os.path.join('results', 'figure2', '2b', 'tsne_cazy_gh_gt_only.png')
    os.makedirs(os.path.dirname(gh_gt_output), exist_ok=True)
    plot_outputs_with_gh_gt = PLOT_OUTPUTS.copy()
    plot_outputs_with_gh_gt['gh_gt_only'] = gh_gt_output
    plot_gh_gt_only(df, PLOT_CONFIG, plot_outputs_with_gh_gt)
    
    # Apply filtering for report
    if CAZY_CONFIG.get('filter_options'):
        logger.info("Applying filters for report...")
        df_filtered = filter_dataframe(df.copy(), CAZY_CONFIG['filter_options'])
    else:
        df_filtered = df
    
    # Write summary report
    logger.info("Writing summary report...")
    with open(OUTPUT_FILES['report'], 'w') as f:
        f.write(f"CAZy tSNE Analysis Report\n")
        f.write(f"========================\n\n")
        f.write(f"Original dataset size: {len(df)}\n")
        f.write(f"Filtered dataset size: {len(df_filtered)}\n")
        
        if CAZY_CONFIG.get('filter_options'):
            f.write(f"\nFiltering applied:\n")
            if CAZY_CONFIG['filter_options'].get('drop_multi_family'):
                f.write(f"  - Dropped multi-family sequences\n")
            if CAZY_CONFIG['filter_options'].get('drop_unlabeled'):
                f.write(f"  - Dropped unlabeled sequences\n")
            f.write(f"  - Sequences removed: {len(df) - len(df_filtered)}\n\n")
        
        f.write(f"Sequences with CAZy families: {len(df_filtered[df_filtered['n_families'] > 0])}\n")
        f.write(f"Sequences without CAZy families: {len(df_filtered[df_filtered['n_families'] == 0])}\n\n")
        
        # Family statistics for filtered data
        family_counts = {}
        for families_list in df_filtered['Families']:
            for family in families_list:
                family_counts[family] = family_counts.get(family, 0) + 1
        
        f.write("CAZy Family Counts (filtered):\n")
        for family, count in sorted(family_counts.items(), key=lambda x: x[1], reverse=True):
            f.write(f"  {family}: {count}\n")
        
        # Multi-family statistics (should be 0 if filtered)
        multi_family = df_filtered[df_filtered['n_families'] > 1]
        f.write(f"\nSequences with multiple families: {len(multi_family)}\n")
        
        if len(multi_family) > 0:
            f.write("Multi-family combinations:\n")
            combo_counts = {}
            for families in multi_family['Families']:
                combo = '+'.join(sorted(families))
                combo_counts[combo] = combo_counts.get(combo, 0) + 1
            
            for combo, count in sorted(combo_counts.items(), key=lambda x: x[1], reverse=True):
                f.write(f"  {combo}: {count}\n")
    
    logger.info("Pipeline completed successfully!")
    logger.info(f"Output files: {OUTPUT_FILES['report']}")


if __name__ == "__main__":
    main() 
