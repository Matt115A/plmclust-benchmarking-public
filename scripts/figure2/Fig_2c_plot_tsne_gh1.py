"""
Modular tSNE plotting script for GH1 analysis.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import re
import logging
from pathlib import Path

# -----------------------------------------------------------------------------
# Local config (self-contained)
# -----------------------------------------------------------------------------

PROJECT_NAME = "Figure 2c GH1 tSNE"

INPUT_FILES = {
    "tsne_csv": "data/figure2/2c/tsne_coordinates_gh1fig2c.csv",
}

OUTPUT_DIR = Path("results/figure2/2c")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PLOT_OUTPUTS = {
    "all_points": str(OUTPUT_DIR / "tsne_gh1_all_points.png"),
    "characterized_only": str(OUTPUT_DIR / "tsne_gh1_characterized_only.png"),
    "multiec_stars": str(OUTPUT_DIR / "tsne_gh1_multiec_stars.png"),
}

PLOT_CONFIG = {
    "figure_size": (10, 8),
    "alpha": 0.7,
    "dpi": 300,
    "marker_size": {
        "unlabeled": 14,
        "single_ec": 18,
    },
    "colors": {
        "colormap": "tab20",
        "unlabeled": "#BDBDBD",
    },
    "min_ec_count": 11,
}

EC_CONFIG = {
    "separator": ";",
}

LOGGING_CONFIG = {
    "level": logging.INFO,
}


def setup_logging(cfg):
    logging.basicConfig(
        level=cfg.get("level", logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("plot_gh1_tsne")


def extract_ec_from_header(header: str, separator: str = ";") -> list:
    if not isinstance(header, str):
        return []
    text = header.lstrip(">").strip()
    matches = re.findall(r"EC=([0-9.]+)", text)
    if not matches:
        return []
    ecs = matches[0].split(separator)
    return [ec for ec in (ec.strip() for ec in ecs) if ec]

def main():
    """Main function for tSNE plotting pipeline."""
    
    # Setup logging
    logger = setup_logging(LOGGING_CONFIG)
    logger.info(f"Starting {PROJECT_NAME} tSNE plotting pipeline")
    
    # Read CSV file
    logger.info(f"Reading tSNE coordinates from {INPUT_FILES['tsne_csv']}")
    df = pd.read_csv(INPUT_FILES['tsne_csv'])
    
    # Extract EC numbers from headers
    logger.info("Extracting EC numbers from headers...")
    df['ECs'] = df['header'].apply(lambda h: extract_ec_from_header(h, EC_CONFIG['separator']))
    df['n_ecs'] = df['ECs'].apply(lambda ecs: len([ec for ec in ecs if ec]))
    
    # Get unique EC numbers for coloring
    ec_fulls = sorted({ec for ecs in df['ECs'] for ec in ecs if ec})
    logger.info(f"Found {len(ec_fulls)} unique EC numbers")
    
    # Filter ECs based on minimum count
    ec_counts = {}
    for ecs in df['ECs']:
        for ec in ecs:
            if ec:
                ec_counts[ec] = ec_counts.get(ec, 0) + 1
    
    # Only include ECs that meet the minimum count threshold
    min_ec_count = PLOT_CONFIG.get('min_ec_count', 1)
    ec_fulls = sorted([ec for ec, count in ec_counts.items() if count >= min_ec_count])
    logger.info(f"After filtering (min count {min_ec_count}): {len(ec_fulls)} EC numbers")
    
    # Setup color mapping
    from matplotlib.cm import get_cmap
    cmap = get_cmap(PLOT_CONFIG['colors']['colormap'], max(9, len(ec_fulls)))
    ec_full_to_color = {ec: cmap(i % cmap.N) for i, ec in enumerate(ec_fulls)}
    grey = PLOT_CONFIG['colors']['unlabeled']
    
    # 1. Plot all points (colored by EC, grey for unlabeled)
    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figure_size'])
    for idx, row in df.iterrows():
        x, y = row['Dim1'], row['Dim2']
        ecs = [ec for ec in row['ECs'] if ec and ec in ec_fulls]  # Only include ECs that meet threshold
        if not ecs:
            ax.scatter(x, y, color=grey, alpha=PLOT_CONFIG['alpha'], 
                      s=PLOT_CONFIG['marker_size']['unlabeled'], marker='o')
        elif len(ecs) == 1:
            ax.scatter(x, y, color=ec_full_to_color[ecs[0]], alpha=PLOT_CONFIG['alpha'], 
                      s=PLOT_CONFIG['marker_size']['unlabeled'], marker='o')
        else:
            # Multi-EC as pie charts
            n = len(ecs)
            for i, ec in enumerate(ecs):
                theta1 = 360 * i / n
                theta2 = 360 * (i + 1) / n
                wedge = mpatches.Wedge((x, y), 0.7, theta1, theta2, 
                                     color=ec_full_to_color.get(ec, grey), alpha=PLOT_CONFIG['alpha'])
                ax.add_patch(wedge)
    
    legend_patches = [mpatches.Patch(color=ec_full_to_color[ec], label=f'EC {ec}') for ec in ec_fulls]
    legend_patches.append(mpatches.Patch(color=grey, label='Other / uncharacterized'))
    ax.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc='upper left', 
              fontsize='small', ncol=1)
    ax.set_xlabel('tSNE 1')
    ax.set_ylabel('tSNE 2')
    ax.set_title('GH1 tSNE colored by full EC number (all points)')
    plt.tight_layout()
    plt.savefig(PLOT_OUTPUTS['all_points'], dpi=PLOT_CONFIG['dpi'])
    plt.close()
    
    # 2. Only characterized (EC-labeled) points
    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figure_size'])
    df_char = df[df['n_ecs'] > 0].copy()
    for idx, row in df_char.iterrows():
        x, y = row['Dim1'], row['Dim2']
        ecs = [ec for ec in row['ECs'] if ec and ec in ec_fulls]  # Only include ECs that meet threshold
        if not ecs:
            # This point has ECs but none meet the threshold, so show as grey
            ax.scatter(x, y, color=grey, alpha=PLOT_CONFIG['alpha'], 
                      s=PLOT_CONFIG['marker_size']['unlabeled'], marker='o')
        elif len(ecs) == 1:
            ax.scatter(x, y, color=ec_full_to_color[ecs[0]], alpha=PLOT_CONFIG['alpha'], 
                      s=PLOT_CONFIG['marker_size']['unlabeled'], marker='o')
        else:
            # Multi-EC as pie charts
            n = len(ecs)
            for i, ec in enumerate(ecs):
                theta1 = 360 * i / n
                theta2 = 360 * (i + 1) / n
                wedge = mpatches.Wedge((x, y), 0.7, theta1, theta2, 
                                     color=ec_full_to_color.get(ec, grey), alpha=PLOT_CONFIG['alpha'])
                ax.add_patch(wedge)
    
    legend_patches = [mpatches.Patch(color=ec_full_to_color[ec], label=f'EC {ec}') for ec in ec_fulls]
    ax.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc='upper left', 
              fontsize='small', ncol=1)
    ax.set_xlabel('tSNE 1')
    ax.set_ylabel('tSNE 2')
    ax.set_title('GH1 tSNE colored by full EC number (characterized only)')
    plt.tight_layout()
    plt.savefig(PLOT_OUTPUTS['characterized_only'], dpi=PLOT_CONFIG['dpi'])
    plt.close()
    
    # 3. All points, single-ECs as circles, multi-ECs as squares with multiple colors
    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figure_size'])
    for idx, row in df.iterrows():
        x, y = row['Dim1'], row['Dim2']
        ecs = [ec for ec in row['ECs'] if ec and ec in ec_fulls]  # Only include ECs that meet threshold
        if not ecs:
            ax.scatter(x, y, color=grey, alpha=PLOT_CONFIG['alpha'], 
                      s=PLOT_CONFIG['marker_size']['unlabeled'], marker='o')
        elif len(ecs) == 1:
            ax.scatter(x, y, color=ec_full_to_color[ecs[0]], alpha=PLOT_CONFIG['alpha'], 
                      s=PLOT_CONFIG['marker_size']['single_ec'], marker='o', 
                      edgecolor='k', linewidth=0.5)
        else:
            # Multi-EC as pie charts
            n = len(ecs)
            for i, ec in enumerate(ecs):
                theta1 = 360 * i / n
                theta2 = 360 * (i + 1) / n
                wedge = mpatches.Wedge((x, y), 0.7, theta1, theta2, 
                                     color=ec_full_to_color.get(ec, grey), alpha=PLOT_CONFIG['alpha'])
                ax.add_patch(wedge)
    
    legend_patches = [mpatches.Patch(color=ec_full_to_color[ec], label=f'EC {ec}') for ec in ec_fulls]
    legend_patches.append(mpatches.Patch(color=grey, label='Other / uncharacterized'))
    ax.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc='upper left', 
              fontsize='small', ncol=1)
    ax.set_xlabel('tSNE 1')
    ax.set_ylabel('tSNE 2')
    ax.set_title('GH1 tSNE: single-ECs as circles, multi-ECs as pie charts')
    plt.tight_layout()
    plt.savefig(PLOT_OUTPUTS['multiec_stars'], dpi=PLOT_CONFIG['dpi'])
    plt.close()
    
    logger.info("tSNE plotting completed successfully!")
    logger.info(f"Generated plots: {', '.join(PLOT_OUTPUTS.values())}")

if __name__ == "__main__":
    main() 
