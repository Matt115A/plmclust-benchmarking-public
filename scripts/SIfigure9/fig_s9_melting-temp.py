#!/usr/bin/env python3
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind

# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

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

def sigmoid(x, a, b, c, d):
    """4-parameter sigmoid."""
    return a / (1 + np.exp(-c * (x - d))) + b

def add_statistical_annotations(ax, means, stds, conditions, results_df):
    """
    Draw pairwise significance stars on a bar plot.
    """
    y_max = max(means + stds) * 1.2
    x_positions = np.arange(len(conditions))
    # all unique i<j comparisons
    comparisons = [(i, j) for i in range(len(conditions)) for j in range(i+1, len(conditions))]
    for i, j in comparisons:
        ci, cj = conditions[i], conditions[j]
        p = ttest_ind(
            results_df.loc[results_df['Condition'] == ci, 'Tm'],
            results_df.loc[results_df['Condition'] == cj, 'Tm']
        ).pvalue
        sig = ''
        if p < 0.001:
            sig = '***'
        elif p < 0.01:
            sig = '**'
        elif p < 0.05:
            sig = '*'

        if sig:
            x1, x2 = x_positions[i], x_positions[j]
            y = y_max + 0.1
            ax.plot([x1, x2], [y, y], color='black', lw=1.5)
            ax.text((x1 + x2) / 2, y + 0.02, sig,
                    ha='center', va='bottom', fontsize=12)

# -----------------------------------------------------------------------------
# Core processing
# -----------------------------------------------------------------------------

def process_tsa_data(data_fp, replicate_map, output_dir):
    """
    1) Fits sigmoids to each well in data_fp according to replicate_map.
    2) Saves:
       - TSA curves plot
       - Barplot of mean±STD with stats
       - tm_results.csv and tm_summary.csv
       all under output_dir.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and clean
    data = pd.read_csv(data_fp)
    # remove any unnamed columns, keep Temperature + wells
    data = data.loc[:, ~(data.columns.str.startswith('Unnamed'))]
    temp = data['Temperature'].values

    results = []

    # TSA curve plot
    plt.figure(figsize=(15, 10))
    colors = plt.cm.tab10.colors

    for idx, (cond, wells) in enumerate(replicate_map.items()):
        color = colors[idx % len(colors)]
        for well in wells:
            if well not in data.columns:
                print(f"Warning: {well} not in data columns, skipping.")
                continue
            y = data[well].values
            # truncate at first maximum to get the rising phase
            max_i = np.argmax(y)
            t_sub = temp[: max_i + 1]
            y_sub = y[: max_i + 1]

            # require ≥4 points to fit 4-param sigmoid
            if len(t_sub) < 4:
                print(f"Skipping {well}: only {len(t_sub)} points (need ≥4).")
                continue

            try:
                popt, _ = curve_fit(
                    sigmoid,
                    t_sub,
                    y_sub,
                    p0=[y.max(), y.min(), 1, np.median(t_sub)]
                )
                tm = popt[3]
                results.append({'Well': well, 'Condition': cond, 'Tm': tm})

                # raw vs fit
                plt.scatter(t_sub, y_sub, alpha=0.6, color=color)
                plt.plot(t_sub, sigmoid(t_sub, *popt), color=color)
            except RuntimeError:
                print(f"Sigmoid fit failed for {well}.")
                continue

    plt.xlabel('Temperature (°C)')
    plt.ylabel('Fluorescence (RFU)')
    plt.title('TSA Curves with Sigmoid Fits')
    plt.tight_layout()
    plt.savefig(output_dir / 'TSA_curves.png')
    plt.close()

    # assemble results
    df_results = pd.DataFrame(results)
    df_summary = df_results.groupby('Condition')['Tm'].agg(['mean', 'std']).reset_index()

    # save CSVs
    df_results.to_csv(output_dir / 'tm_results.csv', index=False)
    df_summary.to_csv(output_dir / 'tm_summary.csv', index=False)

    # barplot with stats
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("deep", n_colors=len(df_summary))
    ax.bar(
        df_summary['Condition'],
        df_summary['mean'],
        yerr=df_summary['std'],
        capsize=5,
        color=palette
    )
    add_statistical_annotations(
        ax,
        df_summary['mean'].tolist(),
        df_summary['std'].tolist(),
        df_summary['Condition'].tolist(),
        df_results
    )
    ax.set_xlabel('Condition')
    ax.set_ylabel('Tm (°C)')
    ax.set_title('Mean Tm by Condition')
    plt.tight_layout()
    plt.savefig(output_dir / 'TSA_barplot.png')
    plt.close()

    return df_results, df_summary

# -----------------------------------------------------------------------------
# Script entrypoint
# -----------------------------------------------------------------------------

if __name__ == '__main__':
    # 1) Define input/output roots
    base_in = Path('data/SIfigure9')
    base_out = Path('results/SIfigure9')

    # 3) Read column-map → replicate_map
    map_candidates = sorted(base_in.glob('*column-map*.csv'))
    if not map_candidates:
        raise FileNotFoundError(f"No column-map.csv in {base_in}")
    map_fp = map_candidates[0]
    map_df = pd.read_csv(map_fp)
    replicate_map = {
        row['condition']: [
            row[c] for c in map_df.columns
            if c != 'condition' and pd.notnull(row[c])
        ]
        for _, row in map_df.iterrows()
    }

    # 4) Find the one data CSV
    data_files = [
        f for f in base_in.glob('*.csv')
        if f.name not in (map_fp.name, 'tm_results.csv', 'tm_summary.csv')
    ]
    if not data_files:
        raise RuntimeError(f"No data CSV found in {base_in!r} (excluding column-map.csv and tm_*.csv)")
    if len(data_files) > 1:
        print(f"Warning: Multiple data CSVs found; using the first: {data_files[0].name}")
    data_fp = data_files[0]

    # 5) Run it
    tm_df, tm_summary = process_tsa_data(data_fp, replicate_map, base_out)
    print(f"Processed {len(tm_df)} wells across {len(tm_summary)} conditions.")
    print(f"All outputs in: {base_out}")
