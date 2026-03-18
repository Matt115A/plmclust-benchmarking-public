import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy.stats import spearmanr
import numpy as np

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

# Load the data
df = pd.read_csv('data/SIfigure2/fig_s2_distance_comparison.csv')

# Extract the columns
cosine_dist = df['cosine_distance']
euclidean_dist = df['euclidean_distance']

# Calculate Spearman correlation
spearman_r, spearman_p = spearmanr(cosine_dist, euclidean_dist)

# Create the scatter plot
plt.figure(figsize=(8, 6))
plt.scatter(cosine_dist, euclidean_dist, color='#F77189', alpha=0.6, s=10)
plt.xlabel('Cosine Distance', fontsize=12)
plt.ylabel('Euclidean Distance', fontsize=12)
plt.grid(False)  # No gridlines
plt.tight_layout()

# Save the plot
output_path = os.path.join('results', 'SIfigure2', 'fig_s2_distance_scatter_plot.png')
os.makedirs(os.path.dirname(output_path), exist_ok=True)
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Plot saved as '{output_path}'")
print(f"\nSpearman correlation coefficient (r): {spearman_r:.4f}")
print(f"P-value: {spearman_p:.2e}")
