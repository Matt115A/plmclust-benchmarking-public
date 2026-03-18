import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# Publication-grade color schemes (Nature/Science style)
# Using colorblind-friendly palette
colors = {
    'it0': '#2E86AB',  # Blue
    'it1': '#A23B72',  # Purple/Magenta
    'control': '#F18F01',  # Orange for control
}

# Output directory (repo-level results/figure5/5j)
output_dir = os.path.normpath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'figure5', '5j')
)
os.makedirs(output_dir, exist_ok=True)

# it0 data
it0_labels = ["SrIRED", "C0", "C1", "C2", "C3", "C4", "C5"]
it0_chxcpa_means = np.array([1.066887513, 0.958566333, 3.807397322, 4.131968275, -0.118213528, -0.129521375, 1.59549984])
it0_chxcpa_stds = np.array([0.076661251, 0.235119694, 0.868572585, 0.265299889, 0.177693415, 0.057646459, 0.935650784])
it0_mepy_means = np.array([1.221651549, 0.023727977, 0.106193416, 0.801931654, 0.025506531, -0.004370863, 0.04884408])
it0_mepy_stds = np.array([0.056937377, 0.003111699, 0.040387195, 0.078859854, 0.002864988, 0.001940249, 0.009703012])

# it1 data (C2 from it0 is carried forward, becomes C6 in it1 but labeled as C2)
it1_labels = ["SrIRED", "C0", "C1", "C2", "C3", "C4"]
it1_chxcpa_means = np.array([1.066887513, 1.011170419, 2.470502012, 2.035585852, 0.010536846, 2.308525422])
it1_chxcpa_stds = np.array([0.076661251, 0.175846365, 0.0741089, 0.131047484, 0.006206636, 0.066203487])
it1_mepy_means = np.array([1.221651549, 0.006055663, 0.323798689, 0.041016395, 0.003768453, 0.050247216])
it1_mepy_stds = np.array([0.056937377, 0.001215255, 0.007288718, 0.004350515, 0.004663878, 0.002947898])

# Clip negative values to zero for plotting
it0_chxcpa_means_adj = np.clip(it0_chxcpa_means, 0, None)
it0_mepy_means_adj = np.clip(it0_mepy_means, 0, None)
it1_chxcpa_means_adj = np.clip(it1_chxcpa_means, 0, None)
it1_mepy_means_adj = np.clip(it1_mepy_means, 0, None)

# Separate indices for control and variants
def get_indices(labels):
    control_idx = labels.index("SrIRED")
    variant_indices = [i for i, label in enumerate(labels) if label != "SrIRED"]
    return control_idx, variant_indices

it0_control_idx, it0_variant_indices = get_indices(it0_labels)
it1_control_idx, it1_variant_indices = get_indices(it1_labels)

# Set publication-grade style
plt.rcParams['font.size'] = 11
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.major.width'] = 1.2
plt.rcParams['ytick.major.width'] = 1.2
plt.rcParams['xtick.minor.width'] = 0.8
plt.rcParams['ytick.minor.width'] = 0.8

# ========== (a) Separate plots ==========

# Plot 1: it0
fig1, ax1 = plt.subplots(figsize=(6, 6))
ax1.grid(False)

# Determine axis limits for y=x line
max_val = max(np.max(it0_chxcpa_means_adj), np.max(it0_mepy_means_adj)) * 1.1
min_val = 0

# Plot y=x line
ax1.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.3, linewidth=1, label='y=x', zorder=1)

# Plot control (SrIRED) separately
ax1.errorbar(
    it0_chxcpa_means_adj[it0_control_idx],
    it0_mepy_means_adj[it0_control_idx],
    xerr=it0_chxcpa_stds[it0_control_idx],
    yerr=it0_mepy_stds[it0_control_idx],
    fmt='o',
    color=colors['control'],
    markersize=8,
    capsize=3,
    capthick=1.5,
    elinewidth=1.5,
    label='SrIRED (control)',
    zorder=3
)

# Plot variants
for idx in it0_variant_indices:
    ax1.errorbar(
        it0_chxcpa_means_adj[idx],
        it0_mepy_means_adj[idx],
        xerr=it0_chxcpa_stds[idx],
        yerr=it0_mepy_stds[idx],
        fmt='o',
        color=colors['it0'],
        markersize=8,
        capsize=3,
        capthick=1.5,
        elinewidth=1.5,
        alpha=0.7,
        zorder=2
    )
    # Add label
    ax1.annotate(
        it0_labels[idx],
        (it0_chxcpa_means_adj[idx], it0_mepy_means_adj[idx]),
        xytext=(5, 5),
        textcoords='offset points',
        fontsize=9,
        color=colors['it0']
    )

ax1.set_xlabel('Activity against chxcpa (s$^{-1}$)', fontsize=12, fontweight='normal')
ax1.set_ylabel('Activity against mepy (s$^{-1}$)', fontsize=12, fontweight='normal')
ax1.set_title('it0', fontsize=13, fontweight='normal')
ax1.set_xlim(min_val, max_val)
ax1.set_ylim(min_val, max_val)
ax1.set_aspect('equal', adjustable='box')
ax1.legend(loc='best', frameon=False, fontsize=10)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'comparative_activity_it0.png'), dpi=300, bbox_inches='tight')
plt.close()

# Plot 2: it1
fig2, ax2 = plt.subplots(figsize=(6, 6))
ax2.grid(False)

# Determine axis limits for y=x line
max_val = max(np.max(it1_chxcpa_means_adj), np.max(it1_mepy_means_adj), 
              it0_chxcpa_means_adj[it0_control_idx], it0_mepy_means_adj[it0_control_idx]) * 1.1
min_val = 0

# Plot y=x line
ax2.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.3, linewidth=1, label='y=x', zorder=1)

# Plot control (SrIRED) - use it0 values
ax2.errorbar(
    it0_chxcpa_means_adj[it0_control_idx],
    it0_mepy_means_adj[it0_control_idx],
    xerr=it0_chxcpa_stds[it0_control_idx],
    yerr=it0_mepy_stds[it0_control_idx],
    fmt='o',
    color=colors['control'],
    markersize=8,
    capsize=3,
    capthick=1.5,
    elinewidth=1.5,
    label='SrIRED (control, it0)',
    zorder=3
)

# Plot variants
for idx in it1_variant_indices:
    ax2.errorbar(
        it1_chxcpa_means_adj[idx],
        it1_mepy_means_adj[idx],
        xerr=it1_chxcpa_stds[idx],
        yerr=it1_mepy_stds[idx],
        fmt='o',
        color=colors['it1'],
        markersize=8,
        capsize=3,
        capthick=1.5,
        elinewidth=1.5,
        alpha=0.7,
        zorder=2
    )
    # Add label
    ax2.annotate(
        it1_labels[idx],
        (it1_chxcpa_means_adj[idx], it1_mepy_means_adj[idx]),
        xytext=(5, 5),
        textcoords='offset points',
        fontsize=9,
        color=colors['it1']
    )

ax2.set_xlabel('Activity against chxcpa (s$^{-1}$)', fontsize=12, fontweight='normal')
ax2.set_ylabel('Activity against mepy (s$^{-1}$)', fontsize=12, fontweight='normal')
ax2.set_title('it1', fontsize=13, fontweight='normal')
ax2.set_xlim(min_val, max_val)
ax2.set_ylim(min_val, max_val)
ax2.set_aspect('equal', adjustable='box')
ax2.legend(loc='best', frameon=False, fontsize=10)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'comparative_activity_it1.png'), dpi=300, bbox_inches='tight')
plt.close()

# ========== (b) Combined plot ==========

fig3, ax3 = plt.subplots(figsize=(7, 6))
ax3.grid(False)

# Determine axis limits for y=x line
max_val = max(np.max(it0_chxcpa_means_adj), np.max(it0_mepy_means_adj),
              np.max(it1_chxcpa_means_adj), np.max(it1_mepy_means_adj)) * 1.1
min_val = 0

# Plot y=x line
ax3.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.3, linewidth=1, label='y=x', zorder=1)

# Plot control (SrIRED) - use it0 values, labeled separately
ax3.errorbar(
    it0_chxcpa_means_adj[it0_control_idx],
    it0_mepy_means_adj[it0_control_idx],
    xerr=it0_chxcpa_stds[it0_control_idx],
    yerr=it0_mepy_stds[it0_control_idx],
    fmt='s',
    color=colors['control'],
    markersize=10,
    capsize=3,
    capthick=1.5,
    elinewidth=1.5,
    label='SrIRED (control)',
    zorder=4,
    markeredgecolor='white',
    markeredgewidth=1
)

# Plot it0 variants
for idx in it0_variant_indices:
    ax3.errorbar(
        it0_chxcpa_means_adj[idx],
        it0_mepy_means_adj[idx],
        xerr=it0_chxcpa_stds[idx],
        yerr=it0_mepy_stds[idx],
        fmt='o',
        color=colors['it0'],
        markersize=8,
        capsize=3,
        capthick=1.5,
        elinewidth=1.5,
        alpha=0.7,
        zorder=2
    )
    # Add label
    ax3.annotate(
        f"{it0_labels[idx]} (it0)",
        (it0_chxcpa_means_adj[idx], it0_mepy_means_adj[idx]),
        xytext=(5, 5),
        textcoords='offset points',
        fontsize=8,
        color=colors['it0']
    )

# Plot it1 variants
for idx in it1_variant_indices:
    ax3.errorbar(
        it1_chxcpa_means_adj[idx],
        it1_mepy_means_adj[idx],
        xerr=it1_chxcpa_stds[idx],
        yerr=it1_mepy_stds[idx],
        fmt='^',
        color=colors['it1'],
        markersize=8,
        capsize=3,
        capthick=1.5,
        elinewidth=1.5,
        alpha=0.7,
        zorder=2
    )
    # Add label
    ax3.annotate(
        f"{it1_labels[idx]} (it1)",
        (it1_chxcpa_means_adj[idx], it1_mepy_means_adj[idx]),
        xytext=(5, 5),
        textcoords='offset points',
        fontsize=8,
        color=colors['it1']
    )

ax3.set_xlabel('Activity against chxcpa (s$^{-1}$)', fontsize=12, fontweight='normal')
ax3.set_ylabel('Activity against mepy (s$^{-1}$)', fontsize=12, fontweight='normal')
ax3.set_xlim(min_val, max_val)
ax3.set_ylim(min_val, max_val)
ax3.set_aspect('equal', adjustable='box')
ax3.legend(loc='best', frameon=False, fontsize=10)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'comparative_activity_combined.png'), dpi=300, bbox_inches='tight')
plt.close()

# ========== (c) Ratio bar plots ==========

# Calculate ratios and errors for it0
def calculate_ratio_with_error(mean_a, std_a, mean_b, std_b):
    """Calculate ratio a/b with error propagation"""
    # Avoid division by zero
    ratio = np.where(mean_b > 0, mean_a / mean_b, np.nan)
    # Error propagation: std_r = r * sqrt((std_a/a)^2 + (std_b/b)^2)
    std_ratio = np.where((mean_a > 0) & (mean_b > 0),
                         ratio * np.sqrt((std_a/mean_a)**2 + (std_b/mean_b)**2),
                         np.nan)
    return ratio, std_ratio

it0_ratios, it0_ratio_stds = calculate_ratio_with_error(
    it0_chxcpa_means, it0_chxcpa_stds, it0_mepy_means, it0_mepy_stds
)
it1_ratios, it1_ratio_stds = calculate_ratio_with_error(
    it1_chxcpa_means, it1_chxcpa_stds, it1_mepy_means, it1_mepy_stds
)

# Bar plot for it0 ratios
fig4, ax4 = plt.subplots(figsize=(8, 5))
ax4.grid(False)

# Add SrIRED control first
it0_bar_labels = ['SrIRED']
it0_bar_ratios = [it0_ratios[it0_control_idx]]
it0_bar_ratio_stds = [it0_ratio_stds[it0_control_idx]]

# Add variants with original labels and raw ratio values
for idx in it0_variant_indices:
    it0_bar_labels.append(it0_labels[idx])
    it0_bar_ratios.append(it0_ratios[idx])
    it0_bar_ratio_stds.append(it0_ratio_stds[idx])

# Clip negative ratios to zero and handle NaN
it0_bar_ratios_adj = np.nan_to_num(np.clip(it0_bar_ratios, 0, None), nan=0.0)

x_pos = np.arange(len(it0_bar_labels))
# Plot bars with different color for control
bar_colors = [colors['control']] + [colors['it0']] * (len(it0_bar_labels) - 1)
bars = ax4.bar(x_pos, it0_bar_ratios_adj, color=bar_colors, alpha=0.7, width=0.6)

# Add error bars (handle NaN) - only show for non-zero bars
it0_bar_ratio_stds_adj = np.nan_to_num(it0_bar_ratio_stds, nan=0.0)
# Only show error bars for bars with height > 0
mask = it0_bar_ratios_adj > 0
if np.any(mask):
    ax4.errorbar(x_pos[mask], it0_bar_ratios_adj[mask], yerr=it0_bar_ratio_stds_adj[mask],
                 fmt='none', ecolor='black', capsize=4, capthick=1.5, elinewidth=1.5)

ax4.set_xticks(x_pos)
ax4.set_xticklabels(it0_bar_labels, rotation=45, ha='right')
ax4.set_ylabel('chxcpa/mepy activity ratio', fontsize=12, fontweight='normal')
ax4.set_title('it0', fontsize=13, fontweight='normal')
ax4.spines['top'].set_visible(False)
ax4.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'activity_ratio_it0.png'), dpi=300, bbox_inches='tight')
plt.close()

# Bar plot for it1 ratios
fig5, ax5 = plt.subplots(figsize=(7, 5))
ax5.grid(False)

# Add SrIRED control first (use it0 values)
it1_bar_labels = ['SrIRED']
it1_bar_ratios = [it0_ratios[it0_control_idx]]
it1_bar_ratio_stds = [it0_ratio_stds[it0_control_idx]]

# Add variants with original labels and raw ratio values
for idx in it1_variant_indices:
    it1_bar_labels.append(it1_labels[idx])
    it1_bar_ratios.append(it1_ratios[idx])
    it1_bar_ratio_stds.append(it1_ratio_stds[idx])

# Clip negative ratios to zero and handle NaN
it1_bar_ratios_adj = np.nan_to_num(np.clip(it1_bar_ratios, 0, None), nan=0.0)

x_pos = np.arange(len(it1_bar_labels))
# Plot bars with different color for control
bar_colors = [colors['control']] + [colors['it1']] * (len(it1_bar_labels) - 1)
bars = ax5.bar(x_pos, it1_bar_ratios_adj, color=bar_colors, alpha=0.7, width=0.6)

# Add error bars (handle NaN) - only show for non-zero bars
it1_bar_ratio_stds_adj = np.nan_to_num(it1_bar_ratio_stds, nan=0.0)
# Only show error bars for bars with height > 0
mask = it1_bar_ratios_adj > 0
if np.any(mask):
    ax5.errorbar(x_pos[mask], it1_bar_ratios_adj[mask], yerr=it1_bar_ratio_stds_adj[mask],
                 fmt='none', ecolor='black', capsize=4, capthick=1.5, elinewidth=1.5)

ax5.set_xticks(x_pos)
ax5.set_xticklabels(it1_bar_labels, rotation=45, ha='right')
ax5.set_ylabel('chxcpa/mepy activity ratio', fontsize=12, fontweight='normal')
ax5.set_title('it1', fontsize=13, fontweight='normal')
ax5.spines['top'].set_visible(False)
ax5.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'activity_ratio_it1.png'), dpi=300, bbox_inches='tight')
plt.close()

# Combined bar plot - it0 on left, it1 on right
fig6, ax6 = plt.subplots(figsize=(12, 5))
ax6.grid(False)

# Add SrIRED control first for it0
it0_combined_labels = ['SrIRED']
it0_combined_ratios = [it0_ratios[it0_control_idx]]
it0_combined_ratio_stds = [it0_ratio_stds[it0_control_idx]]
it0_combined_indices = [it0_control_idx]

# Add it0 variants with original labels and raw ratio values
for idx in it0_variant_indices:
    it0_combined_labels.append(it0_labels[idx])
    it0_combined_ratios.append(it0_ratios[idx])
    it0_combined_ratio_stds.append(it0_ratio_stds[idx])
    it0_combined_indices.append(idx)

# Add SrIRED control first for it1 (use it0 values)
it1_combined_labels = ['SrIRED']
it1_combined_ratios = [it0_ratios[it0_control_idx]]
it1_combined_ratio_stds = [it0_ratio_stds[it0_control_idx]]
it1_combined_indices = [it0_control_idx]

# Add it1 variants with original labels and raw ratio values
for idx in it1_variant_indices:
    it1_combined_labels.append(it1_labels[idx])
    it1_combined_ratios.append(it1_ratios[idx])
    it1_combined_ratio_stds.append(it1_ratio_stds[idx])
    it1_combined_indices.append(idx)

# Process values
it0_values = np.array([np.nan_to_num(np.clip(r, 0, None), nan=0.0) for r in it0_combined_ratios])
it0_errors = np.array([np.nan_to_num(s, nan=0.0) for s in it0_combined_ratio_stds])
it1_values = np.array([np.nan_to_num(np.clip(r, 0, None), nan=0.0) for r in it1_combined_ratios])
it1_errors = np.array([np.nan_to_num(s, nan=0.0) for s in it1_combined_ratio_stds])

# Create x positions: it0 on left, gap, then it1 on right
n_it0 = len(it0_combined_labels)
n_it1 = len(it1_combined_labels)
gap = 1  # Gap between it0 and it1 sections

x_it0 = np.arange(n_it0)
x_it1 = np.arange(n_it1) + n_it0 + gap

# Plot it0 bars - special handling for C2 (founder) and control
c2_idx_it0 = None
for i, idx in enumerate(it0_combined_indices):
    if it0_labels[idx] == 'C2':
        c2_idx_it0 = i
        break

# Plot it0 bars individually to handle C2 and control specially
first_it0_bar = True
it0_bar_colors = []
for i, (x_pos, value, error) in enumerate(zip(x_it0, it0_values, it0_errors)):
    idx = it0_combined_indices[i]
    if idx == it0_control_idx:
        # Control: orange color
        ax6.bar(x_pos, value, width=0.6, color=colors['control'], alpha=0.7, label='SrIRED (control)' if first_it0_bar else '')
        it0_bar_colors.append(colors['control'])
        first_it0_bar = False
    elif i == c2_idx_it0 and value > 0:
        # C2: split color bar (half blue, half purple) - only if value > 0
        half_value = value / 2
        ax6.bar(x_pos, half_value, width=0.6, color=colors['it0'], alpha=0.7)
        ax6.bar(x_pos, half_value, width=0.6, bottom=half_value, 
                color=colors['it1'], alpha=0.7)
        it0_bar_colors.append(colors['it0'])
    else:
        # Other variants: normal blue (add label only to first bar)
        label = 'it0' if first_it0_bar else ''
        ax6.bar(x_pos, value, width=0.6, color=colors['it0'], alpha=0.7, label=label)
        it0_bar_colors.append(colors['it0'])
        first_it0_bar = False

# Add error bars for it0 - only show for non-zero bars
mask_it0 = it0_values > 0
if np.any(mask_it0):
    ax6.errorbar(x_it0[mask_it0], it0_values[mask_it0], yerr=it0_errors[mask_it0],
                 fmt='none', ecolor='black', capsize=4, capthick=1.5, elinewidth=1.5)

# Plot it1 bars - special handling for control
it1_bar_colors = []
first_it1_variant = True
for i, (x_pos, value) in enumerate(zip(x_it1, it1_values)):
    idx = it1_combined_indices[i]
    if idx == it0_control_idx:
        # Control: orange color (no label, already added in it0 section)
        ax6.bar(x_pos, value, width=0.6, color=colors['control'], alpha=0.7)
        it1_bar_colors.append(colors['control'])
    else:
        # Variants: purple color
        label = 'it1' if first_it1_variant else ''
        ax6.bar(x_pos, value, width=0.6, color=colors['it1'], alpha=0.7, label=label)
        it1_bar_colors.append(colors['it1'])
        first_it1_variant = False
# Add error bars for it1 - only show for non-zero bars
mask_it1 = it1_values > 0
if np.any(mask_it1):
    ax6.errorbar(x_it1[mask_it1], it1_values[mask_it1], yerr=it1_errors[mask_it1],
                 fmt='none', ecolor='black', capsize=4, capthick=1.5, elinewidth=1.5)

# Set x-axis labels
all_x_ticks = np.concatenate([x_it0, x_it1])
all_labels = it0_combined_labels + it1_combined_labels
ax6.set_xticks(all_x_ticks)
ax6.set_xticklabels(all_labels, rotation=45, ha='right')

# Add vertical line to separate it0 and it1
ax6.axvline(x=n_it0 - 0.5 + gap/2, color='gray', linestyle='--', linewidth=1, alpha=0.5)

ax6.set_ylabel('chxcpa/mepy activity ratio', fontsize=12, fontweight='normal')
ax6.legend(loc='best', frameon=False, fontsize=10)
ax6.spines['top'].set_visible(False)
ax6.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'activity_ratio_combined.png'), dpi=300, bbox_inches='tight')

# Also save a log-scale y-axis version of the combined ratio plot
positive_values = np.concatenate([it0_values[it0_values > 0], it1_values[it1_values > 0]])
if positive_values.size > 0:
    min_positive = np.min(positive_values)
    max_positive = np.max(positive_values)
    ax6.set_yscale('log')
    ax6.set_ylim(min_positive / 1.8, max_positive * 1.3)
    ax6.set_ylabel('chxcpa/mepy activity ratio (log scale)', fontsize=12, fontweight='normal')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'activity_ratio_combined_logy.png'), dpi=300, bbox_inches='tight')

plt.close()

print("Plots saved:")
print("  - comparative_activity_it0.png")
print("  - comparative_activity_it1.png")
print("  - comparative_activity_combined.png")
print("  - activity_ratio_it0.png")
print("  - activity_ratio_it1.png")
print("  - activity_ratio_combined.png")
print("  - activity_ratio_combined_logy.png")
