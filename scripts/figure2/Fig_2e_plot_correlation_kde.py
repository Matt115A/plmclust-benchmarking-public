#!/usr/bin/env python3
"""
Script to plot KDE plots for correlation coefficients from phylogenetic analysis.
Filters for samples with over 10 sequences and plots Pearson r, Pearson r², and Spearman r.
"""

import re
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats

def parse_summary_log(file_path):
    """
    Parse the summary log file and extract correlation coefficients.
    Returns a list of dictionaries with file info and correlation data.
    """
    results = []
    
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Split by file sections
    file_sections = content.split('\n  File: ')[1:]  # Skip the header
    
    for section in file_sections:
        lines = section.strip().split('\n')
        
        # Extract filename
        filename = lines[0].split('.fasta')[0]
        
        # Extract sequence count
        seq_match = re.search(r'Sequences: (\d+)', section)
        if not seq_match:
            continue
        seq_count = int(seq_match.group(1))
        
        # Skip if less than 10 sequences
        if seq_count <= 10:
            continue
        
        # Extract correlation coefficients for Phylogenetic vs Cosine Distance
        pearson_r = None
        pearson_r2 = None
        spearman_r = None
        
        for line in lines:
            if 'Phylogenetic vs Cosine Distance:' in line:
                # Look for the next few lines containing correlation data
                start_idx = lines.index(line)
                for i in range(start_idx + 1, min(start_idx + 10, len(lines))):
                    if 'Pearson r:' in lines[i]:
                        pearson_r = float(lines[i].split('Pearson r:')[1].strip())
                    elif 'Pearson r²:' in lines[i]:
                        pearson_r2 = float(lines[i].split('Pearson r²:')[1].strip())
                    elif 'Spearman r:' in lines[i]:
                        spearman_r = float(lines[i].split('Spearman r:')[1].strip())
                    elif 'Phylogenetic vs Dot Product:' in lines[i]:
                        break
        
        # Only add if we have all three correlation coefficients
        if pearson_r is not None and pearson_r2 is not None and spearman_r is not None:
            results.append({
                'filename': filename,
                'sequences': seq_count,
                'pearson_r': pearson_r,
                'pearson_r2': pearson_r2,
                'spearman_r': spearman_r
            })
    
    return results

def create_kde_plots(data, output_prefix='correlation_kde'):
    """
    Create KDE plots for the three correlation coefficients.
    """
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame(data)
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('KDE Plots of Correlation Coefficients\n(Phylogenetic vs Cosine Distance, >10 sequences)', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: Pearson r
    sns.kdeplot(data=df['pearson_r'], ax=axes[0], fill=True, alpha=0.6, linewidth=2)
    axes[0].axvline(df['pearson_r'].mean(), color='red', linestyle='--')
    axes[0].axvline(df['pearson_r'].median(), color='orange', linestyle='--')
    axes[0].set_title('Pearson r Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Pearson r', fontsize=12)
    axes[0].set_ylabel('Density', fontsize=12)
    
    # Plot 2: Pearson r²
    sns.kdeplot(data=df['pearson_r2'], ax=axes[1], fill=True, alpha=0.6, linewidth=2)
    axes[1].axvline(df['pearson_r2'].mean(), color='red', linestyle='--')
    axes[1].axvline(df['pearson_r2'].median(), color='orange', linestyle='--')
    axes[1].set_title('Pearson r² Distribution', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Pearson r²', fontsize=12)
    axes[1].set_ylabel('Density', fontsize=12)
    
    # Plot 3: Spearman r
    sns.kdeplot(data=df['spearman_r'], ax=axes[2], fill=True, alpha=0.6, linewidth=2)
    axes[2].axvline(df['spearman_r'].mean(), color='red', linestyle='--')
    axes[2].axvline(df['spearman_r'].median(), color='orange', linestyle='--')
    axes[2].set_title('Spearman r Distribution', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Spearman r', fontsize=12)
    axes[2].set_ylabel('Density', fontsize=12)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(f'{output_prefix}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_prefix}.pdf', bbox_inches='tight')
    
    print(f"Plots saved as {output_prefix}.png and {output_prefix}.pdf")
    
    return fig

def print_summary_statistics(data):
    """
    Print summary statistics for the correlation coefficients.
    """
    df = pd.DataFrame(data)
    
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"Total samples analyzed: {len(data)}")
    print(f"Sequence count range: {df['sequences'].min()} - {df['sequences'].max()}")
    print(f"Mean sequence count: {df['sequences'].mean():.1f}")
    
    print("\nPearson r:")
    print(f"  Mean: {df['pearson_r'].mean():.4f}")
    print(f"  Median: {df['pearson_r'].median():.4f}")
    print(f"  Std: {df['pearson_r'].std():.4f}")
    print(f"  Min: {df['pearson_r'].min():.4f}")
    print(f"  Max: {df['pearson_r'].max():.4f}")
    
    print("\nPearson r²:")
    print(f"  Mean: {df['pearson_r2'].mean():.4f}")
    print(f"  Median: {df['pearson_r2'].median():.4f}")
    print(f"  Std: {df['pearson_r2'].std():.4f}")
    print(f"  Min: {df['pearson_r2'].min():.4f}")
    print(f"  Max: {df['pearson_r2'].max():.4f}")
    
    print("\nSpearman r:")
    print(f"  Mean: {df['spearman_r'].mean():.4f}")
    print(f"  Median: {df['spearman_r'].median():.4f}")
    print(f"  Std: {df['spearman_r'].std():.4f}")
    print(f"  Min: {df['spearman_r'].min():.4f}")
    print(f"  Max: {df['spearman_r'].max():.4f}")
    
    # Calculate correlation between the different measures
    print("\nCorrelations between measures:")
    pearson_spearman_corr = df['pearson_r'].corr(df['spearman_r'])
    pearson_r2_corr = df['pearson_r'].corr(df['pearson_r2'])
    spearman_r2_corr = df['spearman_r'].corr(df['pearson_r2'])
    
    print(f"  Pearson r vs Spearman r: {pearson_spearman_corr:.4f}")
    print(f"  Pearson r vs Pearson r²: {pearson_r2_corr:.4f}")
    print(f"  Spearman r vs Pearson r²: {spearman_r2_corr:.4f}")

def main():
    """
    Main function to run the analysis.
    """
    # File paths
    log_file = Path('data/figure2/2e/summary_log_GH_sampled.txt')
    output_dir = Path('results/figure2/2e')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = output_dir / 'correlation_kde'
    
    print("Parsing summary log file...")
    data = parse_summary_log(log_file)
    
    if not data:
        print("No data found or no samples with >10 sequences.")
        return
    
    print(f"Found {len(data)} samples with >10 sequences.")
    
    # Print summary statistics
    print_summary_statistics(data)
    
    # Create KDE plots
    print("\nCreating KDE plots...")
    fig = create_kde_plots(data, output_prefix=str(output_prefix))
    
    # Show the plot
    plt.show()
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
