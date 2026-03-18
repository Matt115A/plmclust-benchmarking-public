#!/usr/bin/env python3
"""
Evaluate PLMClustV2 performance on clinical variant prediction.
Calculates comprehensive statistics and generates plots.
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, 
    average_precision_score, matthews_corrcoef, confusion_matrix
)

def calculate_cohens_d(group1, group2):
    """Calculate Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
    return (np.mean(group1) - np.mean(group2)) / pooled_std if pooled_std > 0 else 0

def evaluate_protein(df):
    """Evaluate a single protein's predictions."""
    # Convert labels to binary (1 = Pathogenic, 0 = Benign)
    labels = (df['DMS_bin_score'] == 'Pathogenic').astype(int)
    scores = df['PLMClustV2_score'].values
    
    # Check if we have both classes
    if len(np.unique(labels)) < 2:
        return None
    
    # Calculate metrics
    try:
        auc = roc_auc_score(labels, scores)
        ap = average_precision_score(labels, scores)
        
        # Separate pathogenic and benign scores
        pathogenic_scores = scores[labels == 1]
        benign_scores = scores[labels == 0]
        
        # Statistical test (Mann-Whitney U test)
        u_stat, p_value = stats.mannwhitneyu(pathogenic_scores, benign_scores, alternative='greater')
        
        # Effect size (Cohen's d)
        cohens_d = calculate_cohens_d(pathogenic_scores, benign_scores)
        
        # Matthews Correlation Coefficient (using median threshold)
        threshold = np.median(scores)
        predictions = (scores > threshold).astype(int)
        mcc = matthews_corrcoef(labels, predictions)
        
        return {
            'n_variants': len(df),
            'n_pathogenic': np.sum(labels == 1),
            'n_benign': np.sum(labels == 0),
            'auc': auc,
            'average_precision': ap,
            'mann_whitney_u': u_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'mcc': mcc,
            'mean_pathogenic_score': np.mean(pathogenic_scores),
            'mean_benign_score': np.mean(benign_scores),
            'std_pathogenic_score': np.std(pathogenic_scores),
            'std_benign_score': np.std(benign_scores)
        }
    except Exception as e:
        print(f"Error evaluating: {e}")
        return None

def load_all_results(scores_folder):
    """Load all scored protein files."""
    csv_files = glob.glob(os.path.join(scores_folder, "*.csv"))
    
    all_data = []
    protein_stats = []
    
    for csv_file in csv_files:
        protein_id = os.path.basename(csv_file).replace('.csv', '')
        df = pd.read_csv(csv_file)
        
        # Evaluate this protein
        stats_dict = evaluate_protein(df)
        if stats_dict is not None:
            stats_dict['protein_id'] = protein_id
            protein_stats.append(stats_dict)
            
            # Add to pooled data
            df['protein_id'] = protein_id
            all_data.append(df)
    
    # Combine all data
    pooled_df = pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()
    stats_df = pd.DataFrame(protein_stats)
    
    return pooled_df, stats_df

def evaluate_pooled_performance(pooled_df):
    """Evaluate performance across all proteins pooled together."""
    labels = (pooled_df['DMS_bin_score'] == 'Pathogenic').astype(int)
    scores = pooled_df['PLMClustV2_score'].values
    
    # Calculate metrics
    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    
    # ROC curve
    fpr, tpr, thresholds = roc_curve(labels, scores)
    
    # Precision-Recall curve
    precision, recall, pr_thresholds = precision_recall_curve(labels, scores)
    
    # Statistical test
    pathogenic_scores = scores[labels == 1]
    benign_scores = scores[labels == 0]
    u_stat, p_value = stats.mannwhitneyu(pathogenic_scores, benign_scores, alternative='greater')
    cohens_d = calculate_cohens_d(pathogenic_scores, benign_scores)
    
    return {
        'auc': auc,
        'average_precision': ap,
        'mann_whitney_u': u_stat,
        'p_value': p_value,
        'cohens_d': cohens_d,
        'n_total': len(labels),
        'n_pathogenic': np.sum(labels == 1),
        'n_benign': np.sum(labels == 0),
        'roc_curve': (fpr, tpr, thresholds),
        'pr_curve': (precision, recall, pr_thresholds)
    }

def generate_plots(pooled_df, stats_df, pooled_stats, output_dir):
    """Generate comprehensive evaluation plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    labels = (pooled_df['DMS_bin_score'] == 'Pathogenic').astype(int)
    scores = pooled_df['PLMClustV2_score'].values
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.dpi'] = 300
    
    # 1. ROC Curve
    fig, ax = plt.subplots(figsize=(8, 8))
    fpr, tpr, _ = pooled_stats['roc_curve']
    ax.plot(fpr, tpr, linewidth=2, label=f'PLMClustV2 (AUC = {pooled_stats["auc"]:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve - Clinical Variant Classification', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Score Distributions
    fig, ax = plt.subplots(figsize=(10, 6))
    pathogenic_scores = scores[labels == 1]
    benign_scores = scores[labels == 0]
    
    ax.hist(benign_scores, bins=50, alpha=0.6, label=f'Benign (n={len(benign_scores)})', color='green')
    ax.hist(pathogenic_scores, bins=50, alpha=0.6, label=f'Pathogenic (n={len(pathogenic_scores)})', color='red')
    ax.axvline(np.mean(benign_scores), color='green', linestyle='--', linewidth=2, label=f'Mean Benign: {np.mean(benign_scores):.4f}')
    ax.axvline(np.mean(pathogenic_scores), color='red', linestyle='--', linewidth=2, label=f'Mean Pathogenic: {np.mean(pathogenic_scores):.4f}')
    ax.set_xlabel('PLMClustV2 Score', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Score Distribution: Benign vs Pathogenic Variants', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'score_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Per-Protein AUC Distribution
    if len(stats_df) > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(stats_df['auc'], bins=20, alpha=0.7, color='steelblue', edgecolor='black')
        ax.axvline(stats_df['auc'].mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean AUC: {stats_df["auc"].mean():.3f}')
        ax.axvline(stats_df['auc'].median(), color='orange', linestyle='--', linewidth=2, 
                   label=f'Median AUC: {stats_df["auc"].median():.3f}')
        ax.set_xlabel('AUC', fontsize=12)
        ax.set_ylabel('Number of Proteins', fontsize=12)
        ax.set_title('Distribution of Per-Protein AUC Scores', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'protein_auc_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Top/Bottom Proteins by AUC
    if len(stats_df) > 1:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Top 10
        top_proteins = stats_df.nlargest(min(10, len(stats_df)), 'auc')
        ax1.barh(range(len(top_proteins)), top_proteins['auc'], color='green', alpha=0.7)
        ax1.set_yticks(range(len(top_proteins)))
        ax1.set_yticklabels(top_proteins['protein_id'], fontsize=9)
        ax1.set_xlabel('AUC', fontsize=12)
        ax1.set_title('Top 10 Proteins by AUC', fontsize=12, fontweight='bold')
        ax1.axvline(0.5, color='red', linestyle='--', linewidth=1)
        ax1.grid(axis='x', alpha=0.3)
        
        # Bottom 10
        bottom_proteins = stats_df.nsmallest(min(10, len(stats_df)), 'auc')
        ax2.barh(range(len(bottom_proteins)), bottom_proteins['auc'], color='red', alpha=0.7)
        ax2.set_yticks(range(len(bottom_proteins)))
        ax2.set_yticklabels(bottom_proteins['protein_id'], fontsize=9)
        ax2.set_xlabel('AUC', fontsize=12)
        ax2.set_title('Bottom 10 Proteins by AUC', fontsize=12, fontweight='bold')
        ax2.axvline(0.5, color='red', linestyle='--', linewidth=1)
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'top_bottom_proteins.png'), dpi=300, bbox_inches='tight')
        plt.close()

def generate_report(pooled_stats, stats_df, output_file):
    """Generate a text report with all statistics."""
    with open(output_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PLMClustV2 Clinical Variant Prediction Performance Report\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("POOLED PERFORMANCE (All variants across all proteins)\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total variants: {pooled_stats['n_total']:,}\n")
        f.write(f"  - Pathogenic: {pooled_stats['n_pathogenic']:,} ({100*pooled_stats['n_pathogenic']/pooled_stats['n_total']:.1f}%)\n")
        f.write(f"  - Benign: {pooled_stats['n_benign']:,} ({100*pooled_stats['n_benign']/pooled_stats['n_total']:.1f}%)\n\n")
        
        f.write(f"AUC (Area Under ROC Curve): {pooled_stats['auc']:.4f}\n")
        f.write(f"Average Precision: {pooled_stats['average_precision']:.4f}\n")
        f.write(f"Cohen's d (Effect Size): {pooled_stats['cohens_d']:.4f}\n")
        f.write(f"Mann-Whitney U statistic: {pooled_stats['mann_whitney_u']:.2f}\n")
        f.write(f"P-value (pathogenic > benign): {pooled_stats['p_value']:.2e}\n")
        
        # Interpretation
        f.write("\nINTERPRETATION:\n")
        if pooled_stats['p_value'] < 0.001:
            f.write("✓ HIGHLY SIGNIFICANT: PLMClustV2 scores are significantly higher for pathogenic variants (p < 0.001)\n")
        elif pooled_stats['p_value'] < 0.05:
            f.write("✓ SIGNIFICANT: PLMClustV2 scores are significantly higher for pathogenic variants (p < 0.05)\n")
        else:
            f.write("✗ NOT SIGNIFICANT: No significant difference between pathogenic and benign variants\n")
        
        if pooled_stats['auc'] > 0.7:
            f.write(f"✓ GOOD DISCRIMINATION: AUC = {pooled_stats['auc']:.3f} indicates good discriminative ability\n")
        elif pooled_stats['auc'] > 0.6:
            f.write(f"~ MODERATE DISCRIMINATION: AUC = {pooled_stats['auc']:.3f} indicates moderate discriminative ability\n")
        else:
            f.write(f"✗ POOR DISCRIMINATION: AUC = {pooled_stats['auc']:.3f} indicates poor discriminative ability\n")
        
        if abs(pooled_stats['cohens_d']) > 0.8:
            f.write(f"✓ LARGE EFFECT SIZE: Cohen's d = {pooled_stats['cohens_d']:.3f} (large effect)\n")
        elif abs(pooled_stats['cohens_d']) > 0.5:
            f.write(f"~ MEDIUM EFFECT SIZE: Cohen's d = {pooled_stats['cohens_d']:.3f} (medium effect)\n")
        else:
            f.write(f"✗ SMALL EFFECT SIZE: Cohen's d = {pooled_stats['cohens_d']:.3f} (small effect)\n")
        
        f.write("\n" + "=" * 80 + "\n\n")
        
        if len(stats_df) > 0:
            f.write("PER-PROTEIN STATISTICS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Number of proteins evaluated: {len(stats_df)}\n\n")
            
            f.write(f"AUC Summary:\n")
            f.write(f"  Mean ± Std: {stats_df['auc'].mean():.3f} ± {stats_df['auc'].std():.3f}\n")
            f.write(f"  Median [IQR]: {stats_df['auc'].median():.3f} [{stats_df['auc'].quantile(0.25):.3f}-{stats_df['auc'].quantile(0.75):.3f}]\n")
            f.write(f"  Range: {stats_df['auc'].min():.3f} - {stats_df['auc'].max():.3f}\n")
            f.write(f"  Proteins with AUC > 0.7: {np.sum(stats_df['auc'] > 0.7)} ({100*np.sum(stats_df['auc'] > 0.7)/len(stats_df):.1f}%)\n")
            f.write(f"  Proteins with AUC > 0.5: {np.sum(stats_df['auc'] > 0.5)} ({100*np.sum(stats_df['auc'] > 0.5)/len(stats_df):.1f}%)\n\n")
            
            f.write(f"P-value Summary (pathogenic > benign):\n")
            f.write(f"  Proteins with p < 0.001: {np.sum(stats_df['p_value'] < 0.001)} ({100*np.sum(stats_df['p_value'] < 0.001)/len(stats_df):.1f}%)\n")
            f.write(f"  Proteins with p < 0.01: {np.sum(stats_df['p_value'] < 0.01)} ({100*np.sum(stats_df['p_value'] < 0.01)/len(stats_df):.1f}%)\n")
            f.write(f"  Proteins with p < 0.05: {np.sum(stats_df['p_value'] < 0.05)} ({100*np.sum(stats_df['p_value'] < 0.05)/len(stats_df):.1f}%)\n\n")
            
            f.write("\nTop 10 Proteins by AUC:\n")
            top_10 = stats_df.nlargest(min(10, len(stats_df)), 'auc')
            for idx, row in top_10.iterrows():
                f.write(f"  {row['protein_id']}: AUC={row['auc']:.3f}, p={row['p_value']:.2e}, "
                       f"d={row['cohens_d']:.2f}, n={row['n_variants']}\n")

def main():
    parser = argparse.ArgumentParser(description='Evaluate PLMClustV2 results')
    parser.add_argument('--scores_folder', default='results/figure3/3e/scores', type=str,
                       help='Folder containing scored CSV files')
    parser.add_argument('--output_dir', default='results/figure3/3e/evaluation', type=str,
                       help='Output directory for results')
    args = parser.parse_args()
    
    print("=" * 80)
    print("PLMClustV2 Clinical Variant Prediction Evaluation")
    print("=" * 80)
    print()
    
    # Load all results
    print(f"Loading results from: {args.scores_folder}")
    pooled_df, stats_df = load_all_results(args.scores_folder)
    
    if len(pooled_df) == 0:
        print("Error: No valid data found!")
        return
    
    print(f"Loaded {len(stats_df)} proteins with {len(pooled_df)} total variants")
    print()
    
    # Evaluate pooled performance
    print("Calculating pooled performance metrics...")
    pooled_stats = evaluate_pooled_performance(pooled_df)
    print()
    
    # Generate plots
    print("Generating plots...")
    os.makedirs(args.output_dir, exist_ok=True)
    generate_plots(pooled_df, stats_df, pooled_stats, args.output_dir)
    print(f"  ✓ Plots saved to: {args.output_dir}/")
    print()
    
    # Generate report
    report_file = os.path.join(args.output_dir, 'performance_report.txt')
    print("Generating report...")
    generate_report(pooled_stats, stats_df, report_file)
    print(f"  ✓ Report saved to: {report_file}")
    print()
    
    # Save detailed statistics
    stats_file = os.path.join(args.output_dir, 'per_protein_statistics.csv')
    stats_df.to_csv(stats_file, index=False)
    print(f"  ✓ Per-protein statistics saved to: {stats_file}")
    print()
    
    # Print summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Pooled AUC: {pooled_stats['auc']:.4f}")
    print(f"P-value: {pooled_stats['p_value']:.2e}")
    print(f"Cohen's d: {pooled_stats['cohens_d']:.4f}")
    print(f"Total variants: {pooled_stats['n_total']:,} ({pooled_stats['n_pathogenic']:,} pathogenic, {pooled_stats['n_benign']:,} benign)")
    print(f"Proteins evaluated: {len(stats_df)}")
    print("=" * 80)

if __name__ == '__main__':
    main()
