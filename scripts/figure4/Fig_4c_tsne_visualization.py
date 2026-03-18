import os
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

# Set up matplotlib styling for publication quality
sns.set_style("ticks")
sns.set_context("paper", font_scale=1.0)
sns.set_palette("deep")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans', 'Helvetica'],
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
    'axes.grid': False,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'legend.frameon': True,
    'legend.fancybox': False,
    'legend.shadow': False,
    'legend.edgecolor': 'black',
    'legend.facecolor': 'white',
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'xtick.minor.size': 2,
    'ytick.minor.size': 2,
})


def load_tsne_data(input_dir, target):
    """
    Load tSNE coordinates from CSV file.
    """
    # Look for CSV files in the input directory
    csv_files = [f for f in os.listdir(input_dir) if f.endswith('.csv')]
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")
    
    # Use the first CSV file found (or could be more specific)
    csv_file = csv_files[0]
    csv_path = os.path.join(input_dir, csv_file)
    
    print(f"Loading tSNE data from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Check if required columns exist
    required_cols = ['Dim1', 'Dim2', 'cluster']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    print(f"Loaded {len(df)} data points with {df['cluster'].nunique()} clusters")
    return df


def create_modern_scientific_palette(n_clusters, style='viridis'):
    """
    Create modern scientific color palettes optimized for publication.
    
    Args:
        n_clusters (int): Number of clusters to color
        style (str): Color palette style ('viridis', 'plasma', 'categorical', 'diverging')
    
    Returns:
        list: List of hex color codes
    """
    if style == 'viridis':
        # Use viridis colormap for continuous-like appearance
        cmap = plt.cm.viridis
        colors = [cmap(i / max(1, n_clusters - 1)) for i in range(n_clusters)]
        return [matplotlib.colors.to_hex(color) for color in colors]
    
    elif style == 'plasma':
        # Use plasma colormap for high contrast
        cmap = plt.cm.plasma
        colors = [cmap(i / max(1, n_clusters - 1)) for i in range(n_clusters)]
        return [matplotlib.colors.to_hex(color) for color in colors]
    
    elif style == 'categorical':
        # Modern categorical palette (ColorBrewer Set2 + additional colors)
        base_colors = [
            '#1f77b4',  # blue
            '#ff7f0e',  # orange  
            '#2ca02c',  # green
            '#d62728',  # red
            '#9467bd',  # purple
            '#8c564b',  # brown
            '#e377c2',  # pink
            '#7f7f7f',  # gray
            '#bcbd22',  # olive
            '#17becf',  # cyan
        ]
        
        # Extend with additional modern colors if needed
        extended_colors = [
            '#aec7e8',  # light blue
            '#ffbb78',  # light orange
            '#98df8a',  # light green
            '#ff9896',  # light red
            '#c5b0d5',  # light purple
            '#c49c94',  # light brown
            '#f7b6d3',  # light pink
            '#c7c7c7',  # light gray
            '#dbdb8d',  # light olive
            '#9edae5',  # light cyan
        ]
        
        all_colors = base_colors + extended_colors
        return all_colors[:n_clusters]
    
    elif style == 'diverging':
        # Diverging palette for when clusters have meaningful ordering
        if n_clusters <= 11:
            cmap = plt.cm.RdYlBu_r
            colors = [cmap(i / max(1, n_clusters - 1)) for i in range(n_clusters)]
            return [matplotlib.colors.to_hex(color) for color in colors]
        else:
            # Fall back to categorical for many clusters
            return create_modern_scientific_palette(n_clusters, 'categorical')
    
    else:
        # Default to viridis
        return create_modern_scientific_palette(n_clusters, 'viridis')


def calculate_adaptive_point_properties(df, base_size=30, base_alpha=0.7):
    """
    Calculate adaptive point sizes and alpha values based on data density.
    
    Args:
        df (DataFrame): Data with cluster information
        base_size (int): Base point size
        base_alpha (float): Base alpha value
    
    Returns:
        tuple: (sizes, alphas) arrays for each point
    """
    # Calculate cluster sizes
    cluster_sizes = df['cluster'].value_counts()
    
    # Normalize cluster sizes to point sizes (larger clusters = smaller points)
    max_cluster_size = cluster_sizes.max()
    min_cluster_size = cluster_sizes.min()
    
    # Size scaling: larger clusters get smaller points to avoid overplotting
    size_scale = np.where(
        cluster_sizes[df['cluster']].values > max_cluster_size * 0.5,
        base_size * 0.6,  # Smaller points for large clusters
        base_size
    )
    
    # Alpha scaling: larger clusters get lower alpha for better visibility
    alpha_scale = np.where(
        cluster_sizes[df['cluster']].values > max_cluster_size * 0.5,
        base_alpha * 0.8,  # Lower alpha for large clusters
        base_alpha
    )
    
    return size_scale, alpha_scale


def create_modern_tsne_plot(df, results_dir, target, style='minimal', palette_style='viridis'):
    """
    Create a modern, publication-grade t-SNE plot with professional styling.
    
    Args:
        df (DataFrame): Data with t-SNE coordinates and cluster labels
        results_dir (str): Directory to save the plot
        target (str): Target name for file naming
        style (str): Plot style ('minimal', 'detailed', 'publication')
        palette_style (str): Color palette style
    
    Returns:
        str: Path to saved plot
    """
    print(f"Creating modern t-SNE visualization (style: {style})...")
    
    # Get unique clusters and sort them
    clusters = sorted(df['cluster'].unique())
    n_clusters = len(clusters)

    # Use fixed cluster-to-color mapping (C0 -> palette[0], C1 -> palette[1], etc.)
    cluster_palette = sns.color_palette("deep", 10)

    def cluster_to_index(cluster):
        if isinstance(cluster, str) and cluster.startswith("C") and cluster[1:].isdigit():
            return int(cluster[1:])
        if isinstance(cluster, (int, np.integer)):
            return int(cluster)
        # Fallback: map by position in sorted list
        return clusters.index(cluster)
    
    # Calculate adaptive point properties
    sizes, alphas = calculate_adaptive_point_properties(df, base_size=40, base_alpha=0.8)
    
    # Set up figure with modern aspect ratio
    if style == 'minimal':
        fig, ax = plt.subplots(figsize=(10, 8))
    elif style == 'detailed':
        fig, ax = plt.subplots(figsize=(12, 10))
    else:  # publication
        fig, ax = plt.subplots(figsize=(14, 11))
    
    # Create scatter plot with modern styling
    for i, cluster in enumerate(clusters):
        cluster_data = df[df['cluster'] == cluster]
        cluster_size = len(cluster_data)
        
        # Get point properties for this cluster
        cluster_mask = df['cluster'] == cluster
        cluster_sizes = sizes[cluster_mask]
        cluster_alphas = alphas[cluster_mask]
        
        color = cluster_palette[cluster_to_index(cluster) % len(cluster_palette)]
        scatter = ax.scatter(
            cluster_data['Dim1'], 
            cluster_data['Dim2'], 
            c=[color],
            s=cluster_sizes,
            alpha=cluster_alphas,
            edgecolors='white',
            linewidth=0.8,
            label=f'Cluster {cluster} (n={cluster_size})',
            rasterized=True  # For better performance with large datasets
        )
    
    # Modern axis styling
    ax.set_xlabel('t-SNE Dimension 1', fontsize=14, fontweight='600', labelpad=10)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=14, fontweight='600', labelpad=10)
    
    # Professional title styling
    if style == 'minimal':
        title = f't-SNE Visualization\n{target}'
        title_fontsize = 16
    elif style == 'detailed':
        title = f't-SNE Visualization of Sequence Clusters\n{target}'
        title_fontsize = 18
    else:  # publication
        title = f't-SNE Visualization of Sequence Clusters\n{target}'
        title_fontsize = 20
    
    ax.set_title(title, fontsize=title_fontsize, fontweight='700', pad=25)
    
    # Modern legend styling
    legend = ax.legend(
        bbox_to_anchor=(1.02, 1), 
        loc='upper left', 
        fontsize=11,
        frameon=True,
        fancybox=False,
        shadow=False,
        edgecolor='black',
        facecolor='white',
        title='Clusters',
        title_fontsize=12
    )
    
    # Set title font weight if supported
    try:
        legend.get_title().set_fontweight('600')
    except AttributeError:
        pass  # Older matplotlib versions don't support this
    
    # Set axis limits with intelligent padding
    x_range = df['Dim1'].max() - df['Dim1'].min()
    y_range = df['Dim2'].max() - df['Dim2'].min()
    padding_x = x_range * 0.05
    padding_y = y_range * 0.05
    
    ax.set_xlim(df['Dim1'].min() - padding_x, df['Dim1'].max() + padding_x)
    ax.set_ylim(df['Dim2'].min() - padding_y, df['Dim2'].max() + padding_y)
    
    # Add subtle grid for better readability (optional)
    if style in ['detailed', 'publication']:
        ax.grid(True, alpha=0.1, linestyle='-', linewidth=0.5)
    
    # Add statistics annotation for publication style
    if style == 'publication':
        stats_text = f'n = {len(df):,} sequences\nk = {n_clusters} clusters'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='gray'))
    
    # Adjust layout with proper spacing
    plt.tight_layout()
    
    # Save with high quality settings
    plot_path = os.path.join(results_dir, f'tsne_visualization_{style}_{target}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"Modern t-SNE plot saved to: {plot_path}")
    return plot_path


def create_tsne_plot(df, results_dir, target):
    """
    Legacy function for backward compatibility - creates modern plot by default.
    """
    return create_modern_tsne_plot(df, results_dir, target, style='publication', palette_style='viridis')


def create_tsne_plot_seaborn(df, results_dir, target):
    """
    Create a modern seaborn-style tSNE plot with enhanced styling.
    """
    print("Creating modern seaborn t-SNE visualization...")
    
    # Set seaborn style
    sns.set_style("ticks")
    sns.set_context("paper", font_scale=1.0)
    sns.set_palette("deep")
    
    # Create the plot with modern styling
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Add cluster sizes to the dataframe for legend
    cluster_sizes = df['cluster'].value_counts().to_dict()
    df['cluster_with_size'] = df['cluster'].apply(lambda x: f'Cluster {x} (n={cluster_sizes[x]})')
    # Fixed palette mapping to keep C0/C1/... consistent even if some clusters are missing
    cluster_palette = sns.color_palette("deep", 10)

    def cluster_to_index(cluster):
        if isinstance(cluster, str) and cluster.startswith("C") and cluster[1:].isdigit():
            return int(cluster[1:])
        if isinstance(cluster, (int, np.integer)):
            return int(cluster)
        return sorted(df['cluster'].unique()).index(cluster)

    palette_map = {
        f'Cluster {cluster} (n={cluster_sizes[cluster]})': cluster_palette[cluster_to_index(cluster) % len(cluster_palette)]
        for cluster in df['cluster'].unique()
    }
    
    # Create scatter plot using seaborn with modern styling
    scatter = sns.scatterplot(
        data=df,
        x='Dim1',
        y='Dim2',
        hue='cluster_with_size',
        palette=palette_map,
        s=60,
        alpha=0.8,
        edgecolor='white',
        linewidth=0.8,
        ax=ax
    )
    
    # Modern axis styling
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.set_title(f't-SNE Visualization (Seaborn Style)\n{target}')
    
    # Modern legend styling
    legend = ax.legend(
        bbox_to_anchor=(1.02, 1), 
        loc='upper left', 
        fontsize=9,
        title='Clusters',
        title_fontsize=10,
        frameon=True,
        fancybox=False,
        shadow=False
    )
    
    # Set title font weight if supported
    try:
        legend.get_title().set_fontweight('600')
    except AttributeError:
        pass  # Older matplotlib versions don't support this
    
    # Set axis limits with intelligent padding
    x_range = df['Dim1'].max() - df['Dim1'].min()
    y_range = df['Dim2'].max() - df['Dim2'].min()
    padding_x = x_range * 0.05
    padding_y = y_range * 0.05
    
    ax.set_xlim(df['Dim1'].min() - padding_x, df['Dim1'].max() + padding_x)
    ax.set_ylim(df['Dim2'].min() - padding_y, df['Dim2'].max() + padding_y)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the plot
    plot_path = os.path.join(results_dir, f'tsne_visualization_seaborn_{target}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"Modern seaborn t-SNE plot saved to: {plot_path}")
    return plot_path


def calculate_tsne_quality_metrics(df):
    """
    Calculate quality metrics for t-SNE visualization.
    
    Args:
        df (DataFrame): Data with t-SNE coordinates and cluster labels
    
    Returns:
        dict: Dictionary containing quality metrics
    """
    from scipy.spatial.distance import pdist, squareform
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    
    # Prepare data
    X = df[['Dim1', 'Dim2']].values
    labels = df['cluster'].values
    
    # Calculate clustering quality metrics
    try:
        silhouette = silhouette_score(X, labels)
        calinski_harabasz = calinski_harabasz_score(X, labels)
        davies_bouldin = davies_bouldin_score(X, labels)
    except:
        silhouette = calinski_harabasz = davies_bouldin = np.nan
    
    # Calculate cluster separation metrics
    cluster_centers = df.groupby('cluster')[['Dim1', 'Dim2']].mean()
    inter_cluster_distances = pdist(cluster_centers.values)
    avg_inter_cluster_distance = np.mean(inter_cluster_distances)
    
    # Calculate intra-cluster compactness
    intra_cluster_distances = []
    for cluster in df['cluster'].unique():
        cluster_points = df[df['cluster'] == cluster][['Dim1', 'Dim2']].values
        if len(cluster_points) > 1:
            distances = pdist(cluster_points)
            intra_cluster_distances.extend(distances)
    
    avg_intra_cluster_distance = np.mean(intra_cluster_distances) if intra_cluster_distances else 0
    
    # Calculate separation ratio
    separation_ratio = avg_inter_cluster_distance / avg_intra_cluster_distance if avg_intra_cluster_distance > 0 else np.inf
    
    metrics = {
        'silhouette_score': silhouette,
        'calinski_harabasz_score': calinski_harabasz,
        'davies_bouldin_score': davies_bouldin,
        'avg_inter_cluster_distance': avg_inter_cluster_distance,
        'avg_intra_cluster_distance': avg_intra_cluster_distance,
        'separation_ratio': separation_ratio,
        'n_clusters': len(df['cluster'].unique()),
        'n_points': len(df),
        'cluster_size_std': df['cluster'].value_counts().std(),
        'cluster_size_cv': df['cluster'].value_counts().std() / df['cluster'].value_counts().mean()
    }
    
    return metrics


def generate_summary_statistics(df, results_dir, target):
    """
    Generate comprehensive summary statistics and quality metrics for the t-SNE visualization.
    """
    print("Generating comprehensive summary statistics...")
    
    # Calculate basic cluster statistics
    cluster_stats = df.groupby('cluster').agg({
        'Dim1': ['count', 'mean', 'std', 'min', 'max'],
        'Dim2': ['mean', 'std', 'min', 'max']
    }).round(4)
    
    # Flatten column names
    cluster_stats.columns = ['_'.join(col).strip() for col in cluster_stats.columns]
    cluster_stats = cluster_stats.reset_index()
    
    # Calculate quality metrics
    quality_metrics = calculate_tsne_quality_metrics(df)
    
    # Create comprehensive statistics summary
    summary_stats = {
        'dataset_info': {
            'total_sequences': len(df),
            'total_clusters': len(df['cluster'].unique()),
            'target_name': target
        },
        'clustering_quality': {
            'silhouette_score': quality_metrics['silhouette_score'],
            'calinski_harabasz_score': quality_metrics['calinski_harabasz_score'],
            'davies_bouldin_score': quality_metrics['davies_bouldin_score']
        },
        'cluster_separation': {
            'avg_inter_cluster_distance': quality_metrics['avg_inter_cluster_distance'],
            'avg_intra_cluster_distance': quality_metrics['avg_intra_cluster_distance'],
            'separation_ratio': quality_metrics['separation_ratio']
        },
        'cluster_size_distribution': {
            'cluster_size_std': quality_metrics['cluster_size_std'],
            'cluster_size_cv': quality_metrics['cluster_size_cv'],
            'largest_cluster_size': df['cluster'].value_counts().max(),
            'smallest_cluster_size': df['cluster'].value_counts().min()
        }
    }
    
    # Save detailed cluster statistics
    stats_path = os.path.join(results_dir, f'tsne_statistics_{target}.csv')
    cluster_stats.to_csv(stats_path, index=False)
    
    # Save quality metrics as JSON
    import json
    metrics_path = os.path.join(results_dir, f'tsne_quality_metrics_{target}.json')
    with open(metrics_path, 'w') as f:
        json.dump(summary_stats, f, indent=2, default=str)
    
    # Create a human-readable summary report
    report_path = os.path.join(results_dir, f'tsne_summary_report_{target}.txt')
    with open(report_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("T-SNE VISUALIZATION SUMMARY REPORT\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Dataset: {target}\n")
        f.write(f"Total sequences: {len(df):,}\n")
        f.write(f"Number of clusters: {len(df['cluster'].unique())}\n\n")
        
        f.write("CLUSTERING QUALITY METRICS:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Silhouette Score: {quality_metrics['silhouette_score']:.4f}\n")
        f.write(f"Calinski-Harabasz Score: {quality_metrics['calinski_harabasz_score']:.2f}\n")
        f.write(f"Davies-Bouldin Score: {quality_metrics['davies_bouldin_score']:.4f}\n\n")
        
        f.write("CLUSTER SEPARATION METRICS:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Average inter-cluster distance: {quality_metrics['avg_inter_cluster_distance']:.4f}\n")
        f.write(f"Average intra-cluster distance: {quality_metrics['avg_intra_cluster_distance']:.4f}\n")
        f.write(f"Separation ratio: {quality_metrics['separation_ratio']:.4f}\n\n")
        
        f.write("CLUSTER SIZE DISTRIBUTION:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Largest cluster size: {df['cluster'].value_counts().max()}\n")
        f.write(f"Smallest cluster size: {df['cluster'].value_counts().min()}\n")
        f.write(f"Cluster size standard deviation: {quality_metrics['cluster_size_std']:.2f}\n")
        f.write(f"Cluster size coefficient of variation: {quality_metrics['cluster_size_cv']:.4f}\n\n")
        
        f.write("INTERPRETATION GUIDE:\n")
        f.write("-" * 30 + "\n")
        f.write("• Silhouette Score: Higher is better (range: -1 to 1)\n")
        f.write("• Calinski-Harabasz Score: Higher is better\n")
        f.write("• Davies-Bouldin Score: Lower is better\n")
        f.write("• Separation Ratio: Higher indicates better cluster separation\n")
        f.write("• Cluster Size CV: Lower indicates more balanced cluster sizes\n")
    
    print(f"Statistics saved to: {stats_path}")
    print(f"Quality metrics saved to: {metrics_path}")
    print(f"Summary report saved to: {report_path}")
    
    return stats_path, metrics_path, report_path


def run(cfg=None):
    """
    Main function to run modern t-SNE visualization with multiple styles and comprehensive analysis.
    """
    # Get project directory from config
    cfg = cfg or {}
    target = cfg.get('tsnereplicate_project_directory', '4c')
    
    print(f"Running modern t-SNE visualization for project: {target}")
    
    # Set up input and output directories
    input_dir = os.path.join('data', 'figure4', '4c')
    results_dir = os.path.join('results', 'figure4', '4c')
    
    # Create results directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)
    
    # Check if input directory exists
    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    
    # Load t-SNE data
    df = load_tsne_data(input_dir, target)
    
    # Create seaborn visualization only
    print("\nCreating t-SNE visualization...")
    seaborn_plot = create_tsne_plot_seaborn(df, results_dir, target)
    
    # Generate comprehensive statistics and quality metrics
    stats_path, metrics_path, report_path = generate_summary_statistics(df, results_dir, target)
    
    # Calculate and display quality metrics
    quality_metrics = calculate_tsne_quality_metrics(df)
    
    # Print comprehensive summary
    print("\n" + "="*80)
    print("MODERN T-SNE VISUALIZATION COMPLETE")
    print("="*80)
    print(f"Project: {target}")
    print(f"Results directory: {results_dir}")
    print(f"Total data points: {len(df):,}")
    print(f"Number of clusters: {df['cluster'].nunique()}")
    
    print(f"\nCLUSTERING QUALITY METRICS:")
    print(f"  • Silhouette Score: {quality_metrics['silhouette_score']:.4f}")
    print(f"  • Calinski-Harabasz Score: {quality_metrics['calinski_harabasz_score']:.2f}")
    print(f"  • Davies-Bouldin Score: {quality_metrics['davies_bouldin_score']:.4f}")
    print(f"  • Separation Ratio: {quality_metrics['separation_ratio']:.4f}")
    
    print(f"\nGENERATED VISUALIZATIONS:")
    print(f"  • Seaborn style: {seaborn_plot}")
    
    print(f"\nGENERATED ANALYSIS FILES:")
    print(f"  • Detailed statistics: {stats_path}")
    print(f"  • Quality metrics (JSON): {metrics_path}")
    print(f"  • Summary report: {report_path}")
    
    print("="*80)
    
    return {
        'seaborn_plot': seaborn_plot,
        'stats_path': stats_path,
        'metrics_path': metrics_path,
        'report_path': report_path,
        'quality_metrics': quality_metrics,
        'n_points': len(df),
        'n_clusters': df['cluster'].nunique()
    }


if __name__ == '__main__':
    run()
