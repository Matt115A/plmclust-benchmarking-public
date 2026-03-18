#!/usr/bin/env python3
"""
Final comprehensive model comparison using only downloaded models.
Includes clustering agreement matrices and PPL correlations.
"""

import sys
from pathlib import Path
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from Bio import SeqIO
import torch
import time
import gc
from pathlib import Path

PLMLIB_PARENT = Path(__file__).resolve().parent
if (PLMLIB_PARENT / "plmlib").exists():
    sys.path.insert(0, str(PLMLIB_PARENT))
try:
    from plmlib.factory import get_embedding_extractor
except ModuleNotFoundError:
    print("plmlib not found. Add scripts/figure6/plmlib to run this analysis.", flush=True)
    sys.exit(0)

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

# Set random seed for reproducibility
np.random.seed(42)

print("=" * 80, flush=True)
print("FINAL COMPREHENSIVE MODEL COMPARISON", flush=True)
print("=" * 80, flush=True)

# Configuration
FASTA_FILE = "data/figure6/6c/fig_6c_combined_hits_bsgh11_trimmed.fasta"
NUM_CLUSTERS = 6
MAX_SEQUENCES = 200  # Conservative limit
CHUNK_SIZE = 10      # Small chunks
BATCH_SIZE = 2       # Small batch size
OUTPUT_DIR = Path("results/figure6/6a")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Only use fully downloaded and working models
WORKING_MODELS = [
    "esm2_t6_8M_UR50D",
    "esm2_t12_35M_UR50D", 
    "esm2_t30_150M_UR50D",
    "esm2_t33_650M_UR50D",
    "prot_bert"
]

MODEL_LABELS = {
    "esm2_t6_8M_UR50D": "ESM-2 8M",
    "esm2_t12_35M_UR50D": "ESM-2 35M",
    "esm2_t30_150M_UR50D": "ESM-2 150M",
    "esm2_t33_650M_UR50D": "ESM-2 650M",
    "prot_bert": "ProtBERT"
}

# Device setup
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"\nUsing device: {device}", flush=True)

# Load sequences
print(f"\nLoading sequences from {FASTA_FILE}...", flush=True)
sequences = []
seq_ids = []

for i, record in enumerate(SeqIO.parse(FASTA_FILE, "fasta")):
    if i >= MAX_SEQUENCES:
        break
    sequences.append(str(record.seq))
    seq_ids.append(record.id)

print(f"Processing {len(sequences)} sequences", flush=True)

def clear_all_memory():
    """Aggressively clear all memory"""
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

# ============================================================================
# PART 1: EMBEDDING EXTRACTION AND CLUSTERING
# ============================================================================

print("\n" + "=" * 80, flush=True)
print("PART 1: EMBEDDING EXTRACTION AND CLUSTERING", flush=True)
print("=" * 80, flush=True)

cluster_labels_dict = {}
successful_models = []

for model_idx, model_name in enumerate(WORKING_MODELS):
    print(f"\n{'='*80}", flush=True)
    print(f"PROCESSING MODEL {model_idx+1}/{len(WORKING_MODELS)}: {MODEL_LABELS[model_name]}", flush=True)
    print(f"{'='*80}", flush=True)
    
    extractor = None
    try:
        start_time = time.time()
        
        # Load model
        print(f"Loading {MODEL_LABELS[model_name]}...", flush=True)
        extractor = get_embedding_extractor(model_name, device=device)
        
        # Process in small chunks
        print(f"Extracting embeddings in chunks of {CHUNK_SIZE}...", flush=True)
        all_embeddings = []
        
        for chunk_start in range(0, len(sequences), CHUNK_SIZE):
            chunk_end = min(chunk_start + CHUNK_SIZE, len(sequences))
            chunk_seqs = sequences[chunk_start:chunk_end]
            
            print(f"  Chunk {chunk_start//CHUNK_SIZE + 1}/{(len(sequences)-1)//CHUNK_SIZE + 1} ({len(chunk_seqs)} seqs)", flush=True)
            
            # Extract embeddings for this chunk
            chunk_embeddings = extractor.get_batch_mean_pooled_embeddings(chunk_seqs, batch_size=BATCH_SIZE)
            all_embeddings.append(chunk_embeddings)
            
            # Clear chunk memory immediately
            del chunk_embeddings
            clear_all_memory()
        
        # Combine embeddings
        embeddings = np.vstack(all_embeddings)
        print(f"Combined embeddings shape: {embeddings.shape}", flush=True)
        
        elapsed = time.time() - start_time
        print(f"Extracted embeddings in {elapsed:.1f}s ({len(sequences)/elapsed:.1f} seq/s)", flush=True)
        
        # Perform clustering
        print(f"Performing k-means clustering (k={NUM_CLUSTERS})...", flush=True)
        kmeans = KMeans(n_clusters=NUM_CLUSTERS, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        cluster_labels_dict[model_name] = labels
        
        # Clear embeddings from memory
        del embeddings
        del all_embeddings
        clear_all_memory()
        
        successful_models.append(model_name)
        print(f"✓ {MODEL_LABELS[model_name]} complete", flush=True)
        
    except Exception as e:
        print(f"✗ Failed to process {MODEL_LABELS[model_name]}: {e}", flush=True)
        import traceback
        traceback.print_exc()
    finally:
        # ALWAYS clear model memory
        if extractor is not None:
            if hasattr(extractor, 'model'):
                del extractor.model
            if hasattr(extractor, 'tokenizer'):
                del extractor.tokenizer
            if hasattr(extractor, 'alphabet'):
                del extractor.alphabet
            del extractor
        
        clear_all_memory()
        
        # Wait for memory to clear
        print("Waiting for memory to clear...", flush=True)
        time.sleep(2)

print(f"\nSuccessfully processed {len(successful_models)} models", flush=True)

# Create random sequence control
print(f"\n{'='*80}", flush=True)
print(f"Creating random sequence control...", flush=True)
print(f"{'='*80}", flush=True)

try:
    random_sequences = sequences.copy()
    np.random.shuffle(random_sequences)
    
    print(f"Processing random control with ESM-2 650M...", flush=True)
    extractor_random = get_embedding_extractor("esm2_t33_650M_UR50D", device=device)
    
    # Process random control in chunks
    random_embeddings = []
    for chunk_start in range(0, len(random_sequences), CHUNK_SIZE):
        chunk_end = min(chunk_start + CHUNK_SIZE, len(random_sequences))
        chunk_seqs = random_sequences[chunk_start:chunk_end]
        
        chunk_embeddings = extractor_random.get_batch_mean_pooled_embeddings(chunk_seqs, batch_size=BATCH_SIZE)
        random_embeddings.append(chunk_embeddings)
        
        del chunk_embeddings
        clear_all_memory()
    
    embeddings_random = np.vstack(random_embeddings)
    kmeans_random = KMeans(n_clusters=NUM_CLUSTERS, random_state=42, n_init=10)
    labels_random = kmeans_random.fit_predict(embeddings_random)
    cluster_labels_dict["random_control"] = labels_random
    
    print(f"✓ Random control complete", flush=True)
    
except Exception as e:
    print(f"✗ Failed to create random control: {e}", flush=True)
finally:
    clear_all_memory()

# ============================================================================
# PART 2: CALCULATE CLUSTERING AGREEMENT METRICS (NMI & ARI)
# ============================================================================

print("\n" + "=" * 80, flush=True)
print("PART 2: CLUSTERING AGREEMENT ANALYSIS", flush=True)
print("=" * 80, flush=True)

all_models = list(cluster_labels_dict.keys())
n_models = len(all_models)

# Initialize matrices
nmi_matrix = np.zeros((n_models, n_models))
ari_matrix = np.zeros((n_models, n_models))

print(f"\nCalculating NMI and ARI for all {n_models} x {n_models} pairs...", flush=True)

for i, model_i in enumerate(all_models):
    for j, model_j in enumerate(all_models):
        if i == j:
            nmi_matrix[i, j] = 1.0
            ari_matrix[i, j] = 1.0
        else:
            nmi = normalized_mutual_info_score(
                cluster_labels_dict[model_i], 
                cluster_labels_dict[model_j]
            )
            ari = adjusted_rand_score(
                cluster_labels_dict[model_i], 
                cluster_labels_dict[model_j]
            )
            nmi_matrix[i, j] = nmi
            ari_matrix[i, j] = ari
    
    model_label = MODEL_LABELS.get(model_i, "Random Control")
    print(f"  Completed comparisons for {model_label}", flush=True)

# Save raw data
print(f"\nSaving clustering agreement data...", flush=True)

model_display_names = [MODEL_LABELS.get(m, "Random Control") for m in all_models]

nmi_df = pd.DataFrame(nmi_matrix, index=model_display_names, columns=model_display_names)
ari_df = pd.DataFrame(ari_matrix, index=model_display_names, columns=model_display_names)

nmi_df.to_csv(OUTPUT_DIR / "clustering_nmi_matrix.csv")
ari_df.to_csv(OUTPUT_DIR / "clustering_ari_matrix.csv")

print(f"  Saved: clustering_nmi_matrix.csv", flush=True)
print(f"  Saved: clustering_ari_matrix.csv", flush=True)

# Plot NMI matrix
print(f"\nPlotting NMI matrix...", flush=True)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    nmi_df, 
    annot=True, 
    fmt='.3f', 
    cmap='YlOrRd', 
    vmin=0, 
    vmax=1,
    square=True,
    cbar_kws={'label': 'Normalized Mutual Information'},
    ax=ax,
    linewidths=0.5
)
ax.set_title('Clustering Agreement: Normalized Mutual Information (NMI)', 
             fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "clustering_nmi_heatmap.png", dpi=300, bbox_inches='tight')
plt.savefig(OUTPUT_DIR / "clustering_nmi_heatmap.pdf", bbox_inches='tight')
plt.close()
print(f"  Saved: clustering_nmi_heatmap.png/.pdf", flush=True)

# Plot ARI matrix
print(f"Plotting ARI matrix...", flush=True)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    ari_df, 
    annot=True, 
    fmt='.3f', 
    cmap='YlGnBu', 
    vmin=0, 
    vmax=1,
    square=True,
    cbar_kws={'label': 'Adjusted Rand Index'},
    ax=ax,
    linewidths=0.5
)
ax.set_title('Clustering Agreement: Adjusted Rand Index (ARI)', 
             fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "clustering_ari_heatmap.png", dpi=300, bbox_inches='tight')
plt.savefig(OUTPUT_DIR / "clustering_ari_heatmap.pdf", bbox_inches='tight')
plt.close()
print(f"  Saved: clustering_ari_heatmap.png/.pdf", flush=True)

# ============================================================================
# PART 3: CALCULATE PSEUDO-PERPLEXITY (NLL) FOR ALL MODELS
# ============================================================================

print("\n" + "=" * 80, flush=True)
print("PART 3: PSEUDO-PERPLEXITY (NLL) ANALYSIS", flush=True)
print("=" * 80, flush=True)

# Only use actual models (not random control) for PPL
ppl_models = [m for m in successful_models if m in cluster_labels_dict]
ppl_results = {}

for model_idx, model_name in enumerate(ppl_models):
    print(f"\n{'='*80}", flush=True)
    print(f"CALCULATING PPL {model_idx+1}/{len(ppl_models)}: {MODEL_LABELS[model_name]}", flush=True)
    print(f"{'='*80}", flush=True)
    
    extractor = None
    try:
        start_time = time.time()
        extractor = get_embedding_extractor(model_name, device=device)
        
        from plmlib.models.perplexity import calculate_pseudo_perplexity
        nll_scores = calculate_pseudo_perplexity(extractor, sequences, batch_size=BATCH_SIZE)
        ppl_results[model_name] = nll_scores
        
        elapsed = time.time() - start_time
        print(f"Calculated PPL in {elapsed:.1f}s ({len(sequences)/elapsed:.1f} seq/s)", flush=True)
        print(f"  Mean NLL: {np.mean(nll_scores):.3f} ± {np.std(nll_scores):.3f}", flush=True)
        
    except Exception as e:
        print(f"✗ Failed to calculate PPL for {MODEL_LABELS[model_name]}: {e}", flush=True)
        import traceback
        traceback.print_exc()
    finally:
        # ALWAYS clear model memory
        if extractor is not None:
            if hasattr(extractor, 'model'):
                del extractor.model
            if hasattr(extractor, 'tokenizer'):
                del extractor.tokenizer
            if hasattr(extractor, 'alphabet'):
                del extractor.alphabet
            del extractor
        
        clear_all_memory()
        time.sleep(2)

print(f"\nSuccessfully calculated PPL for {len(ppl_results)} models", flush=True)

# Save PPL data
print(f"\nSaving PPL data...", flush=True)
ppl_df = pd.DataFrame(ppl_results)
ppl_df.columns = [MODEL_LABELS[m] for m in ppl_df.columns]
ppl_df.to_csv(OUTPUT_DIR / "pseudo_perplexity_scores.csv", index=False)
print(f"  Saved: pseudo_perplexity_scores.csv", flush=True)

# Calculate PPL correlation matrix
print(f"\nCalculating PPL correlations...", flush=True)
ppl_corr = ppl_df.corr(method='pearson')
ppl_corr.to_csv(OUTPUT_DIR / "ppl_correlation_matrix.csv")
print(f"  Saved: ppl_correlation_matrix.csv", flush=True)

# Plot PPL correlation matrix
print(f"Plotting PPL correlation matrix...", flush=True)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    ppl_corr, 
    annot=True, 
    fmt='.3f', 
    cmap='coolwarm', 
    vmin=0, 
    vmax=1,
    square=True,
    cbar_kws={'label': 'Pearson Correlation'},
    ax=ax,
    linewidths=0.5
)
ax.set_title('Pseudo-Perplexity Correlation Between Models', 
             fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "ppl_correlation_heatmap.png", dpi=300, bbox_inches='tight')
plt.savefig(OUTPUT_DIR / "ppl_correlation_heatmap.pdf", bbox_inches='tight')
plt.close()
print(f"  Saved: ppl_correlation_heatmap.png/.pdf", flush=True)

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 80, flush=True)
print("ANALYSIS COMPLETE", flush=True)
print("=" * 80, flush=True)

print(f"\nAll results saved to: {OUTPUT_DIR}", flush=True)
print(f"\nGenerated files:", flush=True)
print(f"  Data files (CSV - easily replotted):", flush=True)
print(f"    - clustering_nmi_matrix.csv", flush=True)
print(f"    - clustering_ari_matrix.csv", flush=True)
print(f"    - pseudo_perplexity_scores.csv", flush=True)
print(f"    - ppl_correlation_matrix.csv", flush=True)
print(f"  Plots (PNG + PDF):", flush=True)
print(f"    - clustering_nmi_heatmap", flush=True)
print(f"    - clustering_ari_heatmap", flush=True)
print(f"    - ppl_correlation_heatmap", flush=True)

print("\n" + "=" * 80, flush=True)
print("SUMMARY STATISTICS", flush=True)
print("=" * 80, flush=True)

print(f"\nDataset: {len(sequences)} sequences", flush=True)
print(f"Models analyzed: {len(cluster_labels_dict)} (including random control)", flush=True)
print(f"Successful models: {[MODEL_LABELS[m] for m in successful_models]}", flush=True)

if len(nmi_matrix) > 1:
    print(f"\nClustering Agreement (NMI):", flush=True)
    print(f"  Mean (excluding diagonal): {nmi_matrix[np.triu_indices_from(nmi_matrix, k=1)].mean():.3f}", flush=True)
    print(f"  Std (excluding diagonal): {nmi_matrix[np.triu_indices_from(nmi_matrix, k=1)].std():.3f}", flush=True)

    print(f"\nClustering Agreement (ARI):", flush=True)
    print(f"  Mean (excluding diagonal): {ari_matrix[np.triu_indices_from(ari_matrix, k=1)].mean():.3f}", flush=True)
    print(f"  Std (excluding diagonal): {ari_matrix[np.triu_indices_from(ari_matrix, k=1)].std():.3f}", flush=True)

if len(ppl_corr) > 1:
    print(f"\nPPL Correlation:", flush=True)
    print(f"  Mean (excluding diagonal): {ppl_corr.values[np.triu_indices_from(ppl_corr.values, k=1)].mean():.3f}", flush=True)
    print(f"  Std (excluding diagonal): {ppl_corr.values[np.triu_indices_from(ppl_corr.values, k=1)].std():.3f}", flush=True)

print("\n" + "=" * 80, flush=True)
print("All data saved in CSV format for easy replotting!", flush=True)
print("=" * 80, flush=True)
