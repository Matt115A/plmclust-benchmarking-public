#!/usr/bin/env python3
"""
Fast cross-model visualization using BATCHED embedding extraction.
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import umap
import time
from datetime import datetime
from pathlib import Path
import random

sys.stdout.reconfigure(line_buffering=True)

PLMLIB_PARENT = Path(__file__).resolve().parent
if (PLMLIB_PARENT / "plmlib").exists():
    sys.path.insert(0, str(PLMLIB_PARENT))
try:
    from plmlib import get_embedding_extractor
except ModuleNotFoundError:
    print("plmlib not found. Add scripts/figure6/plmlib to run this analysis.", flush=True)
    sys.exit(0)

print("="*70, flush=True)
print("🧬 CROSS-MODEL VIZ (BATCHED - FAST!)", flush=True)
print("="*70, flush=True)


def load_fasta(fasta_file):
    sequences, headers = [], []
    current_seq, current_header = [], None
    
    with open(fasta_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_header:
                    sequences.append(''.join(current_seq))
                    headers.append(current_header)
                current_header = line[1:]
                current_seq = []
            else:
                current_seq.append(line)
        if current_header:
            sequences.append(''.join(current_seq))
            headers.append(current_header)
    return headers, sequences


def select_sequences(headers, sequences, n=100, seed=42):
    random.seed(seed)
    indices = list(range(len(sequences)))
    random.shuffle(indices)
    selected = indices[:n]
    return [headers[i] for i in selected], [sequences[i] for i in selected]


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

def main():
    # Use MPS if available
    if torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f"💻 Device: {device}", flush=True)
    
    # Load sequences
    fasta_file = 'data/figure6/6b/GH11_sequences_trimmed.fasta'
    print(f"\n⏳ Loading sequences...", flush=True)
    headers, sequences = load_fasta(fasta_file)
    selected_headers, selected_sequences = select_sequences(headers, sequences, n=100, seed=42)
    print(f"   ✓ Selected 100 sequences (avg: {np.mean([len(s) for s in selected_sequences]):.1f} aa)", flush=True)
    
    # Extract ESM-2 650M embeddings with batching
    print(f"\n{'='*70}", flush=True)
    print(f"Extracting ESM-2 650M embeddings (BATCHED)", flush=True)
    print(f"{'='*70}", flush=True)
    start = time.time()
    esm_extractor = get_embedding_extractor("esm2_t33_650M_UR50D", device=device)
    esm_embeddings = esm_extractor.get_batch_mean_pooled_embeddings(selected_sequences, batch_size=8)
    esm_time = time.time() - start
    print(f"   ✓ ESM-2 650M: {esm_embeddings.shape} in {esm_time:.2f}s ({100/esm_time:.1f} seq/s)", flush=True)
    del esm_extractor
    if device == 'mps':
        torch.mps.empty_cache()
    
    # Extract ProtBERT embeddings with batching  
    print(f"\n{'='*70}", flush=True)
    print(f"Extracting ProtBERT embeddings (BATCHED)", flush=True)
    print(f"{'='*70}", flush=True)
    start = time.time()
    pb_extractor = get_embedding_extractor("prot_bert", device=device)
    
    # ProtBERT doesn't have batch method yet, so do it manually but faster
    print(f"⏳ Processing 100 sequences...", flush=True)
    pb_embeddings = []
    for i, seq in enumerate(selected_sequences):
        emb = pb_extractor.get_mean_pooled_embedding(seq)
        pb_embeddings.append(emb)
        if (i + 1) % 25 == 0:
            print(f"   Progress: {i+1}/100 ({(i+1)/( time.time()-start):.1f} seq/s)", flush=True)
    pb_embeddings = np.array(pb_embeddings)
    pb_time = time.time() - start
    print(f"   ✓ ProtBERT: {pb_embeddings.shape} in {pb_time:.2f}s ({100/pb_time:.1f} seq/s)", flush=True)
    del pb_extractor
    if device == 'mps':
        torch.mps.empty_cache()
    
    # Cluster
    print(f"\n⏳ Clustering...", flush=True)
    esm_labels = KMeans(n_clusters=6, random_state=42, n_init=10).fit_predict(esm_embeddings)
    pb_labels = KMeans(n_clusters=6, random_state=42, n_init=10).fit_predict(pb_embeddings)
    print(f"   ✓ Done", flush=True)
    
    # Dimensionality reduction
    print(f"\n⏳ Computing t-SNE...", flush=True)
    tsne_coords = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000).fit_transform(esm_embeddings)
    print(f"   ✓ t-SNE done", flush=True)
    
    print(f"\n⏳ Computing UMAP...", flush=True)
    umap_coords = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1).fit_transform(esm_embeddings)
    print(f"   ✓ UMAP done", flush=True)
    
    # Plot
    print(f"\n⏳ Creating visualization...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # t-SNE with ESM labels
    ax = axes[0, 0]
    scatter = ax.scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=esm_labels, cmap='tab10', s=40, alpha=0.7, edgecolor='white', linewidth=0.5)
    ax.set_title('t-SNE: ESM-2 650M Embeddings\nColored by ESM-2 650M Clusters')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.grid(True, alpha=0.15, linewidth=0.5)
    plt.colorbar(scatter, ax=ax, label='ESM-2 650M Cluster')
    
    # t-SNE with ProtBERT labels
    ax = axes[0, 1]
    scatter = ax.scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=pb_labels, cmap='tab10', s=40, alpha=0.7, edgecolor='white', linewidth=0.5)
    ax.set_title('t-SNE: ESM-2 650M Embeddings\nColored by ProtBERT Clusters')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.grid(True, alpha=0.15, linewidth=0.5)
    plt.colorbar(scatter, ax=ax, label='ProtBERT Cluster')
    
    # UMAP with ESM labels
    ax = axes[1, 0]
    scatter = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c=esm_labels, cmap='tab10', s=40, alpha=0.7, edgecolor='white', linewidth=0.5)
    ax.set_title('UMAP: ESM-2 650M Embeddings\nColored by ESM-2 650M Clusters')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.grid(True, alpha=0.15, linewidth=0.5)
    plt.colorbar(scatter, ax=ax, label='ESM-2 650M Cluster')
    
    # UMAP with ProtBERT labels
    ax = axes[1, 1]
    scatter = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c=pb_labels, cmap='tab10', s=40, alpha=0.7, edgecolor='white', linewidth=0.5)
    ax.set_title('UMAP: ESM-2 650M Embeddings\nColored by ProtBERT Clusters')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.grid(True, alpha=0.15, linewidth=0.5)
    plt.colorbar(scatter, ax=ax, label='ProtBERT Cluster')
    
    plt.suptitle('Cross-Model Clustering: ESM-2 650M Embeddings with ProtBERT Labels\n100 GH11 Protein Sequences', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    output_path = Path('results/figure6/6b/cross_model_ESM650_ProtBERT.png')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved to: {output_path}", flush=True)
    plt.close()
    
    print(f"\n🏁 Complete: {datetime.now().strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
