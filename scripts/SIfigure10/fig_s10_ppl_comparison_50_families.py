#!/usr/bin/env python3
"""
PPL comparison across 50 random GH families - one sequence from each family.
"""

import os
import sys
import time
import gc
import warnings
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Bio import SeqIO
import torch
import psutil
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm
import random
warnings.filterwarnings('ignore')

PLMLIB_PARENT = Path(__file__).resolve().parents[1] / "figure6"
if (PLMLIB_PARENT / "plmlib").exists():
    sys.path.insert(0, str(PLMLIB_PARENT))
try:
    from plmlib.factory import get_embedding_extractor
    from plmlib.models.perplexity import calculate_pseudo_perplexity
except ModuleNotFoundError:
    print(f"plmlib not found. Expected at: {PLMLIB_PARENT / 'plmlib'}", flush=True)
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

# Set random seed
np.random.seed(42)
random.seed(42)
torch.manual_seed(42)

print("=" * 80, flush=True)
print("PPL COMPARISON ACROSS 50 RANDOM GH FAMILIES", flush=True)
print("=" * 80, flush=True)

# Configuration
GH_SAMPLED_DIR = Path("data/SIfigure10/fig_s10_GH_sampled")
OUTPUT_DIR = Path("results/SIfigure10")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Models to test
MODELS = [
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
def resolve_device(requested=None):
    def mps_ok():
        try:
            _ = torch.tensor([0.0], device="mps")
            return True, None
        except Exception as exc:
            return False, exc

    mps_available = torch.backends.mps.is_available()
    mps_ok_flag, mps_exc = mps_ok()

    if requested is None or requested == "auto":
        if mps_available or mps_ok_flag:
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if requested == "mps" and not (mps_available or mps_ok_flag):
        print(
            f"Warning: torch reports MPS unavailable (available={mps_available}, test_ok={mps_ok_flag}); "
            "falling back to CPU so the script can run.",
            flush=True,
        )
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA, but torch.cuda.is_available() is False.")
    return requested


device = resolve_device(os.environ.get("PLMCLUST_DEVICE", "auto"))

print(f"Using device: {device}", flush=True)

results_dir = Path("results/SIfigure10")
results_dir.mkdir(parents=True, exist_ok=True)
output_png = results_dir / "fig_s10_ppl_comparison_clean_50_families.png"
output_pdf = results_dir / "fig_s10_ppl_comparison_clean_50_families.pdf"
output_csv = results_dir / "fig_s10_ppl_comparison_results_50_families.csv"
output_summary = results_dir / "fig_s10_ppl_comparison_summary_50_families.csv"
if all(p.exists() for p in [output_png, output_pdf, output_csv, output_summary]) and not os.environ.get("PLMCLUST_FORCE"):
    print("Existing SI10 outputs found; skipping re-run. Set PLMCLUST_FORCE=1 to recompute.", flush=True)
    raise SystemExit(0)

# Memory management
def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024 / 1024

def clear_all_memory():
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    time.sleep(2)

def safe_model_cleanup(extractor):
    if extractor is not None:
        try:
            if hasattr(extractor, 'model'):
                del extractor.model
            if hasattr(extractor, 'tokenizer'):
                del extractor.tokenizer
            if hasattr(extractor, 'alphabet'):
                del extractor.alphabet
            del extractor
        except:
            pass
    clear_all_memory()

# Load 50 random FASTA files and sample one sequence from each
print(f"\nLoading sequences from {GH_SAMPLED_DIR}...", flush=True)

fasta_files = list(GH_SAMPLED_DIR.glob("*.fasta"))
print(f"Found {len(fasta_files)} FASTA files", flush=True)

# Sample 50 random files
selected_files = random.sample(fasta_files, 50)
print(f"Selected {len(selected_files)} random files", flush=True)

sequences = []
sequence_info = []

for fasta_file in tqdm(selected_files, desc="Loading sequences"):
    try:
        # Load all sequences from this file
        file_sequences = []
        file_ids = []
        
        for record in SeqIO.parse(fasta_file, "fasta"):
            file_sequences.append(str(record.seq))
            file_ids.append(record.id)
        
        if file_sequences:
            # Sample one random sequence from this file
            idx = random.randint(0, len(file_sequences) - 1)
            sequences.append(file_sequences[idx])
            sequence_info.append({
                'file': fasta_file.name,
                'sequence_id': file_ids[idx],
                'total_sequences_in_file': len(file_sequences)
            })
        else:
            print(f"⚠️  No sequences found in {fasta_file.name}", flush=True)
            
    except Exception as e:
        print(f"⚠️  Error loading {fasta_file.name}: {e}", flush=True)

print(f"Loaded {len(sequences)} sequences from {len(selected_files)} files", flush=True)
print(f"Initial memory usage: {get_memory_usage():.2f}GB", flush=True)

# CORRECTED ProtBERT masked PPL calculation
def calculate_true_masked_ppl_protbert(sequences, device):
    """Calculate PPL using TRUE masked language modeling for ProtBERT."""
    from transformers import BertForMaskedLM, BertTokenizer
    
    # Load the MLM version
    tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert", do_lower_case=False)
    model = BertForMaskedLM.from_pretrained("Rostlab/prot_bert").to(device)
    model.eval()
    
    all_scores = []
    
    with torch.no_grad():
        for seq in tqdm(sequences, desc="Processing sequences", leave=False):
            # Prepare sequence (add spaces between amino acids)
            spaced_sequence = " ".join(list(seq))
            
            # Tokenize
            inputs = tokenizer(
                spaced_sequence,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=512
            )
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            
            # Calculate NLL for each position by actually masking it
            seq_scores = []
            
            # Skip CLS and SEP tokens (positions 0 and -1)
            for pos in range(1, input_ids.size(1) - 1):
                # Create a copy with this position masked
                masked_input_ids = input_ids.clone()
                original_token = masked_input_ids[0, pos].item()
                masked_input_ids[0, pos] = tokenizer.mask_token_id
                
                # Forward pass with masked token
                outputs = model(masked_input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                
                # Get logits for the masked position
                pos_logits = logits[0, pos, :]
                
                # Calculate log probability of the original token
                log_probs = torch.log_softmax(pos_logits, dim=0)
                nll = -log_probs[original_token].item()
                seq_scores.append(nll)
            
            # Average NLL for this sequence
            if seq_scores:
                all_scores.append(np.mean(seq_scores))
            else:
                all_scores.append(np.nan)
    
    # Clean up
    del model
    del tokenizer
    clear_all_memory()
    
    return np.array(all_scores)

# ESM masked PPL calculation
def calculate_true_masked_ppl_esm(model, alphabet, sequences, device):
    """Calculate PPL using TRUE masked language modeling for ESM models."""
    model.eval()
    batch_converter = alphabet.get_batch_converter()
    mask_token_id = alphabet.mask_idx
    
    all_scores = []
    
    with torch.no_grad():
        for seq in tqdm(sequences, desc="Processing sequences", leave=False):
            # Convert sequence to tokens
            batch_labels, batch_strs, batch_tokens = batch_converter([("seq", seq)])
            batch_tokens = batch_tokens.to(device)
            
            # Calculate NLL for each position by actually masking it
            seq_scores = []
            
            # Skip CLS and SEP tokens (positions 0 and -1)
            for pos in range(1, batch_tokens.size(1) - 1):
                # Create a copy of the tokens with this position masked
                masked_tokens = batch_tokens.clone()
                original_token = masked_tokens[0, pos].item()
                masked_tokens[0, pos] = mask_token_id
                
                # Forward pass with masked token
                results = model(masked_tokens, repr_layers=[33])
                logits = results["logits"]
                
                # Get logits for the masked position
                pos_logits = logits[0, pos, :]
                
                # Calculate log probability of the original token
                log_probs = torch.log_softmax(pos_logits, dim=0)
                nll = -log_probs[original_token].item()
                seq_scores.append(nll)
            
            # Average NLL for this sequence
            if seq_scores:
                all_scores.append(np.mean(seq_scores))
            else:
                all_scores.append(np.nan)
    
    return np.array(all_scores)

# Main comparison loop
print(f"\n{'='*80}", flush=True)
print("COMPARING PPL METHODS FOR EACH MODEL", flush=True)
print(f"{'='*80}", flush=True)

results = {}

for model_idx, model_name in enumerate(MODELS):
    print(f"\n{'='*80}", flush=True)
    print(f"Processing {model_idx+1}/{len(MODELS)}: {MODEL_LABELS[model_name]}", flush=True)
    print(f"{'='*80}", flush=True)
    
    extractor = None
    try:
        print(f"Memory before model load: {get_memory_usage():.2f}GB", flush=True)
        
        # Load model
        print(f"Loading {MODEL_LABELS[model_name]}...", flush=True)
        extractor = get_embedding_extractor(model_name, device=device)
        
        print(f"Memory after model load: {get_memory_usage():.2f}GB", flush=True)
        
        # Method 1: Single-pass PPL
        print(f"\nCalculating single-pass PPL...", flush=True)
        start_time = time.time()
        single_pass_ppl = calculate_pseudo_perplexity(extractor, sequences, batch_size=1)
        single_pass_time = time.time() - start_time
        
        print(f"Single-pass PPL completed in {single_pass_time:.1f}s", flush=True)
        print(f"  Mean NLL: {np.mean(single_pass_ppl):.3f} ± {np.std(single_pass_ppl):.3f}", flush=True)
        
        # Method 2: TRUE Masked language modeling PPL
        print(f"\nCalculating TRUE masked language modeling PPL...", flush=True)
        start_time = time.time()
        
        if model_name.startswith("esm"):
            # ESM models
            masked_ppl = calculate_true_masked_ppl_esm(
                extractor.model, extractor.alphabet, sequences, device
            )
        elif model_name == "prot_bert":
            # ProtBERT - use the corrected function
            masked_ppl = calculate_true_masked_ppl_protbert(sequences, device)
        else:
            print(f"⚠️  Unsupported model type: {model_name}", flush=True)
            continue
        
        masked_time = time.time() - start_time
        
        print(f"TRUE Masked PPL completed in {masked_time:.1f}s", flush=True)
        print(f"  Mean NLL: {np.mean(masked_ppl):.3f} ± {np.std(masked_ppl):.3f}", flush=True)
        
        # Calculate correlations
        valid_mask = ~(np.isnan(single_pass_ppl) | np.isnan(masked_ppl))
        single_pass_clean = single_pass_ppl[valid_mask]
        masked_clean = masked_ppl[valid_mask]
        
        if len(single_pass_clean) > 1:
            pearson_r, pearson_p = pearsonr(single_pass_clean, masked_clean)
            spearman_r, spearman_p = spearmanr(single_pass_clean, masked_clean)
            
            print(f"\nCorrelations (n={len(single_pass_clean)} valid sequences):", flush=True)
            print(f"  Pearson r: {pearson_r:.3f} (p={pearson_p:.3e})", flush=True)
            print(f"  Spearman r: {spearman_r:.3f} (p={spearman_p:.3e})", flush=True)
        else:
            print(f"⚠️  Not enough valid sequences for correlation", flush=True)
            pearson_r, pearson_p = np.nan, np.nan
            spearman_r, spearman_p = np.nan, np.nan
        
        # Store results
        results[model_name] = {
            'single_pass_ppl': single_pass_ppl,
            'masked_ppl': masked_ppl,
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'spearman_r': spearman_r,
            'spearman_p': spearman_p,
            'single_pass_time': single_pass_time,
            'masked_time': masked_time,
            'n_valid': len(single_pass_clean) if len(single_pass_clean) > 1 else 0
        }
        
        print(f"✓ {MODEL_LABELS[model_name]} complete", flush=True)
        
    except Exception as e:
        print(f"✗ Failed to process {MODEL_LABELS[model_name]}: {e}", flush=True)
        import traceback
        traceback.print_exc()
    finally:
        # Clean up model memory
        print(f"Cleaning up {MODEL_LABELS[model_name]}...", flush=True)
        safe_model_cleanup(extractor)
        print(f"Memory after cleanup: {get_memory_usage():.2f}GB", flush=True)
        time.sleep(3)

print(f"\nSuccessfully processed {len(results)} models", flush=True)

# Save results
print(f"\nSaving results...", flush=True)

# Create comprehensive results DataFrame
all_data = []
for model_name, data in results.items():
    for i, (single, masked) in enumerate(zip(data['single_pass_ppl'], data['masked_ppl'])):
        if i < len(sequence_info):
            info = sequence_info[i]
            all_data.append({
                'model': MODEL_LABELS[model_name],
                'model_name': model_name,
                'file': info['file'],
                'sequence_id': info['sequence_id'],
                'total_sequences_in_file': info['total_sequences_in_file'],
                'single_pass_ppl': single,
                'masked_ppl': masked,
                'pearson_r': data['pearson_r'],
                'pearson_p': data['pearson_p'],
                'spearman_r': data['spearman_r'],
                'spearman_p': data['spearman_p'],
                'single_pass_time': data['single_pass_time'],
                'masked_time': data['masked_time'],
                'n_valid': data['n_valid']
            })

results_df = pd.DataFrame(all_data)
results_df.to_csv(OUTPUT_DIR / "fig_s10_ppl_comparison_results_50_families.csv", index=False)
print(f"  Saved: fig_s10_ppl_comparison_results_50_families.csv", flush=True)

# Create summary statistics
summary_data = []
for model_name, data in results.items():
    summary_data.append({
        'model': MODEL_LABELS[model_name],
        'model_name': model_name,
        'n_sequences': len(data['single_pass_ppl']),
        'n_valid': data['n_valid'],
        'single_pass_mean': np.mean(data['single_pass_ppl']),
        'single_pass_std': np.std(data['single_pass_ppl']),
        'masked_mean': np.mean(data['masked_ppl']),
        'masked_std': np.std(data['masked_ppl']),
        'pearson_r': data['pearson_r'],
        'pearson_p': data['pearson_p'],
        'spearman_r': data['spearman_r'],
        'spearman_p': data['spearman_p'],
        'single_pass_time': data['single_pass_time'],
        'masked_time': data['masked_time'],
        'speedup_ratio': data['single_pass_time'] / data['masked_time'] if data['masked_time'] > 0 else np.nan
    })

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv(OUTPUT_DIR / "fig_s10_ppl_comparison_summary_50_families.csv", index=False)
print(f"  Saved: fig_s10_ppl_comparison_summary_50_families.csv", flush=True)

# Create clean plots
print(f"Creating clean plots...", flush=True)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for idx, (model_name, data) in enumerate(results.items()):
    ax = axes[idx]
    
    # Remove NaN values for plotting
    valid_mask = ~(np.isnan(data['single_pass_ppl']) | np.isnan(data['masked_ppl']))
    single_clean = data['single_pass_ppl'][valid_mask]
    masked_clean = data['masked_ppl'][valid_mask]
    
    # Create scatter plot with black, semi-transparent dots
    ax.scatter(single_clean, masked_clean, c='black', alpha=0.6, s=30, edgecolors='none')
    
    # Set axis limits to be sensible for each dataset
    x_range = np.max(single_clean) - np.min(single_clean)
    y_range = np.max(masked_clean) - np.min(masked_clean)
    
    x_min = np.min(single_clean) - 0.05 * x_range
    x_max = np.max(single_clean) + 0.05 * x_range
    y_min = np.min(masked_clean) - 0.05 * y_range
    y_max = np.max(masked_clean) + 0.05 * y_range
    
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    
    # Labels and title
    ax.set_xlabel('Single-pass PPL (NLL)', fontsize=12)
    ax.set_ylabel('Masked PPL (NLL)', fontsize=12)
    ax.set_title(f'{MODEL_LABELS[model_name]}', fontsize=14, fontweight='bold', pad=15)
    
    # Clean styling - white background, no gridlines
    ax.set_facecolor('white')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    
    # Add correlation info as text
    pearson_r = data['pearson_r']
    spearman_r = data['spearman_r']
    
    ax.text(0.05, 0.95, f'Pearson r = {pearson_r:.3f}\nSpearman r = {spearman_r:.3f}', 
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

# Remove empty subplots
for idx in range(len(results), len(axes)):
    fig.delaxes(axes[idx])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig_s10_ppl_comparison_clean_50_families.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig(OUTPUT_DIR / "fig_s10_ppl_comparison_clean_50_families.pdf", bbox_inches='tight', facecolor='white')

print(f"  Saved: fig_s10_ppl_comparison_clean_50_families.png/.pdf", flush=True)

# Final summary
print(f"\n{'='*80}", flush=True)
print("PPL COMPARISON ACROSS 50 GH FAMILIES COMPLETE", flush=True)
print(f"{'='*80}", flush=True)

print(f"\nFinal memory usage: {get_memory_usage():.2f}GB", flush=True)
print(f"All results saved to: {OUTPUT_DIR}", flush=True)

print(f"\nSummary of correlations:", flush=True)
for model_name, data in results.items():
    print(f"  {MODEL_LABELS[model_name]}:", flush=True)
    print(f"    Pearson r = {data['pearson_r']:.3f} (p = {data['pearson_p']:.2e})", flush=True)
    print(f"    Spearman r = {data['spearman_r']:.3f} (p = {data['spearman_p']:.2e})", flush=True)
    print(f"    Speedup ratio = {data['single_pass_time']/data['masked_time']:.1f}x faster", flush=True)

print(f"\n{'='*80}", flush=True)
print("ANALYSIS COMPLETE - 50 GH FAMILIES PROCESSED!", flush=True)
print(f"{'='*80}", flush=True)
