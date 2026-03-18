#!/usr/bin/env python3
"""
Multiple Sequence Alignment Analysis
- Performs MSA on all sequences
- Calculates Shannon entropy at each position
- Identifies sites conserved in it1 but not in natural_proteins
- Creates visualizations
"""

import os
import sys
import subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from Bio import SeqIO, AlignIO
from Bio.Align import MultipleSeqAlignment
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# Set style
sns.set_style("ticks")
sns.set_context("paper", font_scale=1.0)
sns.set_palette("deep")
plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.size': 3,
    'ytick.major.size': 3,
})

def read_fasta_files(directory):
    """Read all FASTA files in the directory and return sequences with labels."""
    sequences = {}
    fasta_files = list(Path(directory).glob("*.fasta"))
    
    for fasta_file in fasta_files:
        file_label = fasta_file.stem
        for record in SeqIO.parse(fasta_file, "fasta"):
            # Create unique identifier
            seq_id = f"{file_label}_{record.id}"
            sequences[seq_id] = record
    
    return sequences

def perform_msa(sequences, method='mafft'):
    """Perform Multiple Sequence Alignment using MAFFT or MUSCLE."""
    # Write sequences to temporary file
    temp_input = Path("temp_input.fasta")
    temp_output = Path("temp_aligned.fasta")
    
    SeqIO.write(sequences.values(), temp_input, "fasta")
    
    try:
        if method == 'mafft':
            # Try MAFFT first
            cmd = ['mafft', '--auto', '--quiet', str(temp_input)]
            with open(temp_output, 'w') as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, check=True)
        elif method == 'muscle':
            # Try MUSCLE
            cmd = ['muscle', '-in', str(temp_input), '-out', str(temp_output), '-quiet']
            subprocess.run(cmd, check=True)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Read aligned sequences
        alignment = AlignIO.read(temp_output, "fasta")
        
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Fallback to BioPython's pairwise alignment (simple approach)
        print(f"Warning: {method} not found, using BioPython's simple alignment")
        alignment = simple_align(sequences)
    finally:
        # Clean up temp files
        if temp_input.exists():
            temp_input.unlink()
        if temp_output.exists():
            temp_output.unlink()
    
    return alignment

def simple_align(sequences):
    """Simple alignment using BioPython (for fallback)."""
    # This is a very basic approach - pad sequences to same length
    seq_list = list(sequences.values())
    max_len = max(len(seq.seq) for seq in seq_list)
    
    aligned_seqs = []
    for seq in seq_list:
        padded = str(seq.seq) + '-' * (max_len - len(seq.seq))
        aligned_seqs.append(SeqRecord(Seq(padded), id=seq.id, description=seq.description))
    
    return MultipleSeqAlignment(aligned_seqs)

def calculate_shannon_entropy(alignment, position):
    """Calculate Shannon entropy at a specific position in the alignment."""
    column = alignment[:, position]
    # Remove gaps
    column_no_gaps = [aa for aa in column if aa != '-']
    
    if len(column_no_gaps) == 0:
        return 0.0
    
    # Count amino acids
    counts = Counter(column_no_gaps)
    total = len(column_no_gaps)
    
    # Calculate Shannon entropy
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * np.log2(p)
    
    return entropy

def calculate_all_entropies(alignment):
    """Calculate Shannon entropy for all positions in the alignment."""
    length = alignment.get_alignment_length()
    entropies = []
    
    for pos in range(length):
        entropy = calculate_shannon_entropy(alignment, pos)
        entropies.append(entropy)
    
    return np.array(entropies)

def get_conservation_score(column):
    """Calculate conservation score (1 - normalized entropy)."""
    column_no_gaps = [aa for aa in column if aa != '-']
    
    if len(column_no_gaps) == 0:
        return 0.0
    
    counts = Counter(column_no_gaps)
    total = len(column_no_gaps)
    
    # Most common amino acid frequency
    if counts:
        max_freq = max(counts.values()) / total
        return max_freq
    return 0.0

def identify_conserved_sites(alignment_it1, alignment_natural):
    """Identify sites conserved in it1 but not in natural_proteins."""
    length = min(alignment_it1.get_alignment_length(), 
                 alignment_natural.get_alignment_length())
    
    conserved_it1_not_natural = []
    
    for pos in range(length):
        col_it1 = alignment_it1[:, pos]
        col_natural = alignment_natural[:, pos]
        
        # Calculate conservation scores
        cons_it1 = get_conservation_score(col_it1)
        cons_natural = get_conservation_score(col_natural)
        
        # Site is conserved in it1 if >80% identical
        # Site is NOT conserved in natural if <60% identical
        if cons_it1 > 0.8 and cons_natural < 0.6:
            conserved_it1_not_natural.append({
                'position': pos + 1,  # 1-indexed
                'it1_conservation': cons_it1,
                'natural_conservation': cons_natural,
                'it1_column': col_it1,
                'natural_column': col_natural
            })
    
    return conserved_it1_not_natural

def plot_entropy(entropies, output_file='shannon_entropy.png'):
    """Plot Shannon entropy at each position."""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    positions = np.arange(1, len(entropies) + 1)
    ax.plot(positions, entropies, linewidth=1.5, color='steelblue', alpha=0.7)
    ax.fill_between(positions, entropies, alpha=0.3, color='steelblue')
    
    ax.set_xlabel('Position in Alignment', fontsize=12, fontweight='bold')
    ax.set_ylabel('Shannon Entropy (bits)', fontsize=12, fontweight='bold')
    ax.set_title('Shannon Entropy at Each Position in MSA', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add horizontal line at max entropy (log2(20) ≈ 4.32 for 20 amino acids)
    max_entropy = np.log2(20)
    ax.axhline(y=max_entropy, color='red', linestyle='--', alpha=0.5, 
               label=f'Max Entropy (log2(20) = {max_entropy:.2f})')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    print(f"Saved entropy plot to {output_file}")
    plt.close()

def plot_conservation_comparison(alignment_it1, alignment_natural, 
                                conserved_sites, output_file='conservation_comparison.png'):
    """Plot comparison of conservation between it1 and natural_proteins."""
    length = min(alignment_it1.get_alignment_length(), 
                 alignment_natural.get_alignment_length())
    
    positions = np.arange(1, length + 1)
    it1_conservation = []
    natural_conservation = []
    
    for pos in range(length):
        col_it1 = alignment_it1[:, pos]
        col_natural = alignment_natural[:, pos]
        it1_conservation.append(get_conservation_score(col_it1))
        natural_conservation.append(get_conservation_score(col_natural))
    
    it1_conservation = np.array(it1_conservation)
    natural_conservation = np.array(natural_conservation)
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), height_ratios=[1, 1, 0.5])
    
    # Plot 1: Conservation scores
    ax1 = axes[0]
    ax1.plot(positions, it1_conservation, linewidth=1.5, label='it1 set', 
             color='#2E86AB', alpha=0.8)
    ax1.plot(positions, natural_conservation, linewidth=1.5, label='natural_proteins set', 
             color='#A23B72', alpha=0.8)
    ax1.fill_between(positions, it1_conservation, alpha=0.3, color='#2E86AB')
    ax1.fill_between(positions, natural_conservation, alpha=0.3, color='#A23B72')
    ax1.set_ylabel('Conservation Score\n(Max Frequency)', fontsize=11, fontweight='bold')
    ax1.set_title('Conservation Comparison: it1 vs natural_proteins', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.05)
    
    # Plot 2: Difference (it1 - natural)
    ax2 = axes[1]
    difference = it1_conservation - natural_conservation
    colors = ['green' if d > 0.2 else 'red' if d < -0.2 else 'gray' for d in difference]
    ax2.bar(positions, difference, color=colors, alpha=0.6, width=1.0)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax2.axhline(y=0.2, color='green', linestyle='--', alpha=0.5, label='High it1 conservation')
    ax2.set_ylabel('Conservation Difference\n(it1 - natural)', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Position in Alignment', fontsize=11, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Highlight conserved sites in it1 but not natural
    ax3 = axes[2]
    highlight_positions = [site['position'] for site in conserved_sites]
    highlight_values = [1] * len(highlight_positions)
    
    if highlight_positions:
        ax3.bar(highlight_positions, highlight_values, color='orange', 
                alpha=0.7, width=1.0, label='Conserved in it1, not in natural')
        ax3.set_ylabel('Special Sites', fontsize=10, fontweight='bold')
        ax3.set_xlabel('Position in Alignment', fontsize=11, fontweight='bold')
        ax3.set_ylim(0, 1.2)
        ax3.set_yticks([0, 1])
        ax3.set_yticklabels(['', 'Yes'])
        ax3.legend(loc='upper right', fontsize=9)
    else:
        ax3.text(0.5, 0.5, 'No sites found that are conserved in it1 but not in natural_proteins',
                ha='center', va='center', transform=ax3.transAxes, fontsize=11)
        ax3.set_ylabel('Special Sites', fontsize=10, fontweight='bold')
        ax3.set_xlabel('Position in Alignment', fontsize=11, fontweight='bold')
    
    ax3.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    print(f"Saved conservation comparison plot to {output_file}")
    plt.close()

def extract_subset_from_alignment(alignment, sequence_ids):
    """Extract a subset of sequences from an alignment by matching IDs."""
    subset_records = []
    seen_ids = set()  # Track which IDs we've already added to avoid duplicates
    # Create a set of normalized IDs for faster lookup
    normalized_ids = {seq_id.lower() for seq_id in sequence_ids}
    
    for record in alignment:
        record_id_lower = record.id.lower()
        # Skip if we've already added this ID
        if record.id in seen_ids:
            continue
        # Check if the record ID matches any of the sequence IDs
        # Try exact match first, then partial match
        if record_id_lower in normalized_ids:
            subset_records.append(record)
            seen_ids.add(record.id)
        else:
            # Try partial match (in case IDs have prefixes/suffixes)
            for seq_id in normalized_ids:
                if seq_id in record_id_lower or record_id_lower in seq_id:
                    subset_records.append(record)
                    seen_ids.add(record.id)
                    break
    return MultipleSeqAlignment(subset_records)

def plot_entropy_comparison(alignment_all, it1_ids, natural_ids, output_file='entropy_comparison.png'):
    """Compare Shannon entropy between it1 and natural_proteins sets from combined alignment."""
    # Extract subsets from the combined alignment
    alignment_it1 = extract_subset_from_alignment(alignment_all, it1_ids)
    alignment_natural = extract_subset_from_alignment(alignment_all, natural_ids)
    
    # Calculate entropies for both sets at the same positions
    length = alignment_all.get_alignment_length()
    entropies_it1 = []
    entropies_natural = []
    
    for pos in range(length):
        # Extract columns for this position from each subset
        col_it1 = alignment_it1[:, pos]
        col_natural = alignment_natural[:, pos]
        
        # Calculate entropy for each set
        entropy_it1 = calculate_shannon_entropy(alignment_it1, pos)
        entropy_natural = calculate_shannon_entropy(alignment_natural, pos)
        
        entropies_it1.append(entropy_it1)
        entropies_natural.append(entropy_natural)
    
    entropies_it1 = np.array(entropies_it1)
    entropies_natural = np.array(entropies_natural)
    
    positions = np.arange(1, length + 1)
    entropy_diff = entropies_it1 - entropies_natural
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), height_ratios=[1, 1, 0.6])
    
    # Plot 1: Entropy comparison
    ax1 = axes[0]
    ax1.plot(positions, entropies_it1, linewidth=1.5, label='it1 set', 
             color='#2E86AB', alpha=0.8)
    ax1.plot(positions, entropies_natural, linewidth=1.5, label='natural_proteins set', 
             color='#A23B72', alpha=0.8)
    ax1.fill_between(positions, entropies_it1, alpha=0.3, color='#2E86AB')
    ax1.fill_between(positions, entropies_natural, alpha=0.3, color='#A23B72')
    ax1.set_ylabel('Shannon Entropy (bits)', fontsize=11, fontweight='bold')
    ax1.set_title('Shannon Entropy Comparison: it1 vs natural_proteins', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Add max entropy line
    max_entropy = np.log2(20)
    ax1.axhline(y=max_entropy, color='red', linestyle='--', alpha=0.3, linewidth=0.8)
    
    # Plot 2: Entropy difference
    ax2 = axes[1]
    colors = ['green' if d < -0.2 else 'red' if d > 0.2 else 'gray' for d in entropy_diff]
    ax2.bar(positions, entropy_diff, color=colors, alpha=0.6, width=1.0)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax2.axhline(y=0.2, color='red', linestyle='--', alpha=0.5, linewidth=0.8, label='Higher in it1')
    ax2.axhline(y=-0.2, color='green', linestyle='--', alpha=0.5, linewidth=0.8, label='Higher in natural')
    ax2.set_ylabel('Entropy Difference\n(it1 - natural)', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Position in Alignment', fontsize=11, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add text explaining colors
    ax2.text(0.02, 0.98, 'Green: Lower entropy in it1 (more conserved)\nRed: Higher entropy in it1 (more variable)', 
             transform=ax2.transAxes, fontsize=9, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot 3: Statistics
    ax3 = axes[2]
    ax3.axis('off')
    
    # Calculate statistics
    mean_it1 = np.mean(entropies_it1)
    mean_natural = np.mean(entropies_natural)
    mean_diff = np.mean(entropy_diff)
    std_diff = np.std(entropy_diff)
    
    # Count positions with significant differences
    sig_higher_it1 = np.sum(entropy_diff > 0.2)
    sig_lower_it1 = np.sum(entropy_diff < -0.2)
    
    stats_text = f"""
    Entropy Statistics:
    • Mean entropy (it1): {mean_it1:.3f} bits
    • Mean entropy (natural): {mean_natural:.3f} bits
    • Mean difference (it1 - natural): {mean_diff:.3f} bits
    • Std deviation of difference: {std_diff:.3f} bits
    • Positions with entropy >0.2 bits higher in it1: {sig_higher_it1}
    • Positions with entropy >0.2 bits lower in it1: {sig_lower_it1}
    """
    
    ax3.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
             verticalalignment='center', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    print(f"Saved entropy comparison plot to {output_file}")
    plt.close()
    
    # Print statistics
    print(f"\nEntropy Comparison Statistics:")
    print(f"  Mean entropy (it1): {mean_it1:.3f} bits")
    print(f"  Mean entropy (natural): {mean_natural:.3f} bits")
    print(f"  Mean difference: {mean_diff:.3f} bits")
    print(f"  Positions with entropy >0.2 bits higher in it1: {sig_higher_it1}")
    print(f"  Positions with entropy >0.2 bits lower in it1: {sig_lower_it1}")

def calculate_pairwise_identity(seq1, seq2):
    """Calculate pairwise sequence identity between two aligned sequences."""
    matches = 0
    total = 0
    
    for aa1, aa2 in zip(seq1, seq2):
        # Skip if both are gaps
        if aa1 == '-' and aa2 == '-':
            continue
        total += 1
        if aa1 == aa2 and aa1 != '-':
            matches += 1
    
    if total == 0:
        return 0.0
    
    return matches / total

def plot_pairwise_identity_heatmap(alignment, template_ids, natural_ids, it1_ids, 
                                     output_file='pairwise_identity_heatmap.png'):
    """Create a heatmap of pairwise sequence identity."""
    # Create ordered list: template first, then natural, then it1
    # Use a set to track which IDs we've already added to avoid duplicates
    seen_ids = set()
    ordered_ids = []
    ordered_labels = []
    
    # Add template sequences first
    for record in alignment:
        if any(tid.lower() in record.id.lower() for tid in template_ids):
            if record.id not in seen_ids:
                ordered_ids.append(record.id)
                seen_ids.add(record.id)
                # Create short label
                label = record.id
                if len(label) > 30:
                    label = label[:27] + "..."
                ordered_labels.append(label)
    
    # Add natural_proteins sequences
    for record in alignment:
        if any(nid.lower() in record.id.lower() for nid in natural_ids):
            if record.id not in seen_ids:
                ordered_ids.append(record.id)
                seen_ids.add(record.id)
                label = record.id
                if len(label) > 30:
                    label = label[:27] + "..."
                ordered_labels.append(label)
    
    # Add it1 sequences
    for record in alignment:
        if any(iid.lower() in record.id.lower() for iid in it1_ids):
            if record.id not in seen_ids:
                ordered_ids.append(record.id)
                seen_ids.add(record.id)
                label = record.id
                if len(label) > 30:
                    label = label[:27] + "..."
                ordered_labels.append(label)
    
    # Create a dictionary to map IDs to indices in alignment
    # Use first occurrence of each ID to handle duplicates
    id_to_index = {}
    for i, record in enumerate(alignment):
        if record.id not in id_to_index:
            id_to_index[record.id] = i
    
    # Calculate pairwise identity matrix
    n = len(ordered_ids)
    identity_matrix = np.zeros((n, n))
    
    for i, id1 in enumerate(ordered_ids):
        for j, id2 in enumerate(ordered_ids):
            if i == j:
                identity_matrix[i, j] = 1.0
            else:
                idx1 = id_to_index.get(id1)
                idx2 = id_to_index.get(id2)
                if idx1 is not None and idx2 is not None:
                    seq1 = str(alignment[idx1].seq)
                    seq2 = str(alignment[idx2].seq)
                    identity_matrix[i, j] = calculate_pairwise_identity(seq1, seq2)
    
    # Create the heatmap
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Create custom colormap
    cmap = plt.cm.viridis
    
    # Plot heatmap
    im = ax.imshow(identity_matrix, cmap=cmap, aspect='auto', vmin=0, vmax=1)
    
    # Set ticks and labels
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(ordered_labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(ordered_labels, fontsize=8)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Sequence Identity', fontsize=11, fontweight='bold')
    
    # Add text annotations for values (only for off-diagonal, and only if space allows)
    # Only show text for smaller matrices or use smaller font
    if n <= 15:
        for i in range(n):
            for j in range(n):
                if i != j:  # Skip diagonal (always 1.0)
                    text_color = 'white' if identity_matrix[i, j] < 0.5 else 'black'
                    text = f'{identity_matrix[i, j]:.2f}'
                    ax.text(j, i, text, ha="center", va="center", 
                           color=text_color, fontsize=7)
                else:
                    # Show "1.00" on diagonal in smaller font
                    ax.text(j, i, '1.00', ha="center", va="center", 
                           color='white', fontsize=6, alpha=0.7)
    
    # Add divider lines
    # Find where template ends
    template_end = len([id for id in ordered_ids if any(tid.lower() in id.lower() for tid in template_ids)])
    natural_end = template_end + len([id for id in ordered_ids if any(nid.lower() in id.lower() for nid in natural_ids)])
    
    # Draw vertical lines
    if template_end > 0:
        ax.axvline(x=template_end - 0.5, color='white', linewidth=2, linestyle='--')
    if natural_end > template_end:
        ax.axvline(x=natural_end - 0.5, color='white', linewidth=2, linestyle='--')
    
    # Draw horizontal lines
    if template_end > 0:
        ax.axhline(y=template_end - 0.5, color='white', linewidth=2, linestyle='--')
    if natural_end > template_end:
        ax.axhline(y=natural_end - 0.5, color='white', linewidth=2, linestyle='--')
    
    # Add labels for sections (above x-axis)
    label_y = n + 0.5
    if template_end > 0:
        ax.text(template_end / 2 - 0.5, label_y, 'Template', ha='center', va='bottom', 
               fontsize=10, fontweight='bold', color='black',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    if natural_end > template_end:
        natural_mid = (template_end + natural_end) / 2 - 0.5
        ax.text(natural_mid, label_y, 'Natural', ha='center', va='bottom', 
               fontsize=10, fontweight='bold', color='black',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    if n > natural_end:
        it1_mid = (natural_end + n) / 2 - 0.5
        ax.text(it1_mid, label_y, 'it1', ha='center', va='bottom', 
               fontsize=10, fontweight='bold', color='black',
               bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    
    # Also add labels on the left side (y-axis)
    label_x = -0.5
    if template_end > 0:
        ax.text(label_x, template_end / 2 - 0.5, 'Template', ha='right', va='center', 
               fontsize=10, fontweight='bold', color='black', rotation=90,
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    if natural_end > template_end:
        natural_mid_y = (template_end + natural_end) / 2 - 0.5
        ax.text(label_x, natural_mid_y, 'Natural', ha='right', va='center', 
               fontsize=10, fontweight='bold', color='black', rotation=90,
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    if n > natural_end:
        it1_mid_y = (natural_end + n) / 2 - 0.5
        ax.text(label_x, it1_mid_y, 'it1', ha='right', va='center', 
               fontsize=10, fontweight='bold', color='black', rotation=90,
               bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    
    ax.set_title('Pairwise Sequence Identity Heatmap', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    print(f"Saved pairwise identity heatmap to {output_file}")
    plt.close()
    
    # Print summary statistics
    print(f"\nPairwise Identity Statistics:")
    print(f"  Total sequences: {n}")
    print(f"  Template sequences: {template_end}")
    print(f"  Natural sequences: {natural_end - template_end}")
    print(f"  it1 sequences: {n - natural_end}")
    print(f"  Mean pairwise identity: {np.mean(identity_matrix[np.triu_indices(n, k=1)]):.3f}")
    print(f"  Min pairwise identity: {np.min(identity_matrix[np.triu_indices(n, k=1)]):.3f}")
    print(f"  Max pairwise identity: {np.max(identity_matrix[np.triu_indices(n, k=1)]):.3f}")

def plot_pairwise_identity_kde(alignment, natural_ids, it1_ids, 
                                  output_file='pairwise_identity_kde.png'):
    """Create KDE plot of pairwise sequence identities within it1 and natural_proteins pools."""
    # Extract subsets from the alignment
    alignment_natural = extract_subset_from_alignment(alignment, natural_ids)
    alignment_it1 = extract_subset_from_alignment(alignment, it1_ids)
    
    # Calculate pairwise identities within natural_proteins pool
    natural_identities = []
    n_natural = len(alignment_natural)
    for i in range(n_natural):
        for j in range(i + 1, n_natural):
            seq1 = str(alignment_natural[i].seq)
            seq2 = str(alignment_natural[j].seq)
            identity = calculate_pairwise_identity(seq1, seq2)
            natural_identities.append(identity)
    
    # Calculate pairwise identities within it1 pool
    it1_identities = []
    n_it1 = len(alignment_it1)
    for i in range(n_it1):
        for j in range(i + 1, n_it1):
            seq1 = str(alignment_it1[i].seq)
            seq2 = str(alignment_it1[j].seq)
            identity = calculate_pairwise_identity(seq1, seq2)
            it1_identities.append(identity)
    
    natural_identities = np.array(natural_identities)
    it1_identities = np.array(it1_identities)
    
    # Create the plot with white background (use default style to avoid grid)
    with plt.style.context('default'):
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
        ax.set_facecolor('white')
        
        # Plot KDE for natural_proteins (red, shaded)
        sns.kdeplot(data=natural_identities, ax=ax, color='red', 
                    label=f'Natural proteins (n={len(natural_identities)})', 
                    fill=True, alpha=0.5, linewidth=2)
        
        # Plot KDE for it1 (blue, shaded)
        sns.kdeplot(data=it1_identities, ax=ax, color='blue', 
                    label=f'it1 (n={len(it1_identities)})', 
                    fill=True, alpha=0.5, linewidth=2)
        
        # Calculate means for statistics (but don't plot lines)
        mean_natural = np.mean(natural_identities)
        mean_it1 = np.mean(it1_identities)
        
        ax.set_xlabel('Pairwise Sequence Identity', fontsize=12, fontweight='bold')
        ax.set_ylabel('Density', fontsize=12, fontweight='bold')
        ax.set_title('Distribution of Pairwise Sequence Identities\nWithin Natural Proteins and it1 Pools', 
                     fontsize=13, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.set_xlim(0, 1)
        
        # Remove grid and spines for cleaner look
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_file, bbox_inches='tight', dpi=300, facecolor='white')
        plt.close()
    
    print(f"Saved pairwise identity KDE plot to {output_file}")
    
    # Print statistics
    print(f"\nPairwise Identity KDE Statistics:")
    print(f"  Natural proteins:")
    print(f"    Count: {len(natural_identities)}")
    print(f"    Mean: {mean_natural:.3f}")
    print(f"    Std: {np.std(natural_identities):.3f}")
    print(f"    Min: {np.min(natural_identities):.3f}")
    print(f"    Max: {np.max(natural_identities):.3f}")
    print(f"  it1:")
    print(f"    Count: {len(it1_identities)}")
    print(f"    Mean: {mean_it1:.3f}")
    print(f"    Std: {np.std(it1_identities):.3f}")
    print(f"    Min: {np.min(it1_identities):.3f}")
    print(f"    Max: {np.max(it1_identities):.3f}")

def main():
    input_dir = Path('data/figure5/5k')
    output_dir = Path('results/figure5/5k')
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Reading FASTA files...")
    all_sequences = read_fasta_files(input_dir)
    print(f"Found {len(all_sequences)} sequences")
    
    # Separate sequences by type
    it1_sequences = {k: v for k, v in all_sequences.items() 
                     if 'it1' in k.lower()}
    natural_sequences = {k: v for k, v in all_sequences.items() 
                         if 'natural' in k.lower()}
    template_sequences = {k: v for k, v in all_sequences.items() 
                          if 'template' in k.lower() or 'srired' in k.lower()}
    
    print(f"  - it1 sequences: {len(it1_sequences)}")
    print(f"  - natural_proteins sequences: {len(natural_sequences)}")
    print(f"  - template sequences: {len(template_sequences)}")
    
    # Perform MSA on all sequences
    print("\nPerforming MSA on all sequences...")
    try:
        alignment_all = perform_msa(all_sequences, method='mafft')
    except:
        try:
            alignment_all = perform_msa(all_sequences, method='muscle')
        except:
            print("Using simple alignment method")
            alignment_all = perform_msa(all_sequences, method='simple')
    
    print(f"Alignment length: {alignment_all.get_alignment_length()}")
    print(f"Number of sequences: {len(alignment_all)}")
    
    # Save alignment
    msa_output = output_dir / "msa_all_sequences.fasta"
    AlignIO.write(alignment_all, str(msa_output), "fasta")
    print(f"Saved full alignment to {msa_output}")
    
    # Calculate Shannon entropy
    print("\nCalculating Shannon entropy...")
    entropies = calculate_all_entropies(alignment_all)
    print(f"Mean entropy: {np.mean(entropies):.3f}")
    print(f"Min entropy: {np.min(entropies):.3f} (most conserved)")
    print(f"Max entropy: {np.max(entropies):.3f} (most variable)")
    
    # Plot entropy
    plot_entropy(entropies, str(output_dir / 'shannon_entropy.png'))
    
    # Compare Shannon entropy between sets using the combined alignment
    print("\nComparing Shannon entropy between it1 and natural_proteins sets...")
    # Use original record IDs (not dictionary keys)
    it1_ids = [record.id for record in it1_sequences.values()]
    natural_ids = [record.id for record in natural_sequences.values()]
    template_ids = [record.id for record in template_sequences.values()]
    print(f"  it1 IDs: {it1_ids}")
    print(f"  natural IDs: {natural_ids}")
    print(f"  template IDs: {template_ids}")
    plot_entropy_comparison(alignment_all, it1_ids, natural_ids, str(output_dir / 'entropy_comparison.png'))
    
    # Create pairwise identity heatmap
    print("\nCreating pairwise identity heatmap...")
    plot_pairwise_identity_heatmap(
        alignment_all,
        template_ids,
        natural_ids,
        it1_ids,
        str(output_dir / 'pairwise_identity_heatmap.png'),
    )
    
    # Create KDE plot of pairwise identities within pools
    print("\nCreating pairwise identity KDE plot...")
    plot_pairwise_identity_kde(
        alignment_all,
        natural_ids,
        it1_ids,
        str(output_dir / 'pairwise_identity_kde.png'),
    )
    
    # Perform separate MSAs for it1 and natural for conservation comparison
    print("\nPerforming separate MSAs for conservation comparison...")
    try:
        alignment_it1 = perform_msa(it1_sequences, method='mafft')
    except:
        try:
            alignment_it1 = perform_msa(it1_sequences, method='muscle')
        except:
            alignment_it1 = perform_msa(it1_sequences, method='simple')
    
    try:
        alignment_natural = perform_msa(natural_sequences, method='mafft')
    except:
        try:
            alignment_natural = perform_msa(natural_sequences, method='muscle')
        except:
            alignment_natural = perform_msa(natural_sequences, method='simple')
    
    # Identify conserved sites
    print("\nIdentifying sites conserved in it1 but not in natural_proteins...")
    conserved_sites = identify_conserved_sites(alignment_it1, alignment_natural)
    print(f"Found {len(conserved_sites)} sites conserved in it1 but not in natural_proteins")
    
    if conserved_sites:
        print("\nTop 10 sites:")
        for i, site in enumerate(conserved_sites[:10], 1):
            print(f"  Position {site['position']}: "
                  f"it1_cons={site['it1_conservation']:.3f}, "
                  f"natural_cons={site['natural_conservation']:.3f}")
    
    # Plot conservation comparison
    plot_conservation_comparison(alignment_it1, alignment_natural, 
                                conserved_sites, 'conservation_comparison.png')
    
    # Save conserved sites to file
    if conserved_sites:
        conserved_sites_path = output_dir / 'conserved_sites_it1_not_natural.txt'
        with open(conserved_sites_path, 'w') as f:
            f.write("Sites conserved in it1 but not in natural_proteins\n")
            f.write("=" * 60 + "\n\n")
            for site in conserved_sites:
                f.write(f"Position {site['position']}:\n")
                f.write(f"  it1 conservation: {site['it1_conservation']:.3f}\n")
                f.write(f"  natural conservation: {site['natural_conservation']:.3f}\n")
                f.write(f"  it1 column: {''.join(site['it1_column'])}\n")
                f.write(f"  natural column: {''.join(site['natural_column'])}\n\n")
        print(f"Saved conserved sites to {conserved_sites_path}")
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
