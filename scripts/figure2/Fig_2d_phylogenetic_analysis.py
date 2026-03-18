#!/usr/bin/env python3
"""
Phylogenetic Analysis Module
Generates phylogenetic trees and compares phylogenetic distances with embedding space distances
"""

import os
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Bio import SeqIO, AlignIO, Phylo
from Bio.Phylo.TreeConstruction import DistanceCalculator, DistanceTreeConstructor
from Bio.Phylo.Consensus import bootstrap_trees, get_support
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr
import warnings
from tqdm import tqdm
import pickle
import json
import sqlite3
import hashlib

warnings.filterwarnings('ignore')

# Set publication-quality plotting style
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 14

class EmbeddingCache:
    """Efficient caching system for ESM2 embeddings using SQLite."""
    
    def __init__(self, cache_dir="embeddings/esm2"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.db_path = os.path.join(cache_dir, "embeddings.db")
        self._init_database()
    
    def _init_database(self):
        """Initialize the SQLite database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    sequence_hash TEXT PRIMARY KEY,
                    sequence TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sequence_hash ON embeddings(sequence_hash)")
    
    def _hash_sequence(self, sequence):
        """Create a hash of the sequence for efficient lookup."""
        return hashlib.sha256(sequence.encode()).hexdigest()
    
    def get_embedding(self, sequence):
        """Get embedding from cache if it exists."""
        sequence_hash = self._hash_sequence(sequence)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT embedding FROM embeddings WHERE sequence_hash = ?",
                (sequence_hash,)
            )
            result = cursor.fetchone()
            
            if result:
                return pickle.loads(result[0])
            return None
    
    def store_embedding(self, sequence, embedding):
        """Store embedding in cache."""
        sequence_hash = self._hash_sequence(sequence)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO embeddings (sequence_hash, sequence, embedding) VALUES (?, ?, ?)",
                (sequence_hash, sequence, pickle.dumps(embedding))
            )
    
    def get_cached_embeddings(self, sequences):
        """Get cached embeddings for multiple sequences."""
        cached = {}
        missing = []
        
        for seq_id, sequence in sequences.items():
            embedding = self.get_embedding(sequence)
            if embedding is not None:
                cached[seq_id] = embedding
            else:
                missing.append((seq_id, sequence))
        
        return cached, missing

def create_output_directories(results_dir):
    """Create the output directory structure."""
    directories = [
        os.path.join(results_dir, 'figures'),
        os.path.join(results_dir, 'data'),
        os.path.join(results_dir, 'trees'),
        os.path.join(results_dir, 'reports')
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("Created output directory structure")

class PhylogeneticAnalyzer:
    """Analyzer for phylogenetic trees and embedding space comparisons."""
    
    def __init__(self, sequences, tree_file=None, embedding_file=None, results_dir="results/figure2/2d"):
        """Initialize the phylogenetic analyzer."""
        self.sequences = sequences
        self.tree_file = tree_file
        self.embedding_file = embedding_file
        self.results_dir = results_dir
        self.tree = None
        self.embeddings = None
        self.embedding_distances = None
        self.comparison_data = None
        self.correlation_metrics = None
        
        # Set random seed for reproducible sampling
        np.random.seed(42)
        
        # Initialize embedding cache
        self.embedding_cache = EmbeddingCache()
        
        # Create results directory structure
        create_output_directories(results_dir)
        
        # Store the common pairs to ensure consistency between distance calculations
        self.common_pairs = None
    
    def _generate_common_pairs(self, max_distances=10000):
        """Generate a common set of pairs for both phylogenetic and embedding distance calculations."""
        if self.common_pairs is not None:
            return self.common_pairs
            
        # Get sequence IDs (use embeddings if available, otherwise sequences)
        if self.embeddings:
            seq_ids = list(self.embeddings.keys())
        else:
            seq_ids = list(self.sequences.keys())
        
        # Calculate total possible pairs
        total_pairs = len(seq_ids) * (len(seq_ids) - 1) // 2
        
        if total_pairs > max_distances:
            print(f"Sampling {max_distances:,} random pairs from {total_pairs:,} total pairs")
            # Generate all possible pairs and sample randomly
            all_pairs = [(seq_ids[i], seq_ids[j]) 
                         for i in range(len(seq_ids)) 
                         for j in range(i+1, len(seq_ids))]
            sampled_pairs = np.random.choice(len(all_pairs), max_distances, replace=False)
            self.common_pairs = [all_pairs[i] for i in sampled_pairs]
        else:
            self.common_pairs = [(seq_ids[i], seq_ids[j]) 
                                for i in range(len(seq_ids)) 
                                for j in range(i+1, len(seq_ids))]
        
        print(f"Generated {len(self.common_pairs)} common pairs for distance calculations")
        return self.common_pairs
    
    def set_random_seed(self, seed):
        """Set random seed for reproducible sampling."""
        np.random.seed(seed)
        print(f"Random seed set to {seed} for reproducible sampling")
        # Reset common pairs so they'll be regenerated with new seed
        self.common_pairs = None
    
    def load_sequences(self):
        """Load sequences from FASTA file or use provided sequences."""
        print("Loading sequences...")
        
        if self.sequences:
            print(f"Using {len(self.sequences)} provided sequences")
            return self.sequences
        
        # If no sequences provided, try to load from file
        if hasattr(self, 'fasta_file') and self.fasta_file:
            for record in SeqIO.parse(self.fasta_file, 'fasta'):
                self.sequences[record.id] = str(record.seq)
            print(f"Loaded {len(self.sequences)} sequences from file")
        else:
            print("No sequences provided and no file specified")
            return None
        
        return self.sequences
    
    def create_alignment(self):
        """Create multiple sequence alignment using MAFFT."""
        print("Creating multiple sequence alignment using MAFFT...")
        
        import tempfile
        import subprocess
        
        # Create temporary files
        with tempfile.TemporaryDirectory() as temp_dir:
            input_file = os.path.join(temp_dir, "input.fasta")
            output_file = os.path.join(temp_dir, "aligned.fasta")
            
            # Write sequences to temporary file
            with open(input_file, 'w') as f:
                for seq_id, sequence in self.sequences.items():
                    f.write(f">{seq_id}\n{sequence}\n")
            
            # Run MAFFT alignment
            try:
                with open(output_file, 'w') as outfile:
                    subprocess.run([
                        "mafft", "--auto", input_file
                    ], check=True, stdout=outfile, stderr=subprocess.PIPE)
                
                # Load alignment
                self.alignment = AlignIO.read(output_file, 'fasta')
                print(f"MAFFT alignment created with {len(self.alignment)} sequences")
                
            except Exception as e:
                print(f"Warning: MAFFT alignment failed: {e}")
                print("Using simple alignment approach...")
                self._create_simple_alignment()
        
        return self.alignment
    
    def _create_simple_alignment(self):
        """Create a simple alignment by padding sequences."""
        print("Creating simple alignment by padding sequences...")
        
        # Find the longest sequence
        max_length = max(len(seq) for seq in self.sequences.values())
        
        # Pad all sequences to the same length
        aligned_sequences = []
        for seq_id, sequence in self.sequences.items():
            padded_seq = sequence + '-' * (max_length - len(sequence))
            aligned_sequences.append((seq_id, padded_seq))
        
        # Create alignment object
        from Bio.Align import MultipleSeqAlignment
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord
        
        alignment_records = []
        for seq_id, sequence in aligned_sequences:
            record = SeqRecord(Seq(sequence), id=seq_id, description="")
            alignment_records.append(record)
        
        self.alignment = MultipleSeqAlignment(alignment_records)
        print(f"Simple alignment created with {len(self.alignment)} sequences")
    
    def build_phylogenetic_tree(self):
        """Build phylogenetic tree using FastTree."""
        print("Building phylogenetic tree using FastTree...")
        
        if self.alignment is None:
            print("Error: No alignment available. Run create_alignment() first.")
            return None
        
        import tempfile
        import subprocess
        
        # Create temporary files
        with tempfile.TemporaryDirectory() as temp_dir:
            alignment_file = os.path.join(temp_dir, "alignment.fasta")
            tree_file = os.path.join(temp_dir, "tree.newick")
            
            # Write alignment to file
            AlignIO.write(self.alignment, alignment_file, "fasta")
            
            # Run FastTree
            try:
                subprocess.run([
                    "FastTree", "-out", tree_file, alignment_file
                ], check=True, capture_output=True)
                
                # Load tree
                self.tree = Phylo.read(tree_file, 'newick')
                print("FastTree phylogenetic tree built successfully")
                
            except Exception as e:
                print(f"Warning: FastTree failed: {e}")
                print("Falling back to BioPython tree construction...")
                self._build_tree_with_biopython()
        
        return self.tree
    
    def _build_tree_with_biopython(self):
        """Fallback tree construction using BioPython."""
        print("Building tree using BioPython UPGMA method...")
        
        # Calculate distance matrix
        calculator = DistanceCalculator('identity')
        dm = calculator.get_distance(self.alignment)
        self.distance_matrix = dm
        
        # Build tree using UPGMA method
        constructor = DistanceTreeConstructor()
        self.tree = constructor.upgma(dm)
        
        print("Phylogenetic tree built successfully")
        return self.tree
    
    def get_phylogenetic_distances(self):
        """Extract pairwise phylogenetic distances from the tree."""
        print("Extracting phylogenetic distances...")
        
        if self.tree is None:
            print("Error: No tree available. Run build_phylogenetic_tree() first.")
            return None
        
        # Get all leaf names
        leaf_names = [leaf.name for leaf in self.tree.get_terminals()]
        
        # Use common pairs if available, otherwise generate them
        if self.common_pairs is None:
            self._generate_common_pairs()
        
        # Map sequence IDs to leaf names for phylogenetic distance calculation
        # We need to find the intersection of sequence IDs and leaf names
        available_leaf_names = set(leaf_names)
        available_seq_ids = set(self.sequences.keys())
        
        # Find common identifiers
        common_ids = available_leaf_names.intersection(available_seq_ids)
        if not common_ids:
            print("Warning: No common identifiers between tree leaves and sequences")
            # Fall back to using all leaf names
            pairs_to_calculate = [(leaf_names[i], leaf_names[j]) 
                                for i in range(len(leaf_names)) 
                                for j in range(i+1, len(leaf_names))]
        else:
            # Use the common pairs that have both sequence and leaf representation
            pairs_to_calculate = []
            for seq1, seq2 in self.common_pairs:
                if seq1 in common_ids and seq2 in common_ids:
                    pairs_to_calculate.append((seq1, seq2))
            
            if len(pairs_to_calculate) == 0:
                print("Warning: No common pairs found between tree and sequences")
                # Fall back to using all leaf names
                pairs_to_calculate = [(leaf_names[i], leaf_names[j]) 
                                    for i in range(len(leaf_names)) 
                                    for j in range(i+1, len(leaf_names))]
        
        # Calculate pairwise distances with progress bar
        distances = {}
        
        with tqdm(total=len(pairs_to_calculate), desc="Extracting phylogenetic distances") as pbar:
            for name1, name2 in pairs_to_calculate:
                try:
                    distance = self.tree.distance(name1, name2)
                    distances[(name1, name2)] = distance
                    distances[(name2, name1)] = distance  # Symmetric
                except Exception as e:
                    print(f"Warning: Could not calculate distance between {name1} and {name2}: {e}")
                    distances[(name1, name2)] = np.nan
                    distances[(name2, name1)] = np.nan
                pbar.update(1)
        
        return distances
    
    def load_embeddings(self, embedding_file=None):
        """Load embeddings from cache or generate them."""
        print("Loading embeddings...")
        
        if embedding_file and os.path.exists(embedding_file):
            # Load pre-computed embeddings
            with open(embedding_file, 'rb') as f:
                self.embeddings = pickle.load(f)
            print(f"Loaded embeddings for {len(self.embeddings)} sequences")
        else:
            # Check cache first, then generate missing embeddings
            print("Checking embedding cache...")
            cached_embeddings, missing_sequences = self.embedding_cache.get_cached_embeddings(self.sequences)
            
            print(f"Found {len(cached_embeddings)} cached embeddings")
            if missing_sequences:
                print(f"Generating {len(missing_sequences)} new embeddings...")
                new_embeddings = self._generate_embeddings(missing_sequences)
                
                # Store new embeddings in cache
                for seq_id, embedding in new_embeddings.items():
                    self.embedding_cache.store_embedding(self.sequences[seq_id], embedding)
                
                # Combine cached and new embeddings
                self.embeddings = {**cached_embeddings, **new_embeddings}
            else:
                self.embeddings = cached_embeddings
        
        return self.embeddings
    
    def _generate_embeddings(self, sequences_to_generate):
        """Generate embeddings using plmclustv2 ESM2 strategy."""
        print("Generating embeddings using ESM2 model (plmclustv2 strategy)...")
        
        try:
            import torch
            import esm
        except ImportError:
            print("Warning: ESM2 not available. Using random embeddings for demonstration.")
            print("Please install: pip install fair-esm torch")
            return self._generate_random_embeddings(sequences_to_generate)
        
        # Check for MPS availability
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        print(f"Using device: {device}")
        
        # Use the same strategy as plmclustv2
        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        model.eval().to(device)
        batch_converter = alphabet.get_batch_converter()
        pad_idx = batch_converter.alphabet.padding_idx
        
        embeddings = {}
        
        print(f"Computing ESM2 embeddings for {len(sequences_to_generate)} sequences...")
        
        # Process in batches for efficiency
        batch_size = 4  # Adjust based on memory
        sequences_list = list(sequences_to_generate)
        
        for i in tqdm(range(0, len(sequences_list), batch_size), desc="Computing embeddings"):
            batch_sequences = sequences_list[i:i+batch_size]
            
            try:
                # Prepare batch
                batch = [(seq_id, sequence) for seq_id, sequence in batch_sequences]
                labels, strs, tokens = batch_converter(batch)
                tokens = tokens.to(device)
                
                with torch.no_grad():
                    # Get representations
                    out = model(tokens, repr_layers=[33], return_contacts=False)
                    
                    # Extract embeddings (mean pooling over sequence length)
                    reps = out['representations'][33]
                    for j, (seq_id, sequence) in enumerate(batch_sequences):
                        emb = reps[j, 1:len(sequence)+1].mean(0)  # Skip CLS token, mean over sequence
                        embeddings[seq_id] = emb.cpu().numpy()
                
                # Memory cleanup
                del out, reps, tokens
                if device == 'mps':
                    torch.mps.empty_cache()
                
            except Exception as e:
                print(f"Warning: Failed to generate embeddings for batch starting with {batch_sequences[0][0]}: {e}")
                # Fallback to random embeddings for failed sequences
                for seq_id, sequence in batch_sequences:
                    embeddings[seq_id] = np.random.randn(1280)  # ESM2 embedding dimension
        
        print(f"Generated embeddings for {len(embeddings)} sequences")
        return embeddings
    
    def _generate_random_embeddings(self, sequences_to_generate):
        """Generate random embeddings as fallback."""
        print("Warning: Using random embeddings for demonstration")
        print("Please implement the actual plmclustv2 embedding strategy")
        
        embeddings = {}
        for seq_id, sequence in sequences_to_generate:
            # Generate random embedding (replace with actual plmclustv2 embedding)
            embedding = np.random.randn(1280)  # ESM2 embedding dimension
            embeddings[seq_id] = embedding
        
        return embeddings
    
    def calculate_embedding_distances(self):
        """Calculate distances in embedding space using cosine similarity, L2 norm, and Euclidean distance."""
        print("Calculating embedding space distances...")
        
        if self.embeddings is None:
            print("Error: No embeddings available. Run load_embeddings() first.")
            return None
        
        # Use common pairs if available, otherwise generate them
        if self.common_pairs is None:
            self._generate_common_pairs()
        
        # Filter common pairs to only include those with embeddings
        available_seq_ids = set(self.embeddings.keys())
        pairs_to_calculate = []
        for seq1, seq2 in self.common_pairs:
            if seq1 in available_seq_ids and seq2 in available_seq_ids:
                pairs_to_calculate.append((seq1, seq2))
        
        if len(pairs_to_calculate) == 0:
            print("Warning: No common pairs found between common pairs and embeddings")
            # Fall back to using all available embedding pairs
            seq_ids = list(self.embeddings.keys())
            total_pairs = len(seq_ids) * (len(seq_ids) - 1) // 2
            max_distances = 10000
            if total_pairs > max_distances:
                print(f"Sampling {max_distances:,} random pairs from {total_pairs:,} total pairs")
                all_pairs = [(seq_ids[i], seq_ids[j]) 
                             for i in range(len(seq_ids)) 
                             for j in range(i+1, len(seq_ids))]
                sampled_pairs = np.random.choice(len(all_pairs), max_distances, replace=False)
                pairs_to_calculate = [all_pairs[i] for i in sampled_pairs]
            else:
                pairs_to_calculate = [(seq_ids[i], seq_ids[j]) 
                                    for i in range(len(seq_ids)) 
                                    for j in range(i+1, len(seq_ids))]
        
        # Calculate multiple distance metrics
        cosine_distances = {}
        l2_norm_distances = {}
        euclidean_distances = {}
        euclidean_l2norm_distances = {}
        
        with tqdm(total=len(pairs_to_calculate), desc="Calculating embedding distances") as pbar:
            for seq_id1, seq_id2 in pairs_to_calculate:
                emb1 = self.embeddings[seq_id1]
                emb2 = self.embeddings[seq_id2]
                
                # Cosine similarity
                cosine_sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
                cosine_dist = 1 - cosine_sim  # Convert to distance
                cosine_distances[(seq_id1, seq_id2)] = cosine_dist
                cosine_distances[(seq_id2, seq_id1)] = cosine_dist
                
                # Cosine distance on L2-normalized embeddings
                emb1_norm = emb1 / np.linalg.norm(emb1)
                emb2_norm = emb2 / np.linalg.norm(emb2)
                l2_norm = 1 - np.dot(emb1_norm, emb2_norm)  # Cosine distance on normalized vectors
                l2_norm_distances[(seq_id1, seq_id2)] = l2_norm
                l2_norm_distances[(seq_id2, seq_id1)] = l2_norm
                
                # Euclidean distance
                euclidean_dist = np.linalg.norm(emb1 - emb2)
                euclidean_distances[(seq_id1, seq_id2)] = euclidean_dist
                euclidean_distances[(seq_id2, seq_id1)] = euclidean_dist
                
                # Euclidean distance with L2 normalized vectors (reuse already normalized vectors)
                euclidean_l2norm_dist = np.linalg.norm(emb1_norm - emb2_norm)
                euclidean_l2norm_distances[(seq_id1, seq_id2)] = euclidean_l2norm_dist
                euclidean_l2norm_distances[(seq_id2, seq_id1)] = euclidean_l2norm_dist
                
                pbar.update(1)
        
        self.embedding_distances = {
            'cosine': cosine_distances,
            'l2_norm': l2_norm_distances,
            'euclidean': euclidean_distances,
            'euclidean_l2norm': euclidean_l2norm_distances
        }
        
        return self.embedding_distances
    
    def compare_distances(self):
        """Compare phylogenetic distances with embedding distances."""
        print("Comparing phylogenetic and embedding distances...")
        
        # Get phylogenetic distances
        phylo_distances = self.get_phylogenetic_distances()
        if phylo_distances is None:
            return None
        
        # Get embedding distances
        if self.embedding_distances is None:
            self.calculate_embedding_distances()
        
        # Get the set of pairs that exist in both distance matrices
        phylo_pairs = set(phylo_distances.keys())
        embedding_pairs = set(self.embedding_distances['cosine'].keys())
        common_pairs = phylo_pairs.intersection(embedding_pairs)
        
        print(f"Found {len(common_pairs)} common pairs for comparison")
        
        # Prepare data for comparison
        comparison_data = []
        
        for (seq1, seq2) in common_pairs:
            if seq1 < seq2:  # Avoid duplicates
                phylo_dist = phylo_distances[(seq1, seq2)]
                cosine_dist = self.embedding_distances['cosine'].get((seq1, seq2), np.nan)
                l2_norm = self.embedding_distances['l2_norm'].get((seq1, seq2), np.nan)
                euclidean_dist = self.embedding_distances['euclidean'].get((seq1, seq2), np.nan)
                euclidean_l2norm_dist = self.embedding_distances['euclidean_l2norm'].get((seq1, seq2), np.nan)
                
                comparison_data.append({
                    'seq1': seq1,
                    'seq2': seq2,
                    'phylogenetic_distance': phylo_dist,
                    'cosine_distance': cosine_dist,
                    'l2_norm': l2_norm,
                    'euclidean_distance': euclidean_dist,
                    'euclidean_l2norm_distance': euclidean_l2norm_dist
                })
        
        self.comparison_data = pd.DataFrame(comparison_data)
        return self.comparison_data
    
    def calculate_correlation_metrics(self):
        """Calculate comprehensive correlation metrics between phylogenetic and embedding distances."""
        if not hasattr(self, 'comparison_data') or self.comparison_data.empty:
            return None
        
        # Find common indices for pairwise comparisons
        common_phylo_cosine = self.comparison_data[['phylogenetic_distance', 'cosine_distance']].dropna()
        common_phylo_l2norm = self.comparison_data[['phylogenetic_distance', 'l2_norm']].dropna()
        common_phylo_euclidean = self.comparison_data[['phylogenetic_distance', 'euclidean_distance']].dropna()
        common_phylo_euclidean_l2norm = self.comparison_data[['phylogenetic_distance', 'euclidean_l2norm_distance']].dropna()
        
        metrics = {}
        
        # Helper function to calculate correlations
        def calc_correlations(phylo_vals, metric_vals, metric_name):
            if len(phylo_vals) > 1:
                pearson_r, pearson_p = pearsonr(phylo_vals, metric_vals)
                spearman_r, spearman_p = spearmanr(phylo_vals, metric_vals)
                
                return {
                    'pearson_r': pearson_r,
                    'pearson_r_squared': pearson_r ** 2,
                    'pearson_p_value': pearson_p,
                    'spearman_r': spearman_r,
                    'spearman_p_value': spearman_p,
                    'n_pairs': len(phylo_vals)
                }
            else:
                return {
                    'pearson_r': np.nan,
                    'pearson_r_squared': np.nan,
                    'pearson_p_value': np.nan,
                    'spearman_r': np.nan,
                    'spearman_p_value': np.nan,
                    'n_pairs': len(phylo_vals)
                }
        
        # Phylogenetic vs Cosine Distance correlations
        metrics['phylo_vs_cosine'] = calc_correlations(
            common_phylo_cosine['phylogenetic_distance'], 
            common_phylo_cosine['cosine_distance'],
            'cosine'
        )
        
        # Phylogenetic vs L2 Norm correlations
        metrics['phylo_vs_l2_norm'] = calc_correlations(
            common_phylo_l2norm['phylogenetic_distance'],
            common_phylo_l2norm['l2_norm'],
            'l2_norm'
        )
        
        # Phylogenetic vs Euclidean Distance correlations
        metrics['phylo_vs_euclidean'] = calc_correlations(
            common_phylo_euclidean['phylogenetic_distance'],
            common_phylo_euclidean['euclidean_distance'],
            'euclidean'
        )
        
        # Phylogenetic vs Euclidean L2 Norm Distance correlations
        metrics['phylo_vs_euclidean_l2norm'] = calc_correlations(
            common_phylo_euclidean_l2norm['phylogenetic_distance'],
            common_phylo_euclidean_l2norm['euclidean_l2norm_distance'],
            'euclidean_l2norm'
        )
        
        # Store metrics
        self.correlation_metrics = metrics
        return metrics
    
    def create_visualizations(self):
        """Create visualizations comparing phylogenetic and embedding distances."""
        print("Creating visualizations...")
        
        if not hasattr(self, 'comparison_data'):
            self.compare_distances()
        
        # Helper function to create scatter plot with correlation
        def plot_scatter(subplot_pos, x_data, y_data, xlabel, ylabel, title):
            plt.subplot(3, 2, subplot_pos)
            plt.scatter(x_data, y_data, alpha=0.6)
            plt.xlabel(xlabel)
            plt.ylabel(ylabel)
            plt.title(title)
            
            # Add correlation coefficient
            try:
                corr, p_value = pearsonr(x_data.dropna(), y_data.dropna())
                plt.text(0.05, 0.95, f'r = {corr:.3f}\np = {p_value:.2e}', 
                        transform=plt.gca().transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
            except:
                pass
        
        # Create scatter plots for all metrics
        plt.figure(figsize=(14, 18))
        
        plot_scatter(1, self.comparison_data['phylogenetic_distance'], 
                    self.comparison_data['cosine_distance'], 
                    'Phylogenetic Distance', 'Cosine Distance', 'Phylogenetic vs Cosine Distance')
        
        plot_scatter(2, self.comparison_data['phylogenetic_distance'], 
                    self.comparison_data['l2_norm'], 
                    'Phylogenetic Distance', 'L2 Norm', 'Phylogenetic vs L2 Norm')
        
        plot_scatter(3, self.comparison_data['phylogenetic_distance'], 
                    self.comparison_data['euclidean_distance'], 
                    'Phylogenetic Distance', 'Euclidean Distance', 'Phylogenetic vs Euclidean Distance')
        
        plot_scatter(4, self.comparison_data['phylogenetic_distance'], 
                    self.comparison_data['euclidean_l2norm_distance'], 
                    'Phylogenetic Distance', 'Euclidean Distance (L2 Norm)', 'Phylogenetic vs Euclidean Distance (L2 Norm)')
        
        # 5. Correlation heatmap
        plt.subplot(3, 2, 5)
        correlation_matrix = self.comparison_data[['phylogenetic_distance', 'cosine_distance', 'l2_norm', 
                                                    'euclidean_distance', 'euclidean_l2norm_distance']].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, square=True, fmt='.3f')
        plt.title('Distance Correlation Matrix')
        
        # 6. Distribution comparison
        plt.subplot(3, 2, 6)
        plt.hist(self.comparison_data['phylogenetic_distance'], alpha=0.7, label='Phylogenetic', bins=20)
        plt.hist(self.comparison_data['cosine_distance'], alpha=0.7, label='Cosine', bins=20)
        plt.hist(self.comparison_data['euclidean_distance'], alpha=0.7, label='Euclidean', bins=20)
        plt.xlabel('Distance')
        plt.ylabel('Frequency')
        plt.title('Distance Distributions')
        plt.legend()
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.results_dir, 'figures', 'distance_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Distance comparison plot saved to: {plot_path}")
        
        # Create additional plots
        self._create_distance_heatmaps()
        self._create_tree_visualization()
    
    def _create_distance_heatmaps(self):
        """Create heatmaps of distance matrices."""
        print("Creating distance heatmaps...")
        
        # Get sequence IDs
        seq_ids = sorted(list(self.sequences.keys()))
        n_seqs = len(seq_ids)
        
        # Use the same common pairs for consistency
        if self.common_pairs is None:
            self._generate_common_pairs()
        
        # Filter common pairs to only include those with sequences
        available_seq_ids = set(seq_ids)
        pairs_to_visualize = []
        for seq1, seq2 in self.common_pairs:
            if seq1 in available_seq_ids and seq2 in available_seq_ids:
                pairs_to_visualize.append((seq1, seq2))
        
        if len(pairs_to_visualize) == 0:
            print("Warning: No common pairs found for heatmap visualization")
            # Fall back to using all available sequence pairs
            total_pairs = n_seqs * (n_seqs - 1) // 2
            max_distances = 10000
            
            if total_pairs > max_distances:
                print(f"Sampling {max_distances:,} random pairs for heatmap visualization")
                all_pairs = [(seq_ids[i], seq_ids[j]) 
                             for i in range(len(seq_ids)) 
                             for j in range(i+1, len(seq_ids))]
                sampled_pairs = np.random.choice(len(all_pairs), max_distances, replace=False)
                pairs_to_visualize = [all_pairs[i] for i in sampled_pairs]
            else:
                pairs_to_visualize = [(seq_ids[i], seq_ids[j]) 
                                    for i in range(len(seq_ids)) 
                                    for j in range(i+1, len(seq_ids))]
        
        # Create phylogenetic distance matrix (sparse, only sampled pairs)
        phylo_distances = {}
        with tqdm(total=len(pairs_to_visualize), desc="Calculating phylogenetic distances for heatmap") as pbar:
            for seq1, seq2 in pairs_to_visualize:
                try:
                    distance = self.tree.distance(seq1, seq2)
                    phylo_distances[(seq1, seq2)] = distance
                    phylo_distances[(seq2, seq1)] = distance
                except Exception as e:
                    print(f"Warning: Could not calculate distance between {seq1} and {seq2}: {e}")
                    phylo_distances[(seq1, seq2)] = np.nan
                    phylo_distances[(seq2, seq1)] = np.nan
                pbar.update(1)
        
        # Create cosine distance matrix (sparse, only sampled pairs)
        cosine_distances = {}
        with tqdm(total=len(pairs_to_visualize), desc="Calculating embedding distances for heatmap") as pbar:
            for seq1, seq2 in pairs_to_visualize:
                emb1 = self.embeddings[seq1]
                emb2 = self.embeddings[seq2]
                
                # Cosine similarity
                cosine_sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
                cosine_dist = 1 - cosine_sim  # Convert to distance
                cosine_distances[(seq1, seq2)] = cosine_dist
                cosine_distances[(seq2, seq1)] = cosine_dist
                pbar.update(1)
        
        # Create a smaller subset for visualization (top 50 sequences by frequency)
        pair_counts = {}
        for seq1, seq2 in pairs_to_visualize:
            pair_counts[seq1] = pair_counts.get(seq1, 0) + 1
            pair_counts[seq2] = pair_counts.get(seq2, 0) + 1
        
        # Get top sequences by frequency
        top_sequences = sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)[:50]
        top_seq_ids = [seq_id for seq_id, count in top_sequences]
        
        # Create matrices for visualization
        phylo_matrix = np.zeros((len(top_seq_ids), len(top_seq_ids)))
        cosine_matrix = np.zeros((len(top_seq_ids), len(top_seq_ids)))
        
        for i, seq1 in enumerate(top_seq_ids):
            for j, seq2 in enumerate(top_seq_ids):
                if i == j:
                    phylo_matrix[i, j] = 0
                    cosine_matrix[i, j] = 0
                else:
                    phylo_matrix[i, j] = phylo_distances.get((seq1, seq2), np.nan)
                    cosine_matrix[i, j] = cosine_distances.get((seq1, seq2), np.nan)
        
        # Create plots
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Phylogenetic distance heatmap
        sns.heatmap(phylo_matrix, xticklabels=top_seq_ids, yticklabels=top_seq_ids, 
                   cmap='viridis', ax=axes[0], square=True)
        axes[0].set_title('Phylogenetic Distance Matrix (Top 50 Sequences)')
        axes[0].set_xlabel('Sequence ID')
        axes[0].set_ylabel('Sequence ID')
        
        # Cosine distance heatmap
        sns.heatmap(cosine_matrix, xticklabels=top_seq_ids, yticklabels=top_seq_ids, 
                   cmap='viridis', ax=axes[1], square=True)
        axes[1].set_title('Cosine Distance Matrix (Top 50 Sequences)')
        axes[1].set_xlabel('Sequence ID')
        axes[1].set_ylabel('Sequence ID')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.results_dir, 'figures', 'distance_matrices.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Distance matrices plot saved to: {plot_path}")
    
    def _create_tree_visualization(self):
        """Create phylogenetic tree visualization."""
        print("Creating phylogenetic tree visualization...")
        
        if self.tree is None:
            print("No tree available for visualization")
            return
        
        # Create tree plot
        plt.figure(figsize=(12, 8))
        Phylo.draw(self.tree, do_show=False)
        plt.title('Phylogenetic Tree')
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.results_dir, 'figures', 'phylogenetic_tree.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Phylogenetic tree plot saved to: {plot_path}")
    
    def save_data(self):
        """Save all data for later analysis."""
        print("Saving data...")
        
        # Save comparison data
        data_path = os.path.join(self.results_dir, 'data', 'distance_comparison.csv')
        self.comparison_data.to_csv(data_path, index=False)
        print(f"Comparison data saved to: {data_path}")
        
        # Save phylogenetic tree
        tree_path = os.path.join(self.results_dir, 'trees', 'phylogenetic_tree.newick')
        Phylo.write(self.tree, tree_path, 'newick')
        print(f"Phylogenetic tree saved to: {tree_path}")
        
        # Save distance matrices
        matrices_path = os.path.join(self.results_dir, 'data', 'distance_matrices.pkl')
        matrices_data = {
            'phylogenetic_distances': self.get_phylogenetic_distances(),
            'cosine_distances': self.embedding_distances['cosine'],
            'l2_norm_distances': self.embedding_distances['l2_norm'],
            'euclidean_distances': self.embedding_distances['euclidean'],
            'euclidean_l2norm_distances': self.embedding_distances['euclidean_l2norm']
        }
        with open(matrices_path, 'wb') as f:
            pickle.dump(matrices_data, f)
        print(f"Distance matrices saved to: {matrices_path}")
        
        # Save embeddings
        embeddings_path = os.path.join(self.results_dir, 'data', 'embeddings.pkl')
        with open(embeddings_path, 'wb') as f:
            pickle.dump(self.embeddings, f)
        print(f"Embeddings saved to: {embeddings_path}")
    
    def generate_report(self):
        """Generate comprehensive report."""
        print("Generating report...")
        
        report = []
        report.append("# Phylogenetic vs Embedding Distance Analysis Report")
        report.append("")
        report.append(f"**Analysis Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if hasattr(self, 'fasta_file') and self.fasta_file:
            report.append(f"**Input File**: {os.path.basename(self.fasta_file)}")
        else:
            report.append(f"**Input**: {len(self.sequences)} sequences provided directly")
        report.append(f"**Number of Sequences**: {len(self.sequences)}")
        report.append("")
        
        # Correlation analysis
        if hasattr(self, 'comparison_data'):
            report.append("## Distance Correlation Analysis")
            report.append("")
            
            # Helper function to add correlation section
            def add_correlation_section(metric_name, data_col, title):
                try:
                    corr, p_value = pearsonr(self.comparison_data['phylogenetic_distance'].dropna(), 
                                            data_col.dropna())
                    report.append(f"### Phylogenetic vs {title}")
                    report.append(f"- **Pearson correlation**: {corr:.3f}")
                    report.append(f"- **P-value**: {p_value:.2e}")
                    report.append(f"- **Interpretation**: {'Strong correlation' if abs(corr) > 0.7 else 'Moderate correlation' if abs(corr) > 0.3 else 'Weak correlation'}")
                    report.append("")
                except:
                    report.append(f"### Phylogenetic vs {title}")
                    report.append(f"- Unable to calculate correlation")
                    report.append("")
            
            add_correlation_section('cosine', self.comparison_data['cosine_distance'], 'Cosine Distance')
            add_correlation_section('l2_norm', self.comparison_data['l2_norm'], 'L2 Norm')
            add_correlation_section('euclidean', self.comparison_data['euclidean_distance'], 'Euclidean Distance')
            add_correlation_section('euclidean_l2norm', self.comparison_data['euclidean_l2norm_distance'], 'Euclidean Distance (L2 Normalized)')
        
        # Save report
        report_path = os.path.join(self.results_dir, 'reports', 'phylogenetic_analysis_report.md')
        with open(report_path, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"Report saved to: {report_path}")
    
    def run_complete_analysis(self):
        """Run the complete phylogenetic analysis."""
        print("Starting phylogenetic analysis...")
        
        # Ensure sequences are loaded
        if not self.sequences:
            self.load_sequences()

        # Sequences are already loaded from the length check
        # Create alignment
        self.create_alignment()
        
        # Build phylogenetic tree
        self.build_phylogenetic_tree()
        
        # Load embeddings
        self.load_embeddings()
        
        # Calculate embedding distances
        self.calculate_embedding_distances()
        
        # Compare distances
        self.compare_distances()
        
        # Calculate correlation metrics
        self.calculate_correlation_metrics()
        
        # Create visualizations
        self.create_visualizations()
        
        # Save data
        self.save_data()
        
        # Generate report
        self.generate_report()
        
        print("Phylogenetic analysis complete!")
        return self.comparison_data

def process_single_fasta(fasta_path, project_name, results_base_dir):
    """
    Process a single FASTA file independently.
    
    Args:
        fasta_path: Path to the FASTA file
        project_name: Project name
        results_base_dir: Base results directory
    
    Returns:
        dict with processing results
    """
    # Extract filename without extension for subdirectory naming
    fasta_name = os.path.basename(fasta_path)
    file_stem = os.path.splitext(fasta_name)[0]
    
    print(f"\nProcessing {fasta_name}...")
    
    # Create subdirectory for this file's results
    file_results_dir = os.path.join(results_base_dir, file_stem)
    
    # Create analyzer and run analysis
    analyzer = PhylogeneticAnalyzer(sequences={}, tree_file=None, results_dir=file_results_dir)
    analyzer.fasta_file = fasta_path  # Set for backward compatibility
    
    # Load sequences first to check length before proceeding
    try:
        sequences = analyzer.load_sequences()
        
        # Check for individual sequences over 5000 aa and filter them out
        if sequences:
            original_count = len(sequences)
            filtered_sequences = {}
            for seq_id, seq in sequences.items():
                if len(seq) <= 5000:
                    filtered_sequences[seq_id] = seq
                else:
                    print(f"    ⚠️  Warning: Sequence {seq_id} ({len(seq)} aa) > 5000 aa. Skipping.")
            
            # Update sequences to filtered version
            analyzer.sequences = filtered_sequences
            sequences = filtered_sequences
            
            if len(sequences) == 0:
                print(f"  ❌ All sequences in {fasta_name} were over 5000 aa. Skipping file.")
                return {
                    'fasta_name': fasta_name,
                    'file_stem': file_stem,
                    'results_dir': file_results_dir,
                    'num_sequences': 0,
                    'skipped': True,
                    'reason': 'All sequences > 5000 aa',
                    'success': False
                }
            
            if len(sequences) < original_count:
                print(f"  → Filtered out {original_count - len(sequences)} sequences > 5000 aa")
                print(f"  → Remaining sequences: {len(sequences)}")
            
            # Calculate average sequence length and skip if too long
            avg_length = sum(len(seq) for seq in sequences.values()) / len(sequences)
            if avg_length > 1500:
                print(f"  ⚠️  Warning: Average sequence length ({avg_length:.1f} aa) > 1500 aa. Skipping {fasta_name}")
                return {
                    'fasta_name': fasta_name,
                    'file_stem': file_stem,
                    'results_dir': file_results_dir,
                    'num_sequences': len(sequences),
                    'avg_length': avg_length,
                    'skipped': True,
                    'reason': 'Average sequence length > 1500 aa',
                    'success': False
                }
            print(f"  → Average sequence length: {avg_length:.1f} aa")
    except Exception as e:
        print(f"  ❌ Error loading sequences from {fasta_name}: {str(e)}")
        return {
            'fasta_name': fasta_name,
            'file_stem': file_stem,
            'results_dir': file_results_dir,
            'error': str(e),
            'success': False
        }
    
    try:
        results = analyzer.run_complete_analysis()
        
        print(f"  → Results saved to: {file_results_dir}")
        print(f"  → Sequences analyzed: {len(analyzer.sequences)}")
        
        # Get correlation metrics if available
        correlation_metrics = getattr(analyzer, 'correlation_metrics', None)
        
        return {
            'fasta_name': fasta_name,
            'file_stem': file_stem,
            'results_dir': file_results_dir,
            'num_sequences': len(analyzer.sequences),
            'results': results,
            'correlation_metrics': correlation_metrics,
            'success': True
        }
    except Exception as e:
        print(f"  ❌ Error processing {fasta_name}: {str(e)}")
        return {
            'fasta_name': fasta_name,
            'file_stem': file_stem,
            'results_dir': file_results_dir,
            'error': str(e),
            'success': False
        }

def run_merged_mode(fasta_paths, project_name, results_dir, start_time):
    """Process multiple FASTA files in merged mode (original behavior)."""
    print("Merging all FASTA files into single analysis...")
    
    # Create a temporary merged FASTA file
    import tempfile
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as temp_file:
        merged_fasta = temp_file.name
        
        # Merge all FASTA files, checking length for each file
        sequence_count = 0
        skipped_files = 0
        
        for fasta_path in fasta_paths:
            fasta_name = os.path.basename(fasta_path)
            print(f"  Checking {fasta_name}...")
            
            # Check average length for this file and filter long sequences
            sequences = {}
            for record in SeqIO.parse(fasta_path, 'fasta'):
                if len(record.seq) <= 5000:
                    sequences[record.id] = str(record.seq)
                else:
                    print(f"      ⚠️  Warning: Sequence {record.id} ({len(record.seq)} aa) > 5000 aa. Skipping.")
            
            if sequences:
                avg_length = sum(len(seq) for seq in sequences.values()) / len(sequences)
                if avg_length > 1500:
                    print(f"    ⚠️  Warning: Average sequence length ({avg_length:.1f} aa) > 1500 aa. Skipping {fasta_name}")
                    skipped_files += 1
                    continue
                print(f"    → Average sequence length: {avg_length:.1f} aa")
                print(f"    → Sequences to add: {len(sequences)}")
                
                # Add sequences from this file to merged file
                print(f"  Adding sequences from: {fasta_name}")
                for seq_id, seq in sequences.items():
                    # Add file prefix to sequence ID to avoid conflicts
                    file_prefix = os.path.splitext(fasta_name)[0]
                    new_id = f"{file_prefix}_{seq_id}"
                    temp_file.write(f">{new_id}\n{seq}\n")
                    sequence_count += 1
            else:
                print(f"    ❌ No sequences under 5000 aa in {fasta_name}. Skipping file.")
                skipped_files += 1
                continue
        
        temp_file.flush()
    
    print(f"Merged {sequence_count} sequences from {len(fasta_paths) - skipped_files} files (skipped {skipped_files} files with avg length > 1500 aa)")
    
    try:
        # Create analyzer with merged file
        analyzer = PhylogeneticAnalyzer(sequences={}, tree_file=None, results_dir=results_dir)
        analyzer.fasta_file = merged_fasta  # Set for backward compatibility
        results = analyzer.run_complete_analysis()
        
        # Clean up temporary file
        os.unlink(merged_fasta)
        
        end_time = datetime.datetime.now()
        
        print(f"\n✅ Merged analysis complete!")
        print(f"📊 Results saved to: {results_dir}")
        print(f"🌳 Phylogenetic tree generated")
        print(f"📈 Distance comparisons completed")
        print(f"⏱️  Duration: {end_time - start_time}")
        
        return {
            'mode': 'merged',
            'files_processed': len(fasta_paths) - skipped_files,
            'files_skipped': skipped_files,
            'total_sequences': sequence_count,
            'results': results,
            'results_dir': results_dir,
            'duration': end_time - start_time
        }
        
    except Exception as e:
        # Clean up temporary file on error
        if os.path.exists(merged_fasta):
            os.unlink(merged_fasta)
        raise e

def run_separate_mode(fasta_paths, project_name, results_dir, start_time):
    """Process each FASTA file separately."""
    all_results = []
    
    # Create base results directory
    os.makedirs(results_dir, exist_ok=True)
    
    for i, fasta_path in enumerate(fasta_paths, 1):
        print(f"\n--- Processing file {i}/{len(fasta_paths)} ---")
        result = process_single_fasta(fasta_path, project_name, results_dir)
        all_results.append(result)
    
    # Create a summary log for all files
    end_time = datetime.datetime.now()
    summary_log_path = os.path.join(results_dir, f"summary_log_{project_name}.txt")
    
    successful_results = [r for r in all_results if r['success']]
    failed_results = [r for r in all_results if not r['success']]
    
    with open(summary_log_path, 'w') as log_f:
        log_f.write("Phylogenetic Analysis Separate Mode Summary\n")
        log_f.write("==========================================\n\n")
        log_f.write(f"Run start: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_f.write(f"Run end:   {end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_f.write(f"Duration:  {end_time - start_time}\n\n")
        log_f.write("Configuration:\n")
        log_f.write(f"  PROJECT: {project_name}\n")
        log_f.write(f"  Mode: Keep Separate\n")
        log_f.write(f"  Total files processed: {len(all_results)}\n")
        log_f.write(f"  Successful: {len(successful_results)}\n")
        log_f.write(f"  Failed: {len(failed_results)}\n\n")
        
        if successful_results:
            total_sequences = sum(r['num_sequences'] for r in successful_results)
            log_f.write(f"Total sequences across successful files: {total_sequences}\n\n")
            
            log_f.write("Successful file-by-file results:\n")
            for result in successful_results:
                log_f.write(f"\n  File: {result['fasta_name']}\n")
                log_f.write(f"    Sequences: {result['num_sequences']}\n")
                log_f.write(f"    Results directory: {result['results_dir']}\n")
                
                # Add correlation metrics if available
                if result.get('correlation_metrics'):
                    metrics = result['correlation_metrics']
                    
                    log_f.write(f"    \n")
                    log_f.write(f"    Correlation Analysis:\n")
                    
                    # Helper function to log correlation metrics
                    def log_metric(key, title):
                        if key in metrics:
                            metric_data = metrics[key]
                            log_f.write(f"      Phylogenetic vs {title}:\n")
                            log_f.write(f"        Pearson r: {metric_data['pearson_r']:.4f}\n")
                            log_f.write(f"        Pearson r²: {metric_data['pearson_r_squared']:.4f}\n")
                            log_f.write(f"        Pearson p-value: {metric_data['pearson_p_value']:.2e}\n")
                            log_f.write(f"        Spearman r: {metric_data['spearman_r']:.4f}\n")
                            log_f.write(f"        Spearman p-value: {metric_data['spearman_p_value']:.2e}\n")
                            log_f.write(f"        N pairs: {metric_data['n_pairs']}\n")
                    
                    log_metric('phylo_vs_cosine', 'Cosine Distance')
                    log_metric('phylo_vs_l2_norm', 'L2 Norm')
                    log_metric('phylo_vs_euclidean', 'Euclidean Distance')
                    log_metric('phylo_vs_euclidean_l2norm', 'Euclidean Distance (L2 Normalized)')
        
        if failed_results:
            log_f.write(f"\nFailed files:\n")
            for result in failed_results:
                log_f.write(f"\n  File: {result['fasta_name']}\n")
                if result.get('skipped'):
                    log_f.write(f"    Reason: {result['reason']}\n")
                    if result.get('avg_length'):
                        log_f.write(f"    Average length: {result['avg_length']:.1f} aa\n")
                else:
                    log_f.write(f"    Error: {result['error']}\n")
        
        log_f.write(f"\nAll results saved under: {results_dir}\n")
        log_f.write("Each successful file has its own subdirectory with complete phylogenetic analysis.\n")
    
    print(f"\n=== SUMMARY ===")
    print(f"Processed {len(all_results)} files")
    print(f"Successful: {len(successful_results)}")
    
    # Count skipped vs failed files
    skipped_results = [r for r in failed_results if r.get('skipped')]
    error_results = [r for r in failed_results if not r.get('skipped')]
    
    if skipped_results:
        print(f"Skipped: {len(skipped_results)} (avg length > 1500 aa)")
    if error_results:
        print(f"Failed: {len(error_results)}")
    
    if successful_results:
        print(f"Total sequences: {sum(r['num_sequences'] for r in successful_results)}")
    print(f"Summary log: {summary_log_path}")
    print(f"Results directory: {results_dir}")
    print(f"Duration: {end_time - start_time}")
    
    return {
        'mode': 'separate',
        'files_processed': len(all_results),
        'successful_files': len(successful_results),
        'skipped_files': len(skipped_results),
        'failed_files': len(error_results),
        'total_sequences': sum(r['num_sequences'] for r in successful_results) if successful_results else 0,
        'results': all_results,
        'summary_log': summary_log_path,
        'results_dir': results_dir,
        'duration': end_time - start_time
    }

def compile_correlation_stats(results_dir, output_file):
    """Compile correlation statistics from all analyzed datasets."""
    import glob
    
    print("Compiling correlation statistics...")
    print(f"Scanning results directory: {results_dir}")
    
    # Find all subdirectories containing analysis results
    result_dirs = []
    if os.path.exists(results_dir):
        for item in os.listdir(results_dir):
            item_path = os.path.join(results_dir, item)
            if os.path.isdir(item_path) and item != '.DS_Store':
                result_dirs.append(item)
    
    result_dirs = sorted(result_dirs)
    print(f"Found {len(result_dirs)} result directories")
    
    all_stats = []
    
    for dir_name in result_dirs:
        dir_path = os.path.join(results_dir, dir_name)
        correlation_file = os.path.join(dir_path, 'reports', 'phylogenetic_analysis_report.md')
        
        if not os.path.exists(correlation_file):
            print(f"  ⚠️  Skipping {dir_name}: no correlation report found")
            continue
        
        # Try to load distance comparison data to get correlation metrics
        distance_comparison_file = os.path.join(dir_path, 'data', 'distance_comparison.csv')
        
        if os.path.exists(distance_comparison_file):
            try:
                df = pd.read_csv(distance_comparison_file)
                
                # Calculate correlations for each metric type
                metrics = [
                    ('cosine_distance', 'Cosine Distance'),
                    ('l2_norm', 'L2 Norm'),
                    ('euclidean_distance', 'Euclidean Distance'),
                    ('euclidean_l2norm_distance', 'Euclidean L2Norm')
                ]
                
                for col, name in metrics:
                    if col in df.columns:
                        # Calculate correlations
                        phylo = df['phylogenetic_distance'].dropna()
                        metric = df[col].dropna()
                        
                        # Find common indices
                        common_idx = phylo.index.intersection(metric.index)
                        if len(common_idx) > 1:
                            phylo_vals = df.loc[common_idx, 'phylogenetic_distance']
                            metric_vals = df.loc[common_idx, col]
                            
                            # Pearson correlation
                            try:
                                pearson_r, pearson_p = pearsonr(phylo_vals, metric_vals)
                            except:
                                pearson_r, pearson_p = np.nan, np.nan
                            
                            # Spearman correlation
                            try:
                                spearman_r, spearman_p = spearmanr(phylo_vals, metric_vals)
                            except:
                                spearman_r, spearman_p = np.nan, np.nan
                            
                            all_stats.append({
                                'dataset': dir_name,
                                'metric': name,
                                'pearson_r': pearson_r,
                                'pearson_r_squared': pearson_r ** 2 if not np.isnan(pearson_r) else np.nan,
                                'pearson_p_value': pearson_p,
                                'spearman_r': spearman_r,
                                'spearman_p_value': spearman_p,
                                'n_pairs': len(common_idx)
                            })
            
            except Exception as e:
                print(f"  ⚠️  Error processing {dir_name}: {e}")
                continue
    
    # Create DataFrame and save to CSV
    if all_stats:
        stats_df = pd.DataFrame(all_stats)
        
        # Sort by dataset and metric
        stats_df = stats_df.sort_values(['dataset', 'metric'])
        
        # Save to CSV
        output_path = os.path.join(results_dir, output_file)
        stats_df.to_csv(output_path, index=False)
        
        print(f"\n✅ Correlation statistics compiled")
        print(f"   Total datasets: {len(stats_df['dataset'].unique())}")
        print(f"   Total metrics: {len(stats_df)}")
        print(f"   Output file: {output_path}")
        
        # Print summary statistics
        print("\nSummary by metric type:")
        for metric in stats_df['metric'].unique():
            metric_data = stats_df[stats_df['metric'] == metric]
            print(f"  {metric}:")
            print(f"    Mean Pearson r: {metric_data['pearson_r'].mean():.3f}")
            print(f"    Mean Spearman r: {metric_data['spearman_r'].mean():.3f}")
            print(f"    Significant correlations (p<0.05): {(metric_data['pearson_p_value'] < 0.05).sum()}/{len(metric_data)}")
        
        return stats_df
    else:
        print("⚠️  No correlation statistics found")
        return None

def run(cfg):
    """Main entry point for phylogenetic analysis."""
    import glob
    import datetime
    
    # Get project directory from config
    project_key = 'phylo'
    project_name = cfg.get(f'{project_key}_project_directory', '2d')
    keep_separate = cfg.get(f'{project_key}_keepseparate', False)
    compile_stats = cfg.get(f'{project_key}_compile_stats', False)
    
    # Construct paths
    input_dir = os.path.join('data', 'figure2', '2d')
    results_dir = os.path.join('results', 'figure2', '2d')
    
    print(f"Phylogenetic Analysis")
    print(f"Project: {project_name}")
    print(f"Input directory: {input_dir}")
    print(f"Results directory: {results_dir}")
    print()
    
    # Check for compile stats mode
    if compile_stats:
        print("Mode: Compile Statistics")
        print()
        compile_correlation_stats(results_dir, 'correlation_statistics.csv')
        return
    
    # Find FASTA files
    fasta_paths = sorted(glob.glob(os.path.join(input_dir, '*.fasta')))
    
    if not fasta_paths:
        print(f"Error: No FASTA files found in '{input_dir}'.")
        print(f"Please ensure your FASTA files are in: {input_dir}")
        return
    
    print(f"Found {len(fasta_paths)} FASTA file(s)")
    
    start_time = datetime.datetime.now()
    
    if keep_separate:
        print(f"Processing {len(fasta_paths)} FASTA files separately...")
        return run_separate_mode(fasta_paths, project_name, results_dir, start_time)
    else:
        print(f"Processing {len(fasta_paths)} FASTA files in merged mode...")
        return run_merged_mode(fasta_paths, project_name, results_dir, start_time) 
