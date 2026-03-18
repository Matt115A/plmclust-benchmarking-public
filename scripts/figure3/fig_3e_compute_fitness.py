#!/usr/bin/env python3
"""
PLMClustV2: Protein Language Model-based Clinical Variant Scorer for ProteinGym

This module implements the PLMClustV2 method for predicting the effects of protein
mutations using ESM-2 (Evolutionary Scale Modeling). The method computes negative 
log-likelihood (NLL) scores to assess mutation pathogenicity.
"""

import os
import argparse
import warnings
from typing import List, Optional

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings('ignore')

try:
    import esm
except ImportError:
    print("ESM not found. Installing fair-esm...")
    os.system("pip install fair-esm")
    import esm


class PLMClustV2Scorer:
    """
    PLMClustV2 scorer using ESM-2 for protein mutation effect prediction.
    
    This implementation computes negative log-likelihood (NLL) scores for protein sequences
    using the ESM-2 language model. Higher NLL scores indicate more disruptive mutations.
    
    Attributes:
        model_name (str): Name of the ESM model to use
        device (str): Device for computation ('cpu', 'cuda', 'mps')
        batch_size (int): Batch size for inference
    """
    
    def __init__(
        self, 
        model_name: str = "esm2_t33_650M_UR50D", 
        device: str = 'cpu', 
        batch_size: int = 1
    ):
        """Initialize the PLMClustV2 scorer."""
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        
        # Load ESM-2 model
        print(f"Loading ESM model: {model_name} on {device}")
        self.model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        self.model.eval().to(device)
        self.batch_converter = self.alphabet.get_batch_converter()
        self.pad_idx = self.batch_converter.alphabet.padding_idx
        print("Model loaded successfully")
    
    def score_sequence(self, sequence: str) -> float:
        """
        Compute NLL score for a single protein sequence.
        
        Args:
            sequence: Amino acid sequence as string
            
        Returns:
            Negative log-likelihood score (higher = more disruptive)
        """
        try:
            batch = [("sequence", sequence)]
            labels, strs, tokens = self.batch_converter(batch)
            tokens = tokens.to(self.device)
            
            with torch.no_grad():
                out = self.model(tokens, repr_layers=[33], return_contacts=False)
                lps = torch.log_softmax(out["logits"], dim=-1)
                tp = lps.gather(2, tokens.unsqueeze(-1)).squeeze(-1)
                mask = (tokens != self.pad_idx)
                raw = -(tp * mask).sum(dim=1).cpu().numpy()
                lengths = mask.sum(dim=1).cpu().numpy()
                score = float(raw[0] / lengths[0])
            
            # Memory cleanup
            self._cleanup_memory()
            return score
            
        except Exception as e:
            print(f"Error scoring sequence: {e}")
            return np.nan
    
    def score_sequences_batch(
        self, 
        sequences: List[str], 
        batch_size: Optional[int] = None,
        show_progress: bool = True
    ) -> List[float]:
        """
        Score multiple sequences in batches.
        
        Args:
            sequences: List of protein sequences
            batch_size: Batch size (uses instance default if None)
            show_progress: Whether to show progress bar
            
        Returns:
            List of NLL scores
        """
        if batch_size is None:
            batch_size = self.batch_size
            
        scores = []
        iterator = range(0, len(sequences), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Scoring sequences")
            
        for i in iterator:
            batch_seqs = sequences[i:i+batch_size]
            batch = [(f"seq_{j}", seq) for j, seq in enumerate(batch_seqs)]
            
            try:
                labels, strs, tokens = self.batch_converter(batch)
                tokens = tokens.to(self.device)
                
                with torch.no_grad():
                    out = self.model(tokens, repr_layers=[33], return_contacts=False)
                    lps = torch.log_softmax(out["logits"], dim=-1)
                    tp = lps.gather(2, tokens.unsqueeze(-1)).squeeze(-1)
                    mask = (tokens != self.pad_idx)
                    raw = -(tp * mask).sum(dim=1).cpu().numpy()
                    lengths = mask.sum(dim=1).cpu().numpy()
                    batch_scores = (raw / lengths).tolist()
                    scores.extend(batch_scores)
                
                self._cleanup_memory()
                    
            except Exception as e:
                print(f"Error in batch scoring: {e}")
                scores.extend([np.nan] * len(batch_seqs))
        
        return scores
    
    def _cleanup_memory(self):
        """Clean up GPU/MPS memory cache."""
        if self.device == 'mps':
            torch.mps.empty_cache()
        elif self.device == 'cuda':
            torch.cuda.empty_cache()


def get_mutated_sequence(focus_seq, mutant, start_idx=1, AA_vocab="ACDEFGHIKLMNPQRSTVWY"):
    """
    Helper function that mutates an input sequence (focus_seq) via an input mutation triplet.
    Mutation triplets are typically based on 1-indexing: start_idx is used for switching to 0-indexing.
    """
    mutated_seq = list(focus_seq)
    for mutation in mutant.split(":"):
        try:
            from_AA, position, to_AA = mutation[0], int(mutation[1:-1]), mutation[-1]
        except:
            print(f"Issue with mutant: {mutation}")
            continue
        
        relative_position = position - start_idx
        assert from_AA == focus_seq[relative_position], \
            f"Invalid from_AA or mutant position: {mutation} from_AA: {from_AA} relative pos: {relative_position}"
        assert to_AA in AA_vocab, f"Mutant to_AA is invalid: {mutation}"
        mutated_seq[relative_position] = to_AA
    
    return "".join(mutated_seq)


def main():
    """Main function for ProteinGym-compatible PLMClustV2 scoring."""
    parser = argparse.ArgumentParser(description='PLMClustV2 scoring')
    parser.add_argument('--DMS_reference_file_path', required=True, type=str, 
                        help='Path to reference CSV file')
    parser.add_argument('--DMS_data_folder', required=True, type=str, 
                        help='Path to DMS data folder')
    parser.add_argument('--DMS_index', required=True, type=int, 
                        help='Index of DMS to score')
    parser.add_argument('--output_scores_folder', required=True, type=str, 
                        help='Folder to write model scores to')
    parser.add_argument('--model_name', default='esm2_t33_650M_UR50D', type=str,
                        help='ESM-2 model name')
    parser.add_argument('--device', default='cuda', type=str,
                        help='Device to use (cuda, mps, or cpu)')
    parser.add_argument('--batch_size', default=1, type=int,
                        help='Batch size for scoring')
    parser.add_argument('--indel_mode', action='store_true', 
                        help='Whether to score sequences with insertions and deletions')
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_scores_folder, exist_ok=True)
    
    # Set device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    elif args.device == 'mps' and not torch.backends.mps.is_available():
        print("MPS not available, using CPU")
        args.device = 'cpu'
    
    # Load ESM-2 model
    print(f"Loading ESM-2 model: {args.model_name} on device: {args.device}")
    scorer = PLMClustV2Scorer(model_name=args.model_name, device=args.device, batch_size=args.batch_size)
    
    # Load reference file to get target sequence
    print(f"Loading reference file: {args.DMS_reference_file_path}")
    mapping_protein_seq_DMS = pd.read_csv(args.DMS_reference_file_path)
    list_DMS = mapping_protein_seq_DMS["DMS_id"]
    DMS_id = list_DMS[args.DMS_index]
    
    print(f"Processing DMS: {DMS_id}")
    DMS_file_name = mapping_protein_seq_DMS["DMS_filename"][
        mapping_protein_seq_DMS["DMS_id"] == DMS_id
    ].values[0]
    target_seq = mapping_protein_seq_DMS["target_seq"][
        mapping_protein_seq_DMS["DMS_id"] == DMS_id
    ].values[0].upper()
    
    print(f"Target sequence length: {len(target_seq)}")
    
    # Load DMS data
    DMS_data = pd.read_csv(os.path.join(args.DMS_data_folder, DMS_file_name), low_memory=False)
    print(f"Loaded {len(DMS_data)} variants")
    
    # Generate mutated sequences if not already present
    if not args.indel_mode and 'mutated_sequence' not in DMS_data.columns:
        print("Generating mutated sequences...")
        DMS_data['mutated_sequence'] = DMS_data['mutant'].apply(
            lambda x: get_mutated_sequence(target_seq, x)
        )
    
    # Compute wildtype score first
    print("Scoring wildtype sequence...")
    wt_score = scorer.score_sequence(target_seq)
    print(f"Wildtype score: {wt_score:.4f}")
    
    # Score all mutant sequences
    print(f"Scoring {len(DMS_data)} variants...")
    mutant_scores = scorer.score_sequences_batch(
        DMS_data['mutated_sequence'].tolist(), 
        batch_size=args.batch_size,
        show_progress=True
    )
    
    # Compute mutation effects (mutant - wildtype; higher = more deleterious)
    mutation_effects = [ms - wt_score for ms in mutant_scores]
    DMS_data['PLMClustV2_score'] = mutation_effects
    
    # Save results
    scoring_filename = os.path.join(args.output_scores_folder, f"{DMS_id}.csv")
    output_cols = ['mutated_sequence', 'PLMClustV2_score']
    if 'DMS_score' in DMS_data.columns:
        output_cols.append('DMS_score')
    if 'DMS_score_bin' in DMS_data.columns:
        output_cols.append('DMS_score_bin')
    if 'DMS_bin_score' in DMS_data.columns:
        output_cols.append('DMS_bin_score')
    
    DMS_data[output_cols].to_csv(scoring_filename, index=False)
    print(f"\nSaved scores to: {scoring_filename}")
    print(f"Score statistics: mean={np.mean(mutation_effects):.4f}, std={np.std(mutation_effects):.4f}, min={np.min(mutation_effects):.4f}, max={np.max(mutation_effects):.4f}")


if __name__ == '__main__':
    main()
