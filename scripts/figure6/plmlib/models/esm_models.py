"""
ESM (Evolutionary Scale Modeling) model implementations.
Meta AI's protein language models.
"""

import torch
import esm
from ..base import ProteinEmbeddingExtractor


class ESMExtractor(ProteinEmbeddingExtractor):
    """
    Embedding extractor for ESM models (ESM-1b, ESM-2).
    """
    
    AVAILABLE_MODELS = {
        "esm1b_t33_650M_UR50S": esm.pretrained.esm1b_t33_650M_UR50S,
        "esm2_t6_8M_UR50D": esm.pretrained.esm2_t6_8M_UR50D,
        "esm2_t12_35M_UR50D": esm.pretrained.esm2_t12_35M_UR50D,
        "esm2_t30_150M_UR50D": esm.pretrained.esm2_t30_150M_UR50D,
        "esm2_t33_650M_UR50D": esm.pretrained.esm2_t33_650M_UR50D,
        "esm2_t36_3B_UR50D": esm.pretrained.esm2_t36_3B_UR50D,
        "esm2_t48_15B_UR50D": esm.pretrained.esm2_t48_15B_UR50D,
    }
    
    def __init__(self, model_name: str, device: str = None):
        super().__init__(model_name, device)
        self.load_model()
    
    def load_model(self):
        """Load ESM model and alphabet."""
        if self.model_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Model {self.model_name} not available. "
                f"Choose from: {list(self.AVAILABLE_MODELS.keys())}"
            )
        
        print(f"Loading {self.model_name}...")
        model_loader = self.AVAILABLE_MODELS[self.model_name]
        self.model, self.alphabet = model_loader()
        self.batch_converter = self.alphabet.get_batch_converter()
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"✓ {self.model_name} loaded successfully")
    
    def get_embeddings(self, sequence: str) -> torch.Tensor:
        """
        Get per-residue embeddings from ESM model.
        
        Args:
            sequence: Protein sequence as a string
            
        Returns:
            Tensor of shape (seq_len, embedding_dim)
        """
        data = [("protein", sequence)]
        batch_labels, batch_strs, batch_tokens = self.batch_converter(data)
        batch_tokens = batch_tokens.to(self.device)
        
        with torch.no_grad():
            results = self.model(batch_tokens, repr_layers=[self.model.num_layers])
        
        # Get embeddings from last layer
        # Shape: (batch_size, seq_len + 2, embedding_dim)
        # Remove BOS and EOS tokens
        embeddings = results["representations"][self.model.num_layers][0, 1:-1]
        
        return embeddings
    
    def get_batch_mean_pooled_embeddings(self, sequences, batch_size=8):
        """
        Get mean-pooled embeddings for multiple sequences using batching.
        
        Args:
            sequences: List of protein sequences
            batch_size: Number of sequences to process at once
            
        Returns:
            Array of shape (num_sequences, embedding_dim)
        """
        import numpy as np
        all_embeddings = []
        
        for i in range(0, len(sequences), batch_size):
            batch_seqs = sequences[i:i+batch_size]
            data = [(f"seq_{j}", seq) for j, seq in enumerate(batch_seqs)]
            batch_labels, batch_strs, batch_tokens = self.batch_converter(data)
            batch_tokens = batch_tokens.to(self.device)
            
            with torch.no_grad():
                results = self.model(batch_tokens, repr_layers=[self.model.num_layers])
            
            # Get embeddings from last layer
            embeddings = results["representations"][self.model.num_layers]
            
            # Mean pool each sequence (skip BOS/EOS tokens)
            for j, seq in enumerate(batch_strs):
                # Extract embeddings for this sequence (skip BOS and EOS)
                seq_emb = embeddings[j, 1:len(seq)+1].mean(dim=0)
                all_embeddings.append(seq_emb.cpu().numpy())
        
        return np.array(all_embeddings)

