"""
Base class for protein embedding extractors.
"""

from abc import ABC, abstractmethod
import torch
import numpy as np
from typing import Union, List


class ProteinEmbeddingExtractor(ABC):
    """
    Abstract base class for protein embedding extractors.
    
    All model implementations should inherit from this class and implement
    the required methods.
    """
    
    def __init__(self, model_name: str, device: str = None):
        """
        Initialize the embedding extractor.
        
        Args:
            model_name: Name/identifier of the model
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
        """
        self.model_name = model_name
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model = None
        self.tokenizer = None
        
    @abstractmethod
    def load_model(self):
        """Load the model and tokenizer."""
        pass
    
    @abstractmethod
    def get_embeddings(self, sequence: str) -> torch.Tensor:
        """
        Get per-residue embeddings for a protein sequence.
        
        Args:
            sequence: Protein sequence as a string
            
        Returns:
            Tensor of shape (seq_len, embedding_dim)
        """
        pass
    
    def get_mean_pooled_embedding(self, sequence: str) -> np.ndarray:
        """
        Get mean-pooled embedding for a protein sequence.
        
        Args:
            sequence: Protein sequence as a string
            
        Returns:
            Mean-pooled embedding as numpy array of shape (embedding_dim,)
        """
        embeddings = self.get_embeddings(sequence)
        mean_pooled = embeddings.mean(dim=0)
        return mean_pooled.cpu().numpy()
    
    def get_batch_mean_pooled_embeddings(self, sequences: List[str], batch_size: int = None) -> np.ndarray:
        """
        Get mean-pooled embeddings for multiple sequences.
        
        Args:
            sequences: List of protein sequences
            batch_size: Optional batch size (may be ignored by some implementations)
            
        Returns:
            Array of shape (num_sequences, embedding_dim)
        """
        embeddings = []
        for seq in sequences:
            emb = self.get_mean_pooled_embedding(seq)
            embeddings.append(emb)
        return np.stack(embeddings)
    
    def get_embedding_dim(self) -> int:
        """
        Get the embedding dimension of the model.
        
        Returns:
            Embedding dimension
        """
        # Test with a short sequence
        test_seq = "ACDEFGHIKLMNPQRSTVWY"
        test_emb = self.get_mean_pooled_embedding(test_seq)
        return test_emb.shape[0]
    
    def __repr__(self):
        return f"{self.__class__.__name__}(model_name='{self.model_name}', device='{self.device}')"



