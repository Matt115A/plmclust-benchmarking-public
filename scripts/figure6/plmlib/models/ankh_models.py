"""
Ankh model implementations.
Large-scale protein language models.
"""

import torch
from transformers import AutoTokenizer, AutoModel
from ..base import ProteinEmbeddingExtractor


class AnkhExtractor(ProteinEmbeddingExtractor):
    """
    Embedding extractor for Ankh models.
    """
    
    AVAILABLE_MODELS = {
        "ankh_base": "ElnaggarLab/ankh-base",
        "ankh_large": "ElnaggarLab/ankh-large",
    }
    
    def __init__(self, model_name: str, device: str = None):
        super().__init__(model_name, device)
        self.load_model()
    
    def load_model(self):
        """Load Ankh model and tokenizer."""
        if self.model_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Model {self.model_name} not available. "
                f"Choose from: {list(self.AVAILABLE_MODELS.keys())}"
            )
        
        print(f"Loading {self.model_name}...")
        model_path = self.AVAILABLE_MODELS[self.model_name]
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModel.from_pretrained(model_path)
            self.model = self.model.to(self.device)
            self.model.eval()
            print(f"✓ {self.model_name} loaded successfully")
        except Exception as e:
            print(f"⚠ Warning: Could not load {self.model_name}: {e}")
            print("Ankh models may require special access or newer transformers version")
            raise
    
    def get_embeddings(self, sequence: str) -> torch.Tensor:
        """
        Get per-residue embeddings from Ankh model.
        
        Args:
            sequence: Protein sequence as a string
            
        Returns:
            Tensor of shape (seq_len, embedding_dim)
        """
        # Tokenize
        inputs = self.tokenizer(
            sequence,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=1024
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Get last hidden state and remove special tokens
        embeddings = outputs.last_hidden_state[0, 1:-1]
        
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
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch_seqs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Get embeddings and mean pool each sequence
            embeddings = outputs.last_hidden_state
            
            for j, seq in enumerate(batch_seqs):
                # Find the actual sequence length (excluding padding and special tokens)
                mask = inputs['attention_mask'][j]
                seq_len = mask.sum().item()
                
                # Get embeddings for this sequence (skip special tokens)
                seq_emb = embeddings[j, 1:seq_len-1].mean(dim=0)
                all_embeddings.append(seq_emb.cpu().numpy())
        
        return np.array(all_embeddings)



