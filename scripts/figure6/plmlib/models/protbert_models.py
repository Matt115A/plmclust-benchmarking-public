"""
ProtBERT model implementations.
BERT-based models trained on protein sequences.
"""

import torch
from transformers import BertModel, BertTokenizer
from ..base import ProteinEmbeddingExtractor


class ProtBERTExtractor(ProteinEmbeddingExtractor):
    """
    Embedding extractor for ProtBERT models.
    """
    
    AVAILABLE_MODELS = {
        "prot_bert": "Rostlab/prot_bert",
        "prot_bert_bfd": "Rostlab/prot_bert_bfd",
    }
    
    def __init__(self, model_name: str, device: str = None):
        super().__init__(model_name, device)
        self.load_model()
    
    def load_model(self):
        """Load ProtBERT model and tokenizer."""
        if self.model_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Model {self.model_name} not available. "
                f"Choose from: {list(self.AVAILABLE_MODELS.keys())}"
            )
        
        print(f"Loading {self.model_name}...")
        model_path = self.AVAILABLE_MODELS[self.model_name]
        self.tokenizer = BertTokenizer.from_pretrained(model_path, do_lower_case=False)
        self.model = BertModel.from_pretrained(model_path)
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"✓ {self.model_name} loaded successfully")
    
    def _prepare_sequence(self, sequence: str) -> str:
        """
        Prepare sequence for ProtBERT (add spaces between residues).
        
        Args:
            sequence: Protein sequence
            
        Returns:
            Space-separated sequence
        """
        return " ".join(list(sequence))
    
    def get_embeddings(self, sequence: str) -> torch.Tensor:
        """
        Get per-residue embeddings from ProtBERT model.
        
        Args:
            sequence: Protein sequence as a string
            
        Returns:
            Tensor of shape (seq_len, embedding_dim)
        """
        # ProtBERT requires spaces between amino acids
        spaced_sequence = self._prepare_sequence(sequence)
        
        # Tokenize
        inputs = self.tokenizer(
            spaced_sequence,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=1024
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Get last hidden state and remove CLS and SEP tokens
        # Shape: (batch_size, seq_len + 2, embedding_dim)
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
            
            # Prepare sequences (add spaces)
            spaced_seqs = [self._prepare_sequence(seq) for seq in batch_seqs]
            
            # Tokenize batch
            inputs = self.tokenizer(
                spaced_seqs,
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
                # Find the actual sequence length (excluding padding, CLS, SEP)
                # attention_mask: 1 for real tokens, 0 for padding
                # We need to exclude CLS (first) and SEP (last real token)
                mask = inputs['attention_mask'][j]
                seq_len = mask.sum().item()
                
                # Get embeddings for this sequence (skip CLS and SEP)
                seq_emb = embeddings[j, 1:seq_len-1].mean(dim=0)
                all_embeddings.append(seq_emb.cpu().numpy())
        
        return np.array(all_embeddings)



