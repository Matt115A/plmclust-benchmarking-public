"""
ProtT5 model implementations.
T5-based encoder models trained on protein sequences.
"""

import torch
from transformers import T5EncoderModel, T5Tokenizer
from ..base import ProteinEmbeddingExtractor
import re


class ProtT5Extractor(ProteinEmbeddingExtractor):
    """
    Embedding extractor for ProtT5 models.
    """
    
    AVAILABLE_MODELS = {
        "prot_t5_xl_uniref50": "Rostlab/prot_t5_xl_uniref50",
        "prot_t5_xl_bfd": "Rostlab/prot_t5_xl_bfd",
        "prot_t5_xxl_uniref50": "Rostlab/prot_t5_xxl_uniref50",
    }
    
    def __init__(self, model_name: str, device: str = None, half_precision: bool = False):
        """
        Initialize ProtT5 extractor.
        
        Args:
            model_name: Name of the model
            device: Device to use
            half_precision: Use half precision (fp16) for large models
        """
        self.half_precision = half_precision
        super().__init__(model_name, device)
        self.load_model()
    
    def load_model(self):
        """Load ProtT5 model and tokenizer."""
        if self.model_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Model {self.model_name} not available. "
                f"Choose from: {list(self.AVAILABLE_MODELS.keys())}"
            )
        
        print(f"Loading {self.model_name}...")
        model_path = self.AVAILABLE_MODELS[self.model_name]
        self.tokenizer = T5Tokenizer.from_pretrained(model_path, do_lower_case=False)
        self.model = T5EncoderModel.from_pretrained(model_path)
        
        if self.half_precision and self.device.type == 'cuda':
            self.model = self.model.half()
            print("Using half precision (fp16)")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"✓ {self.model_name} loaded successfully")
    
    def _prepare_sequence(self, sequence: str) -> str:
        """
        Prepare sequence for ProtT5 (add spaces and replace rare amino acids).
        
        Args:
            sequence: Protein sequence
            
        Returns:
            Space-separated sequence with rare AAs replaced
        """
        # Replace rare/ambiguous amino acids
        sequence = re.sub(r"[UZOB]", "X", sequence)
        # Add spaces between residues
        return " ".join(list(sequence))
    
    def get_embeddings(self, sequence: str) -> torch.Tensor:
        """
        Get per-residue embeddings from ProtT5 model.
        
        Args:
            sequence: Protein sequence as a string
            
        Returns:
            Tensor of shape (seq_len, embedding_dim)
        """
        # ProtT5 requires spaces between amino acids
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
        
        # Get last hidden state and remove padding/special tokens
        # T5 encoder output: (batch_size, seq_len, embedding_dim)
        embeddings = outputs.last_hidden_state[0]
        
        # Remove special tokens (keep only actual sequence)
        # T5 adds </s> at the end
        embeddings = embeddings[:-1]
        
        return embeddings




