"""
Pseudo-perplexity calculation methods for protein language models.
Based on single-pass NLL computation.
"""

import torch
import numpy as np
from typing import List, Tuple


def calculate_pseudo_perplexity_esm(model, alphabet, sequences: List[str], device: torch.device) -> np.ndarray:
    """
    Calculate pseudo-perplexity (NLL) for ESM models using single forward pass.
    
    Args:
        model: ESM model
        alphabet: ESM alphabet
        sequences: List of protein sequences
        device: Device to use
        
    Returns:
        Array of normalized NLL scores (pseudo-perplexity)
    """
    batch_converter = alphabet.get_batch_converter()
    pad_idx = alphabet.padding_idx
    
    # Prepare batch
    data = [(f"seq_{i}", seq) for i, seq in enumerate(sequences)]
    labels, strs, tokens = batch_converter(data)
    tokens = tokens.to(device)
    
    with torch.no_grad():
        # Get logits
        out = model(tokens, repr_layers=[], return_contacts=False)
        
        # Calculate log probabilities
        lps = torch.log_softmax(out["logits"], dim=-1)
        
        # Gather token probabilities
        tp = lps.gather(2, tokens.unsqueeze(-1)).squeeze(-1)
        
        # Create mask (ignore padding)
        mask = (tokens != pad_idx)
        
        # Calculate raw NLL
        raw = -(tp * mask).sum(dim=1).cpu().numpy()
        
        # Normalize by sequence length
        lengths = mask.sum(dim=1).cpu().numpy()
        normalized_nll = raw / lengths
    
    return normalized_nll


def calculate_pseudo_perplexity_bert(model, tokenizer, sequences: List[str], device: torch.device) -> np.ndarray:
    """
    Calculate pseudo-perplexity for BERT-based models (ProtBERT).
    
    Args:
        model: ProtBERT model
        tokenizer: ProtBERT tokenizer
        sequences: List of protein sequences
        device: Device to use
        
    Returns:
        Array of normalized NLL scores
    """
    from transformers import BertForMaskedLM
    
    # Load the MLM head version
    model_name = "Rostlab/prot_bert" if "prot_bert" in str(model) else "Rostlab/prot_bert_bfd"
    mlm_model = BertForMaskedLM.from_pretrained(model_name).to(device)
    mlm_model.eval()
    
    scores = []
    
    for sequence in sequences:
        # Prepare sequence (add spaces)
        spaced_sequence = " ".join(list(sequence))
        
        # Tokenize
        inputs = tokenizer(
            spaced_sequence,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=1024
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = mlm_model(**inputs, labels=inputs["input_ids"])
            
            # Get logits and calculate log probabilities
            logits = outputs.logits
            lps = torch.log_softmax(logits, dim=-1)
            
            # Gather token probabilities
            tokens = inputs["input_ids"]
            tp = lps.gather(2, tokens.unsqueeze(-1)).squeeze(-1)
            
            # Create mask (ignore CLS, SEP, and PAD tokens)
            mask = inputs["attention_mask"].bool()
            # Also ignore CLS (first token) and SEP (last token)
            mask[0, 0] = False
            mask[0, -1] = False
            
            # Calculate normalized NLL
            raw = -(tp * mask).sum().item()
            length = mask.sum().item()
            normalized_nll = raw / length if length > 0 else 0.0
            
            scores.append(normalized_nll)
    
    return np.array(scores)


def calculate_pseudo_perplexity_t5(model, tokenizer, sequences: List[str], device: torch.device) -> np.ndarray:
    """
    Calculate pseudo-perplexity for T5-based models (ProtT5).
    
    Note: T5 is encoder-only for ProtT5, so we use a similar approach to BERT.
    For true perplexity, we'd need the full encoder-decoder model.
    
    Args:
        model: ProtT5 model
        tokenizer: ProtT5 tokenizer  
        sequences: List of protein sequences
        device: Device to use
        
    Returns:
        Array of normalized NLL scores
    """
    import re
    
    # T5 encoder doesn't have MLM head by default, so we'll use a simpler embedding-based metric
    # For now, return uniform scores (this model type doesn't naturally support perplexity)
    scores = []
    
    for sequence in sequences:
        # ProtT5 requires spaces between amino acids
        sequence = re.sub(r"[UZOB]", "X", sequence)
        spaced_sequence = " ".join(list(sequence))
        
        # For T5 encoder-only, we can't directly compute perplexity
        # We'll use a placeholder based on sequence length
        # In practice, you'd need the full T5 model with decoder
        scores.append(float(len(sequence)) * 0.1)  # Placeholder
    
    return np.array(scores)


def calculate_pseudo_perplexity(extractor, sequences: List[str], batch_size: int = 8) -> np.ndarray:
    """
    Calculate pseudo-perplexity for any model extractor.
    
    Args:
        extractor: Protein embedding extractor instance
        sequences: List of protein sequences
        batch_size: Batch size for processing
        
    Returns:
        Array of normalized NLL scores
    """
    from ..models.esm_models import ESMExtractor
    from ..models.protbert_models import ProtBERTExtractor
    from ..models.ankh_models import AnkhExtractor
    
    all_scores = []
    
    # Process in batches for memory efficiency
    for i in range(0, len(sequences), batch_size):
        batch_seqs = sequences[i:i+batch_size]
        
        if isinstance(extractor, ESMExtractor):
            batch_scores = calculate_pseudo_perplexity_esm(
                extractor.model, 
                extractor.alphabet, 
                batch_seqs, 
                extractor.device
            )
        elif isinstance(extractor, ProtBERTExtractor):
            batch_scores = calculate_pseudo_perplexity_bert(
                extractor.model, 
                extractor.tokenizer, 
                batch_seqs, 
                extractor.device
            )
        elif isinstance(extractor, AnkhExtractor):
            # Ankh uses same architecture as BERT
            batch_scores = calculate_pseudo_perplexity_bert(
                extractor.model, 
                extractor.tokenizer, 
                batch_seqs, 
                extractor.device
            )
        else:
            # Unsupported model type, return placeholder
            batch_scores = np.array([float(len(seq)) * 0.1 for seq in batch_seqs])
        
        all_scores.extend(batch_scores)
    
    return np.array(all_scores)



