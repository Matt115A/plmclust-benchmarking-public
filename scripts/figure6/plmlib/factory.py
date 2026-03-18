"""
Factory for creating protein embedding extractors.
"""

from typing import Dict, List
from .base import ProteinEmbeddingExtractor
from .models.esm_models import ESMExtractor
from .models.protbert_models import ProtBERTExtractor
from .models.prott5_models import ProtT5Extractor
from .models.ankh_models import AnkhExtractor


# Registry of all available models
MODEL_REGISTRY: Dict[str, tuple] = {
    # ESM models
    "esm1b_t33_650M_UR50S": (ESMExtractor, {}),
    "esm2_t6_8M_UR50D": (ESMExtractor, {}),
    "esm2_t12_35M_UR50D": (ESMExtractor, {}),
    "esm2_t30_150M_UR50D": (ESMExtractor, {}),
    "esm2_t33_650M_UR50D": (ESMExtractor, {}),
    "esm2_t36_3B_UR50D": (ESMExtractor, {}),
    "esm2_t48_15B_UR50D": (ESMExtractor, {}),
    
    # ProtBERT models
    "prot_bert": (ProtBERTExtractor, {}),
    "prot_bert_bfd": (ProtBERTExtractor, {}),
    
    # ProtT5 models
    "prot_t5_xl_uniref50": (ProtT5Extractor, {}),
    "prot_t5_xl_bfd": (ProtT5Extractor, {}),
    "prot_t5_xxl_uniref50": (ProtT5Extractor, {"half_precision": True}),
    
    # Ankh models
    "ankh_base": (AnkhExtractor, {}),
    "ankh_large": (AnkhExtractor, {}),
}


def get_embedding_extractor(
    model_name: str,
    device: str = None,
    **kwargs
) -> ProteinEmbeddingExtractor:
    """
    Factory function to create an embedding extractor for a given model.
    
    Args:
        model_name: Name of the model to use
        device: Device to use ('cuda', 'cpu', or None for auto-detect)
        **kwargs: Additional arguments to pass to the model
        
    Returns:
        An instance of ProteinEmbeddingExtractor
        
    Raises:
        ValueError: If model_name is not recognized
        
    Example:
        >>> extractor = get_embedding_extractor("esm2_t33_650M_UR50D")
        >>> embedding = extractor.get_mean_pooled_embedding("MKTVRQERLK...")
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Model '{model_name}' not found in registry. "
            f"Available models: {list_available_models()}"
        )
    
    model_class, default_kwargs = MODEL_REGISTRY[model_name]
    
    # Merge default kwargs with user-provided kwargs
    combined_kwargs = {**default_kwargs, **kwargs}
    
    return model_class(model_name=model_name, device=device, **combined_kwargs)


def list_available_models() -> List[str]:
    """
    List all available model names.
    
    Returns:
        List of model names
    """
    return sorted(MODEL_REGISTRY.keys())


def list_models_by_type() -> Dict[str, List[str]]:
    """
    List available models grouped by type.
    
    Returns:
        Dictionary mapping model type to list of model names
    """
    models_by_type = {
        "ESM (Meta AI)": [],
        "ProtBERT": [],
        "ProtT5": [],
        "Ankh": [],
    }
    
    for model_name in MODEL_REGISTRY.keys():
        if model_name.startswith("esm"):
            models_by_type["ESM (Meta AI)"].append(model_name)
        elif model_name.startswith("prot_bert"):
            models_by_type["ProtBERT"].append(model_name)
        elif model_name.startswith("prot_t5"):
            models_by_type["ProtT5"].append(model_name)
        elif model_name.startswith("ankh"):
            models_by_type["Ankh"].append(model_name)
    
    return models_by_type




