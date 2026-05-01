"""Multimodal Ranker: reranking and weighted retrieval results."""

import logging
from typing import List, Dict
import numpy as np

from config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class MultimodalRanker:
    """
    Reranks multimodal retrieval results.
    
    Process:
    1. Apply modality-specific weights
    2. Normalize scores across modalities
    3. Compute weighted similarity
    4. Sort and return top-k
    
    Modality weights (configurable):
    - Text: 1.0 (baseline)
    - Image: 0.9 (high weight)
    - Audio: 0.8 (lower - less common)
    - Video: 0.85 (good weight but less relevant typically)
    """
    
    def __init__(self):
        """Initialize ranker with weights."""
        self.modality_weights = RETRIEVAL_CONFIG.get("modality_weights", {
            "text": 1.0,
            "image": 0.9,
            "audio": 0.8,
            "video": 0.85,
        })
    
    def rerank(self, results: List, top_k: int = 5) -> List:
        """
        Rerank results with modality weights.
        
        Args:
            results: List of RetrievalResult objects
            top_k: Number of results to return
            
        Returns:
            Reranked results
        """
        if not results:
            return []
        
        try:
            # Apply weights
            weighted_results = []
            
            for result in results:
                modality = result.modality
                weight = self.modality_weights.get(modality, 1.0)
                
                # Weighted score = original_score * weight
                weighted_score = result.score * weight
                
                result.weighted_score = weighted_score
                weighted_results.append(result)
            
            # Sort by weighted score
            weighted_results.sort(key=lambda r: r.weighted_score, reverse=True)
            
            return weighted_results[:top_k]
            
        except Exception as e:
            logger.error(f"Error reranking: {e}")
            return results[:top_k]
    
    def compute_unified_score(self, scores: Dict[str, float]) -> float:
        """
        Compute unified score across modalities.
        
        Args:
            scores: Dictionary mapping modality -> similarity_score
            
        Returns:
            Unified score
        """
        total_weight = sum(self.modality_weights.values())
        weighted_sum = sum(
            scores.get(modality, 0) * weight
            for modality, weight in self.modality_weights.items()
        )
        
        return weighted_sum / total_weight if total_weight > 0 else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    ranker = MultimodalRanker()
    print(f"Weights: {ranker.modality_weights}")
