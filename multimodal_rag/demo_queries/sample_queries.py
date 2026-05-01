"""Demo queries and evaluation framework."""

import logging
from typing import List, Dict, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class DemoQueries:
    """Sample queries demonstrating multimodal RAG capabilities."""
    
    DEMO_QUERIES = [
        {
            "query": "Show me information and images about transformer neural networks",
            "expected_modalities": ["text", "image"],
            "topic": "Transformer Architectures",
        },
        {
            "query": "What are the main applications of deep learning in computer vision?",
            "expected_modalities": ["text"],
            "topic": "Deep Learning Applications",
        },
        {
            "query": "Find images and descriptions of famous Indian landmarks",
            "expected_modalities": ["image", "text"],
            "topic": "Indian Culture",
        },
        {
            "query": "Retrieve information about climate change and related visuals",
            "expected_modalities": ["text", "image"],
            "topic": "Climate Science",
        },
        {
            "query": "Search for audio and text about classical music",
            "expected_modalities": ["audio", "text"],
            "topic": "Music",
        },
    ]
    
    @classmethod
    def get_all(cls) -> List[Dict]:
        """Get all demo queries."""
        return cls.DEMO_QUERIES
    
    @classmethod
    def get_by_topic(cls, topic: str) -> List[Dict]:
        """Get queries by topic."""
        return [q for q in cls.DEMO_QUERIES if topic.lower() in q["topic"].lower()]


class EvaluationMetrics:
    """Evaluation metrics for retrieval quality."""
    
    @staticmethod
    def recall_at_k(relevant: List[str], retrieved: List[str], k: int = 5) -> float:
        """
        Recall@K: Fraction of relevant items in top-k retrieved items.
        
        Formula: |relevant ∩ retrieved_top_k| / |relevant|
        """
        if not relevant:
            return 0.0
        
        retrieved_top_k = set(retrieved[:k])
        relevant_set = set(relevant)
        
        intersection = len(relevant_set & retrieved_top_k)
        return intersection / len(relevant)
    
    @staticmethod
    def precision_at_k(relevant: List[str], retrieved: List[str], k: int = 5) -> float:
        """
        Precision@K: Fraction of retrieved items that are relevant.
        
        Formula: |relevant ∩ retrieved_top_k| / k
        """
        retrieved_top_k = set(retrieved[:k])
        relevant_set = set(relevant)
        
        if not retrieved_top_k:
            return 0.0
        
        intersection = len(relevant_set & retrieved_top_k)
        return intersection / len(retrieved_top_k)
    
    @staticmethod
    def ndcg_at_k(scores: List[float], k: int = 5) -> float:
        """
        NDCG@K: Normalized Discounted Cumulative Gain.
        
        Rewards relevant items being ranked higher.
        """
        dcg = sum(score / np.log2(i + 2) for i, score in enumerate(scores[:k]))
        
        # Ideal DCG (all 1s sorted descending)
        ideal_scores = sorted([1.0 if s > 0.5 else 0.0 for s in scores], reverse=True)
        idcg = sum(score / np.log2(i + 2) for i, score in enumerate(ideal_scores[:k]))
        
        return dcg / idcg if idcg > 0 else 0.0
    
    @staticmethod
    def mrr_at_k(relevant: List[str], retrieved: List[str], k: int = 5) -> float:
        """
        MRR@K: Mean Reciprocal Rank.
        
        Rewards finding the first relevant item.
        """
        relevant_set = set(relevant)
        
        for i, item in enumerate(retrieved[:k]):
            if item in relevant_set:
                return 1.0 / (i + 1)
        
        return 0.0


class RetrieverEvaluator:
    """Evaluate retrieval system performance."""
    
    def __init__(self):
        self.metrics = EvaluationMetrics()
    
    def evaluate_query(
        self,
        retrieved_ids: List[str],
        retrieved_scores: List[float],
        relevant_ids: List[str],
        k: int = 5,
    ) -> Dict[str, float]:
        """
        Evaluate single query performance.
        
        Returns:
            Dictionary of metrics: recall, precision, ndcg, mrr
        """
        results = {
            "recall@5": self.metrics.recall_at_k(relevant_ids, retrieved_ids, 5),
            "recall@10": self.metrics.recall_at_k(relevant_ids, retrieved_ids, 10),
            "precision@5": self.metrics.precision_at_k(relevant_ids, retrieved_ids, 5),
            "ndcg@5": self.metrics.ndcg_at_k(retrieved_scores, 5),
            "mrr@5": self.metrics.mrr_at_k(relevant_ids, retrieved_ids, 5),
            "avg_score": np.mean(retrieved_scores) if retrieved_scores else 0,
        }
        
        return results
    
    def evaluate_batch(
        self,
        evaluations: List[Dict],
    ) -> Dict[str, float]:
        """
        Evaluate multiple queries and return aggregate metrics.
        
        Args:
            evaluations: List of evaluation dicts from evaluate_query
            
        Returns:
            Aggregated metrics (means)
        """
        if not evaluations:
            return {}
        
        metrics = {}
        metric_keys = evaluations[0].keys()
        
        for key in metric_keys:
            values = [e[key] for e in evaluations if key in e]
            metrics[f"{key}_mean"] = np.mean(values) if values else 0
            metrics[f"{key}_std"] = np.std(values) if values else 0
        
        return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example demo queries
    print("Demo Queries:")
    for q in DemoQueries.get_all():
        print(f"  - {q['query']}")
    
    # Example evaluation
    evaluator = RetrieverEvaluator()
    metrics = evaluator.evaluate_query(
        retrieved_ids=["a", "b", "c", "d", "e"],
        retrieved_scores=[0.9, 0.8, 0.7, 0.6, 0.5],
        relevant_ids=["a", "c", "e"],
        k=5,
    )
    print(f"\nEvaluation Metrics:\n{metrics}")
