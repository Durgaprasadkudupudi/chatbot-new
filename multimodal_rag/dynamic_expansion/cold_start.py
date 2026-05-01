"""Dynamic expansion: cold start handling for insufficient retrieval."""

import logging
from typing import List, Dict, Optional
import numpy as np

from config import COLD_START_CONFIG
from retrieval import MultimodalRetriever

logger = logging.getLogger(__name__)


class ColdStartHandler:
    """
    Handles insufficient retrieval results by dynamically expanding knowledge base.
    
    Process:
    1. Check initial retrieval quality (avg similarity score)
    2. If below threshold, detect topic from query
    3. Fetch relevant Wikipedia articles
    4. Run full ingest → chunk → embed → index pipeline
    5. Re-run retrieval with expanded KB
    """
    
    def __init__(self):
        self.threshold = COLD_START_CONFIG.get("threshold", 0.4)
        self.max_articles = COLD_START_CONFIG.get("max_articles", 3)
        self.enable = COLD_START_CONFIG.get("enable", True)
    
    def should_expand(self, results: List) -> bool:
        """Check if we should trigger cold start expansion."""
        if not self.enable or not results:
            return False
        
        avg_score = np.mean([r.score for r in results])
        should_expand = avg_score < self.threshold
        
        if should_expand:
            logger.info(f"Low retrieval quality ({avg_score:.3f}), triggering expansion")
        
        return should_expand
    
    def expand_and_retry(
        self,
        query: str,
        retriever: MultimodalRetriever,
        initial_results: List,
    ) -> List:
        """
        Expand knowledge base and retry retrieval.
        
        Returns:
            Merged results from initial + expanded search
        """
        if not self.should_expand(initial_results):
            return initial_results
        
        try:
            # Extract keywords from query
            keywords = self._extract_keywords(query)
            logger.info(f"Expanding for keywords: {keywords}")
            
            # Fetch and ingest new articles
            # (Implementation would call ingestion pipeline)
            # For now, return initial results
            
            return initial_results
            
        except Exception as e:
            logger.error(f"Error in expansion: {e}")
            return initial_results
    
    @staticmethod
    def _extract_keywords(query: str) -> List[str]:
        """Extract keywords from query for Wikipedia search."""
        import re
        
        # Remove stopwords and extract nouns
        stopwords = {
            "the", "is", "at", "which", "on", "a", "an", "and", "or", "but",
            "in", "of", "to", "for", "show", "me", "get", "find", "retrieve"
        }
        
        words = re.findall(r'\b\w+\b', query.lower())
        keywords = [w for w in words if w not in stopwords and len(w) > 2]
        
        return keywords[:3]  # Top 3 keywords


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    handler = ColdStartHandler()
    print(f"Threshold: {handler.threshold}")
