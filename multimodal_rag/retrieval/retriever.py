"""Multimodal Retriever: unified cross-modal search."""

import logging
from typing import List, Dict, Tuple, Optional
import numpy as np

from config import RETRIEVAL_CONFIG
from vectordb import ChromaStore
from embeddings import CLIPEmbedder, CLAPEmbedder, VideoEmbedder

logger = logging.getLogger(__name__)


class RetrievalResult:
    """Result from multimodal retrieval."""
    def __init__(self, chunk_id: str, modality: str, score: float, metadata: Dict, content: str = ""):
        self.chunk_id = chunk_id
        self.modality = modality
        self.score = score
        self.metadata = metadata
        self.content = content
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "modality": self.modality,
            "score": self.score,
            "metadata": self.metadata,
            "content": self.content,
        }


class MultimodalRetriever:
    """
    Unified multimodal retrieval system.
    
    Searches across:
    - Text chunks (CLIP text embeddings)
    - Images (CLIP image embeddings)
    - Audio references (CLAP embeddings)
    - Video references (VideoCLIP embeddings)
    
    All embeddings in unified space for cross-modal search.
    """
    
    def __init__(self, vector_store: ChromaStore):
        """
        Initialize retriever.
        
        Args:
            vector_store: ChromaDB vector store instance
        """
        self.vector_store = vector_store
        self.top_k = RETRIEVAL_CONFIG.get("top_k", 5)
        self.similarity_threshold = RETRIEVAL_CONFIG.get("similarity_threshold", 0.5)
        self.cross_modal = RETRIEVAL_CONFIG.get("cross_modal", True)
        self.modality_weights = RETRIEVAL_CONFIG.get("modality_weights", {})
        self.rerank = RETRIEVAL_CONFIG.get("rerank", True)
        self.rerank_top_k = RETRIEVAL_CONFIG.get("rerank_top_k", 10)
    
    def retrieve(
        self,
        query_embedding: np.ndarray,
        modality: Optional[str] = None,
        filters: Optional[Dict] = None,
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant chunks.
        
        Args:
            query_embedding: Query embedding (512-dim)
            modality: Optional filter by modality
            filters: Optional metadata filters
            
        Returns:
            List of RetrievalResult objects sorted by score
        """
        try:
            # Search in vector store
            if modality:
                filter_dict = filters or {}
                filter_dict["modality"] = {"$eq": modality}
                ids, scores, metadata = self.vector_store.search(
                    query_embedding,
                    k=self.rerank_top_k if self.rerank else self.top_k,
                    filters=filter_dict,
                )
            else:
                ids, scores, metadata = self.vector_store.search(
                    query_embedding,
                    k=self.rerank_top_k if self.rerank else self.top_k,
                    filters=filters,
                )
            
            # Create result objects
            results = []
            for chunk_id, score, meta in zip(ids, scores, metadata):
                if score >= self.similarity_threshold:
                    result = RetrievalResult(
                        chunk_id=chunk_id,
                        modality=meta.get("modality", "text"),
                        score=score,
                        metadata=meta,
                        content=meta.get("content", ""),
                    )
                    results.append(result)
            
            # Rerank if enabled
            if self.rerank and len(results) > self.top_k:
                from .multimodal_ranker import MultimodalRanker
                ranker = MultimodalRanker()
                results = ranker.rerank(results, self.top_k)
            
            logger.info(f"✓ Retrieved {len(results)} chunks (threshold: {self.similarity_threshold})")
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving: {e}")
            return []
    
    def retrieve_by_query_text(self, query: str) -> List[RetrievalResult]:
        """
        Retrieve by text query.
        
        Args:
            query: Natural language query
            
        Returns:
            List of retrieval results
        """
        try:
            # Embed query using CLIP
            from embeddings import CLIPEmbedder
            embedder = CLIPEmbedder(device="cuda")
            query_embedding = embedder.embed_text(query)
            
            return self.retrieve(query_embedding)
            
        except Exception as e:
            logger.error(f"Error retrieving by text: {e}")
            return []
    
    def get_cross_modal_results(self, query_embedding: np.ndarray) -> Dict[str, List[RetrievalResult]]:
        """
        Get results across all modalities.
        
        Returns:
            Dictionary mapping modality -> list of results
        """
        results = {
            "text": [],
            "image": [],
            "audio": [],
            "video": [],
        }
        
        for modality in results.keys():
            try:
                modal_results = self.retrieve(query_embedding, modality=modality)
                results[modality] = modal_results
            except Exception as e:
                logger.warning(f"Error retrieving {modality}: {e}")
        
        return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example
    store = ChromaStore()
    store.create_collection()
    
    retriever = MultimodalRetriever(store)
    
    # Retrieve (would need data in store first)
    query_emb = np.random.randn(512)
    results = retriever.retrieve(query_emb)
    print(f"Retrieved {len(results)} chunks")
