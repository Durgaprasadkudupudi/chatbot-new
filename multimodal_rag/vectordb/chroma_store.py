"""
ChromaStore: Vector database backend using ChromaDB.

WHY ChromaDB:
- Designed for semantic search with embeddings
- Handles vector indexing efficiently
- Supports metadata filtering
- Easy embedding storage and retrieval
- Persistent disk storage

CRITICAL: Vector DB enables:
- Fast similarity search O(log n) with indexing
- Metadata-based filtering
- Deduplication and updates
- Scalability to millions of chunks

System FAILS without vector DB:
- Similarity search becomes O(n) (full scan)
- Cannot scale beyond in-memory search
- No efficient retrieval possible
"""

import logging
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from config import CHROMA_CONFIG

logger = logging.getLogger(__name__)

# Try to import chromadb; if unavailable, provide an in-memory fallback
HAS_CHROMADB = True
try:
    import chromadb
    from chromadb.config import Settings
except Exception:
    HAS_CHROMADB = False
    chromadb = None
    Settings = None


if HAS_CHROMADB:
    class ChromaStore:
        """Vector store using ChromaDB (when available)."""

        def __init__(self):
            self.persist_dir = CHROMA_CONFIG.get("persist_directory", "./chroma_db")
            self.collection_name = CHROMA_CONFIG.get("collection_name", "multimodal_index")
            self.similarity_metric = CHROMA_CONFIG.get("similarity_metric", "cosine")
            self.batch_size = CHROMA_CONFIG.get("batch_size", 100)

            settings = Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=self.persist_dir,
                anonymized_telemetry=False,
            )

            self.client = chromadb.Client(settings)
            self.collection = None

            logger.info(f"✓ Initialized ChromaDB at {self.persist_dir}")
    
    def create_collection(self) -> bool:
        """Create or get the multimodal collection."""
        try:
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": self.similarity_metric
                }
            )
            logger.info(f"✓ Created/retrieved collection: {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            return False
    
    def add_embeddings(
        self,
        embeddings: List[np.ndarray],
        ids: List[str],
        metadata: List[Dict[str, Any]],
        documents: Optional[List[str]] = None,
    ) -> bool:
        """
        Add embeddings to the vector store.
        
        Args:
            embeddings: List of embedding vectors
            ids: List of unique IDs
            metadata: List of metadata dicts
            documents: Optional list of document texts
            
        Returns:
            True if successful
        """
        if not self.collection:
            logger.error("Collection not initialized")
            return False
        
        try:
            # Convert numpy arrays to lists for Chroma
            embeddings_list = [emb.tolist() if isinstance(emb, np.ndarray) else emb for emb in embeddings]
            
            # Process in batches
            for i in range(0, len(ids), self.batch_size):
                batch_end = min(i + self.batch_size, len(ids))
                
                self.collection.add(
                    embeddings=embeddings_list[i:batch_end],
                    ids=ids[i:batch_end],
                    metadatas=metadata[i:batch_end],
                    documents=documents[i:batch_end] if documents else None,
                )
            
            logger.info(f"✓ Added {len(ids)} embeddings to collection")
            return True
            
        except Exception as e:
            logger.error(f"Error adding embeddings: {e}")
            return False
    
    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[str], List[float], List[Dict[str, Any]]]:
        """
        Similarity search in vector store.
        
        Args:
            query_embedding: Query vector
            k: Number of results
            filters: Optional metadata filters
            
        Returns:
            Tuple of (ids, distances, metadata)
        """
        if not self.collection:
            logger.error("Collection not initialized")
            return [], [], []
        
        try:
            # Convert query to list
            query_list = query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else [query_embedding]
            
            # Search
            results = self.collection.query(
                query_embeddings=[query_list],
                n_results=k,
                where=filters,
            )
            
            if not results or not results.get("ids") or not results["ids"][0]:
                return [], [], []
            
            ids = results["ids"][0]
            distances = results.get("distances", [[]])[0]
            metadata = results.get("metadatas", [[]])[0]
            
            # Convert distances to similarity scores (1 - distance for L2, or direct for cosine)
            similarities = [1 - d if d < 1 else 0 for d in distances]
            
            return ids, similarities, metadata
            
        except Exception as e:
            logger.error(f"Error searching: {e}")
            return [], [], []
    
    def search_by_modality(
        self,
        query_embedding: np.ndarray,
        modality: str,
        k: int = 5,
    ) -> Tuple[List[str], List[float], List[Dict[str, Any]]]:
        """
        Search specific modality (text, image, audio, video).
        
        Args:
            query_embedding: Query vector
            modality: Modality to filter by
            k: Number of results
            
        Returns:
            Tuple of (ids, similarities, metadata)
        """
        filters = {"modality": {"$eq": modality}}
        return self.search(query_embedding, k, filters)
    
    def search_by_article(
        self,
        query_embedding: np.ndarray,
        article_title: str,
        k: int = 5,
    ) -> Tuple[List[str], List[float], List[Dict[str, Any]]]:
        """Search within specific article."""
        filters = {"article_title": {"$eq": article_title}}
        return self.search(query_embedding, k, filters)
    
    def update_embeddings(
        self,
        ids: List[str],
        embeddings: List[np.ndarray],
        metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        """Update existing embeddings."""
        try:
            # Delete old
            self.collection.delete(ids=ids)
            
            # Add new
            embeddings_list = [emb.tolist() if isinstance(emb, np.ndarray) else emb for emb in embeddings]
            
            self.collection.add(
                embeddings=embeddings_list,
                ids=ids,
                metadatas=metadata or [{} for _ in ids],
            )
            
            logger.info(f"✓ Updated {len(ids)} embeddings")
            return True
            
        except Exception as e:
            logger.error(f"Error updating embeddings: {e}")
            return False
    
    def delete_embeddings(self, ids: List[str]) -> bool:
        """Delete embeddings by ID."""
        try:
            self.collection.delete(ids=ids)
            logger.info(f"✓ Deleted {len(ids)} embeddings")
            return True
        except Exception as e:
            logger.error(f"Error deleting embeddings: {e}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "total_embeddings": count,
                "similarity_metric": self.similarity_metric,
            }
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}
    
    def persist(self) -> bool:
        """Persist collection to disk."""
        try:
            self.client.persist()
            logger.info("✓ Persisted ChromaDB")
            return True
        except Exception as e:
            logger.error(f"Error persisting: {e}")
            return False


else:
    class ChromaStore:
        """In-memory fallback vector store when ChromaDB isn't installed.

        This provides a minimal compatible interface for development and testing.
        It stores embeddings and metadata in memory and performs cosine similarity
        searches using numpy. Not suitable for production or large datasets.
        """

        def __init__(self):
            self.collection_name = CHROMA_CONFIG.get("collection_name", "multimodal_index")
            self.similarity_metric = CHROMA_CONFIG.get("similarity_metric", "cosine")
            self.batch_size = CHROMA_CONFIG.get("batch_size", 100)
            self._ids: List[str] = []
            self._embeddings: List[np.ndarray] = []
            self._metadatas: List[Dict[str, Any]] = []
            self._documents: List[Optional[str]] = []
            logger.warning("chromadb not available — using in-memory vector store fallback")

        def create_collection(self) -> bool:
            return True

        def add_embeddings(
            self,
            embeddings: List[np.ndarray],
            ids: List[str],
            metadata: List[Dict[str, Any]],
            documents: Optional[List[str]] = None,
        ) -> bool:
            try:
                for i, emb in enumerate(embeddings):
                    _id = ids[i]
                    # Skip if ID already exists to avoid duplicate entries
                    if _id in self._ids:
                        logger.debug(f"Skipping existing id in in-memory store: {_id}")
                        continue
                    self._ids.append(_id)
                    vec = emb if isinstance(emb, np.ndarray) else np.array(emb, dtype=float)
                    self._embeddings.append(vec)
                    self._metadatas.append(metadata[i] if i < len(metadata) else {})
                    self._documents.append(documents[i] if documents and i < len(documents) else None)
                return True
            except Exception as e:
                logger.error(f"Error adding embeddings to in-memory store: {e}")
                return False

        def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
            if a is None or b is None:
                return 0.0
            a = a.astype(float)
            b = b.astype(float)
            denom = (np.linalg.norm(a) * np.linalg.norm(b))
            if denom == 0:
                return 0.0
            return float(np.dot(a, b) / denom)

        def search(self, query_embedding: np.ndarray, k: int = 5, filters: Optional[Dict[str, Any]] = None):
            if not self._embeddings:
                return [], [], []
            q = query_embedding if isinstance(query_embedding, np.ndarray) else np.array(query_embedding, dtype=float)
            sims = [self._cosine_sim(q, v) for v in self._embeddings]

            # Apply simple filtering by metadata equality if filters provided
            indices = list(range(len(sims)))
            if filters:
                def matches(idx: int) -> bool:
                    md = self._metadatas[idx]
                    for key, cond in filters.items():
                        # Support simple {$eq: value} filters
                        if isinstance(cond, dict) and "$eq" in cond:
                            if md.get(key) != cond["$eq"]:
                                return False
                        else:
                            if md.get(key) != cond:
                                return False
                    return True

                indices = [i for i in indices if matches(i)]

            # Sort by similarity
            sorted_idx = sorted(indices, key=lambda i: sims[i], reverse=True)[:k]
            ids = [self._ids[i] for i in sorted_idx]
            similarities = [sims[i] for i in sorted_idx]
            metadata = [self._metadatas[i] for i in sorted_idx]
            return ids, similarities, metadata

        def search_by_modality(self, query_embedding: np.ndarray, modality: str, k: int = 5):
            filters = {"modality": {"$eq": modality}}
            return self.search(query_embedding, k, filters)

        def search_by_article(self, query_embedding: np.ndarray, article_title: str, k: int = 5):
            filters = {"article_title": {"$eq": article_title}}
            return self.search(query_embedding, k, filters)

        def update_embeddings(self, ids: List[str], embeddings: List[np.ndarray], metadata: Optional[List[Dict[str, Any]]] = None) -> bool:
            try:
                for i, _id in enumerate(ids):
                    if _id in self._ids:
                        idx = self._ids.index(_id)
                        self._embeddings[idx] = embeddings[i]
                        if metadata and i < len(metadata):
                            self._metadatas[idx] = metadata[i]
                return True
            except Exception as e:
                logger.error(f"Error updating in-memory embeddings: {e}")
                return False

        def delete_embeddings(self, ids: List[str]) -> bool:
            try:
                for _id in ids:
                    if _id in self._ids:
                        idx = self._ids.index(_id)
                        for lst in (self._ids, self._embeddings, self._metadatas, self._documents):
                            lst.pop(idx)
                return True
            except Exception as e:
                logger.error(f"Error deleting in-memory embeddings: {e}")
                return False

        def get_collection_stats(self) -> Dict[str, Any]:
            return {
                "collection_name": self.collection_name,
                "total_embeddings": len(self._ids),
                "similarity_metric": self.similarity_metric,
            }

        def persist(self) -> bool:
            logger.warning("Persist called on in-memory store — no-op")
            return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    store = ChromaStore()
    store.create_collection()
    
    # Example: Add some embeddings
    sample_embeddings = [np.random.randn(512) for _ in range(3)]
    sample_ids = ["doc1", "doc2", "doc3"]
    sample_metadata = [
        {"article_title": "AI", "section": "Intro", "modality": "text"},
        {"article_title": "AI", "section": "History", "modality": "text"},
        {"article_title": "ML", "section": "Intro", "modality": "text"},
    ]
    
    store.add_embeddings(sample_embeddings, sample_ids, sample_metadata)
    print(f"Stats: {store.get_collection_stats()}")
    
    # Search
    query = np.random.randn(512)
    ids, scores, metadata = store.search(query, k=2)
    print(f"Results: {list(zip(ids, scores))}")
