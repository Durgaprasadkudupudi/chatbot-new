"""
MetadataManager: Manages chunk metadata for retrieval and citation.

CRITICAL: Metadata enables:
1. **Source attribution**: Know exact source article and section
2. **Cross-referencing**: Link chunks across articles
3. **Modality tracking**: Remember what modality each chunk is
4. **Context preservation**: Maintain article/section hierarchy
5. **Evaluation**: Measure retrieval accuracy

System FAILS without metadata because:
- Cannot cite sources
- Cannot track which article/section chunk came from
- Cannot evaluate retrieval correctness (no ground truth)
- Impossible to do human-in-the-loop feedback
"""

import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
import json
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ChunkMetadata:
    """
    Complete metadata for a chunk.
    
    Attributes:
        chunk_id: Unique identifier
        article_title: Source article
        section: Wikipedia section
        subsection: Wikipedia subsection
        modality: "text", "image_caption", "audio_ref", "video_ref"
        source_url: Link to Wikipedia article
        source_urls_media: Links to media files (if applicable)
        content_hash: SHA256 of content (for deduplication)
        token_count: Number of tokens in chunk
        computed_at: Timestamp of chunk creation
        embedding_model: Name of embedding model used
        embedding_dim: Dimension of embedding vector
        similarity_scores: Dict of similarity scores if ranked
    """
    chunk_id: str
    article_title: str
    section: str
    subsection: str = ""
    modality: str = "text"
    source_url: str = ""
    source_urls_media: List[str] = field(default_factory=list)
    content_hash: str = ""
    token_count: int = 0
    computed_at: str = ""
    embedding_model: str = ""
    embedding_dim: int = 0
    similarity_scores: Dict[str, float] = field(default_factory=dict)
    retrieval_count: int = 0  # For tracking popular chunks
    feedback: str = ""  # User feedback for evaluation
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChunkMetadata":
        """Create from dictionary."""
        return cls(**data)


class MetadataManager:
    """
    Manages metadata for all chunks in the system.
    
    Responsibilities:
    1. Track chunk metadata (article, section, modality, etc.)
    2. Generate unique chunk IDs
    3. Compute content hashing for deduplication
    4. Store and retrieve metadata
    5. Support filtering/querying by metadata
    6. Track retrieval statistics for evaluation
    """
    
    def __init__(self, metadata_store_path: Optional[str] = None):
        """
        Initialize metadata manager.
        
        Args:
            metadata_store_path: Path to persist metadata (optional)
        """
        self.metadata_store_path = Path(metadata_store_path) if metadata_store_path else None
        self.metadata_cache: Dict[str, ChunkMetadata] = {}
        self.article_chunks: Dict[str, List[str]] = {}  # article_title -> [chunk_ids]
        self.section_chunks: Dict[str, List[str]] = {}  # "article::section" -> [chunk_ids]
        
        if self.metadata_store_path:
            self.metadata_store_path.parent.mkdir(parents=True, exist_ok=True)
            self._load_metadata()
    
    def register_chunk(
        self,
        chunk_id: str,
        article_title: str,
        section: str,
        subsection: str = "",
        modality: str = "text",
        source_url: str = "",
        content_hash: str = "",
        token_count: int = 0,
        embedding_model: str = "",
        embedding_dim: int = 0,
    ) -> ChunkMetadata:
        """
        Register a new chunk in the metadata system.
        
        Args:
            chunk_id: Unique identifier for chunk
            article_title: Source article
            section: Section name
            subsection: Subsection name
            modality: Type of content (text, image, audio, video)
            source_url: Wikipedia URL
            content_hash: Hash of content for deduplication
            token_count: Number of tokens
            embedding_model: Name of embedding model
            embedding_dim: Dimension of embeddings
            
        Returns:
            ChunkMetadata object
        """
        # If chunk_id already exists, return existing metadata (avoid duplicates)
        if chunk_id in self.metadata_cache:
            logger.debug(f"Chunk already registered: {chunk_id}")
            return self.metadata_cache[chunk_id]

        metadata = ChunkMetadata(
            chunk_id=chunk_id,
            article_title=article_title,
            section=section,
            subsection=subsection,
            modality=modality,
            source_url=source_url,
            content_hash=content_hash,
            token_count=token_count,
            computed_at=datetime.utcnow().isoformat(),
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
        )
        
        # Cache
        self.metadata_cache[chunk_id] = metadata
        
        # Index by article
        if article_title not in self.article_chunks:
            self.article_chunks[article_title] = []
        self.article_chunks[article_title].append(chunk_id)
        
        # Index by section
        section_key = f"{article_title}::{section}"
        if section_key not in self.section_chunks:
            self.section_chunks[section_key] = []
        self.section_chunks[section_key].append(chunk_id)
        
        logger.debug(f"Registered chunk: {chunk_id}")
        
        return metadata
    
    def get_chunk_metadata(self, chunk_id: str) -> Optional[ChunkMetadata]:
        """Retrieve metadata for a chunk."""
        return self.metadata_cache.get(chunk_id)
    
    def get_article_chunks(self, article_title: str) -> List[ChunkMetadata]:
        """Get all chunks from an article."""
        chunk_ids = self.article_chunks.get(article_title, [])
        return [self.metadata_cache[cid] for cid in chunk_ids if cid in self.metadata_cache]
    
    def get_section_chunks(self, article_title: str, section: str) -> List[ChunkMetadata]:
        """Get all chunks from a specific section."""
        section_key = f"{article_title}::{section}"
        chunk_ids = self.section_chunks.get(section_key, [])
        return [self.metadata_cache[cid] for cid in chunk_ids if cid in self.metadata_cache]
    
    def get_chunks_by_modality(self, modality: str) -> List[ChunkMetadata]:
        """Get all chunks of a specific modality."""
        return [
            metadata for metadata in self.metadata_cache.values()
            if metadata.modality == modality
        ]
    
    def filter_by_article(self, article_title: str) -> List[ChunkMetadata]:
        """Filter chunks by article title."""
        return [
            metadata for metadata in self.metadata_cache.values()
            if metadata.article_title == article_title
        ]
    
    def filter_by_section(self, section: str) -> List[ChunkMetadata]:
        """Filter chunks by section name."""
        return [
            metadata for metadata in self.metadata_cache.values()
            if metadata.section == section
        ]
    
    def update_similarity_scores(self, chunk_id: str, scores: Dict[str, float]) -> bool:
        """
        Update similarity scores for a chunk (after retrieval).
        
        Args:
            chunk_id: Chunk identifier
            scores: Dict of {modality -> similarity_score}
            
        Returns:
            True if successful
        """
        if chunk_id not in self.metadata_cache:
            logger.warning(f"Chunk not found: {chunk_id}")
            return False
        
        self.metadata_cache[chunk_id].similarity_scores = scores
        return True
    
    def increment_retrieval_count(self, chunk_id: str) -> bool:
        """Track how many times a chunk was retrieved."""
        if chunk_id not in self.metadata_cache:
            logger.warning(f"Chunk not found: {chunk_id}")
            return False
        
        self.metadata_cache[chunk_id].retrieval_count += 1
        return True
    
    def record_feedback(self, chunk_id: str, feedback: str) -> bool:
        """Record user feedback on a chunk for evaluation."""
        if chunk_id not in self.metadata_cache:
            logger.warning(f"Chunk not found: {chunk_id}")
            return False
        
        self.metadata_cache[chunk_id].feedback = feedback
        return True
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get system statistics from metadata."""
        stats = {
            "total_chunks": len(self.metadata_cache),
            "total_articles": len(self.article_chunks),
            "total_sections": len(self.section_chunks),
            "modalities": {},
            "avg_tokens_per_chunk": 0,
            "most_retrieved": [],
        }
        
        # Count by modality
        modality_counts = {}
        total_tokens = 0
        
        for metadata in self.metadata_cache.values():
            modality = metadata.modality
            modality_counts[modality] = modality_counts.get(modality, 0) + 1
            total_tokens += metadata.token_count
        
        stats["modalities"] = modality_counts
        stats["avg_tokens_per_chunk"] = (
            total_tokens // len(self.metadata_cache)
            if self.metadata_cache
            else 0
        )
        
        # Top retrieved chunks
        top_chunks = sorted(
            self.metadata_cache.values(),
            key=lambda m: m.retrieval_count,
            reverse=True
        )[:10]
        stats["most_retrieved"] = [
            {
                "chunk_id": m.chunk_id,
                "article": m.article_title,
                "section": m.section,
                "count": m.retrieval_count,
            }
            for m in top_chunks
        ]
        
        return stats
    
    def save_metadata(self, filepath: Optional[str] = None) -> bool:
        """
        Persist metadata to disk (JSON or JSONL).
        
        Args:
            filepath: Path to save to (uses default if None)
            
        Returns:
            True if successful
        """
        filepath = Path(filepath) if filepath else self.metadata_store_path
        
        if not filepath:
            logger.warning("No metadata store path configured")
            return False
        
        try:
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            # Save as JSONL (one metadata per line for streaming)
            with open(filepath, 'w') as f:
                for metadata in self.metadata_cache.values():
                    f.write(json.dumps(metadata.to_dict()) + '\n')
            
            logger.info(f"✓ Saved metadata for {len(self.metadata_cache)} chunks to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving metadata: {e}")
            return False
    
    def _load_metadata(self) -> bool:
        """Load metadata from disk."""
        if not self.metadata_store_path or not self.metadata_store_path.exists():
            return False
        
        try:
            with open(self.metadata_store_path, 'r') as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        metadata = ChunkMetadata.from_dict(data)
                        self.metadata_cache[metadata.chunk_id] = metadata
                        
                        # Rebuild indices
                        if metadata.article_title not in self.article_chunks:
                            self.article_chunks[metadata.article_title] = []
                        self.article_chunks[metadata.article_title].append(metadata.chunk_id)
                        
                        section_key = f"{metadata.article_title}::{metadata.section}"
                        if section_key not in self.section_chunks:
                            self.section_chunks[section_key] = []
                        self.section_chunks[section_key].append(metadata.chunk_id)
            
            logger.info(f"✓ Loaded metadata for {len(self.metadata_cache)} chunks")
            return True
            
        except Exception as e:
            logger.error(f"Error loading metadata: {e}")
            return False
    
    def compute_content_hash(self, content: str) -> str:
        """Compute SHA256 hash of content for deduplication."""
        import hashlib
        return hashlib.sha256(content.encode()).hexdigest()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    manager = MetadataManager()
    
    # Example
    metadata = manager.register_chunk(
        chunk_id="test::intro::0",
        article_title="Test Article",
        section="Introduction",
        modality="text",
        token_count=150,
    )
    
    print(f"✓ Registered chunk: {metadata.chunk_id}")
    print(f"  Stats: {manager.get_statistics()}")
