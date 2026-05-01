"""Processing module: semantic chunking and metadata management."""

from .chunker import SemanticChunker, Chunk
from .metadata import MetadataManager, ChunkMetadata

__all__ = ["SemanticChunker", "Chunk", "MetadataManager", "ChunkMetadata"]
