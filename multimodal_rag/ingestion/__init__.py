"""
Ingestion module for multimodal RAG system.
Handles Wikipedia data fetching and media extraction.
"""

from .wikipedia_loader import WikipediaLoader
from .media_extractor import MediaExtractor

__all__ = ["WikipediaLoader", "MediaExtractor"]
