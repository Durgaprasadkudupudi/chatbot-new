"""
Configuration module for Multimodal RAG System.
Centralizes all settings for embeddings, models, database, and API.
"""

import os
from pathlib import Path
from typing import Dict, Any

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_CACHE_DIR = PROJECT_ROOT / "models"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
MODEL_CACHE_DIR.mkdir(exist_ok=True)
CHROMA_DB_DIR.mkdir(exist_ok=True)

# ============================================================================
# EMBEDDING MODELS CONFIGURATION
# ============================================================================

# CLIP Configuration (Text + Image Embeddings)
CLIP_CONFIG = {
    "model_name": "ViT-B/32",  # Options: "ViT-B/32", "ViT-B/16", "ViT-L/14"
    "device": "cuda",  # "cuda" or "cpu"
    "batch_size": 32,
    "embedding_dim": 512,  # ViT-B/32 outputs 512-dim embeddings
    "cache_dir": str(MODEL_CACHE_DIR),
}

# CLAP Configuration (Audio Embeddings)
CLAP_CONFIG = {
    "model_name": "CLAP",  # CLAP model from LAION
    "device": "cuda",
    "batch_size": 16,
    "embedding_dim": 512,
    "sample_rate": 16000,  # Expected audio sample rate
    "audio_duration": 10,  # Duration in seconds
    "cache_dir": str(MODEL_CACHE_DIR),
}

# VideoCLIP Configuration (Video Embeddings)
VIDEO_CLIP_CONFIG = {
    "model_name": "VideoCLIP",  # Uses VideoCLIP model
    "device": "cuda",
    "batch_size": 8,
    "embedding_dim": 512,  # Should match CLIP dim for cross-modal search
    "frames_per_video": 8,  # Number of frames to extract per video
    "video_duration": 30,  # Max duration in seconds
    "fps": 24,  # Frames per second to sample
    "cache_dir": str(MODEL_CACHE_DIR),
}

# SentenceTransformers for optional chunk relevance ranking
SENTENCE_TRANSFORMER_CONFIG = {
    "model_name": "all-MiniLM-L6-v2",
    "device": "cuda",
    "embedding_dim": 384,
    "cache_dir": str(MODEL_CACHE_DIR),
}

# ============================================================================
# VECTOR DATABASE CONFIGURATION (ChromaDB)
# ============================================================================

CHROMA_CONFIG = {
    "persist_directory": str(CHROMA_DB_DIR),
    "collection_name": "multimodal_index",
    "similarity_metric": "cosine",  # "cosine", "l2", "ip"
    "batch_size": 100,  # Batch size for insertions
}

# ============================================================================
# CHUNKING CONFIGURATION
# ============================================================================

CHUNKING_CONFIG = {
    "strategy": "semantic",  # "semantic" or "fixed"
    "max_chunk_length": 512,  # Max tokens per chunk
    "overlap": 50,  # Token overlap between chunks
    "min_chunk_length": 100,  # Minimum tokens per chunk
    "split_by_section": True,  # Preserve Wikipedia section boundaries
}

# ============================================================================
# RETRIEVAL CONFIGURATION
# ============================================================================

RETRIEVAL_CONFIG = {
    "top_k": 5,  # Number of top results to retrieve
    "similarity_threshold": 0.5,  # Minimum similarity score (0-1)
    "cross_modal": True,  # Enable cross-modal retrieval
    "modality_weights": {
        "text": 1.0,
        "image": 0.9,
        "audio": 0.8,
        "video": 0.85,
    },
    "rerank": True,  # Use semantic reranking of results
    "rerank_top_k": 10,  # Rerank top 10 before returning top_k
}

# ============================================================================
# DYNAMIC EXPANSION / COLD START CONFIGURATION
# ============================================================================

COLD_START_CONFIG = {
    "enable": True,
    "threshold": 0.4,  # If avg similarity < this, trigger expansion
    "max_wikipedia_articles": 3,  # Max articles to fetch for expansion
    "ingest_and_retry": True,  # Re-ingest new articles and retry search
}

# ============================================================================
# RAG GENERATION CONFIGURATION
# ============================================================================

RAG_CONFIG = {
    "use_llm": False,  # If True, require LLM; if False, use template-based
    "max_context_length": 2000,  # Max tokens to include in context
    "include_citations": True,  # Include source citations in responses
    "include_media_refs": True,  # Reference retrieved images, audio, video
    "response_template": """
Based on the retrieved information:

{context}

Media References:
{media_refs}

Citations:
{citations}
""",
}

# ============================================================================
# WIKIPEDIA API CONFIGURATION
# ============================================================================

WIKIPEDIA_CONFIG = {
    "api_url": "https://en.wikipedia.org/w/api.php",
    "user_agent": "MultimodalRAG/1.0 (Academic RAG System)",
    "max_retries": 3,
    "timeout": 30,  # seconds
    "auto_suggest": False,
    "charset": "utf-8",
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOGGING_CONFIG = {
    "level": "INFO",  # "DEBUG", "INFO", "WARNING", "ERROR"
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_file": DATA_DIR / "rag_system.log",
}

# ============================================================================
# API CONFIGURATION
# ============================================================================

API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "title": "Multimodal RAG API",
    "description": "Wikipedia-based Multimodal Retrieval-Augmented Generation System",
    "version": "1.0.0",
    "docs_url": "/docs",
    "openapi_url": "/openapi.json",
}

# ============================================================================
# AUDIO/VIDEO PROCESSING
# ============================================================================

MEDIA_PROCESSING_CONFIG = {
    "ffmpeg_path": "ffmpeg",  # Path to ffmpeg binary
    "use_opencv": True,  # Use OpenCV for video frames
    "temp_dir": DATA_DIR / "temp",
    "max_file_size_mb": 500,  # Maximum media file size
    "supported_audio_formats": ["mp3", "wav", "m4a", "flac"],
    "supported_video_formats": ["mp4", "avi", "mov", "mkv"],
}

# ============================================================================
# EVALUATION METRICS CONFIGURATION
# ============================================================================

EVAL_CONFIG = {
    "recall_at_k": [1, 5, 10],  # Recall@1, Recall@5, Recall@10
    "mrr_k": 10,  # Mean Reciprocal Rank @ K
    "ndcg_k": 10,  # Normalized Discounted Cumulative Gain @ K
    "threshold_ranges": [0.3, 0.4, 0.5, 0.6, 0.7],  # Test thresholds
}

# ============================================================================
# ENVIRONMENT-SPECIFIC OVERRIDES
# ============================================================================

def load_env_config() -> Dict[str, Any]:
    """
    Override configuration based on environment variables.
    Useful for deployment and testing scenarios.
    """
    env_config = {}
    
    # Override device if needed
    if os.getenv("DEVICE"):
        CLIP_CONFIG["device"] = os.getenv("DEVICE")
        CLAP_CONFIG["device"] = os.getenv("DEVICE")
        VIDEO_CLIP_CONFIG["device"] = os.getenv("DEVICE")
    
    # Override batch sizes for resource constraints
    if os.getenv("BATCH_SIZE"):
        bs = int(os.getenv("BATCH_SIZE"))
        CLIP_CONFIG["batch_size"] = bs
        CLAP_CONFIG["batch_size"] = max(bs // 2, 1)
        VIDEO_CLIP_CONFIG["batch_size"] = max(bs // 4, 1)
    
    # Override chroma persist directory
    if os.getenv("CHROMA_DB_DIR"):
        CHROMA_CONFIG["persist_directory"] = os.getenv("CHROMA_DB_DIR")
    
    # Override API settings
    if os.getenv("API_PORT"):
        API_CONFIG["port"] = int(os.getenv("API_PORT"))
    
    return env_config


# ============================================================================
# ARCHITECTURE DOCUMENTATION
# ============================================================================

ARCHITECTURE_DOCS = """
╔════════════════════════════════════════════════════════════════════════════╗
║           MULTIMODAL RAG SYSTEM ARCHITECTURE & DATA FLOW                   ║
╚════════════════════════════════════════════════════════════════════════════╝

1. USER QUERY INGESTION
   └─ Input: Natural language query (e.g., "Show me images about architecture")
   └─ Output: Query embedding (512-dim vector)

2. QUERY EMBEDDING
   ├─ Text queries → CLIP text encoder → 512-dim embedding
   ├─ Image queries → CLIP image encoder → 512-dim embedding  
   ├─ Audio queries → CLAP encoder → 512-dim embedding
   └─ All embeddings in unified 512-dim space for cross-modal retrieval

3. VECTOR SIMILARITY SEARCH (ChromaDB)
   ├─ Input: Query embedding + k
   ├─ Operation: Cosine similarity search across all modalities
   ├─ Output: Top-k results with similarity scores
   └─ WHY REQUIRED: Vector search enables semantic matching across different
      modalities without keyword matching or templates. System FAILS without it.

4. MULTIMODAL RETRIEVAL RANKING
   ├─ Input: Top-k results from all modalities
   ├─ Operation: Rerank using semantic relevance scores
   ├─ Apply cross-modal weights (text=1.0, image=0.9, audio=0.8, video=0.85)
   └─ Output: Consolidated ranked results

5. RESULT SUFFICIENCY CHECK
   ├─ Calculate average similarity score of results
   ├─ Compare against threshold (default: 0.4)
   └─ Decision:
       ├─ ✓ Above threshold → Proceed to Response Generation
       └─ ✗ Below threshold → Trigger Cold Start (Dynamic Expansion)

6. COLD START / DYNAMIC EXPANSION (If triggered)
   ├─ Detect insufficient similarity
   ├─ Parse query for topic keywords
   ├─ Fetch relevant Wikipedia articles via API
   ├─ Run FULL PIPELINE:
   │   ├─ Ingest articles
   │   ├─ Extract media (images, audio, video references)
   │   ├─ Chunk with metadata
   │   ├─ Generate embeddings
   │   └─ Index in ChromaDB
   └─ Re-run similarity search (with expanded knowledge base)

7. CONTEXT ASSEMBLY
   ├─ Select top results across modalities
   ├─ Preserve metadata: article_title, section, source_url, similarity_score
   ├─ Truncate to max_context_length tokens
   └─ Prepare structured evidence package

8. GROUNDED RESPONSE GENERATION
   ├─ Use ONLY retrieved context (no hallucinations)
   ├─ Include citations to source articles
   ├─ Reference retrieved images, audio, video clips
   ├─ Format response with evidence
   └─ Output: Multimodal response with citations

╔════════════════════════════════════════════════════════════════════════════╗
║                      CRITICAL SYSTEM DEPENDENCIES                         ║
╚════════════════════════════════════════════════════════════════════════════╝

【Embeddings】
  → System FAILS without embeddings: Cannot perform semantic matching
  → Why: Multimodal similarity search depends entirely on embedding space
  → Impact: Would revert to keyword search (VIOLATES requirements)

【Vector Database】
  → System FAILS without ChromaDB: No semantic retrieval possible
  → Why: All similarity search, deduplication, and reranking depends on indexed data
  → Impact: Cannot scale beyond in-memory search

【Wikipedia API Ingestion】
  → System FAILS without: Cannot fetch new data or expand knowledge base
  → Why: Cold start mechanism and dynamic expansion require live API access
  → Impact: Knowledge base becomes static

【Chunking + Metadata】
  → System FAILS without: Loss of context coherence and traceability
  → Why: Metadata enables citations, section awareness, and cross-referencing
  → Impact: Responses become context-agnostic; cannot cite sources

【Multimodal Retrieval Ranking】
  → System needs: Cross-modal weights to balance different modality importances
  → Why: Images, audio, video have different semantic density than text
  → Impact: Results would not be properly balanced across modalities

"""

if __name__ == "__main__":
    print(ARCHITECTURE_DOCS)
    print("\n✓ Configuration loaded successfully")
