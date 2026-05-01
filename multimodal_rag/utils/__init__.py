"""Utility functions for the RAG system."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """Setup logging configuration."""
    handlers = [
        logging.StreamHandler(),
    ]
    
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers,
    )
    
    logger.info(f"Logging configured at {log_level} level")


def validate_config():
    """Validate configuration before startup."""
    from config import (
        CLIP_CONFIG, CLAP_CONFIG, VIDEO_CLIP_CONFIG,
        CHROMA_CONFIG, RETRIEVAL_CONFIG
    )
    
    checks = {
        "CLIP device": CLIP_CONFIG.get("device") in ["cuda", "cpu"],
        "CLIP model": CLIP_CONFIG.get("model_name") in ["ViT-B/32", "ViT-B/16", "ViT-L/14"],
        "Chroma persistence": CHROMA_CONFIG.get("persist_directory") is not None,
        "Retrieval top_k": RETRIEVAL_CONFIG.get("top_k", 0) > 0,
        "Similarity threshold": 0 <= RETRIEVAL_CONFIG.get("similarity_threshold", 0.5) <= 1.0,
    }
    
    all_valid = all(checks.values())
    
    for check, result in checks.items():
        status = "✓" if result else "✗"
        logger.info(f"{status} {check}")
    
    return all_valid


if __name__ == "__main__":
    setup_logging("INFO")
    validate_config()
