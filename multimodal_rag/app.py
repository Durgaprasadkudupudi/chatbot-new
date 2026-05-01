"""Main entry point for multimodal RAG system."""

import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point."""
    logger.info("Starting Multimodal RAG System...")
    
    from api import app
    import uvicorn
    from config import API_CONFIG
    
    logger.info(f"Starting server on {API_CONFIG['host']}:{API_CONFIG['port']}")
    
    uvicorn.run(
        app,
        host=API_CONFIG["host"],
        port=API_CONFIG["port"],
        log_level="info",
    )


if __name__ == "__main__":
    main()
