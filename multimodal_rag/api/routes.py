"""FastAPI routes for multimodal RAG system."""

from fastapi import APIRouter, Query, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import logging
from fastapi.responses import FileResponse
from pathlib import Path

from config import API_CONFIG
from retrieval import MultimodalRetriever
from rag import RAGGenerator
from vectordb import ChromaStore
from .utils import is_customer_service_intent, extract_identifier_from_text, user_exists, user_requested_media, is_faq_intent
import json
from pathlib import Path

logger = logging.getLogger(__name__)
router = APIRouter()


class QueryRequest(BaseModel):
    """Text query request."""
    query: str
    top_k: int = 5
    modality: Optional[str] = None  # "text", "image", "audio", "video", or None for all


class QueryResponse(BaseModel):
    """API response."""
    query: str
    response: str
    sources: List[Dict[str, Any]]
    media_refs: List[Dict[str, Any]]
    retrieval_quality: Dict[str, Any]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    database: str
    collections: int


# Dependency: Initialize services
vector_store = ChromaStore()
vector_store.create_collection()
retriever = MultimodalRetriever(vector_store)
generator = RAGGenerator(use_llm=False)


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        stats = vector_store.get_collection_stats()
        return HealthResponse(
            status="healthy",
            database="chromadb",
            collections=1,
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Service unavailable")



@router.get("/media/{file_path:path}")
async def serve_media(file_path: str):
    """Serve local media files under the `data` directory.

    The API exposes files using a safe path under the `data` folder.
    """
    try:
        # Try multiple candidate data directories (project may store corpus in different places)
        repo_root = Path(__file__).resolve().parent.parent
        candidates = [
            repo_root / "data",                    # multimodal_rag/data
            repo_root.parent / "data",            # repo_root/../data
            repo_root.parent / "india_data" / "data",  # repo_root/../india_data/data
            repo_root.parent / "india_data",      # repo_root/../india_data (some metadata use data/ prefix)
        ]

        full_path = None
        for base in candidates:
            candidate = (base / file_path).resolve()
            try:
                # Ensure candidate path is within base and exists
                if base.exists() and str(candidate).startswith(str(base)) and candidate.exists() and candidate.is_file():
                    full_path = candidate
                    break
            except Exception:
                continue

        if not full_path:
            raise HTTPException(status_code=404, detail="File not found")

        return FileResponse(str(full_path))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error serving media {file_path}: {e}")
        raise HTTPException(status_code=500, detail="Error serving media")


@router.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """
    Query the multimodal RAG system.
    
    Args:
        request: QueryRequest with query string and optional filters
        
    Returns:
        QueryResponse with answer, sources, and media references
    """
    if not request.query or len(request.query.strip()) == 0:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    try:
        logger.info(f"Processing query: {request.query}")
        
        # Policy:
        # - Customer-service intents require identifier and user existence in DB
        # - FAQ intents are allowed and will use the LLM-enabled RAG flow
        if is_customer_service_intent(request.query):
            # Try to extract an identifier from the query text (email/order id/number)
            identifier = extract_identifier_from_text(request.query)
            if not identifier:
                return QueryResponse(
                    query=request.query,
                    response="Please provide your user identifier (user_id, order_id, or email) so I can look up your account.",
                    sources=[],
                    media_refs=[],
                    retrieval_quality={"num_sources": 0, "avg_score": 0},
                )

            # Verify the user/entity exists in our local metadata DB
            if not user_exists(identifier):
                return QueryResponse(
                    query=request.query,
                    response="User not found. I can only help customers present in our database.",
                    sources=[],
                    media_refs=[],
                    retrieval_quality={"num_sources": 0, "avg_score": 0},
                )

            # Retrieve for customer-service
            results = retriever.retrieve_by_query_text(request.query)
        elif is_faq_intent(request.query):
            # Enable LLM generation for FAQ-like queries
            generator.use_llm = True
            results = retriever.retrieve_by_query_text(request.query)
        else:
            return QueryResponse(
                query=request.query,
                response="I can only help with customer service queries or FAQ questions.",
                sources=[],
                media_refs=[],
                retrieval_quality={"num_sources": 0, "avg_score": 0},
            )

        # Fallback: simple keyword match against local metadata if vector retrieval empty
        if not results:
            try:
                # Search several likely metadata locations: workspace root's india_data, workspace data,
                # and the multimodal_rag/data folder. This handles different run contexts.
                repo_dir = Path(__file__).resolve().parent.parent  # multimodal_rag
                workspace_root = repo_dir.parent
                candidates = [
                    workspace_root / "india_data" / "metadata.json",
                    workspace_root / "data" / "metadata.json",
                    repo_dir / "data" / "metadata.json",
                ]

                md_path = None
                for c in candidates:
                    logger.info(f"Checking metadata candidate: {c}")
                    if c.exists():
                        md_path = c
                        break

                logger.info(f"Selected metadata path: {md_path}")
                if md_path and md_path.exists():
                    logger.info(f"Loading metadata from: {md_path}")
                    with open(md_path, 'r', encoding='utf-8') as f:
                        records = json.load(f)

                    qwords = set(w.lower() for w in request.query.split())
                    # Lightweight local result object to avoid importing heavy retrieval components
                    class SimpleResult:
                        def __init__(self, chunk_id, modality, score, metadata, content=''):
                            self.chunk_id = chunk_id
                            self.modality = modality
                            self.score = score
                            self.metadata = metadata
                            self.content = content

                    simple = []
                    for rec in records:
                        text = ' '.join(filter(None, [rec.get('title',''), rec.get('topic',''), ' '.join(rec.get('tags',[]))])).lower()
                        if any(w in text for w in qwords):
                            meta = {
                                'local_path': rec.get('local_path'),
                                'source_url': rec.get('source_url'),
                                'title': rec.get('title'),
                                'article_title': rec.get('topic'),
                                'filename': rec.get('filename'),
                                'modality': rec.get('modality'),
                                'content': rec.get('description','')
                            }
                            simple.append(SimpleResult(chunk_id=rec.get('id'), modality=rec.get('modality'), score=0.75, metadata=meta, content=rec.get('description','')))
                    logger.info(f"Fallback matched {len(simple)} local metadata records for query '{request.query}'")
                    # If the user likely wants video/audio/images, prefer those modality matches
                    media_pref = []
                    for s in simple:
                        try:
                            if isinstance(s.modality, str) and 'video' in s.modality.lower():
                                media_pref.append(s)
                        except Exception:
                            continue

                    if media_pref:
                        logger.info(f"Selecting {len(media_pref)} video-preferring fallback results")
                        results = media_pref
                    elif simple:
                        results = simple
            except Exception:
                results = []

        if not results:
            return QueryResponse(
                query=request.query,
                response="No matching records found for that user in our database.",
                sources=[],
                media_refs=[],
                retrieval_quality={"num_sources": 0, "avg_score": 0},
            )
        
        # Generate response
        rag_output = generator.generate(request.query, results)

        # If the user explicitly asked for media (image/video/audio/text) but no media refs returned,
        # reply with a clear media-missing message rather than an empty list.
        if user_requested_media(request.query) and not rag_output.get('media_refs'):
            return QueryResponse(
                query=request.query,
                response="The requested media is not available in our database.",
                sources=rag_output.get('citations', []),
                media_refs=[],
                retrieval_quality=rag_output.get('retrieval_quality', {}),
            )
        
        return QueryResponse(
            query=request.query,
            response=rag_output["response"],
            sources=rag_output["citations"],
            media_refs=rag_output["media_refs"],
            retrieval_quality=rag_output.get("retrieval_quality", {}),
        )
        
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats")
async def get_statistics():
    """Get system statistics."""
    try:
        stats = vector_store.get_collection_stats()
        return {
            "status": "ok",
            "vector_db": stats,
            "config": {
                "similarity_threshold": retriever.similarity_threshold,
                "top_k": retriever.top_k,
                "modality_weights": retriever.modality_weights,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Include all routes
__all__ = ["router", "QueryRequest", "QueryResponse", "HealthResponse"]
