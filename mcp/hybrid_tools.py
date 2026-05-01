import os
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from mcp.wiki_tools import extract_topic, fetch_and_ingest, retrieve_wiki

# 🔹 Load model globally
model = SentenceTransformer('all-MiniLM-L6-v2')

LOCAL_INDEX_PATH = "Rag/india_index.index"
LOCAL_DOCS_PATH = "Rag/india_docs.pkl"

_local_index = None
_local_docs = None

def load_local_resources():
    global _local_index, _local_docs
    if _local_index is None:
        if os.path.exists(LOCAL_INDEX_PATH) and os.path.exists(LOCAL_DOCS_PATH):
            try:
                _local_index = faiss.read_index(LOCAL_INDEX_PATH)
                with open(LOCAL_DOCS_PATH, "rb") as f:
                    _local_docs = pickle.load(f)
            except Exception as e:
                print(f"Error loading local India data: {e}")

def retrieve_local(query, top_k=4):
    """Search the local India Multimodal Database first"""
    load_local_resources()
    if _local_index is None or _local_index.ntotal == 0:
        return [], 0.0

    query_vector = model.encode([query]).astype("float32")
    distances, indices = _local_index.search(query_vector, top_k)
    
    results = []
    max_score = 0.0
    
    # Simple media intent detection
    q_lower = query.lower()
    wants_image = any(w in q_lower for w in ["image", "photo", "pic", "picture", "show me"])
    wants_video = any(w in q_lower for w in ["video", "clip", "watch"])
    wants_audio = any(w in q_lower for w in ["audio", "listen", "sound", "song", "music"])
    
    for i in range(top_k * 3): # Search deeper to find media if requested
        if len(results) >= top_k:
            break
            
        if i >= len(indices[0]):
            break
            
        idx = indices[0][i]
        if 0 <= idx < len(_local_docs["chunks"]):
            dist = distances[0][i]
            score = 1.0 / (1.0 + dist)
                
            meta = _local_docs["metadata"][idx]
            media_type = meta.get("type", "text")
            
            # Boost score if the chunk matches the requested media type
            if wants_image and media_type in ["photos", "image"]:
                score += 0.15
            elif wants_video and media_type == "videos":
                score += 0.15
            elif wants_audio and media_type == "audio":
                score += 0.15
                
            if score > max_score:
                max_score = score
                
            # Fix local path mapping: 'india_data/data/photos/...' -> '/media/data/photos/...'
            raw_path = meta.get('local_path', '') or meta.get('filename','')
            raw_path = raw_path.replace(chr(92), '/')
            if raw_path.startswith('india_data/'):
                raw_path = raw_path[len('india_data/'):]
            if raw_path.startswith('./'):
                raw_path = raw_path[2:]
            if raw_path.startswith('data/'):
                raw_path = raw_path[len('data/'):]
            
            results.append({
                "chunk": _local_docs["chunks"][idx],
                "metadata": {
                    "title": meta.get("title", "Local Corpus"),
                    "section": "Media" if media_type in ["photos", "videos", "audio"] else "Text",
                    "url": f"/media/{raw_path}",
                    "type": media_type,
                    "description": meta.get("description", "")
                },
                "score": float(score)
            })
            
    # Sort results by the boosted score
    results = sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]
            
    return results, max_score

def search_hybrid_knowledge_base(query):
    """
    Hybrid Workflow:
    1. Query Local India Database (Media + Text).
    2. If miss, query Wikipedia Database.
    3. If miss, trigger Cold Start Wikipedia Fetch.
    """
    LOCAL_THRESHOLD = 0.35 # Slightly lower threshold for local data to prioritize it
    
    print(f"RAG [Step 1]: Searching LOCAL India Store for '{query}'...")
    local_results, local_max_score = retrieve_local(query, top_k=3)
    
    if local_results and local_max_score >= LOCAL_THRESHOLD:
        print(f"RAG [Step 1]: LOCAL Cache HIT (Score: {local_max_score:.2f}).")
        return {
            "status": "success",
            "message": "Retrieved from local multimodal corpus.",
            "results": local_results,
            "expanded": False,
            "source": "local"
        }
        
    print(f"RAG [Step 2]: LOCAL Miss (Score: {local_max_score:.2f}). Searching WIKIPEDIA Store...")
    WIKI_THRESHOLD = 0.4
    wiki_results, wiki_max_score = retrieve_wiki(query, top_k=4)
    
    if not wiki_results or wiki_max_score < WIKI_THRESHOLD:
        print(f"RAG [Step 3]: WIKI Cache MISS (Score: {wiki_max_score:.2f}). Triggering Dynamic Expansion...")
        topic = extract_topic(query)
        success, msg = fetch_and_ingest(topic)
        print(f"RAG [Step 4]: Ingestion Result: {msg}")
        
        if not success:
            return {
                "status": "error",
                "message": f"Failed to expand knowledge base: {msg}",
                "results": [],
                "expanded": False
            }
            
        print(f"RAG [Step 5]: Re-searching WIKIPEDIA Store...")
        wiki_results, wiki_max_score = retrieve_wiki(query, top_k=4)
        return {
            "status": "success",
            "message": "Knowledge base expanded dynamically.",
            "results": wiki_results,
            "expanded": True,
            "source": "wikipedia"
        }
        
    print(f"RAG [Step 2]: WIKI Cache HIT (Score: {wiki_max_score:.2f}).")
    return {
        "status": "success",
        "message": "Retrieved from Wikipedia vector store.",
        "results": wiki_results,
        "expanded": False,
        "source": "wikipedia"
    }
