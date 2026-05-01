import os
import json
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

# 🔹 Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 🔹 Paths
INDEX_PATH = "Rag/india_index.index"
DOCS_PATH = "Rag/india_docs.pkl"
METADATA_PATH = "india_data/metadata.json"

# 🔹 Cache for index and metadata
_index = None
_docs = None
_metadata = None

def load_resources():
    global _index, _docs, _metadata
    if _index is None:
        if os.path.exists(INDEX_PATH):
            _index = faiss.read_index(INDEX_PATH)
        if os.path.exists(DOCS_PATH):
            with open(DOCS_PATH, "rb") as f:
                _docs = pickle.load(f)
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                _metadata = json.load(f)

def query_india_knowledge(query, top_k=3):
    """Search for textual information about India"""
    load_resources()
    if _index is None or _docs is None:
        return "India knowledge base not loaded."

    query_vector = model.encode([query]).astype("float32")
    distances, indices = _index.search(query_vector, top_k)

    results = []
    for i in range(top_k):
        idx = indices[0][i]
        if idx < len(_docs["metadata"]):
            meta = _docs["metadata"][idx]
            content = _docs["chunks"][idx]
            results.append({
                "title": meta["title"],
                "content": content,
                "type": meta["type"],
                "score": float(distances[0][i])
            })
    
    return results

def get_india_media(query):
    """Find photos, videos, or audio related to a topic"""
    load_resources()
    if _metadata is None:
        return []

    # Simple keyword search in metadata titles/descriptions/tags
    query = query.lower()
    matches = []
    
    for item in _metadata:
        searchable = f"{item['title']} {item['description']} {' '.join(item.get('tags', []))}".lower()
        if query in searchable:
            # Normalize local_path -> strip leading data/ or india_data/ prefix and fix separators
            raw = item.get('local_path', '') or item.get('filename', '')
            raw = raw.replace('\\', '/')
            if raw.startswith('india_data/'):
                raw = raw[len('india_data/'):]
            if raw.startswith('./'):
                raw = raw[2:]
            if raw.startswith('data/'):
                raw = raw[len('data/'):]

            matches.append({
                "id": item["id"],
                "modality": item["modality"],
                "title": item["title"],
                "description": item["description"],
                "path": f"/media/{raw}",
                "mime": item["mime"]
            })
            if len(matches) >= 5: break
            
    return matches

def get_audio_by_language(language_code):
    """Find audio clip for a specific language (e.g., 'hi' for Hindi, 'te' for Telugu)"""
    load_resources()
    if _metadata is None:
        return None

    for item in _metadata:
        if item.get("modality") == "audio" and item.get("language") == language_code:
            return {
                "title": item["title"],
                "path": f"/media/{item['local_path'].replace('\\', '/')}",
                "description": item["description"]
            }
    return None
