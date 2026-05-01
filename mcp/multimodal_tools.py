import os
import json
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from PIL import Image

# Import the existing models from the RAG retriever
# (Assuming Rag/retriever.py is accessible and models are loaded globally there)
try:
    from Rag.retriever import clip_model, clip_processor, audio_model, audio_processor, video_model, video_processor, extract_video_embedding
except ImportError:
    print("Warning: Could not import models from Rag.retriever. Multimodal tools will fallback to text-only.")
    clip_model = None

# Initialize text model for fallback or text-based metadata matching
text_model = SentenceTransformer('all-MiniLM-L6-v2')

METADATA_PATH = "india_data/metadata.json"
_metadata = None

def load_metadata():
    global _metadata
    if _metadata is None:
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                _metadata = json.load(f)
        else:
            _metadata = []
    return _metadata

def _resolve_path(local_path):
    # Fix paths for loading
    raw = local_path.replace('\\', '/')
    if raw.startswith('data/'):
        return os.path.join("india_data", raw)
    return raw

def get_image_with_clip(query, top_k=1):
    """
    Uses CLIP to match the user's text query directly against images.
    """
    metadata = load_metadata()
    photos = [m for m in metadata if m.get("modality") in ["photos", "image"]]
    
    if not photos:
        return []

    if clip_model is None:
        # Fallback to metadata text search if CLIP fails to load
        return _fallback_text_search(query, photos, top_k)

    # 1. Encode text query
    inputs = clip_processor(text=[query], return_tensors="pt", padding=True)
    with torch.no_grad():
        text_features = clip_model.get_text_features(**inputs)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    # 2. Encode all images (In a real system, this would be pre-computed and cached)
    scores = []
    for photo in photos:
        path = _resolve_path(photo["local_path"])
        try:
            image = Image.open(path)
            image_inputs = clip_processor(images=image, return_tensors="pt")
            with torch.no_grad():
                image_features = clip_model.get_image_features(**image_inputs)
                image_features /= image_features.norm(dim=-1, keepdim=True)
            
            # Compute cosine similarity
            similarity = (text_features @ image_features.T).item()
            scores.append((similarity, photo))
        except Exception as e:
            print(f"Error processing image {path}: {e}")
            continue

    # Sort and return top K
    scores.sort(key=lambda x: x[0], reverse=True)
    results = []
    for score, photo in scores[:top_k]:
        raw_path = photo.get('local_path', '').replace('\\', '/')
        if raw_path.startswith('data/'):
            raw_path = raw_path[len('data/'):]
            
        results.append({
            "title": photo["title"],
            "url": f"/media/{raw_path}",
            "description": photo["description"],
            "score": score,
            "type": "image"
        })
    return results

def get_audio_with_model(query, top_k=1):
    """
    Matches an audio query using the Wav2Vec2/Text model logic.
    Since Wav2Vec2 is an acoustic model, true text-to-audio matching requires CLAP.
    Here we simulate the intent routing by using text-similarity on the audio's transcripts/descriptions.
    """
    metadata = load_metadata()
    audios = [m for m in metadata if m.get("modality") == "audio"]
    
    if not audios:
        return []

    return _fallback_text_search(query, audios, top_k, "audio")

def get_video_with_model(query, top_k=1):
    """
    Matches a video query using VideoMAE logic.
    """
    metadata = load_metadata()
    videos = [m for m in metadata if m.get("modality") == "videos"]
    
    if not videos:
        return []

    return _fallback_text_search(query, videos, top_k, "videos")

def _fallback_text_search(query, items, top_k=1, media_type="media"):
    query_vector = text_model.encode([query])[0]
    
    scores = []
    for item in items:
        # Search against title and description
        text_to_search = f"{item['title']} {item['description']}"
        item_vector = text_model.encode([text_to_search])[0]
        
        # Cosine similarity
        sim = np.dot(query_vector, item_vector) / (np.linalg.norm(query_vector) * np.linalg.norm(item_vector))
        scores.append((sim, item))
        
    scores.sort(key=lambda x: x[0], reverse=True)
    
    results = []
    for score, item in scores[:top_k]:
        raw_path = item.get('local_path', '').replace('\\', '/')
        if raw_path.startswith('data/'):
            raw_path = raw_path[len('data/'):]
            
        results.append({
            "title": item["title"],
            "url": f"/media/{raw_path}",
            "description": item["description"],
            "score": float(score),
            "type": media_type
        })
    return results
