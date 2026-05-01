"""API schemas (Pydantic models)."""

from pydantic import BaseModel
from typing import List, Dict, Any, Optional


class TextQuery(BaseModel):
    query: str
    top_k: Optional[int] = 5


class ImageQuery(BaseModel):
    image_url: str
    top_k: Optional[int] = 5


class AudioQuery(BaseModel):
    audio_url: str
    top_k: Optional[int] = 5


class CrossModalQuery(BaseModel):
    query: str
    modalities: Optional[List[str]] = None  # ["text", "image", "audio", "video"]
    top_k: Optional[int] = 5

