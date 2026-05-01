"""Embeddings module: multimodal embedding models."""

from .clip_embedder import CLIPEmbedder
from .clap_embedder import CLAPEmbedder
from .video_embedder import VideoEmbedder

__all__ = ["CLIPEmbedder", "CLAPEmbedder", "VideoEmbedder"]
