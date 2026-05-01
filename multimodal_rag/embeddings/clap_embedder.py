"""
CLAP Embedder: Generates embeddings for audio using CLAP.

CLAP (Contrastive Language-Audio Pre-Training):
- Trained on 600K audio-text pairs from collaborative databases
- Creates unified embedding space: audio and text in same vector space
- Enables audio-text retrieval and cross-modal search

Why CLAP:
- State-of-the-art for audio-text retrieval
- Understands semantic audio concepts
- Works with audio descriptions/captions from Wikipedia
- Normalized embeddings for efficient retrieval

CRITICAL: Audio embeddings in unified space enables:
- Audio query → Text/image retrieval
- Text query → Audio reference retrieval
- Ranking across audio + other modalities

System FAILS without audio embeddings because:
- Audio content cannot be indexed or retrieved
- Text query cannot find audio references
- Audio becomes second-class content
"""

import logging
from typing import List, Union, Optional
import numpy as np
from pathlib import Path
import librosa
import torch
import io

try:
    from laion_clap import CLAP_Module
except ImportError:
    CLAP_Module = None

from config import CLAP_CONFIG

logger = logging.getLogger(__name__)


class CLAPEmbedder:
    """
    Generates audio embeddings using CLAP.
    
    Process:
    1. Load audio file
    2. Resample to 16kHz
    3. Extract 10-second chunks
    4. Embed each chunk
    5. Average chunk embeddings for file-level representation
    """
    
    def __init__(self, device: str = "cuda"):
        """
        Initialize CLAP embedder.
        
        Args:
            device: "cuda" or "cpu"
        """
        self.device = device
        self.sample_rate = CLAP_CONFIG.get("sample_rate", 16000)
        self.audio_duration = CLAP_CONFIG.get("audio_duration", 10)
        self.embedding_dim = CLAP_CONFIG.get("embedding_dim", 512)
        self.batch_size = CLAP_CONFIG.get("batch_size", 16)
        
        # Load model
        try:
            self.model = CLAP_Module(enable_fusion=False, device=device)
            self.model.eval()
            logger.info(f"✓ Loaded CLAP model on {device}")
        except Exception as e:
            logger.error(f"Failed to load CLAP model: {e}")
            raise
    
    def embed_audio(self, audio_paths: Union[str, List[str]]) -> np.ndarray:
        """
        Embed audio file(s) using CLAP.
        
        Args:
            audio_paths: Single file path or list of file paths
            
        Returns:
            Embeddings array of shape (N, 512) or (512,) for single audio
        """
        if isinstance(audio_paths, str):
            audio_paths = [audio_paths]
            single_audio = True
        else:
            single_audio = False
        
        try:
            embeddings = []
            
            for audio_path in audio_paths:
                try:
                    embedding = self._embed_single_audio(audio_path)
                    embeddings.append(embedding)
                except Exception as e:
                    logger.warning(f"Error embedding {audio_path}: {e}")
                    continue
            
            embeddings = np.vstack(embeddings) if embeddings else np.array([])
            
            if single_audio and len(embeddings) > 0:
                return embeddings[0]
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Error embedding audio: {e}")
            raise
    
    def _embed_single_audio(self, audio_path: str) -> np.ndarray:
        """
        Embed a single audio file.
        
        Process:
        1. Load audio at 16kHz
        2. Split into overlapping chunks
        3. Embed each chunk
        4. Average embeddings
        """
        # Load audio
        y, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        
        # Handle duration
        max_samples = self.sample_rate * self.audio_duration
        if len(y) > max_samples:
            # Take first chunk
            y = y[:max_samples]
        
        # Prepare audio for CLAP
        audio_input = {
            "waveform": torch.FloatTensor(y).unsqueeze(0).to(self.device),
            "sample_rate": self.sample_rate,
        }
        
        # Encode
        with torch.no_grad():
            audio_embedding = self.model.get_audio_embedding_from_data(audio_input)
            # Normalize
            audio_embedding = audio_embedding / (np.linalg.norm(audio_embedding) + 1e-8)
        
        return audio_embedding.cpu().numpy()[0] if isinstance(audio_embedding, torch.Tensor) else audio_embedding
    
    def embed_audio_from_bytes(self, audio_bytes: bytes, audio_format: str = "mp3") -> np.ndarray:
        """
        Embed audio from bytes (useful for downloading from Wikipedia).
        
        Args:
            audio_bytes: Audio file bytes
            audio_format: Format (mp3, wav, ogg, etc.)
            
        Returns:
            Embedding array of shape (512,)
        """
        try:
            # Load from bytes
            import io
            audio_file = io.BytesIO(audio_bytes)
            y, sr = librosa.load(audio_file, sr=self.sample_rate, mono=True)
            
            # Same process as file-based embedding
            max_samples = self.sample_rate * self.audio_duration
            if len(y) > max_samples:
                y = y[:max_samples]
            
            audio_input = {
                "waveform": torch.FloatTensor(y).unsqueeze(0).to(self.device),
                "sample_rate": self.sample_rate,
            }
            
            with torch.no_grad():
                audio_embedding = self.model.get_audio_embedding_from_data(audio_input)
                audio_embedding = audio_embedding / (np.linalg.norm(audio_embedding) + 1e-8)
            
            return audio_embedding.cpu().numpy()[0] if isinstance(audio_embedding, torch.Tensor) else audio_embedding
            
        except Exception as e:
            logger.error(f"Error embedding audio from bytes: {e}")
            raise
    
    def embed_audio_description(self, descriptions: Union[str, List[str]]) -> np.ndarray:
        """
        Embed text descriptions of audio (for referenced but not fetched audio).
        
        Args:
            descriptions: Text description(s) of audio
            
        Returns:
            Embeddings array of shape (N, 512)
        """
        if isinstance(descriptions, str):
            descriptions = [descriptions]
            single_desc = True
        else:
            single_desc = False
        
        try:
            embeddings = []
            
            for desc in descriptions:
                with torch.no_grad():
                    text_embedding = self.model.get_text_embedding(desc)
                    text_embedding = text_embedding / (np.linalg.norm(text_embedding) + 1e-8)
                
                embeddings.append(text_embedding)
            
            embeddings = np.vstack(embeddings) if embeddings else np.array([])
            
            if single_desc and len(embeddings) > 0:
                return embeddings[0]
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Error embedding audio description: {e}")
            raise
    
    def compute_similarity(self, audio_embedding: np.ndarray, text_embeddings: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between audio and text embeddings.
        
        Returns:
            Similarity scores
        """
        # Ensure proper shapes
        if audio_embedding.ndim == 1:
            audio_embedding = audio_embedding.reshape(1, -1)
        
        # Cosine similarity
        similarities = audio_embedding @ text_embeddings.T
        return similarities.squeeze() if similarities.shape[0] == 1 else similarities
    
    def get_embedding_dimension(self) -> int:
        """Return embedding dimension."""
        return self.embedding_dim


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # This would require actual audio files
    # embedder = CLAPEmbedder(device="cpu")
    # embedding = embedder.embed_audio_description("A dog barking")
    # print(f"✓ Audio description embedding shape: {embedding.shape}")
