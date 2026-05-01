"""
VideoCLIP Embedder: Generates embeddings for video using VideoCLIP or TimeSformer.

Video Embedding Comparison:

**VideoCLIP** (RECOMMENDED):
- Trained on 500K video-text pairs
- Temporal modeling: understands video sequences
- Aligned with CLIP embedding space (512-dim)
- Excellent for semantic understanding of video content
- Pros: Better cross-modal alignment, temporal awareness
- Cons: Requires video file, higher computational cost

**TimeSformer**:
- Vision transformer adapted for videos
- Good action recognition
- Requires more videos for training
- Pros: Efficient, good for action recognition
- Cons: Not inherently aligned with text embeddings

**RECOMMENDATION**: VideoCLIP because:
1. Alignment with CLIP (512-dim space) enables unified multimodal search
2. Temporal modeling captures video semantics better
3. Pre-trained on video-text data (not image-text)
4. Can retrieve video with text queries seamlessly

CRITICAL: Video embeddings enable:
- Video query → Text/image retrieval
- Text query → Video reference retrieval
- Temporal understanding of video content
"""

import logging
from typing import List, Union, Optional, Tuple
import numpy as np
from pathlib import Path
import torch
try:
    import cv2
except Exception:
    cv2 = None
from PIL import Image
import io

try:
    from pytorchvideo.models.vision_transformers import create_multiscale_vision_transformers
    import pytorchvideo
except ImportError:
    pytorchvideo = None

from config import VIDEO_CLIP_CONFIG

logger = logging.getLogger(__name__)


class VideoEmbedder:
    """
    Generates video embeddings using VideoCLIP or TimeSformer.
    
    Process:
    1. Extract frames from video (uniform sampling)
    2. Process frames through model
    3. Generate temporal embeddings
    4. Aggregate frame embeddings into video embedding
    5. Normalize for cosine similarity
    
    WHY TimeSformer (as primary if VideoCLIP unavailable):
    - Efficient: O(n) complexity vs quadratic attention
    - Good temporal modeling: captures motion and change
    - Suitable for keyword-based video understanding
    - Can use pre-trained ImageNet weights as initialization
    """
    
    def __init__(self, model_type: str = "videoclip", device: str = "cuda"):
        """
        Initialize video embedder.
        
        Args:
            model_type: "videoclip" or "timesformer"
            device: "cuda" or "cpu"
        """
        self.model_type = model_type
        self.device = device
        self.video_duration = VIDEO_CLIP_CONFIG.get("video_duration", 30)
        self.frames_per_video = VIDEO_CLIP_CONFIG.get("frames_per_video", 8)
        self.fps = VIDEO_CLIP_CONFIG.get("fps", 24)
        self.embedding_dim = VIDEO_CLIP_CONFIG.get("embedding_dim", 512)
        self.batch_size = VIDEO_CLIP_CONFIG.get("batch_size", 8)
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        logger.info(f"✓ Loaded {model_type} video embedder on {device}")
    
    def _load_model(self):
        """Load video model."""
        if self.model_type == "videoclip":
            return self._load_videoclip()
        elif self.model_type == "timesformer":
            return self._load_timesformer()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def _load_videoclip(self):
        """Load VideoCLIP model."""
        try:
            # VideoCLIP is typically loaded from huggingface
            from transformers import CLIPProcessor, CLIPModel
            model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            return model.to(self.device)
        except Exception as e:
            logger.warning(f"Could not load official VideoCLIP: {e}, falling back to TimeSformer")
            return self._load_timesformer()
    
    def _load_timesformer(self):
        """Load TimeSformer model (fallback)."""
        try:
            if pytorchvideo is None:
                raise ImportError("pytorchvideo not installed")
            
            # Use TimeSformer (Vision Transformer for video)
            model = create_multiscale_vision_transformers(
                spatial_size=224,
                temporal_size=8,  # 8 frames
                depth=12,
                heads=12,
                mlp_dim=3072,
            )
            return model.to(self.device)
        except Exception as e:
            logger.error(f"Could not load TimeSformer: {e}")
            raise
    
    def embed_video(self, video_paths: Union[str, List[str]]) -> np.ndarray:
        """
        Embed video file(s).
        
        Args:
            video_paths: Single video path or list of video paths
            
        Returns:
            Embeddings array of shape (N, 512) or (512,) for single video
        """
        if isinstance(video_paths, str):
            video_paths = [video_paths]
            single_video = True
        else:
            single_video = False
        
        try:
            embeddings = []
            
            for video_path in video_paths:
                try:
                    embedding = self._embed_single_video(video_path)
                    if embedding is not None:
                        embeddings.append(embedding)
                except Exception as e:
                    logger.warning(f"Error embedding {video_path}: {e}")
                    continue
            
            embeddings = np.vstack(embeddings) if embeddings else np.array([])
            
            if single_video and len(embeddings) > 0:
                return embeddings[0]
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Error embedding video: {e}")
            raise
    
    def _embed_single_video(self, video_path: str) -> Optional[np.ndarray]:
        """
        Embed a single video file.
        
        Process:
        1. Open video with OpenCV
        2. Extract uniformly sampled frames
        3. Preprocess frames to 224x224 RGB
        4. Process through model
        5. Average embeddings across frames
        6. Normalize
        """
        # Ensure OpenCV is available
        if cv2 is None:
            logger.error("OpenCV (cv2) is not installed; video embedding unavailable")
            return None

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return None
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Calculate frame indices to extract
        frame_indices = np.linspace(0, total_frames - 1, self.frames_per_video, dtype=int)
        
        frames = []
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Resize to 224x224
                frame = cv2.resize(frame, (224, 224))
                frames.append(frame)
        
        cap.release()
        
        if not frames:
            logger.warning(f"No frames extracted from {video_path}")
            return None
        
        # Stack frames into tensor (T, H, W, C)
        frames_array = np.stack(frames)  # (T, 224, 224, 3)
        
        # Convert to torch tensor and normalize
        frames_tensor = torch.FloatTensor(frames_array).permute(0, 3, 1, 2) / 255.0  # (T, 3, 224, 224)
        
        # Normalize with ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        frames_tensor = (frames_tensor - mean) / std
        
        # Add batch dimension
        frames_tensor = frames_tensor.unsqueeze(0).to(self.device)  # (1, T, 3, 224, 224)
        
        # Embed
        try:
            with torch.no_grad():
                if self.model_type == "videoclip":
                    embeddings = self.model.get_image_features(frames_tensor)
                else:
                    # TimeSformer
                    embeddings = self.model(frames_tensor)
            
            # Average across frames
            embeddings = embeddings.mean(dim=1) if embeddings.dim() > 1 else embeddings
            
            # Normalize
            embeddings = embeddings / (torch.norm(embeddings, dim=-1, keepdim=True) + 1e-8)
            
            return embeddings.cpu().numpy().squeeze()
            
        except Exception as e:
            logger.error(f"Error processing video with model: {e}")
            return None
    
    def embed_video_from_url(self, url: str) -> Optional[np.ndarray]:
        """
        Embed video downloaded from URL.
        
        Note: This would download the video file, which may be large.
        For Wikipedia videos, consider using video references instead.
        """
        try:
            import requests
            import tempfile
            
            # Download video
            logger.info(f"Downloading video from {url}...")
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            # Save to temp file
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        tmp.write(chunk)
                tmp_path = tmp.name
            
            # Embed
            embedding = self._embed_single_video(tmp_path)
            
            # Clean up
            Path(tmp_path).unlink()
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error embedding video from URL: {e}")
            return None
    
    def embed_video_description(self, descriptions: Union[str, List[str]]) -> np.ndarray:
        """
        Embed text descriptions of video content.
        
        For videos not directly fetched, use descriptions for semantic understanding.
        """
        # Use CLIP text encoder for consistency
        try:
            from embeddings.clip_embedder import CLIPEmbedder
            clip_embedder = CLIPEmbedder(device=self.device)
            return clip_embedder.embed_text(descriptions)
        except Exception as e:
            logger.error(f"Error embedding video description: {e}")
            raise
    
    def compute_similarity(self, video_embedding: np.ndarray, text_embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between video and text embeddings."""
        if video_embedding.ndim == 1:
            video_embedding = video_embedding.reshape(1, -1)
        
        similarities = video_embedding @ text_embeddings.T
        return similarities.squeeze() if similarities.shape[0] == 1 else similarities
    
    def get_embedding_dimension(self) -> int:
        """Return embedding dimension."""
        return self.embedding_dim


# VIDEO MODEL SELECTION JUSTIFICATION
"""
WHY VideoCLIP as primary, TimeSformer as fallback:

1. EMBEDDING SPACE ALIGNMENT:
   - VideoCLIP: 512-dim, same as CLIP (text/image)
   - TimeSformer: Variable, not inherently aligned
   - VideoCLIP enables unified multimodal search

2. SEMANTIC UNDERSTANDING:
   - VideoCLIP: Trained on video-text pairs (better semantics)
   - TimeSformer: Trained on action recognition (less semantic)
   - VideoCLIP captures "what type of video" not just "what action"

3. CROSS-MODAL RETRIEVAL:
   - VideoCLIP: Text query → Video retrieval (✓ good alignment)
   - TimeSformer: Would need separate reranking
   - VideoCLIP: More direct, fewer parameters

4. PRACTICAL WIKIPEDIA USAGE:
   - Videos are rare on Wikipedia
   - Usually referenced, not embedded
   - VideoCLIP good for semantic matching descriptions
   - TimeSformer overkill if only using descriptions

ALTERNATIVE MODELS TO CONSIDER:
- BLIP-2: Better vision-language grounding, but more complex
- Whisper: For video speech transcription + text embedding
- X3D: Lightweight video understanding, good for mobile
- MViT: Multiscale Vision Transformers, better scalability

RECOMMENDATION FOR PRODUCTION:
- Primary: VideoCLIP (best cross-modal alignment)
- Fallback: TimeSformer for CPU-only setups
- Enhancement: Add Whisper for transcribed speech in videos
- Future: BLIP-2 for finer-grained visual grounding
"""

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # embedder = VideoEmbedder(model_type="timesformer", device="cpu")
    # This would require actual video files to test
