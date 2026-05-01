"""
CLIP Embedder: Generates embeddings for text and images using CLIP.

OpenAI's CLIP (Contrastive Language-Image Pre-training):
- Trained on 400M image-text pairs from the internet
- Creates unified embedding space: text and images share same vector space
- Enables cross-modal retrieval: text query can retrieve images and vice versa

Why CLIP:
- State-of-the-art for cross-modal text-image retrieval
- Robust to domain shifts (Wikipedia content)
- Efficient: ViT-B/32 is fast while maintaining quality
- Better than separate text/image embeddings

CRITICAL: Text and image embeddings in SAME space enables:
- Text query → Image retrieval
- Image query → Text retrieval
- Ranking across modalities

System FAILS without CLIP because:
- Text and images are in different spaces
- Cannot do cross-modal similarity
- Must use separate retrieval systems (not unified vector search)
"""

import logging
from typing import List, Union, Optional, Tuple
import numpy as np
from pathlib import Path
import torch
from PIL import Image
import io

try:
    import clip
except ImportError:
    try:
        import open_clip as clip
    except ImportError:
        clip = None

from config import CLIP_CONFIG

logger = logging.getLogger(__name__)


class CLIPEmbedder:
    """
    Generates text and image embeddings using CLIP.
    
    Architecture:
    - Uses vision transformer backbone (ViT-B/32 by default)
    - Text: CLIP text tokenizer + text encoder
    - Images: Vision transformer + image encoder
    - Both output 512-dimension embeddings
    - Normalized for cosine similarity
    """
    
    def __init__(self, model_name: str = "ViT-B/32", device: str = "cuda"):
        """
        Initialize CLIP embedder.
        
        Args:
            model_name: CLIP model variant (ViT-B/32, ViT-B/16, ViT-L/14)
            device: "cuda" or "cpu"
        """
        self.model_name = model_name
        self.device = device
        self.embedding_dim = CLIP_CONFIG.get("embedding_dim", 512)
        self.batch_size = CLIP_CONFIG.get("batch_size", 32)
        
        # Load model
        try:
            self.model, self.preprocess = clip.load(model_name, device=device)
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            raise
        
        self.model.eval()
        logger.info(f"✓ Loaded CLIP model: {model_name} on {device}")
    
    def embed_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Embed text(s) using CLIP text encoder.
        
        Args:
            texts: Single text or list of texts
            
        Returns:
            Embeddings array of shape (N, 512) or (512,) for single text
        """
        if isinstance(texts, str):
            texts = [texts]
            single_text = True
        else:
            single_text = False
        
        try:
            embeddings = []
            
            # Process in batches
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                
                # Tokenize
                text_tokens = clip.tokenize(batch, context_length=77).to(self.device)
                
                # Encode
                with torch.no_grad():
                    text_features = self.model.encode_text(text_tokens)
                    # Normalize
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                
                embeddings.append(text_features.cpu().numpy())
            
            embeddings = np.vstack(embeddings) if embeddings else np.array([])
            
            if single_text and len(embeddings) > 0:
                return embeddings[0]
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Error embedding text: {e}")
            raise
    
    def embed_images(self, images: Union[str, Image.Image, List[Union[str, Image.Image]]]) -> np.ndarray:
        """
        Embed image(s) using CLIP image encoder.
        
        Args:
            images: Single image, list of images
                   Can be PIL Image, filepath string, or URL
            
        Returns:
            Embeddings array of shape (N, 512) or (512,) for single image
        """
        if not isinstance(images, list):
            images = [images]
            single_image = True
        else:
            single_image = False
        
        try:
            # Load images
            image_objects = []
            for img in images:
                if isinstance(img, Image.Image):
                    image_objects.append(img)
                elif isinstance(img, str):
                    if img.startswith(('http://', 'https://')):
                        # URL - download
                        import requests
                        response = requests.get(img, timeout=5)
                        image_objects.append(Image.open(io.BytesIO(response.content)))
                    else:
                        # File path
                        image_objects.append(Image.open(img))
                else:
                    logger.warning(f"Unsupported image type: {type(img)}")
                    continue
            
            if not image_objects:
                logger.error("No valid images to embed")
                return np.array([])
            
            embeddings = []
            
            # Process in batches
            for i in range(0, len(image_objects), self.batch_size):
                batch = image_objects[i : i + self.batch_size]
                
                # Preprocess images
                processed_images = []
                for img in batch:
                    try:
                        if img.mode != 'RGB':
                            img = img.convert('RGB')
                        processed_images.append(self.preprocess(img))
                    except Exception as e:
                        logger.warning(f"Error preprocessing image: {e}")
                        continue
                
                if not processed_images:
                    continue
                
                image_tensors = torch.stack(processed_images).to(self.device)
                
                # Encode
                with torch.no_grad():
                    image_features = self.model.encode_image(image_tensors)
                    # Normalize
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                embeddings.append(image_features.cpu().numpy())
            
            embeddings = np.vstack(embeddings) if embeddings else np.array([])
            
            if single_image and len(embeddings) > 0:
                return embeddings[0]
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Error embedding images: {e}")
            raise
    
    def embed_batch(self, texts: List[str] = None, images: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Embed texts and images in batch mode.
        
        Returns:
            Tuple of (text_embeddings, image_embeddings)
        """
        text_embeddings = self.embed_text(texts) if texts else np.array([])
        image_embeddings = self.embed_images(images) if images else np.array([])
        
        return text_embeddings, image_embeddings
    
    def compute_similarity(self, text_embeddings: np.ndarray, image_embeddings: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between text and image embeddings.
        Both should be normalized (unit vectors).
        
        Returns:
            Similarity matrix of shape (len(texts), len(images))
        """
        # Cosine similarity = normalized_a @ normalized_b.T
        similarities = text_embeddings @ image_embeddings.T
        return similarities
    
    def get_embedding_dimension(self) -> int:
        """Return embedding dimension."""
        return self.embedding_dim


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    embedder = CLIPEmbedder(device="cpu")  # Use CPU for demo
    
    # Example: embed text
    text_embedding = embedder.embed_text("A dog playing in a park")
    print(f"✓ Text embedding shape: {text_embedding.shape}")
    
    # Example: embed image
    # image_embedding = embedder.embed_images("path/to/image.jpg")
    # print(f"✓ Image embedding shape: {image_embedding.shape}")
