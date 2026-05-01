"""
MediaExtractor: Extracts and downloads media from Wikipedia articles.

This module handles:
- Image extraction and download from Wikimedia Commons
- Audio reference extraction
- Video reference extraction
- Metadata preservation for each media item

CRITICAL: Media extraction enables cross-modal retrieval.
System needs to:
1. Associate images with text chunks
2. Index audio/video references separately
3. Enable image queries to retrieve related text
Without media extraction, system is TEXT-ONLY (violates multimodal requirement).
"""

import logging
import os
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import requests
from urllib.parse import urlparse, quote

logger = logging.getLogger(__name__)


@dataclass
class MediaItem:
    """Represents a media item (image, audio, video) with metadata."""
    media_type: str  # "image", "audio", "video"
    url: str
    title: str
    description: str = ""
    source: str = "wikipedia"
    article_title: str = ""
    license: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "media_type": self.media_type,
            "url": self.url,
            "title": self.title,
            "description": self.description,
            "source": self.source,
            "article_title": self.article_title,
            "license": self.license,
        }


class MediaExtractor:
    """
    Extracts media from Wikipedia articles.
    
    Process:
    1. Parse Wikipedia HTML for embedded images
    2. Query Wikimedia Commons API for metadata
    3. Download or reference media files
    4. Extract captions and source information
    5. Preserve licensing metadata
    """
    
    WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
    WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
    
    def __init__(self, download_media: bool = False, media_cache_dir: Optional[str] = None):
        """
        Initialize MediaExtractor.
        
        Args:
            download_media: If True, download media files locally
            media_cache_dir: Directory to cache downloaded media
        """
        self.download_media = download_media
        self.media_cache_dir = Path(media_cache_dir) if media_cache_dir else Path("./media_cache")
        
        if self.download_media:
            self.media_cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "MultimodalRAG/1.0"
        })
    
    def extract_media_from_article(self, article_title: str, page_id: int) -> Dict[str, List[MediaItem]]:
        """
        Extract all media from Wikipedia article.
        
        Returns:
            Dictionary with keys: "images", "audio", "video"
            Each containing list of MediaItem objects
        """
        media_dict = {
            "images": [],
            "audio": [],
            "video": [],
        }
        
        try:
            # Extract images
            images = self._extract_images(page_id, article_title)
            media_dict["images"].extend(images)
            
            # Extract audio references
            audio = self._extract_audio(page_id, article_title)
            media_dict["audio"].extend(audio)
            
            # Extract video references
            video = self._extract_video(page_id, article_title)
            media_dict["video"].extend(video)
            
            logger.info(
                f"✓ Extracted media from '{article_title}': "
                f"{len(images)} images, {len(audio)} audio, {len(video)} video"
            )
            
        except Exception as e:
            logger.error(f"Error extracting media from {article_title}: {e}")
        
        return media_dict
    
    def _extract_images(self, page_id: int, article_title: str) -> List[MediaItem]:
        """
        Extract images from Wikipedia article using API.
        
        Returns:
            List of MediaItem objects for images
        """
        images = []
        
        try:
            params = {
                "action": "query",
                "format": "json",
                "pageids": page_id,
                "prop": "images|imageinfo",
                "iiprop": "url|metadata|extmetadata",
                "iilimit": 50,
            }
            
            response = self.session.get(
                self.WIKIPEDIA_API_URL,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            pages = data.get("query", {}).get("pages", {})
            
            if str(page_id) not in pages:
                return images
            
            image_titles = pages[str(page_id)].get("images", [])
            
            for img in image_titles:
                img_title = img.get("title", "")
                
                # Filter out link arrows, logos, etc.
                if any(skip in img_title.lower() for skip in ["link", "logo", "arrow", "icon"]):
                    continue
                
                # Fetch detailed image info
                media_item = self._fetch_image_info(img_title, article_title)
                if media_item:
                    images.append(media_item)
            
        except Exception as e:
            logger.warning(f"Error extracting images: {e}")
        
        return images
    
    def _fetch_image_info(self, image_title: str, article_title: str) -> Optional[MediaItem]:
        """
        Fetch detailed information about an image from Wikimedia Commons.
        """
        try:
            params = {
                "action": "query",
                "format": "json",
                "titles": image_title,
                "prop": "imageinfo|extmetadata",
                "iiprop": "url|size",
                "iiextmetadatafilter": "Artist|LicenseShortName|ImageDescription",
            }
            
            response = self.session.get(
                self.WIKIMEDIA_API_URL,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            pages = data.get("query", {}).get("pages", {})
            
            if not pages:
                return None
            
            page = list(pages.values())[0]
            images = page.get("imageinfo", [])
            
            if not images:
                return None
            
            img_info = images[0]
            url = img_info.get("url", "")
            
            # Extract metadata
            extmetadata = page.get("extmetadata", {})
            description = extmetadata.get("ImageDescription", {}).get("value", "")
            artist = extmetadata.get("Artist", {}).get("value", "")
            license_info = extmetadata.get("LicenseShortName", {}).get("value", "")
            
            media_item = MediaItem(
                media_type="image",
                url=url,
                title=image_title,
                description=description or artist,
                article_title=article_title,
                license=license_info,
            )
            
            # Download if requested
            if self.download_media and url:
                self._download_media(url, media_item)
            
            return media_item
            
        except Exception as e:
            logger.debug(f"Error fetching image info for {image_title}: {e}")
            return None
    
    def _extract_audio(self, page_id: int, article_title: str) -> List[MediaItem]:
        """
        Extract audio references from Wikipedia article.
        
        Looks for:
        - Embedded audio players in templates
        - Prononciation guides
        - Audio samples of music, speech, etc.
        """
        audio_items = []
        
        try:
            # Query for templates that might contain audio
            params = {
                "action": "query",
                "format": "json",
                "pageids": page_id,
                "prop": "wikitext",
                "iwaction": "full",
            }
            
            response = self.session.get(
                self.WIKIPEDIA_API_URL,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            pages = data.get("query", {}).get("pages", {})
            
            if str(page_id) not in pages:
                return audio_items
            
            wikitext = pages[str(page_id)].get("wikitext", "")
            
            # Extract audio file references (crude regex extraction)
            import re
            audio_files = re.findall(r'\[\[File:([^|\]]*\.(?:ogg|mp3|wav|flac))', wikitext, re.IGNORECASE)
            
            for audio_file in set(audio_files):
                media_item = self._fetch_audio_info(audio_file, article_title)
                if media_item:
                    audio_items.append(media_item)
            
        except Exception as e:
            logger.warning(f"Error extracting audio: {e}")
        
        return audio_items
    
    def _fetch_audio_info(self, audio_title: str, article_title: str) -> Optional[MediaItem]:
        """Fetch information about audio file from Wikimedia."""
        try:
            params = {
                "action": "query",
                "format": "json",
                "titles": f"File:{audio_title}" if not audio_title.startswith("File:") else audio_title,
                "prop": "imageinfo|extmetadata",
                "iiprop": "url",
            }
            
            response = self.session.get(
                self.WIKIMEDIA_API_URL,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            pages = data.get("query", {}).get("pages", {})
            
            if not pages:
                return None
            
            page = list(pages.values())[0]
            images = page.get("imageinfo", [])
            
            if not images:
                return None
            
            img_info = images[0]
            url = img_info.get("url", "")
            
            if url:
                media_item = MediaItem(
                    media_type="audio",
                    url=url,
                    title=audio_title,
                    article_title=article_title,
                )
                
                if self.download_media:
                    self._download_media(url, media_item)
                
                return media_item
            
        except Exception as e:
            logger.debug(f"Error fetching audio info: {e}")
        
        return None
    
    def _extract_video(self, page_id: int, article_title: str) -> List[MediaItem]:
        """
        Extract video references from Wikipedia article.
        
        Looks for embedded video players and video file references.
        """
        video_items = []
        
        try:
            # Look for video file extensions in wikitext
            params = {
                "action": "query",
                "format": "json",
                "pageids": page_id,
                "prop": "wikitext",
            }
            
            response = self.session.get(
                self.WIKIPEDIA_API_URL,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            pages = data.get("query", {}).get("pages", {})
            
            if str(page_id) not in pages:
                return video_items
            
            wikitext = pages[str(page_id)].get("wikitext", "")
            
            # Extract video file references
            import re
            video_files = re.findall(r'\[\[File:([^|\]]*\.(?:webm|mp4|ogv|mkv))', wikitext, re.IGNORECASE)
            
            for video_file in set(video_files):
                media_item = self._fetch_video_info(video_file, article_title)
                if media_item:
                    video_items.append(media_item)
            
        except Exception as e:
            logger.warning(f"Error extracting video: {e}")
        
        return video_items
    
    def _fetch_video_info(self, video_title: str, article_title: str) -> Optional[MediaItem]:
        """Fetch information about video file from Wikimedia."""
        try:
            params = {
                "action": "query",
                "format": "json",
                "titles": f"File:{video_title}" if not video_title.startswith("File:") else video_title,
                "prop": "imageinfo|extmetadata",
                "iiprop": "url",
            }
            
            response = self.session.get(
                self.WIKIMEDIA_API_URL,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            pages = data.get("query", {}).get("pages", {})
            
            if not pages:
                return None
            
            page = list(pages.values())[0]
            images = page.get("imageinfo", [])
            
            if not images:
                return None
            
            img_info = images[0]
            url = img_info.get("url", "")
            
            if url:
                media_item = MediaItem(
                    media_type="video",
                    url=url,
                    title=video_title,
                    article_title=article_title,
                )
                
                if self.download_media:
                    self._download_media(url, media_item)
                
                return media_item
            
        except Exception as e:
            logger.debug(f"Error fetching video info: {e}")
        
        return None
    
    def _download_media(self, url: str, media_item: MediaItem) -> bool:
        """
        Download media file to cache directory.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            response = self.session.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            # Create safe filename
            parsed_url = urlparse(url)
            filename = Path(parsed_url.path).name or f"{media_item.media_type}_{hash(url)}"
            
            filepath = self.media_cache_dir / media_item.media_type / filename
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            # Download file
            with open(filepath, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            
            logger.debug(f"✓ Downloaded: {filepath}")
            return True
            
        except Exception as e:
            logger.warning(f"Failed to download {url}: {e}")
            return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    extractor = MediaExtractor(download_media=False)
    
    # Example: Extract media from article
    media = extractor.extract_media_from_article("Artificial_intelligence", 33971)
    print(f"Found {len(media['images'])} images, "
          f"{len(media['audio'])} audio, {len(media['video'])} videos")
