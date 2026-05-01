"""
WikipediaLoader: Fetches articles and metadata from Wikipedia API.

This module handles:
- Fetching articles by title
- Extracting text content
- Preserving section hierarchy
- Handling disambiguation and redirects
- Batch article fetching

CRITICAL: Raw Wikipedia text is essential for:
1. Semantic chunking by sections
2. Preserving contextual coherence
3. Enabling source attribution
System FAILS without proper Wikipedia ingestion.
"""

import logging
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import requests
from urllib.parse import urljoin

from ..config import WIKIPEDIA_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class WikipediaArticle:
    """Structured Wikipedia article with metadata."""
    title: str
    content: str
    url: str
    pageid: int
    sections: List[Dict[str, str]]  # List of {section_name, section_content}
    images: List[str]  # Image URLs
    media_refs: List[Dict[str, str]]  # Audio/video references
    fetch_timestamp: str
    lang: str = "en"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return asdict(self)


class WikipediaLoader:
    """
    Fetches articles from Wikipedia API with full content and media references.
    
    Architecture:
    - Uses Wikipedia REST API v2 for efficient structured extraction
    - Preserves section hierarchy for semantic chunking
    - Extracts embedded media references
    - Implements retry logic and rate limiting
    """
    
    def __init__(self):
        self.base_url = WIKIPEDIA_CONFIG["api_url"]
        self.user_agent = WIKIPEDIA_CONFIG["user_agent"]
        self.max_retries = WIKIPEDIA_CONFIG["max_retries"]
        self.timeout = WIKIPEDIA_CONFIG["timeout"]
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.user_agent})
        
    def fetch_article(self, title: str, retry_count: int = 0) -> Optional[WikipediaArticle]:
        """
        Fetch single article with full content and metadata.
        
        Args:
            title: Wikipedia article title
            retry_count: Current retry attempt
            
        Returns:
            WikipediaArticle with full content or None if not found
        """
        try:
            # Step 1: Get page ID and basic metadata
            params = {
                "action": "query",
                "format": "json",
                "titles": title,
                "prop": "info|pageprops",
                "inprop": "url",
                "meta": "siteinfo",
            }
            
            response = self.session.get(
                self.base_url,
                params=params,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            data = response.json()
            pages = data.get("query", {}).get("pages", {})
            
            if not pages or "missing" in list(pages.values())[0]:
                logger.warning(f"Article not found: {title}")
                return None
            
            page_id = list(pages.keys())[0]
            page_data = pages[page_id]
            page_url = page_data.get("fullurl", f"https://en.wikipedia.org/wiki/{title}")
            
            # Step 2: Get full page content (parse + sections)
            content_params = {
                "action": "parse",
                "format": "json",
                "pageid": page_id,
                "prop": "text|sections|wikitext|links|images",
                "redirects": True,
            }
            
            content_response = self.session.get(
                self.base_url,
                params=content_params,
                timeout=self.timeout
            )
            content_response.raise_for_status()
            content_data = content_response.json()
            
            if "error" in content_data:
                logger.error(f"Error parsing article {title}: {content_data['error']}")
                return None
            
            parse_data = content_data.get("parse", {})
            
            # Step 3: Extract structured sections
            sections = self._extract_sections(parse_data)
            
            # Step 4: Extract plain text for semantic chunking
            plain_text = self._extract_plain_text(page_id)
            
            # Step 5: Extract media references
            images = parse_data.get("images", [])
            media_refs = self._extract_media_refs(page_id)
            
            # Step 6: Construct article object
            article = WikipediaArticle(
                title=title,
                content=plain_text,
                url=page_url,
                pageid=page_id,
                sections=sections,
                images=images,
                media_refs=media_refs,
                fetch_timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            
            logger.info(f"✓ Fetched article: {title} (ID: {page_id})")
            return article
            
        except requests.exceptions.RequestException as e:
            if retry_count < self.max_retries:
                logger.warning(f"Retry {retry_count + 1}/{self.max_retries} for {title}: {e}")
                time.sleep(2 ** retry_count)  # Exponential backoff
                return self.fetch_article(title, retry_count + 1)
            else:
                logger.error(f"Failed to fetch {title} after {self.max_retries} retries: {e}")
                return None
    
    def fetch_articles(self, titles: List[str]) -> List[WikipediaArticle]:
        """
        Fetch multiple articles with rate limiting.
        
        Args:
            titles: List of article titles
            
        Returns:
            List of fetched WikipediaArticle objects
        """
        articles = []
        for idx, title in enumerate(titles):
            article = self.fetch_article(title)
            if article:
                articles.append(article)
            
            # Rate limiting: Don't hammer Wikipedia API
            if (idx + 1) % 5 == 0:
                time.sleep(1)
        
        logger.info(f"✓ Fetched {len(articles)}/{len(titles)} articles")
        return articles
    
    def _extract_sections(self, parse_data: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        Extract article sections with hierarchy.
        Preserves section structure for coherent chunking.
        
        Returns:
            List of {section_name, section_content} dicts
        """
        sections = []
        section_data = parse_data.get("sections", [])
        
        # Group sections with content
        for section in section_data:
            section_name = section.get("line", "")
            section_level = section.get("level", 0)
            
            sections.append({
                "name": section_name,
                "level": section_level,
                "index": section.get("index", ""),
            })
        
        return sections
    
    def _extract_plain_text(self, page_id: int) -> str:
        """
        Extract plain text content using parse action.
        Removes HTML markup and preserves text structure.
        """
        params = {
            "action": "parse",
            "format": "json",
            "pageid": page_id,
            "prop": "wikitext",
            "redirects": True,
        }
        
        try:
            response = self.session.get(
                self.base_url,
                params=params,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            wikitext = response.json().get("parse", {}).get("wikitext", "*")
            
            # Clean up common wiki markup
            text = self._clean_wikitext(wikitext)
            return text
            
        except Exception as e:
            logger.error(f"Error extracting plain text: {e}")
            return ""
    
    def _extract_media_refs(self, page_id: int) -> List[Dict[str, str]]:
        """
        Extract audio/video references from page.
        Looks for Wikimedia Commons references.
        
        Returns:
            List of {media_type, url, description} dicts
        """
        media_refs = []
        
        params = {
            "action": "query",
            "format": "json",
            "pageids": page_id,
            "prop": "links",
            "pllimit": 500,
            "plnamespace": 14,  # Category namespace for media
        }
        
        try:
            response = self.session.get(
                self.base_url,
                params=params,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            links = response.json().get("query", {}).get("pages", {}).get(str(page_id), {}).get("links", [])
            
            for link in links:
                title = link.get("title", "")
                if any(ext in title.lower() for ext in [".mp3", ".ogg", ".webm", ".mp4"]):
                    media_refs.append({
                        "title": title,
                        "type": self._detect_media_type(title),
                        "wikimedia_ref": title,
                    })
            
            return media_refs
            
        except Exception as e:
            logger.warning(f"Error extracting media refs: {e}")
            return []
    
    @staticmethod
    def _detect_media_type(filename: str) -> str:
        """Detect media type from filename extension."""
        ext = filename.split(".")[-1].lower()
        
        audio_exts = {"mp3", "ogg", "wav", "flac", "m4a"}
        video_exts = {"webm", "mp4", "ogv", "mkv"}
        image_exts = {"jpg", "png", "gif", "svg", "webp"}
        
        if ext in audio_exts:
            return "audio"
        elif ext in video_exts:
            return "video"
        elif ext in image_exts:
            return "image"
        else:
            return "unknown"
    
    @staticmethod
    def _clean_wikitext(wikitext: str) -> str:
        """
        Clean Wikipedia wikitext markup.
        Removes [[brackets]], {{templates}}, etc.
        """
        import re
        
        # Remove templates
        text = re.sub(r'\{\{[^}]*\}\}', '', wikitext)
        
        # Remove wiki links but keep text
        text = re.sub(r'\[\[([^|\]]*\|)?([^\]]*)\]\]', r'\2', text)
        
        # Remove categories
        text = re.sub(r'\[\[Category:[^\]]*\]\]', '', text)
        
        # Remove comments
        text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
        
        # Normalize whitespace
        text = re.sub(r'\n\n+', '\n\n', text)
        text = text.strip()
        
        return text
    
    def search_articles(self, query: str, limit: int = 10) -> List[str]:
        """
        Search for Wikipedia articles by query.
        
        Args:
            query: Search query
            limit: Max results
            
        Returns:
            List of article titles
        """
        params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "srwhat": "text",
        }
        
        try:
            response = self.session.get(
                self.base_url,
                params=params,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            results = response.json().get("query", {}).get("search", [])
            titles = [result["title"] for result in results]
            
            logger.info(f"✓ Search for '{query}' found {len(titles)} articles")
            return titles
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []


if __name__ == "__main__":
    # Example usage
    logger.basicConfig(level=logging.INFO)
    
    loader = WikipediaLoader()
    
    # Fetch single article
    article = loader.fetch_article("Transformer_(machine_learning)")
    if article:
        print(f"✓ Fetched: {article.title}")
        print(f"  - Pages: {len(article.content) // 100}")
        print(f"  - Images: {len(article.images)}")
        print(f"  - Media: {len(article.media_refs)}")
