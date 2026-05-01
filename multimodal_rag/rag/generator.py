"""RAG Generator: response generation using retrieved context."""

import logging
from typing import List, Dict, Optional

from retrieval.retriever import RetrievalResult
from config import RAG_CONFIG, API_CONFIG

logger = logging.getLogger(__name__)


class RAGGenerator:
    """
    Generates grounded responses using retrieved context.
    
    CRITICAL: No hallucinations. Response is ONLY from retrieved chunks.
    
    Process:
    1. Assemble retrieved chunks into context
    2. Format citations
    3. Generate response (template-based or LLM-based)
    4. Include media references
    """
    
    def __init__(self, use_llm: bool = False):
        """
        Initialize generator.
        
        Args:
            use_llm: If True, use LLM for generation. If False, use templates.
        """
        self.use_llm = use_llm
        self.max_context_length = RAG_CONFIG.get("max_context_length", 2000)
        self.include_citations = RAG_CONFIG.get("include_citations", True)
        self.include_media_refs = RAG_CONFIG.get("include_media_refs", True)
    
    def generate(
        self,
        query: str,
        retrieved_results: List[RetrievalResult],
    ) -> Dict[str, str]:
        """
        Generate response from retrieved context.
        
        Args:
            query: Original query
            retrieved_results: Results from retrieval
            
        Returns:
            Dictionary with response, citations, media_refs
        """
        if not retrieved_results:
            return {
                "response": "No relevant information found in knowledge base.",
                "citations": [],
                "media_refs": [],
            }
        
        try:
            # Assemble context
            context = self._assemble_context(retrieved_results)
            
            # Extract citations
            citations = self._extract_citations(retrieved_results)
            
            # Extract media references
            media_refs = self._extract_media_refs(retrieved_results)
            
            # Generate response
            if self.use_llm:
                response = self._generate_with_llm(query, context, citations)
            else:
                response = self._generate_with_template(query, context, citations, media_refs)
            
            result = {
                "response": response,
                "citations": citations,
                "media_refs": media_refs,
                "retrieval_quality": {
                    "num_sources": len(set(c["article"] for c in citations)),
                    "avg_score": sum(r.score for r in retrieved_results) / len(retrieved_results),
                },
            }
            
            logger.info(f"✓ Generated response with {len(citations)} citations")
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {"response": "Error generating response", "citations": [], "media_refs": []}
    
    def _assemble_context(self, results: List[RetrievalResult]) -> str:
        """Assemble retrieved chunks into context string."""
        context_parts = []
        total_length = 0
        
        for result in results:
            chunk_text = f"\n[{result.metadata.get('section', 'Unknown')}] {result.content}"
            chunk_length = len(chunk_text)
            
            if total_length + chunk_length > self.max_context_length:
                break
            
            context_parts.append(chunk_text)
            total_length += chunk_length
        
        return "\n".join(context_parts)
    
    def _extract_citations(self, results: List[RetrievalResult]) -> List[Dict]:
        """Extract citation information."""
        citations = []
        seen = set()
        
        for result in results:
            article = result.metadata.get("article_title", "Unknown")
            section = result.metadata.get("section", "")
            
            # Avoid duplicate citations
            cite_key = f"{article}::{section}"
            if cite_key not in seen and self.include_citations:
                citations.append({
                    "article": article,
                    "section": section,
                    "url": result.metadata.get("source_url", ""),
                    "score": result.score,
                })
                seen.add(cite_key)
        
        return citations
    
    def _extract_media_refs(self, results: List[RetrievalResult]) -> List[Dict]:
        """Extract media references from results."""
        media_refs = []
        
        if not self.include_media_refs:
            return media_refs
        
        # Collect by modality
        images, audio, video = [], [], []
        seen_urls = set()

        def _normalize_modality(m: Optional[str]) -> str:
            if not m:
                return "text"
            m = m.lower()
            if m in ("photos", "photos", "photo", "images", "image", "image_caption"):
                return "image"
            if m in ("videos", "video", "video_ref", "videos_ref"):
                return "video"
            if m in ("audio", "audio_ref"):
                return "audio"
            return m
        
        for result in results:
            modality = _normalize_modality(result.modality)

            if modality == "image":
                # Prefer local_path (ingested corpus) or explicit media urls if present
                local_path = result.metadata.get("local_path") or result.metadata.get("file")
                media_urls = result.metadata.get("source_urls_media") or result.metadata.get("media_urls")

                if local_path:
                    # Normalize and strip redundant leading data/ or ./data/
                    lp = local_path.lstrip().lstrip('./')
                    if lp.startswith('data/'):
                        lp = lp[len('data/'):]
                    # Serve via API media endpoint
                    url = f"/media/{lp.lstrip('/')}"
                elif media_urls and isinstance(media_urls, (list, tuple)) and media_urls:
                    url = media_urls[0]
                else:
                    # Fallback to generic source_url (may be article page)
                    url = result.metadata.get("source_url", "")
                # Build absolute URL if possible
                if url and url.startswith("/"):
                    host = API_CONFIG.get("host", "127.0.0.1")
                    if host in ("0.0.0.0", "::"):
                        host = "127.0.0.1"
                    port = API_CONFIG.get("port", 8000)
                    url = f"http://{host}:{port}{url}"

                # Deduplicate by URL
                if url and url in seen_urls:
                    continue
                if url:
                    seen_urls.add(url)

                images.append({
                    "url": url,
                    "title": result.metadata.get("title", ""),
                    "article": result.metadata.get("article_title", ""),
                })
            elif modality == "audio":
                audio.append({
                    "url": result.metadata.get("source_url", ""),
                    "title": result.metadata.get("title", ""),
                })
            elif modality == "video":
                # Prefer local_path or media_urls for video as well
                local_path = result.metadata.get("local_path") or result.metadata.get("file")
                media_urls = result.metadata.get("source_urls_media") or result.metadata.get("media_urls")

                if local_path:
                    lp = local_path.lstrip().lstrip('./')
                    if lp.startswith('data/'):
                        lp = lp[len('data/'):]
                    url = f"/media/{lp.lstrip('/')}"
                elif media_urls and isinstance(media_urls, (list, tuple)) and media_urls:
                    url = media_urls[0]
                else:
                    url = result.metadata.get("source_url", "")
                # Build absolute URL if needed
                if url and url.startswith("/"):
                    host = API_CONFIG.get("host", "127.0.0.1")
                    if host in ("0.0.0.0", "::"):
                        host = "127.0.0.1"
                    port = API_CONFIG.get("port", 8000)
                    url = f"http://{host}:{port}{url}"

                if url and url in seen_urls:
                    continue
                if url:
                    seen_urls.add(url)

                video.append({
                    "url": url,
                    "title": result.metadata.get("title", ""),
                })
        
        if images:
            media_refs.append({"type": "images", "count": len(images), "items": images[:3]})
        if audio:
            media_refs.append({"type": "audio", "count": len(audio), "items": audio[:2]})
        if video:
            media_refs.append({"type": "video", "count": len(video), "items": video[:2]})
        
        return media_refs
    
    def _generate_with_template(
        self,
        query: str,
        context: str,
        citations: List[Dict],
        media_refs: List[Dict],
    ) -> str:
        """Generate response using template."""
        response = f"Based on the retrieved information about '{query}':\n\n"
        response += context
        
        if citations:
            response += "\n\n**Sources:**\n"
            for cite in citations:
                response += f"- {cite['article']}"
                if cite['section']:
                    response += f" ({cite['section']})"
                response += f" [Confidence: {cite['score']:.2f}]\n"
        
        if media_refs:
            response += "\n**Related Media:**\n"
            for media in media_refs:
                response += f"- {media['count']} {media['type']}\n"
        
        return response
    
    def _generate_with_llm(self, query: str, context: str, citations: List[Dict]) -> str:
        """Generate response using LLM (requires LLM integration)."""
        # Would integrate with OpenAI, Anthropic, etc.
        # For now, return template-based response
        return self._generate_with_template(query, context, citations, [])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    generator = RAGGenerator(use_llm=False)
    print("RAG Generator initialized")
