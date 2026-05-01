"""
SemanticChunker: Chunks Wikipedia articles preserving semantic structure.

CRITICAL: Chunking strategy directly impacts:
1. **Semantic Coherence**: Section-aware chunking preserves context
2. **Embedding Quality**: Coherent chunks embed better than random splits
3. **Retrieval Accuracy**: Related content stays together
4. **Citation Precision**: Can cite specific sections

System FAILS without semantic chunking because:
- Random fixed-size chunks break context
- Cross-section boundaries lose coherence
- Embeddings lose semantic meaning
- Impossible to attribute retrieved content

Strategy:
- Chunk by Wikipedia section hierarchy
- Respect subsection boundaries
- Merge small sections for minimum coherence
- Add overlap for continuity
- Preserve section titles for context
"""

import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import re

from config import CHUNKING_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """
    Represents a semantic chunk from an article.
    
    Attributes:
        content: The text content of the chunk
        article_title: Title of source article
        section: Section name from Wikipedia
        subsection: Subsection name (if applicable)
        start_idx: Character index in original document
        end_idx: Character index in original document
        chunk_id: Unique identifier (article_title:section:chunk_num)
        modality: "text" for all chunks (individual media gets their own modality)
        token_count: Approximate token count (for large model compatibility)
    """
    content: str
    article_title: str
    section: str
    subsection: str = ""
    start_idx: int = 0
    end_idx: int = 0
    chunk_id: str = ""
    modality: str = "text"
    token_count: int = 0
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for storage."""
        return {
            "content": self.content,
            "article_title": self.article_title,
            "section": self.section,
            "subsection": self.subsection,
            "start_idx": self.start_idx,
            "end_idx": self.end_idx,
            "chunk_id": self.chunk_id,
            "modality": self.modality,
            "token_count": self.token_count,
            "metadata": self.metadata,
        }


class SemanticChunker:
    """
    Chunks Wikipedia articles by semantic structure (sections, subsections).
    
    Process:
    1. Parse article into sections using Wikipedia == Section == format
    2. Split sections into logical subsections
    3. For each subsection:
       a. If too large: split by paragraphs with overlap
       b. If too small: merge with adjacent sections
       c. Add section context to chunk
    4. Generate chunk IDs and metadata
    
    Why section-aware chunking:
    - Preserves topic coherence (all info about one topic stays together)
    - Enables precise citations (can say "from Tensorflow section")
    - Improves embedding quality (related concepts grouped)
    - Maintains Wikipedia's editorial structure
    """
    
    def __init__(self):
        self.max_chunk_length = CHUNKING_CONFIG.get("max_chunk_length", 512)
        self.min_chunk_length = CHUNKING_CONFIG.get("min_chunk_length", 100)
        self.overlap = CHUNKING_CONFIG.get("overlap", 50)
        self.split_by_section = CHUNKING_CONFIG.get("split_by_section", True)
    
    def chunk_article(
        self,
        content: str,
        article_title: str,
        sections: Optional[List[Dict]] = None,
    ) -> List[Chunk]:
        """
        Chunk a Wikipedia article into semantic chunks.
        
        Args:
            content: Full article text
            article_title: Title of article
            sections: List of section metadata from Wikipedia API
            
        Returns:
            List of Chunk objects
        """
        chunks = []
        
        try:
            if self.split_by_section and sections:
                # Use Wikipedia section structure
                chunks = self._chunk_by_sections_structured(content, article_title, sections)
            else:
                # Fallback: paragraph-based chunking
                chunks = self._chunk_by_paragraphs(content, article_title)
            
            # Generate chunk IDs
            for idx, chunk in enumerate(chunks):
                chunk.chunk_id = f"{article_title}::{chunk.section}::{idx}"
                chunk.token_count = self._estimate_tokens(chunk.content)
            
            logger.info(f"✓ Chunked '{article_title}' into {len(chunks)} semantic chunks")
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error chunking article {article_title}: {e}")
            # Fallback to simple chunking
            return self._chunk_by_paragraphs(content, article_title)
    
    def _chunk_by_sections_structured(
        self,
        content: str,
        article_title: str,
        sections: List[Dict],
    ) -> List[Chunk]:
        """
        Chunk by Wikipedia section hierarchy.
        
        Process:
        1. Split content by == Section == markers
        2. Group by section level
        3. Create chunks preserving hierarchy
        """
        chunks = []
        
        # Split by Wikipedia section headers (== Section ==)
        # Pattern: == SectionName == or === SubsectionName ===
        section_pattern = r'^(=+)\s+([^=]+)\s+\1\s*$'
        
        lines = content.split('\n')
        current_section = "Introduction"
        current_subsection = ""
        current_content = []
        current_char_pos = 0
        
        for line_num, line in enumerate(lines):
            match = re.match(section_pattern, line)
            
            if match:
                # Found a section header
                level = len(match.group(1))  # Number of = signs
                section_title = match.group(2).strip()
                
                # Save previous section if it has content
                if current_content:
                    chunk_text = '\n'.join(current_content).strip()
                    if len(chunk_text) >= self.min_chunk_length:
                        chunk = Chunk(
                            content=chunk_text,
                            article_title=article_title,
                            section=current_section,
                            subsection=current_subsection,
                            start_idx=current_char_pos,
                            end_idx=current_char_pos + len(chunk_text),
                        )
                        chunks.append(chunk)
                
                # Update section hierarchy
                if level == 2:  # == Main Section ==
                    current_section = section_title
                    current_subsection = ""
                elif level == 3:  # === Subsection ===
                    current_subsection = section_title
                
                current_content = []
                current_char_pos += len(line) + 1
                
            else:
                # Accumulate content
                current_content.append(line)
                current_char_pos += len(line) + 1
        
        # Don't forget last section
        if current_content:
            chunk_text = '\n'.join(current_content).strip()
            if len(chunk_text) >= self.min_chunk_length:
                chunk = Chunk(
                    content=chunk_text,
                    article_title=article_title,
                    section=current_section,
                    subsection=current_subsection,
                    start_idx=current_char_pos,
                    end_idx=current_char_pos + len(chunk_text),
                )
                chunks.append(chunk)
        
        # Post-process: merge small sections, split large ones
        chunks = self._post_process_chunks(chunks)
        
        return chunks
    
    def _chunk_by_paragraphs(self, content: str, article_title: str) -> List[Chunk]:
        """
        Fallback: chunk by paragraphs when section structure not available.
        
        Process:
        1. Split by blank lines (paragraphs)
        2. Group paragraphs to reach target chunk size
        3. Add overlap for continuity
        """
        chunks = []
        paragraphs = content.split('\n\n')
        
        current_chunk = []
        current_char_pos = 0
        chunk_size = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_len = len(para)
            
            # If adding this paragraph exceeds max_chunk_length, save chunk
            if chunk_size + para_len > self.max_chunk_length and current_chunk:
                chunk_text = '\n\n'.join(current_chunk).strip()
                if len(chunk_text) >= self.min_chunk_length:
                    chunk = Chunk(
                        content=chunk_text,
                        article_title=article_title,
                        section="Main",
                        start_idx=current_char_pos,
                        end_idx=current_char_pos + len(chunk_text),
                    )
                    chunks.append(chunk)
                
                # Add overlap: keep last paragraph(s) for context
                overlap_text = current_chunk[-1] if current_chunk else ""
                current_chunk = [overlap_text] if overlap_text else []
                chunk_size = len(overlap_text)
                current_char_pos += len(chunk_text)
            
            current_chunk.append(para)
            chunk_size += para_len + 2  # +2 for newlines
        
        # Don't forget last chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk).strip()
            if len(chunk_text) >= self.min_chunk_length:
                chunk = Chunk(
                    content=chunk_text,
                    article_title=article_title,
                    section="Main",
                    start_idx=current_char_pos,
                    end_idx=current_char_pos + len(chunk_text),
                )
                chunks.append(chunk)
        
        return chunks
    
    def _post_process_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Post-process chunks:
        1. Merge very small chunks with adjacent ones
        2. Split very large chunks
        3. Add context from section titles
        """
        if not chunks:
            return chunks
        
        processed = []
        i = 0
        
        while i < len(chunks):
            chunk = chunks[i]
            
            # If chunk too small, merge with next
            if len(chunk.content) < self.min_chunk_length and i < len(chunks) - 1:
                next_chunk = chunks[i + 1]
                merged_content = chunk.content + "\n\n" + next_chunk.content
                
                merged = Chunk(
                    content=merged_content,
                    article_title=chunk.article_title,
                    section=chunk.section,
                    subsection=chunk.subsection,
                    start_idx=chunk.start_idx,
                    end_idx=next_chunk.end_idx,
                )
                processed.append(merged)
                i += 2
                continue
            
            # If chunk too large, split by paragraphs
            if len(chunk.content) > self.max_chunk_length * 1.5:
                split_chunks = self._split_large_chunk(chunk)
                processed.extend(split_chunks)
            else:
                processed.append(chunk)
            
            i += 1
        
        return processed
    
    def _split_large_chunk(self, chunk: Chunk) -> List[Chunk]:
        """Split a chunk that's too large."""
        result = []
        paragraphs = chunk.content.split('\n\n')
        
        current_content = []
        current_size = 0
        start_idx = chunk.start_idx
        
        for para in paragraphs:
            para_len = len(para)
            
            if current_size + para_len > self.max_chunk_length and current_content:
                chunk_text = '\n\n'.join(current_content)
                result.append(Chunk(
                    content=chunk_text,
                    article_title=chunk.article_title,
                    section=chunk.section,
                    subsection=chunk.subsection,
                    start_idx=start_idx,
                    end_idx=start_idx + len(chunk_text),
                ))
                
                start_idx += len(chunk_text)
                current_content = [para]
                current_size = para_len
            else:
                current_content.append(para)
                current_size += para_len + 2
        
        if current_content:
            chunk_text = '\n\n'.join(current_content)
            result.append(Chunk(
                content=chunk_text,
                article_title=chunk.article_title,
                section=chunk.section,
                subsection=chunk.subsection,
                start_idx=start_idx,
                end_idx=start_idx + len(chunk_text),
            ))
        
        return result
    
    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough token count estimation (word-based)."""
        # Rough approximation: 1 token ≈ 0.75 words
        words = len(text.split())
        return int(words / 0.75)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    chunker = SemanticChunker()
    
    # Example
    sample_content = """
== Introduction ==
This is the introduction section.

== Main Topic ==
This is content about the main topic.

=== Subsection A ===
More details here.

=== Subsection B ===
Even more details.

== Conclusion ==
Final thoughts.
"""
    
    chunks = chunker.chunk_article(sample_content, "Test Article")
    
    print(f"✓ Created {len(chunks)} chunks:")
    for chunk in chunks:
        print(f"  - {chunk.section} :: {chunk.subsection}: {len(chunk.content)} chars")
