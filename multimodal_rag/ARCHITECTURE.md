"""Architecture diagram for multimodal RAG system."""

ARCHITECTURE_ASCII = """
╔════════════════════════════════════════════════════════════════════════════════════╗
║                    MULTIMODAL RAG SYSTEM - COMPLETE ARCHITECTURE                   ║
╚════════════════════════════════════════════════════════════════════════════════════╝

        ┌─────────────────────────────────────────────────────────────┐
        │                    USER INTERFACE LAYER                     │
        │  FastAPI @ /query  | /stats  | /health  | Interactive UI   │
        └──────────────────────────┬──────────────────────────────────┘
                                   │
        ┌──────────────────────────▼──────────────────────────────────┐
        │                   API CONTROLLER LAYER                      │
        │  Route Handler → Request Validation → Service Orchestration │
        └──────────────────────────┬──────────────────────────────────┘
                                   │
        ┌──────────────────────────▼──────────────────────────────────┐
        │                  RETRIEVAL PIPELINE                         │
        │                                                             │
        │  ┌─────────────────────────────────────────────────────┐   │
        │  │ 1. QUERY EMBEDDING                                 │   │
        │  │    ├─ Text: CLIP Text Encoder → 512-dim vector   │   │
        │  │    ├─ Image: CLIP Image Encoder → 512-dim vector │   │
        │  │    ├─ Audio: CLAP → 512-dim vector               │   │
        │  │    └─ Video: VideoCLIP → 512-dim vector          │   │
        │  └────┬────────────────────────────────────────────────┘   │
        │       │                                                    │
        │  ┌────▼─────────────────────────────────────────────────┐  │
        │  │ 2. VECTOR SIMILARITY SEARCH (ChromaDB)              │  │
        │  │    ├─ All modalities in unified 512-dim space       │  │
        │  │    ├─ Cosine similarity search                      │  │
        │  │    ├─ Metadata filtering (article, section)         │  │
        │  │    └─ Top-K retrieval (default K=5)                │  │
        │  └────┬─────────────────────────────────────────────────┘  │
        │       │                                                    │
        │  ┌────▼─────────────────────────────────────────────────┐  │
        │  │ 3. MULTIMODAL RANKING                               │  │
        │  │    ├─ Apply modality weights (text=1.0, img=0.9)   │  │
        │  │    ├─ Cross-modal normalization                     │  │
        │  │    └─ Rerank top-10 → return top-K                │  │
        │  └────┬─────────────────────────────────────────────────┘  │
        │       │                                                    │
        │  ┌────▼─────────────────────────────────────────────────┐  │
        │  │ 4. RESULT QUALITY CHECK                             │  │
        │  │    └─ Avg score >= threshold (0.4)?                │  │
        │  └────┬─────────────────────────────────────────────────┘  │
        │       │                                                    │
        │  ┌────┴────────────────────────────────────────────────┐  │
        │  │        DECISION TREE                               │  │
        │  │  YES → Proceed to Response Generation             │  │
        │  │  NO  → Dynamic Wikipedia Expansion                │  │
        │  └────┬────────────────────────────────────────────────┘  │
        │       │                                                    │
        └───────┼────────────────────────────────────────────────────┘
                │
        ┌───────┴────────────────────────────────────────────────┐
        │     COLD START / DYNAMIC EXPANSION (If Triggered)     │
        │                                                        │
        │  1. Extract Keywords from Query                       │
        │  2. Search Wikipedia API by Keywords                  │
        │  3. Full Ingestion Pipeline:                          │
        │     a. Fetch Article ──┐                              │
        │     b. Media Extraction │─┐                           │
        │     c. Chunking        │─┼─┐                          │
        │     d. Embedding       │─┼─┼─┐                        │
        │     e. Index (Chroma)  │─┼─┼─┼─┐                      │
        │  4. Re-run Retrieval   │─┼─┼─┼─┼─→ Merged Results   │
        │                        └─┴─┴─┴─┘                      │
        └───────┬────────────────────────────────────────────────┘
                │
        ┌───────▼────────────────────────────────────────────────┐
        │            RAG RESPONSE GENERATION                    │
        │                                                        │
        │  1. Assemble Context (top results)                    │
        │  2. Extract Citations (article + section)            │
        │  3. Collect Media References (images, audio, video)  │
        │  4. Generate Response (grounded, no hallucination)   │
        │  5. Format with Metadata                             │
        └───────┬────────────────────────────────────────────────┘
                │
        ┌───────▼────────────────────────────────────────────────┐
        │            RESPONSE FORMAT JSON                       │
        │ {                                                      │
        │   "response": "Grounded answer from context",         │
        │   "citations": [                                      │
        │     {"article": "Transformers", "section": "...",     │
        │      "score": 0.92}                                   │
        │   ],                                                  │
        │   "media_refs": [                                     │
        │     {"type": "image", "count": 3, "items": [...]}   │
        │   ],                                                  │
        │   "retrieval_quality": {...}                          │
        │ }                                                      │
        └────────────────────────────────────────────────────────┘

════════════════════════════════════════════════════════════════════════════════════

DATA FLOW - INGESTION PIPELINE (One-time Setup)
═════════════════════════════════════════════════════════════════════════════════════

Wikipedia API
    │
    ├─→ WikipediaLoader ──────────┐
    │   ├─ Fetch article text      │
    │   ├─ Extract sections        │
    │   ├─ Preserve metadata       │
    │   └─ Rate limiting (5req/s)  │
    │                             
    └─ MediaExtractor ────────────┐
        ├─ Extract images (wiki)  │
        ├─ Audio references       │
        ├─ Video references       │
        └─ License metadata       │
                                  
    ↓                             
                                  
SemanticChunker
    ├─ Split by === Sections ===  
    ├─ Preserve hierarchy         
    ├─ Min/max chunk enforcement  
    ├─ Add metadata to chunks     
    └─ Generate chunk IDs         
                                  
    ↓                             
                                  
Multimodal Embeddings
    ├─ Text: CLIP Text Encoder    
    │   └─ 512-dim vectors        
    ├─ Images: CLIP Image Encoder 
    │   └─ 512-dim vectors        
    ├─ Audio: CLAP                
    │   └─ 512-dim vectors        
    └─ Video: VideoCLIP           
        └─ 512-dim vectors        
                                  
    ↓                             
                                  
MetadataManager
    ├─ Track chunk origins        
    ├─ Compute content hashes     
    ├─ Index by article/section   
    └─ Store retrieval stats      
                                  
    ↓                             
                                  
ChromaDB Vector Store
    ├─ Store embeddings (512-dim) 
    ├─ Store metadata             
    ├─ Create HNSW index          
    └─ Persist to disk            

════════════════════════════════════════════════════════════════════════════════════

KEY DESIGN DECISIONS & JUSTIFICATIONS
═════════════════════════════════════════════════════════════════════════════════════

1. WHY CLIP FOR TEXT + IMAGE?
   ✓ Pre-trained on 400M image-text pairs
   ✓ Unified embedding space (both 512-dim)
   ✓ Enables text→image and image→text retrieval
   ✓ OpenAI SOTA, well-supported
   ✗ Alternative: Separate models (cannot cross-modal search)

2. WHY CLAP FOR AUDIO?
   ✓ Actually trained on audio (not spectrograms)
   ✓ 512-dim (matches CLIP) for unified search
   ✓ Semantic audio-text understanding
   ✓ Better than phone recognition
   ✗ Alternative: Not using audio (incomplete modality)

3. WHY VideoCLIP OVER TimeSFormer?
   ✓ Trained on 500K video-text pairs
   ✓ 512-dim output (aligns with CLIP/CLAP)
   ✓ Understands "what is the video about" not just "what action"
   ✓ Directly retrievable with text queries
   ✗ TimeSFormer: 1) Different embedding dim, 2) Activity-focused

4. WHY CHROMADB?
   ✓ Built for semantic search with embeddings
   ✓ HNSW indexing (O(log n) search)
   ✓ Metadata filtering + full-text search
   ✓ Persistent storage
   ✗ Vector DB complexity not needed for research

5. WHY SEMANTIC CHUNKING?
   ✓ Preserves topic coherence (all about X stays together)
   ✓ Enables precise citations ("section X of article Y")
   ✓ Better embeddings (related concepts grouped)
   ✓ Respects Wikipedia's editorial structure
   ✗ Fixed-size chunks: Break context, poor citations

6. WHY COLD START EXPANSION?
   ✓ Handles out-of-distribution queries
   ✓ Grows knowledge base dynamically
   ✓ No manual system retraining needed
   ✓ Keeps system current
   ✗ Static KB: Misses new topics

7. WHY GROUNDED GENERATION ONLY?
   ✓ Prevents hallucinations
   ✓ All claims are verifiable
   ✓ Fair for academic evaluation
   ✓ Enables human-in-the-loop feedback
   ✗ LLM generation: Risks hallucinations, harder to evaluate

════════════════════════════════════════════════════════════════════════════════════

CRITICAL FAILURE POINTS (WHAT BREAKS)?
═════════════════════════════════════════════════════════════════════════════════════

System FAILS if we remove:

1. Embeddings
   → Cannot do similarity matching
   → Must revert to keyword search (violates requirements)

2. Vector Database  
   → Retrieval becomes O(n) linear scan
   → Cannot scale beyond in-memory search
   → No efficient lookup possible

3. Chunking + Metadata
   → Loss of context coherence
   → Cannot cite sources (no traceability)
   → Responses become fragmented

4. Wikipedia API Ingestion
   → No dynamic expansion possible
   → Static knowledge base (no new topics)
   → Cannot demonstrate cold start

5. Cross-Modal Ranking
   → Images weighted same as text
   → Text-heavy results (bad user experience)
   → Cannot balance modalities

════════════════════════════════════════════════════════════════════════════════════
"""

print(ARCHITECTURE_ASCII)
