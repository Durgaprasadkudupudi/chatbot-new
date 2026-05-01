# Multimodal Retrieval-Augmented Generation (RAG) System

**Production-Grade Academic Implementation**

A complete end-to-end multimodal RAG system using Wikipedia as the data source, supporting text, images, audio, and video retrieval with grounded response generation.

## 🎯 Quick Start

### Prerequisites
- Python 3.9+
- CUDA 12.1+ (recommended) or CPU-only setup
- ffmpeg (for video processing): `choco install ffmpeg` (Windows) or `brew install ffmpeg` (Mac)

### Installation

```bash
# Clone repository
cd multimodal_rag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\Activate.ps1  # Windows PowerShell

# Install dependencies
pip install -r requirements.txt

# Download models (first run)
python -c "from embeddings import CLIPEmbedder; CLIPEmbedder(device='cpu')"
```

### Running the System

```bash
# Start API server
python app.py
# Server runs at http://localhost:8000

# Generate API documentation
# Visit http://localhost:8000/docs
```

### Sample Query

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "Show me information and images about transformer neural networks", "top_k": 5}'
```

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    USER QUERY (Natural Language)                 │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                    ┌──────▼───────┐
                    │ Query         │
                    │ Embedding     │
                    │ (CLIP/CLAP)   │
                    └──────┬────────┘
                           │
              ┌────────────▼────────────┐
              │   Vector Similarity     │
              │   Search (ChromaDB)     │
              └────────────┬────────────┘
                           │
         ┌─────────────────┼─────────────────┐
         │                 │                 │
    ┌────▼───┐     ┌──────▼──────┐    ┌─────▼─────┐
    │  Text  │     │   Images    │    │   Audio   │
    │Results │     │   Results   │    │ References│
    └────┬───┘     └──────┬──────┘    └─────┬─────┘
         │                 │                 │
         └─────────────────┼─────────────────┘
                           │
                 ┌─────────▼──────────┐
                 │ Multimodal Ranking │
                 │ (Cross-modal Score)│
                 └─────────┬──────────┘
                           │
           ┌───────────────┼───────────────┐
           │ Check Quality │               │
           └───┬───────┬───┘               │
               │       │                   │
        ┌──────▼──┐   └───────────────┐   │
        │Sufficient│                  │   │
        │Results?  │                  │   │
        └────┬────┘        ┌──────────▼───┴─┐
             │ YES         │   Dynamic      │
             │             │   Expansion   │
             │             │   (Cold Start) │
             │             │   Fetch Wiki  │
             │             │   Re-ingest   │
             │             │   Re-index    │
             │             └────────┬──────┘
             │                      │
             └──────────┬───────────┘
                        │
              ┌─────────▼──────────┐
              │  Context Assembly  │
              │  (Top Results)     │
              └─────────┬──────────┘
                        │
              ┌─────────▼──────────┐
              │ RAG Response Gen   │
              │ (Grounded Only)    │
              │ + Citations        │
              └─────────┬──────────┘
                        │
          ┌─────────────▼────────────┐
          │  Response + Sources +    │
          │  Media References        │
          └──────────────────────────┘
```

## 🏗️ Project Structure

```
multimodal_rag/
├── config.py                 # Central configuration
├── requirements.txt          # Python dependencies
├── app.py                    # Main entry point
│
├── ingestion/                # Wikipedia data fetching
│   ├── wikipedia_loader.py  # Fetch articles from Wikipedia API
│   └── media_extractor.py   # Extract images, audio, video refs
│
├── processing/               # Semantic chunking + metadata
│   ├── chunker.py           # Section-aware chunking
│   └── metadata.py          # Metadata management & tracking
│
├── embeddings/               # Multimodal embedding models
│   ├── clip_embedder.py     # Text + image (CLIP)
│   ├── clap_embedder.py     # Audio (CLAP)
│   └── video_embedder.py    # Video (VideoCLIP/TimeSformer)
│
├── vectordb/                 # Vector storage layer
│   └── chroma_store.py      # ChromaDB backend
│
├── retrieval/                # Multimodal similarity search
│   ├── retriever.py         # Cross-modal retrieval
│   └── multimodal_ranker.py # Reranking with weights
│
├── dynamic_expansion/        # Cold start handling
│   └── cold_start.py        # Wikipedia expansion if needed
│
├── rag/                      # Response generation
│   └── generator.py         # Grounded response generation
│
├── api/                      # FastAPI endpoints
│   ├── __init__.py
│   ├── routes.py            # API endpoints
│   └── schemas.py           # Request/response models
│
├── demo_queries/             # Examples & evaluation
│   └── sample_queries.py    # Demo queries, metrics
│
└── README.md                # This file
```

## 🔑 Core Components

### 1. **Ingestion Pipeline** (`ingestion/`)

**Purpose**: Fetch Wikipedia articles and extract multimodal content

```python
from ingestion import WikipediaLoader, MediaExtractor

loader = WikipediaLoader()
article = loader.fetch_article("Transformer_(machine_learning)")

extractor = MediaExtractor(download_media=False)
media = extractor.extract_media_from_article(
    article.title,
    article.pageid
)
```

**Why Required**:
- ✓ Retrieves raw Wikipedia content
- ✓ Preserves metadata (article, section, links)
- ✓ Extracts media references
- ✗ System FAILS without: No data source

### 2. **Semantic Chunking** (`processing/chunker.py`)

**Purpose**: Split articles by sections, preserving context coherence

Strategy:
- Split by `== Wikipedia Sections ==`
- Preserve section hierarchy
- Merge small sections, split large ones
- Add metadata: article, section, subsection

**Why Required**:
- ✓ Preserves topic coherence
- ✓ Enables precise citations
- ✓ Improves embedding quality
- ✗ System FAILS without: Loses context, cannot cite

```python
from processing import SemanticChunker

chunker = SemanticChunker()
chunks = chunker.chunk_article(
    content=article.content,
    article_title=article.title,
    sections=article.sections
)
```

### 3. **Multimodal Embeddings** (`embeddings/`)

**Purpose**: Convert text, images, audio, video to unified 512-dim vectors

| Modality | Model | Dim | Why |
|----------|-------|-----|-----|
| Text | CLIP Text Encoder | 512 | OpenAI SOTA, cross-modal aligned |
| Image | CLIP Image Encoder | 512 | Same space as text, enables text→image |
| Audio | CLAP | 512 | Semantic audio-text understanding |
| Video | VideoCLIP | 512 | Temporal + semantic understanding |

**Why Unified Space**:
- ✓ Text query → image, audio, video retrieval
- ✓ Single vector database
- ✓ Cross-modal ranking
- ✗ System FAILS without: Cannot do cross-modal search

```python
from embeddings import CLIPEmbedder, CLAPEmbedder, VideoEmbedder

clip = CLIPEmbedder(model_name="ViT-B/32")
text_emb = clip.embed_text("Transformer architecture")
image_emb = clip.embed_images(["path/to/image.jpg"])

clap = CLAPEmbedder()
audio_emb = clap.embed_audio("path/to/audio.mp3")

video_model = VideoEmbedder(model_type="videoclip")
video_emb = video_model.embed_video("path/to/video.mp4")
```

### 4. **Vector Database** (`vectordb/chroma_store.py`)

**Purpose**: Efficient semantic search over embeddings

```python
from vectordb import ChromaStore

store = ChromaStore()
store.create_collection()

# Add embeddings
store.add_embeddings(
    embeddings=[np.array(...)],
    ids=["chunk_1"],
    metadata=[{"article_title": "AI", "section": "Intro", "modality": "text"}]
)

# Search
ids, scores, metadata = store.search(query_embedding, k=5)
```

**Why Required**:
- ✓ O(log n) search vs O(n) brute force
- ✓ Metadata filtering
- ✓ Scalability
- ✗ System FAILS without: Similarity search becomes linear

### 5. **Multimodal Retrieval** (`retrieval/retriever.py`)

**Purpose**: Cross-modal similarity search with ranking

```python
from retrieval import MultimodalRetriever

retriever = MultimodalRetriever(vector_store)

# Text query
results = retriever.retrieve_by_query_text(
    "Show transformer architecture diagrams"
)

# Cross-modal results
cross_modal = retriever.get_cross_modal_results(query_embedding)
# Returns: {"text": [...], "image": [...], "audio": [...], "video": [...]}
```

**Ranking**:
- Apply modality weights (text=1.0, image=0.9, audio=0.8, video=0.85)
- Rerank top-10 by weighted score
- Return top-5

### 6. **Dynamic Expansion** (`dynamic_expansion/cold_start.py`)

**Purpose**: Handle insufficient retrieval with Wikipedia expansion

Trigger: If avg similarity score < 0.4
Process:
1. Detect topic keywords
2. Search Wikipedia for related articles
3. Ingest → chunk → embed → store (full pipeline)
4. Re-run retrieval

```python
from dynamic_expansion import ColdStartHandler

handler = ColdStartHandler()

# Check if expansion needed
if handler.should_expand(initial_results):
    expanded_results = handler.expand_and_retry(
        query, retriever, initial_results
    )
```

### 7. **Grounded Response Generation** (`rag/generator.py`)

**Purpose**: Generate responses ONLY from retrieved context (no hallucinations)

```python
from rag import RAGGenerator

generator = RAGGenerator(use_llm=False)

response = generator.generate(
    query="Tell me about transformers",
    retrieved_results=[...]
)

print(response["response"])      # Grounded answer
print(response["citations"])     # Sources
print(response["media_refs"])    # Images, audio, video
```

**Response Format**:
```json
{
  "response": "Transformers are...",
  "citations": [
    {"article": "Transformer (ML)", "section": "Architecture", "score": 0.92}
  ],
  "media_refs": [
    {"type": "image", "count": 3, "items": [...]}
  ],
  "retrieval_quality": {
    "num_sources": 2,
    "avg_score": 0.87
  }
}
```

### 8. **FastAPI Server** (`api/routes.py`)

**Endpoints**:

```bash
POST /query
{
  "query": "Show me images about transformers",
  "top_k": 5,
  "modality": null  # or "text", "image", "audio", "video"
}

GET /stats
GET /health
```

## 📈 Evaluation Metrics

**Recall@K**: Fraction of relevant items in top-K

$$\text{Recall@K} = \frac{|\text{retrieved}_{\text{top-K}} \cap \text{relevant}|}{|\text{relevant}|}$$

**Precision@K**: Fraction of retrieved items that are relevant

$$\text{Precision@K} = \frac{|\text{retrieved}_{\text{top-K}} \cap \text{relevant}|}{K}$$

**NDCG@K**: Normalized Discounted Cumulative Gain (accounts for ranking)

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{\text{relevance}_i}{\log_2(i+1)}$$

**MRR@K**: Mean Reciprocal Rank (rewards first relevant item)

$$\text{MRR@K} = \frac{1}{\text{rank of first relevant item}}$$

## 🎬 Demo Queries

```python
from demo_queries import DemoQueries

for q in DemoQueries.get_all():
    print(q["query"])
```

**Example Queries**:
1. "Show me information and images about transformer neural networks"
2. "What are the main applications of deep learning in computer vision?"
3. "Find images and descriptions of famous Indian landmarks"
4. "Retrieve information about climate change and related visuals"
5. "Search for audio and text about classical music"

## ⚙️ Configuration

Edit `config.py` for:

- **Embedding Models**: CLIP variant, CLAP, VideoCLIP settings
- **Vector DB**: ChromaDB path, similarity metric
- **Chunking**: max/min chunk size, overlap
- **Retrieval**: top_k, similarity threshold, modality weights
- **Cold Start**: expansion threshold, max articles
- **API**: host, port, CORS settings

```python
# Example: Adjust retrieval config
RETRIEVAL_CONFIG = {
    "top_k": 5,                    # Return top 5 results
    "similarity_threshold": 0.5,   # Min similarity score
    "modality_weights": {
        "text": 1.0,
        "image": 0.9,
        "audio": 0.8,
        "video": 0.85,
    },
    "rerank": True,                # Enable reranking
}
```

## 🚀 Production Deployment

### Docker (Recommended)

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000
CMD ["python", "app.py"]
```

```bash
docker build -t multimodal-rag .
docker run -p 8000:8000 multimodal-rag
```

### Environment Variables

```bash
export DEVICE="cuda"           # GPU acceleration
export BATCH_SIZE=32           # Embedding batch size
export API_PORT=8000           # API port
export CHROMA_DB_DIR="./db"    # Database path
```

## 📊 Benchmarking

### Performance

| Model | Embedding Dim | GPU Memory | Speed (1K chunks) |
|-------|---------------|-----------|-------------------|
| CLIP ViT-B/32 | 512 | ~2GB | ~50ms |
| CLAP | 512 | ~1.5GB | ~100ms |
| VideoCLIP | 512 | ~3GB | ~500ms per video |

### Retrieval Quality

| Metric | Target |
|--------|--------|
| Recall@5 | >80% |
| Precision@5 | >75% |
| NDCG@5 | >0.85 |
| MRR@5 | >0.70 |

## 🔬 Advanced Topics

### Cross-Modal Retrieval

Text query matches images, audio, video:

```python
# Query: "Show me nature scenes"
# Results include:
# - Text about nature
# - Images of nature
# - Audio of bird songs
# - Videos of forests
```

### Semantic Chunking Benefits

```
Not this:
┌──────────────────────────────────────────┐
│ [RANDOM 512 TOKENS] ───────────────── │
│ ───────── [RANDOM 512 TOKENS] ──────────│
│ ──────── [RANDOM 512 TOKENS] ──────────────│
└──────────────────────────────────────────┘
(breaks context boundaries)

Do this:
┌─ Article: Transformers ────────────────┐
│ == Introduction ==                      │
│ Transformers are neural networks...    │
├─────────────────────────────────────────┤
│ == Architecture ==                      │
│ Multi-head attention is the key...     │
├─────────────────────────────────────────┤
│ === Attention Mechanism ===             │
│ The attention function computes...     │
└─────────────────────────────────────────┘
(preserves structure, enables citation)
```

### Video Embedding Justification

**Why VideoCLIP over TimeSformer**:

| Aspect | VideoCLIP | TimeSformer |
|--------|-----------|-------------|
| Embedding Space | 512-dim (CLIP aligned) | Variable |
| Semantic Understanding | Video-text pairs | Action recognition |
| Cross-modal Retrieval | Direct (same space) | Requires reranking |
| Wikipedia Use | Good for descriptions | Overkill |
| Recommended | ✓ Primary | Fallback for CPU |

**BLIP-2 Consideration**:
- Better visual grounding (what + where)
- More parameters (~7B)
- Could enhance object detection in images
- Trade-off: Additional complexity vs benefit

## 🐛 Troubleshooting

### Issue: Low Retrieval Scores

**Cause**: Embedding space mismatch or poor chunking
**Solution**:
1. Check chunk size (should be 100-512 tokens)
2. Verify embeddings are normalized
3. Adjust similarity threshold in config

### Issue: Out of Memory

**Solution**:
```python
# In config.py
CLIP_CONFIG["batch_size"] = 8  # Reduce batch size
CLIP_CONFIG["device"] = "cpu"  # Use CPU
```

### Issue: VideosCLIP Model Not Found

**Solution**:
```bash
# Install from source
pip install git+https://github.com/openvla/videoclip.git
```

## 📚 References

- [CLIP: Learning Transferable Models](https://openai.com/research/learning-transferable-models)
- [CLAP: Contrastive Language-Audio Pre-training](https://arxiv.org/abs/2211.06687)
- [VideoCLIP: Aligning Videos and Text with Contrastive Learning](https://arxiv.org/abs/2104.14294)
- [TimeSformer: Is Space-Time Attention All You Need?](https://arxiv.org/abs/2102.05095)
- [ChromaDB: Managing Large-Scale Embeddings](https://www.trychroma.com/)

## 📄 License

MIT License

## 👤 Author

Multimodal RAG System - Academic Implementation
