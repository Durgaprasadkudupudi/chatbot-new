import requests
from multimodal_rag.ingestion.wikipedia_loader import WikipediaLoader
from multimodal_rag.processing.chunker import SemanticChunker
from multimodal_rag.embeddings.clip_embedder import CLIPEmbedder
from multimodal_rag.vectordb.chroma_store import ChromaStore

# Assuming Ollama is running locally for topic extraction if needed
OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"

# Initialize multimodal components lazily to avoid heavy imports at module load
_wiki_loader = None
_chunker = None
_embedder = None
_store = None

def _init_components():
    global _wiki_loader, _chunker, _embedder, _store
    if _wiki_loader is None:
        _wiki_loader = WikipediaLoader()
    if _chunker is None:
        _chunker = SemanticChunker()
    if _embedder is None:
        try:
            _embedder = CLIPEmbedder(device="cpu")
        except Exception:
            # Fallback to a simple sentence-transformers based embedder
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer('all-MiniLM-L6-v2')
    if _store is None:
        _store = ChromaStore()
        try:
            _store.create_collection()
        except Exception:
            pass

def extract_topic(query):
    """
    Use LLM to extract the main Wikipedia topic from a conversational query.
    Example: "Tell me about the history of the Taj Mahal" -> "Taj Mahal"
    """
    prompt = f"Extract the main Wikipedia topic noun phrase from this query. Respond ONLY with the topic name, nothing else. Query: '{query}'"
    try:
        response = requests.post(OLLAMA_API_URL, json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}, timeout=45)
        topic = response.json().get("response", "").strip().strip('"\'')
        return topic if topic else query
    except:
        return query

def search_dynamic_knowledge_base(query):
    """
    Strict Dynamic Expansion Workflow:
    1. Query Vector Store.
    2. If miss or low confidence, fetch Wikipedia.
    3. Ingest, embed, store.
    4. Re-query Vector Store.
    """
    
    # Step 1: Query Vector Store FIRST (Mandatory Constraint)
    print(f"RAG [Step 1]: Searching Vector Store for '{query}'...")
    results, max_score = retrieve_wiki(query, top_k=4)
    
    # Define a threshold. If score is too low or no results, trigger Cold Start
    # L2 converted to similarity score (1/(1+L2)). A score < 0.4 usually means poor match in SentenceTransformers.
    THRESHOLD = 0.4
    
    if not results or max_score < THRESHOLD:
        print(f"RAG [Step 2]: Cache MISS (Score: {max_score:.2f}). Triggering Wikipedia Fetch...")
        
        # Extract Topic
        topic = extract_topic(query)
        print(f"RAG [Step 2a]: Extracted Topic: '{topic}'")
        
        # Fetch and Ingest
        success, msg = fetch_and_ingest(topic)
        print(f"RAG [Step 3]: Ingestion Result: {msg}")
        
        if not success:
            # If we fail to fetch, we must not bypass the DB. We just fail gracefully.
            return {
                "status": "error",
                "message": f"Vector Store miss and failed to expand knowledge base: {msg}",
                "results": [],
                "expanded": False
            }
            
        # Step 4: Re-query Vector Store
        print(f"RAG [Step 4]: Re-searching Vector Store...")
        results, max_score = retrieve_wiki(query, top_k=4)
        return {
            "status": "success",
            "message": "Knowledge base expanded dynamically.",
            "results": results,
            "expanded": True
        }
        
    else:
        print(f"RAG [Step 1]: Cache HIT (Score: {max_score:.2f}). Returning stored data.")
        return {
            "status": "success",
            "message": "Retrieved from existing vector store.",
            "results": results,
            "expanded": False
        }


def retrieve_wiki(query, top_k=4):
    """
    Search the multimodal RAG vector store for the query.
    Returns a tuple (results_list, max_score)
    """
    _init_components()

    try:
        # Embed query
        if hasattr(_embedder, 'embed_text'):
            q_emb = _embedder.embed_text(query)
        else:
            # sentence-transformers fallback
            q_emb = _embedder.encode([query])[0]

        import numpy as np
        q_vec = np.array(q_emb).astype('float32')

        ids, sims, metas = _store.search(q_vec, k=top_k)

        results = []
        for i, _id in enumerate(ids):
            meta = metas[i] if i < len(metas) else {}
            text = meta.get('content') or meta.get('document') or meta.get('text') or ''
            results.append({
                'chunk': text,
                'metadata': meta,
                'score': float(sims[i]) if i < len(sims) else 0.0
            })

        max_score = max(sims) if sims else 0.0
        return results, float(max_score)

    except Exception as e:
        print(f"Error during retrieve_wiki: {e}")
        return [], 0.0


def fetch_and_ingest(topic):
    """
    Fetch a Wikipedia article (by topic/title) and ingest it into the multimodal vector store.
    Returns (success: bool, message: str)
    """
    _init_components()

    try:
        # Try to fetch article directly
        article = _wiki_loader.fetch_article(topic)
        if article is None:
            # Try search to find a likely title
            candidates = _wiki_loader.search_articles(topic, limit=3)
            if not candidates:
                return False, f"No Wikipedia articles found for '{topic}'"
            article = _wiki_loader.fetch_article(candidates[0])
            if article is None:
                return False, f"Failed to fetch article for '{topic}' (candidates tried: {candidates})"

        # Chunk the article
        chunks = _chunker.chunk_article(article.content, article.title, article.sections)
        if not chunks:
            return False, f"No chunks produced for article '{article.title}'"

        texts = [c.content for c in chunks]

        # Embed texts
        if hasattr(_embedder, 'embed_text'):
            embeddings = _embedder.embed_text(texts)
        else:
            embeddings = _embedder.encode(texts)

        # Prepare ids and metadata
        ids = [f"{article.title}::chunk::{i}" for i in range(len(chunks))]
        metadatas = []
        docs = []
        for c in chunks:
            meta = {
                'article_title': article.title,
                'section': c.section,
                'subsection': c.subsection,
                'modality': 'text',
                'content': c.content,
                'source_url': article.url,
            }
            metadatas.append(meta)
            docs.append(c.content)

        # Ensure embeddings is list-like
        import numpy as np
        emb_list = [np.array(e) for e in embeddings]

        ok = _store.add_embeddings(emb_list, ids, metadatas, documents=docs)
        if not ok:
            return False, f"Failed to add embeddings to vector store for '{article.title}'"

        # Optionally persist store
        try:
            _store.persist()
        except Exception:
            pass

        return True, f"Ingested article '{article.title}' with {len(ids)} chunks"

    except Exception as e:
        return False, f"Exception during fetch_and_ingest: {e}"
