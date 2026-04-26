

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# 🔹 Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 🔹 Load FAISS index
try:
    index = faiss.read_index("Rag/faiss_index.index")
except Exception as e:
    print(f"Error loading FAISS index: {e}")
    index = None

# 🔹 Load documents
try:
    with open("Rag/documents.pkl", "rb") as f:
        documents = pickle.load(f)
except Exception as e:
    print(f"Error loading documents: {e}")
    documents = []

# 🔹 Retrieval function with relevance scoring
def retrieve(query, top_k=3):
    # Step 1: Convert query → embedding
    query_vector = model.encode([query])

    # Step 2: Search in FAISS
    distances, indices = index.search(np.array(query_vector), top_k)

    # Step 3: Get matching documents with similarity scores
    results = []
    scores = []
    
    for i, idx in enumerate(indices[0]):
        if idx < 0 or idx >= len(documents):
            continue
        doc = documents[idx]
        # Convert L2 distance to similarity score (0-1, where 1 is perfect match)
        # Using formula: similarity = 1 / (1 + distance)
        distance = distances[0][i]
        similarity_score = 1 / (1 + distance)
        results.append(doc)
        scores.append(similarity_score)
    
    print(f"RAG: Query='{query}' - Top similarity score: {scores[0] if scores else 'N/A'}")
    return results, scores



# 🔹 Llama (Ollama) integration
import requests

OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"  # Changed to use the smaller/faster Mistral model

def build_prompt(query, context_docs):
    context = "\n".join([f"FAQ: {doc}" for doc in context_docs])
    prompt = f"""
You are a helpful assistant. Use the following FAQs to answer the user's question as accurately as possible. If the answer is not in the FAQs, say you don't know.

FAQs:
{context}

User question: {query}
Answer: """
    return prompt

def ask_llama(prompt):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }
    response = requests.post(OLLAMA_API_URL, json=payload, timeout=60)
    response.raise_for_status()
    return response.json().get("response", "No response from Llama.")

#  End-to-end test
if __name__ == "__main__":
    query = "Where is my order?"
    top_docs, scores = retrieve(query)
    print(f"--- Retrieved FAQs (Similarity Scores) ---")
    for doc, score in zip(top_docs, scores):
        print(f"[{score:.2f}] {doc}\n")
    prompt = build_prompt(query, top_docs)
    print("--- Llama Prompt ---\n", prompt)
    answer = ask_llama(prompt)
    print("\n--- Llama Answer ---\n", answer)