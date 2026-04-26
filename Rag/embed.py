from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

#  Step 1: Load your documents
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Rag.data import documents   # our 100 FAQs

#  Step 2: Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

#  Step 3: Convert text → embeddings
embeddings = model.encode(documents)

#  Step 4: Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)

#  Step 5: Add embeddings to index
index.add(np.array(embeddings))

#  Step 6: Save index
faiss.write_index(index, "Rag/faiss_index.index")

#  Step 7: Save documents mapping
with open("Rag/documents.pkl", "wb") as f:
    pickle.dump(documents, f)

print(" Embedding + FAISS setup completed!")