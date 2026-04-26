import os
import json
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

# 🔹 Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 🔹 Paths
DATA_DIR = "india_data"
METADATA_FILE = os.path.join(DATA_DIR, "metadata.json")
OUTPUT_INDEX = "Rag/india_index.index"
OUTPUT_DOCS = "Rag/india_docs.pkl"

def ingest_india_data():
    if not os.path.exists(METADATA_FILE):
        print(f"Error: {METADATA_FILE} not found.")
        return

    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    all_chunks = []
    chunk_metadata = []

    print(f"Processing {len(metadata)} items from metadata...")

    for item in metadata:
        if item["modality"] == "text":
            file_path = os.path.join(DATA_DIR, item["local_path"])
            if os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8") as tf:
                    content = tf.read()
                    
                    # Simple chunking by paragraph
                    paragraphs = [p.strip() for p in content.split("\n\n") if len(p.strip()) > 50]
                    
                    for i, para in enumerate(paragraphs):
                        all_chunks.append(para)
                        chunk_metadata.append({
                            "id": item["id"],
                            "title": item["title"],
                            "type": "text",
                            "paragraph_index": i,
                            "source_url": item.get("source_url", "")
                        })
        
        # Also index titles and descriptions for images/audio to make them searchable
        elif item["modality"] in ["photos", "videos", "audio"]:
            searchable_text = f"{item['title']}: {item['description']} Tags: {', '.join(item.get('tags', []))}"
            all_chunks.append(searchable_text)
            chunk_metadata.append({
                "id": item["id"],
                "title": item["title"],
                "type": item["modality"],
                "local_path": os.path.join(DATA_DIR, item["local_path"]),
                "description": item["description"]
            })

    print(f"Generated {len(all_chunks)} searchable chunks.")

    # 🔹 Create embeddings
    print("Generating embeddings (this may take a minute)...")
    embeddings = model.encode(all_chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    # 🔹 Build FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # 🔹 Save index and metadata
    faiss.write_index(index, OUTPUT_INDEX)
    with open(OUTPUT_DOCS, "wb") as f:
        pickle.dump({"chunks": all_chunks, "metadata": chunk_metadata}, f)

    print(f"Successfully saved index to {OUTPUT_INDEX}")
    print(f"Successfully saved document mapping to {OUTPUT_DOCS}")

if __name__ == "__main__":
    ingest_india_data()
