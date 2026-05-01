from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from transformers import CLIPProcessor, CLIPModel
from transformers import Wav2Vec2Processor, Wav2Vec2Model
try:
    import cv2
except Exception:
    cv2 = None
from transformers import VideoMAEFeatureExtractor, VideoMAEModel

# 🔹 Load model
try:
    model = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    print(f"Warning: could not load SentenceTransformer: {e}")
    model = None

# Initialize CLIP for text and image embeddings
try:
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
except Exception as e:
    print(f"Warning: could not load CLIP model: {e}")
    clip_model = None
    clip_processor = None

# Initialize Wav2Vec2 for audio embeddings
try:
    audio_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
    audio_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
except Exception as e:
    print(f"Warning: could not load Wav2Vec2 model: {e}")
    audio_model = None
    audio_processor = None

# Initialize VideoMAE for video embeddings
try:
    video_model = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base")
    video_processor = VideoMAEFeatureExtractor.from_pretrained("MCG-NJU/videomae-base")
except Exception as e:
    print(f"Warning: could not load VideoMAE model: {e}")
    video_model = None
    video_processor = None

# Load FAISS index
try:
    index = faiss.read_index("Rag/faiss_index.index")
except Exception as e:
    print(f"Error loading FAISS index: {e}")
    index = None

# Load documents
try:
    with open("Rag/documents.pkl", "rb") as f:
        documents = pickle.load(f)
except Exception as e:
    print(f"Error loading documents: {e}")
    documents = []

# Function to extract video embeddings
def extract_video_embedding(video_path):
    # If OpenCV is not available, log and return None so caller can fallback
    if cv2 is None:
        print("OpenCV (cv2) not available — cannot extract video frames")
        return None

    # Read video frames
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Resize frame to model input size (e.g., 224x224)
        frame = cv2.resize(frame, (224, 224))
        frames.append(frame)
    cap.release()

    if not frames:
        return None

    # Process frames through VideoMAE
    inputs = video_processor(frames, return_tensors="pt")
    video_embedding = video_model(**inputs).last_hidden_state.mean(dim=1).detach().numpy()
    return video_embedding

# Function to generate multimodal embeddings
def generate_multimodal_embedding(query, image=None, audio=None, video=None):
    # Text embedding
    text_embedding = model.encode([query])

    # Image embedding (if provided)
    if image:
        inputs = clip_processor(text=[query], images=image, return_tensors="pt", padding=True)
        image_embedding = clip_model.get_image_features(**inputs).detach().numpy()
    else:
        image_embedding = np.zeros_like(text_embedding)

    # Audio embedding (if provided)
    if audio:
        audio_inputs = audio_processor(audio, return_tensors="pt", sampling_rate=16000, padding=True)
        audio_embedding = audio_model(**audio_inputs).last_hidden_state.mean(dim=1).detach().numpy()
    else:
        audio_embedding = np.zeros_like(text_embedding)

    # Video embedding (if provided)
    if video:
        video_embedding = extract_video_embedding(video)
        if video_embedding is None:
            # Fallback to zeros if frames couldn't be extracted (missing cv2 or bad file)
            video_embedding = np.zeros_like(text_embedding)
    else:
        video_embedding = np.zeros_like(text_embedding)

    # Concatenate embeddings
    combined_embedding = np.concatenate([text_embedding, image_embedding, audio_embedding, video_embedding], axis=1)
    return combined_embedding

# Update retrieval function to use only text embeddings since faiss_index is text-only
def retrieve(query, top_k=3, image=None, audio=None, video=None):
    # Step 1: Generate text embedding (384 dimensions)
    if model is None:
        print("SentenceTransformer not loaded. Cannot retrieve.")
        return [], []
        
    query_vector = model.encode([query])

    # Step 2: Search in FAISS
    if index is None:
        print("FAISS index not loaded. Cannot retrieve.")
        return [], []
        
    distances, indices = index.search(np.array(query_vector).astype("float32"), top_k)

    # Step 3: Get matching documents with similarity scores
    results = []
    scores = []

    for i, idx in enumerate(indices[0]):
        if idx < 0 or idx >= len(documents):
            continue
        doc = documents[idx]
        # Convert L2 distance to similarity score (0-1, where 1 is perfect match)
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