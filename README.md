# Multi-Modal RAG Agent & Customer Assistant

A high-performance, intelligent customer service assistant and India Knowledge Base orchestrator. This project combines **Retrieval-Augmented Generation (RAG)** with a **Multi-Agent Control Plane (MCP)** to handle diverse queries ranging from order status checks to multi-modal information retrieval (text, photos, videos, and audio) about Indian culture and history.

## 🚀 Features

- **Intelligent Orchestration**: Automatically routes queries between Customer Service (SQLite) and the India Knowledge Base (FAISS Vector DB).
- **Multi-Modal Retrieval**: Seamlessly serves and renders:
  - 📖 **Text**: Wikipedia-based articles about India.
  - 🖼️ **Photos**: High-quality images of monuments and landmarks.
  - 🎥 **Videos**: Educational video clips (e.g., Indian Railways, Kathakali).
  - 🔊 **Audio**: Language-specific greetings and cultural descriptions.
- **RAG-Powered FAQ**: Uses Mistral (via Ollama) to answer general support questions using a vectorized FAQ database.
- **Low-Latency Pre-checks**: Heuristic keyword detection for near-instant responses to common media and status requests.
- **Premium UI**: Modern, responsive chat interface with dark/light mode support and dynamic media rendering.

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **LLM Engine**: Ollama (Mistral-7B)
- **Vector Search**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Database**: SQLite (for structured customer data)
- **Frontend**: Vanilla HTML/CSS/JS (Modern Glassmorphism Design)

## 📋 Prerequisites

- **Python 3.10+**
- **Ollama**: Installed and running locally.
- **Mistral Model**: Pull the model using:
  ```bash
  ollama pull mistral
  ```

## ⚙️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd Agent
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Initialize the Environment**:
   Ensure Ollama is running at `http://localhost:11434`.

## 🏃 How to Run

Start the Flask application:
```bash
python app.py
```
The application will be available at [http://127.0.0.1:5000](http://127.0.0.1:5000).

## 💬 Usage Examples

### Customer Service
- *"What is the status of Sahitha's order?"*
- *"Where is my delivery?"* (Triggers FAQ RAG)

### India Knowledge Base
- **Photos**: *"Show me a photo of Taj Mahal"*
- **Videos**: *"Show me a video of Indian Railways"*
- **Audio**: *"How does Tamil sound?"* or *"Play an audio clip in Hindi"*
- **Text**: *"Tell me about the history of Kathakali"*

## 📂 Project Structure

- `app.py`: Main Flask entry point and UI logic.
- `mcp/`: Multi-Agent Control Plane (Decision logic, tools, and skill registry).
- `Rag/`: Retrieval-Augmented Generation components (FAISS indices, document retrieval).
- `india_data/`: Multi-modal corpus containing photos, videos, audio, and metadata.
- `orders.db`: SQLite database for customer order tracking.

## 📝 License

This project is developed for educational and demonstration purposes. Media assets are sourced from Wikimedia Commons and other open-source repositories.
