import sqlite3
import json
import requests
import re

from mcp.hybrid_tools import search_hybrid_knowledge_base
from mcp.multimodal_tools import get_image_with_clip, get_audio_with_model, get_video_with_model
from mcp.wiki_tools import retrieve_wiki
import requests


OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"


def build_prompt(query, context_docs):
    context = "\n".join([f"FAQ: {doc.get('chunk','')}" for doc in context_docs])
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
    resp = requests.post(OLLAMA_API_URL, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json().get('response', 'No response from LLM')

def _get_all_customer_names():
    try:
        conn = sqlite3.connect("orders.db")
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM customers")
        results = [row[0] for row in cursor.fetchall()]
        conn.close()
        return results
    except Exception:
        return []

def intent_detection(user_input: str):
    """Detect the intent of the user query."""
    user_input_lower = user_input.lower()
    
    # Check Database Intent (Customer Details)
    customer_names = _get_all_customer_names()
    for name in customer_names:
        if name.lower() in user_input_lower and any(k in user_input_lower for k in ["status", "order", "where", "check", "track", "delivery", "details", "fetch"]):
            return {"intent": "database", "name": name}
    
    # Catch edge cases where name might be combined like John123
    if "customer" in user_input_lower and ("details" in user_input_lower or "fetch" in user_input_lower):
        # Extract potential name
        words = user_input_lower.split()
        for i, w in enumerate(words):
            if w == "customer" and i + 1 < len(words):
                name = words[i+1]
                if name not in ["details", "is", "the"]:
                    return {"intent": "database", "name": name}
    
    # Check Image Intent
    if any(w in user_input_lower for w in ["image", "photo", "pic", "picture", "show me image"]):
        return {"intent": "image"}
        
    # Check Audio Intent
    if any(w in user_input_lower for w in ["audio", "listen", "sound", "song", "music", "play"]):
        return {"intent": "audio"}
        
    # Check Video Intent
    if any(w in user_input_lower for w in ["video", "clip", "watch", "show installation video", "show video"]):
        return {"intent": "video"}
        
    # Default to FAQ / Knowledge
    return {"intent": "faq"}

def agent_decision(user_input: str):
    """
    Agent determines if the user is asking a customer service question, 
    multimedia query, or a general knowledge query.
    """
    intent_data = intent_detection(user_input)
    intent = intent_data["intent"]
    print(f"Agent detected intent: {intent}")
    
    if intent == "database":
        return {"tool": "get_status", "args": {"name": intent_data.get("name", "")}}
        
    elif intent == "image":
        results = get_image_with_clip(user_input, top_k=1)
        if results:
            return {"tool": "render_media", "args": {"media_type": "image", "result": results[0]}}
        else:
            return {"response": "Sorry, I couldn't find an image matching your request."}
            
    elif intent == "audio":
        results = get_audio_with_model(user_input, top_k=1)
        if results:
            return {"tool": "render_media", "args": {"media_type": "audio", "result": results[0]}}
        else:
            return {"response": "Sorry, I couldn't find an audio matching your request."}
            
    elif intent == "video":
        results = get_video_with_model(user_input, top_k=1)
        if results:
            return {"tool": "render_media", "args": {"media_type": "video", "result": results[0]}}
        else:
            return {"response": "Sorry, I couldn't find a video matching your request."}
            
    elif intent == "faq":
        print(f"Agent routing query to Vector Search + LLM: '{user_input}'")
        
        # Step 1: Retrieve context
        try:
            top_docs, scores = retrieve(user_input, top_k=3)
            
            if not top_docs or (scores and scores[0] < 0.2): # Low confidence or no docs
                # Try hybrid tools as fallback if FAQ fails
                kb_response = search_hybrid_knowledge_base(user_input)
                if kb_response["status"] == "success" and kb_response["results"]:
                    # return wiki results
                    return {
                        "tool": "render_wiki_results",
                        "args": {
                            "query": user_input,
                            "results": kb_response["results"],
                            "expanded": kb_response["expanded"],
                            "source": kb_response.get("source", "wikipedia")
                        }
                    }
                return {"response": "I couldn't find an answer to your question in the FAQ or the Knowledge Base."}
                
            # Step 2: Query LLM
            prompt = build_prompt(user_input, top_docs)
            answer = ask_llama(prompt)
            
            return {"response": answer}
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error in FAQ flow: {e}")
            return {"response": "There was an error processing your FAQ request."}