import sqlite3
import json
import requests
import re

# LLM-based agent using Ollama/Llama 
# LLM-based agent using Ollama/Llama 
# MCP Tool definitions - Define available skills/tools for the agent
TOOLS = [
    {"name": "get_status", "description": "Get customer order status using name", "parameters": {"name": "string"}},
    {"name": "search_india_text", "description": "Search Wikipedia corpus about India", "parameters": {"query": "string"}},
    {"name": "search_india_media", "description": "Find photos/videos about India by topic", "parameters": {"topic": "string"}},
    {"name": "get_indian_audio", "description": "Get audio clip for a language code (hi, te, ta, etc.)", "parameters": {"language_code": "string"}}
]

# Ollama configuration
OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"  


def _get_all_customer_names():
    conn = sqlite3.connect("orders.db")
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM customers")
    results = [row[0] for row in cursor.fetchall()]
    conn.close()
    return results


def _extract_customer_name_from_text(user_input: str, customer_names: list):
    """
    Fallback: Try to match customer names in the user input using fuzzy matching
    """
    text_lower = user_input.lower()
    for name in customer_names:
        if name.lower() in text_lower:
            return name
    return None


def agent_decision(user_input: str):
    """
    Orchestrator Agent: Decides whether to use Customer Service tools or India Knowledge tools.
    """
    
    customer_names = _get_all_customer_names()
    names_list = ", ".join(customer_names)
    
    # 🔹 Quick Keyword Pre-check (Heuristic for speed/reliability)
    user_input_lower = user_input.lower()
    
    # 1. Media check
    if any(k in user_input_lower for k in ["photo", "image", "picture", "video", "clip"]):
        topics = {
            "taj mahal": ["taj", "mahal"],
            "indian railways": ["railway", "train"],
            "kathakali dance": ["kathakali", "dance", "performance"],
            "kerala": ["kerala", "backwaters"],
            "varanasi": ["varanasi", "ghat"],
            "madurai": ["madurai", "temple"],
            "indian cuisine": ["cuisine", "food", "dish", "curry"],
            "holi": ["holi", "color"]
        }
        for topic, keywords in topics.items():
            if topic in user_input_lower or any(k in user_input_lower for k in keywords):
                return {"tool": "search_india_media", "args": {"topic": topic}}
    
    # 🔹 Domain Detection (needed for fallbacks)
    india_keywords = ["india", "taj mahal", "cuisine", "holi", "kathak", "railway", "kerala", "varanasi", "madurai", "audio", "video", "photo", "language", "hindi", "tamil", "telugu", "train", "food", "dance"]
    is_india_query = any(k in user_input_lower for k in india_keywords)
    
    # 2. Audio check
    lang_map = {"hindi": "hi", "tamil": "ta", "telugu": "te", "bengali": "bn", "marathi": "mr", "gujarati": "gu", "malayalam": "ml", "kannada": "kn", "punjabi": "pa", "urdu": "ur", "sanskrit": "sa"}
    for lang, code in lang_map.items():
        if lang in user_input_lower:
            return {"tool": "get_indian_audio", "args": {"language_code": code}}
            
    # 3. Status check
    for name in customer_names:
        if name.lower() in user_input_lower and any(k in user_input_lower for k in ["status", "order", "where", "check"]):
            return {"tool": "get_status", "args": {"name": name}}

    system_prompt = f"""You are a multi-domain assistant. You handle two types of queries:
1. **Customer Service**: Checking order status for Sahitha, Rahul, or Ananya.
2. **India Knowledge Base**: Answering questions about India (History, Culture, Media).

Available Tools:
- get_status(name): For customer order status.
- search_india_text(query): Search Wikipedia articles about India.
- search_india_media(topic): Find photos/videos of monuments, dance, etc.
- get_indian_audio(language_code): Get audio clips in specific languages (hi, te, ta, bn, mr, gu, ml, kn, pa, ur, sa, en).

Available Customers: {names_list}

IMPORTANT:
- If the user asks about India, use the India tools.
- If the user asks about a person's status, use get_status.
- If multiple tools are needed (e.g., "Show me a photo and tell me about Taj Mahal"), pick the best one or describe both.

Always respond with valid JSON in this format:
{{"intent": "tool_call" | "chat" | "out_of_scope", "tool_name": "name", "args": {{...}}, "message": "response"}}

User message: {user_input}"""

    try:
        # Make request to Ollama
        response = requests.post(
            OLLAMA_API_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": system_prompt,
                "stream": False,
                "temperature": 0.1 
            },
            timeout=60  # Increased timeout
        )
        
        if response.status_code == 200:
            result = response.json()
            response_text = result.get("response", "").strip()
            
            try:
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    json_str = response_text[json_start:json_end]
                    parsed = json.loads(json_str)
                    
                    intent = parsed.get("intent", "chat")
                    tool_name = parsed.get("tool_name", "")
                    args = parsed.get("args", {})
                    
                    if intent == "tool_call" and tool_name:
                        # Special handling for get_status to ensure name is correct
                        if tool_name == "get_status":
                            c_name = args.get("name", "")
                            if c_name not in customer_names:
                                fallback = _extract_customer_name_from_text(user_input, customer_names)
                                if fallback: args["name"] = fallback
                        
                        return {"tool": tool_name, "args": args}
                    
                    return {"response": parsed.get("message", "I can help you with customer orders or information about India.")}
            except:
                pass
        
        # Fallback logic if LLM output is messy or 200 but failed parsing
        if is_india_query:
            return {"tool": "search_india_text", "args": {"query": user_input}}
        
        fallback_name = _extract_customer_name_from_text(user_input, customer_names)
        if fallback_name:
            return {"tool": "get_status", "args": {"name": fallback_name}}
            
        return {"response": "I can help you with customer orders or information about India. What would you like to know?"}
            
    except Exception as e:
        # Final fallback even on timeout/connection error
        if is_india_query:
            # If it's an India query, try media search first if keywords match, else text
            if any(k in user_input_lower for k in ["photo", "video", "image"]):
                for k in ["taj mahal", "holi", "kathak", "kerala", "varanasi", "madurai", "cuisine"]:
                    if k in user_input_lower:
                        return {"tool": "search_india_media", "args": {"topic": k}}
            return {"tool": "search_india_text", "args": {"query": user_input}}
            
        fallback_name = _extract_customer_name_from_text(user_input, customer_names)
        if fallback_name:
            return {"tool": "get_status", "args": {"name": fallback_name}}
            
        return {"response": f"The AI is currently slow or unavailable, but I can still try to help with basic requests. (Error: {str(e)})"}
