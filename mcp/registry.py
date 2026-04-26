# MCP Registry - Central registration of all skills used by Llama LLM agent
from mcp.skills import get_customer_status, search_india_text, search_india_media, get_indian_audio

# MCP tool registry - Maps tool names to skill functions for LLM agent to invoke
TOOLS = {
    "get_status": {
        "function": get_customer_status,
        "description": "Get customer order status using name",
        "parameters": ["name"]
    },
    "search_india_text": {
        "function": search_india_text,
        "description": "Search Wikipedia corpus for information about India",
        "parameters": ["query"]
    },
    "search_india_media": {
        "function": search_india_media,
        "description": "Find photos or videos about a specific topic in India",
        "parameters": ["topic"]
    },
    "get_indian_audio": {
        "function": get_indian_audio,
        "description": "Get audio clip for a specific Indian language (hi, ta, te, bn, etc.)",
        "parameters": ["language_code"]
    }
}