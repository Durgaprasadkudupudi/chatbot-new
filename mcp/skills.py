import sqlite3
import os
from mcp.india_tools import query_india_knowledge, get_india_media, get_audio_by_language

# MCP Skill - Implements the get_customer_status skill
def get_customer_status(name):
    conn = sqlite3.connect("orders.db")
    cursor = conn.cursor()

    cursor.execute("SELECT status FROM customers WHERE LOWER(name)=?", (name.lower(),))
    result = cursor.fetchone()

    conn.close()

    if result:
        return f"{name}'s order is {result[0]}."
    
    #  FIX: clean not found message
    return f"{name} not found in database."

# 🔹 INDIA KNOWLEDGE SKILLS
def search_india_text(query):
    """Search Wikipedia corpus about India"""
    results = query_india_knowledge(query)
    if isinstance(results, str): return results
    
    formatted = "\n\n".join([f"Source: {r['title']}\n{r['content']}" for r in results])
    return formatted if formatted else "No relevant information found in India text corpus."

def search_india_media(topic):
    """Find photos and videos about India"""
    media = get_india_media(topic)
    if not media: return f"No photos or videos found for '{topic}'."
    
    response = "Found the following media:\n"
    for m in media:
        response += f"- [{m['modality'].upper()}] {m['title']}: {m['description']} (File: {m['path']})\n"
    return response

def get_indian_audio(language_code):
    """Get audio clip for a specific language"""
    audio = get_audio_by_language(language_code)
    if not audio: return f"No audio found for language code '{language_code}'."
    
    return f"Audio found: {audio['title']} - {audio['description']} (File: {audio['path']})"