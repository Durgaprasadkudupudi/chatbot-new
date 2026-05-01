import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from mcp.agent import agent_decision

queries = [
    "Fetch customer Sahitha details",
    "Show me image of my shipped product",
    "Play warranty instructions audio",
    "Show installation video",
    "How to return a product?"
]

print("Testing agent_decision...")
for q in queries:
    print(f"\nQuery: {q}")
    print(agent_decision(q))

