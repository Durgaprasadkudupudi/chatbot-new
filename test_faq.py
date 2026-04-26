#!/usr/bin/env python
"""Quick test of FAQ system"""
from Rag.simple_faq import get_faq_answer

# Test queries
test_queries = [
    "Can I cancel my order?",
    "How to track my order?",
    "What is the refund policy?",
]

print("=" * 60)
print("TESTING FAQ SYSTEM")
print("=" * 60)

for query in test_queries:
    print(f"\nQuery: {query}")
    answer = get_faq_answer(query)
    print(f"Answer: {answer}")
    print("-" * 60)

print("✅ FAQ System Test Complete!")
