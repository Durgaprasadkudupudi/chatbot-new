"""Simple FAQ Retrieval wrapper that follows the RAG architecture.

This module delegates retrieval to `Rag.retriever` and, when relevant
FAQs are found (top-3, similarity >= 0.5), uses the LLM to generate
clean answers. If no relevant FAQ is found, returns None so the
MCP agent fallback can run.
"""

from Rag.retriever import retrieve, build_prompt, ask_llama


def get_faq_answer(query, top_k=3, relevance_threshold=0.5):
    """Retrieve relevant FAQs and return an LLM-generated answer.

    - top_k: number of nearest neighbours to request from FAISS
    - relevance_threshold: minimum similarity score to include in context
    Returns: string answer or None
    """
    try:
        docs, scores = retrieve(query, top_k=top_k)
        if not docs:
            return None

        # Filter docs by threshold
        relevant = [d for d, s in zip(docs, scores) if s >= relevance_threshold]
        if not relevant:
            return None

        # Build prompt and ask LLM to produce a clean answer
        prompt = build_prompt(query, relevant)
        answer = ask_llama(prompt)
        return answer
    except Exception as e:
        print(f"simple_faq error: {e}")
        return None


# Quick manual test
if __name__ == "__main__":
    q = "How to track my order?"
    print(get_faq_answer(q))
